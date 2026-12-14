"""Batch mode: run a whole choice experiment through the providers' batch APIs (50% price, no
per-minute rate limits), then let the normal runner finish from the cache.

  python -m bcmvp.batch export configs/q1_full.yaml          # one JSONL per model, cache misses only
  python -m bcmvp.batch submit configs/q1_full.yaml          # OpenAI / Anthropic: upload + create batch
  python -m bcmvp.batch fetch  configs/q1_full.yaml          # poll; download finished results; ingest
  python -m bcmvp.batch ingest configs/q1_full.yaml <model-name> <results.jsonl>   # manual path (Gemini)
  python -m bcmvp.run configs/q1_full.yaml                   # all cache hits -> decisions.jsonl

Request ids are the cache keys (sha256 hex, 64 chars), so ingest writes straight into the cache.
Multi-turn negotiations (Q2) cannot be batched: each turn depends on the previous one.

Status: export + ingest are covered by tests/test_batch.py. submit/fetch follow the public API docs
(OpenAI Batch, Anthropic Message Batches) but have NOT been run against live APIs yet.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

import yaml

from .core.llm import DiskCache, LLMResult, ModelSpec, call_key
from .design.render import render
from .run import ROOT, build_scenarios

BATCH_DISCOUNT = 0.5


def _items(cfg: dict, spec: ModelSpec, cache: DiskCache, limit: int | None = None):
    scenarios = build_scenarios(cfg)[:limit] if limit else build_scenarios(cfg)
    for sc in scenarios:
        msgs = render(sc)
        for s in range(cfg.get("samples", 1)):
            key = call_key(spec, msgs, s)
            hit = cache.get(key)
            if hit is None or hit.get("error"):
                yield key, msgs


def request_line(spec: ModelSpec, key: str, messages: list[dict]) -> dict:
    if spec.provider == "anthropic":
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        params = {"model": spec.model, "max_tokens": spec.max_tokens,
                  "messages": [m for m in messages if m["role"] != "system"], **spec.extra}
        if system:
            params["system"] = system
        if spec.temperature is not None:
            params["temperature"] = spec.temperature
        return {"custom_id": key, "params": params}
    if spec.extra.get("batch_format") == "gemini":
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        gen = {"maxOutputTokens": spec.max_tokens}
        if spec.temperature is not None:
            gen["temperature"] = spec.temperature
        req = {"contents": [{"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
                            for m in messages if m["role"] != "system"], "generationConfig": gen}
        if system:
            req["systemInstruction"] = {"parts": [{"text": system}]}
        return {"key": key, "request": req}
    body = {"model": spec.model, "messages": messages}
    if spec.max_tokens:
        body["max_completion_tokens" if spec.extra.get("new_tokens_param") else "max_tokens"] = spec.max_tokens
    if spec.temperature is not None:
        body["temperature"] = spec.temperature
    body.update({k: v for k, v in spec.extra.items() if k not in ("new_tokens_param", "batch_format")})
    return {"custom_id": key, "method": "POST", "url": "/v1/chat/completions", "body": body}


def parse_result_line(spec: ModelSpec, line: dict) -> tuple[str, LLMResult] | None:
    """Provider result line -> (cache key, LLMResult). Returns None for failed requests."""
    if "result" in line:  # Anthropic
        if line["result"].get("type") != "succeeded":
            return None
        msg = line["result"]["message"]
        text = "".join(b.get("text", "") for b in msg.get("content", []) if b.get("type") == "text")
        ti, to = msg["usage"].get("input_tokens", 0), msg["usage"].get("output_tokens", 0)
        key = line["custom_id"]
    elif "key" in line:  # Gemini
        resp = line.get("response")
        if not resp or not resp.get("candidates"):
            return None
        parts = resp["candidates"][0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        um = resp.get("usageMetadata", {})
        ti, to = um.get("promptTokenCount", 0), um.get("candidatesTokenCount", 0)
        key = line["key"]
    else:  # OpenAI
        resp = line.get("response") or {}
        if line.get("error") or resp.get("status_code") != 200:
            return None
        body = resp["body"]
        text = body["choices"][0]["message"].get("content") or ""
        ti, to = body.get("usage", {}).get("prompt_tokens", 0), body.get("usage", {}).get("completion_tokens", 0)
        key = line["custom_id"]
    usd = (ti / 1e6 * spec.price_in + to / 1e6 * spec.price_out) * BATCH_DISCOUNT
    return key, LLMResult(text, int(ti), int(to), usd, 0.0, False)


def export(cfg: dict, out_dir: Path, cache: DiskCache, limit: int | None = None) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for m in cfg["models"]:
        spec = ModelSpec(**m)
        if spec.provider == "scripted":
            continue
        n = 0
        with (out_dir / f"{spec.name}.requests.jsonl").open("w") as f:
            for key, msgs in _items(cfg, spec, cache, limit):
                f.write(json.dumps(request_line(spec, key, msgs)) + "\n")
                n += 1
        counts[spec.name] = n
    return counts


def ingest(spec: ModelSpec, results: Path, cache: DiskCache) -> dict[str, int]:
    ok = bad = 0
    for raw in results.read_text().splitlines():
        if not raw.strip():
            continue
        parsed = parse_result_line(spec, json.loads(raw))
        if parsed is None:
            bad += 1
            continue
        key, res = parsed
        cache.put(key, {**res.__dict__, "cached": False})
        ok += 1
    cache.flush()
    return {"ingested": ok, "failed": bad}


# ---- live submit / fetch (not yet exercised against real APIs) -----------------------------------
async def submit(spec: ModelSpec, requests: Path, state: dict) -> None:
    import httpx

    async with httpx.AsyncClient(timeout=300) as http:
        if spec.provider == "anthropic":
            base = os.environ.get(spec.base_url_env, "https://api.anthropic.com").rstrip("/")
            reqs = [json.loads(x) for x in requests.read_text().splitlines() if x.strip()]
            ids = []
            for i in range(0, len(reqs), 50_000):  # API limit is 100k requests or 256 MB per batch
                r = await http.post(f"{base}/v1/messages/batches", json={"requests": reqs[i:i + 50_000]},
                                    headers={"x-api-key": os.environ[spec.api_key_env], "anthropic-version": "2023-06-01"})
                r.raise_for_status()
                ids.append(r.json()["id"])
            state[spec.name] = {"provider": "anthropic", "batch_ids": ids}
        else:
            base = os.environ.get(spec.base_url_env, "https://api.openai.com/v1").rstrip("/")
            h = {"Authorization": f"Bearer {os.environ[spec.api_key_env]}"}
            lines = [x for x in requests.read_text().splitlines() if x.strip()]
            ids = []
            for i in range(0, len(lines), 50_000):  # API limit: 50k requests / 200 MB per file
                up = await http.post(f"{base}/files", headers=h, data={"purpose": "batch"},
                                     files={"file": ("requests.jsonl", "\n".join(lines[i:i + 50_000]).encode())})
                up.raise_for_status()
                b = await http.post(f"{base}/batches", headers=h, json={
                    "input_file_id": up.json()["id"], "endpoint": "/v1/chat/completions", "completion_window": "24h"})
                b.raise_for_status()
                ids.append(b.json()["id"])
            state[spec.name] = {"provider": "openai", "batch_ids": ids}


async def fetch(spec: ModelSpec, st: dict, out_dir: Path, cache: DiskCache) -> dict:
    import httpx

    report = {"done": 0, "pending": 0, "ingested": 0, "failed": 0}
    async with httpx.AsyncClient(timeout=300) as http:
        for bid in st["batch_ids"]:
            if st["provider"] == "anthropic":
                base = os.environ.get(spec.base_url_env, "https://api.anthropic.com").rstrip("/")
                h = {"x-api-key": os.environ[spec.api_key_env], "anthropic-version": "2023-06-01"}
                info = (await http.get(f"{base}/v1/messages/batches/{bid}", headers=h)).json()
                if info.get("processing_status") != "ended":
                    report["pending"] += 1
                    continue
                text = (await http.get(info["results_url"], headers=h)).text
            else:
                base = os.environ.get(spec.base_url_env, "https://api.openai.com/v1").rstrip("/")
                h = {"Authorization": f"Bearer {os.environ[spec.api_key_env]}"}
                info = (await http.get(f"{base}/batches/{bid}", headers=h)).json()
                if info.get("status") != "completed":
                    report["pending"] += 1
                    continue
                text = (await http.get(f"{base}/files/{info['output_file_id']}/content", headers=h)).text
            p = out_dir / f"{spec.name}.{bid}.results.jsonl"
            p.write_text(text)
            r = ingest(spec, p, cache)
            report["done"] += 1
            report["ingested"] += r["ingested"]
            report["failed"] += r["failed"]
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "submit", "fetch", "ingest"])
    ap.add_argument("config", type=Path)
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    cache = DiskCache(ROOT / cfg.get("cache_dir", "cache"))
    out_dir = ROOT / cfg.get("out_dir", "runs") / cfg["experiment"] / "batch"
    specs = {m["name"]: ModelSpec(**m) for m in cfg["models"]}
    state_path = out_dir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if a.cmd == "export":
        print(json.dumps(export(cfg, out_dir, cache, a.limit), indent=1))
    elif a.cmd == "ingest":
        name, results = a.rest
        print(json.dumps(ingest(specs[name], Path(results), cache)))
    elif a.cmd == "submit":
        for name, spec in specs.items():
            req = out_dir / f"{name}.requests.jsonl"
            if spec.provider != "scripted" and req.exists() and req.stat().st_size and name not in state:
                asyncio.run(submit(spec, req, state))
                state_path.write_text(json.dumps(state, indent=1))
        print(json.dumps(state, indent=1))
    else:
        for name, st in state.items():
            print(name, json.dumps(asyncio.run(fetch(specs[name], st, out_dir, cache))))


if __name__ == "__main__":
    main()
