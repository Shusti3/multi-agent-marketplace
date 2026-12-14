"""Async LLM access for BearClaw MVP experiments.

One interface for every provider we use:
  - "openai"    : any OpenAI-compatible chat endpoint (OpenAI, Azure OpenAI v1 endpoint,
                  Gemini's OpenAI-compatible endpoint, Ollama, vLLM). Set base_url + api_key env.
  - "anthropic" : Anthropic Messages API.
  - "scripted"  : no network. A ScriptedAgent decides (used for dry runs and estimator checks).

Every call is cached on disk by sha256(model spec + messages + sample index), so a rerun of the
same config never pays twice, and every call is metered (tokens, USD, latency).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

try:  # httpx ships with the openai/anthropic SDKs that the upstream repo already installs
    import httpx
except ImportError:  # pragma: no cover - scripted mode needs no network
    httpx = None  # type: ignore


@dataclass
class ModelSpec:
    """One model under test. Prices are USD per 1M tokens (input, output); check before a run."""

    name: str  # short label used in datasets, e.g. "gpt-sol", "claude", "gemini-flash"
    provider: str  # openai | anthropic | scripted
    model: str = ""  # provider model id
    base_url_env: str = "OPENAI_BASE_URL"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float | None = None  # None = provider default; we log what was used
    max_tokens: int = 600
    price_in: float = 0.0
    price_out: float = 0.0
    concurrency: int = 16
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. {"reasoning_effort": "low"}


@dataclass
class LLMResult:
    text: str
    tokens_in: int
    tokens_out: int
    usd: float
    latency_s: float
    cached: bool
    error: str | None = None


class Meter:
    def __init__(self) -> None:
        self.calls = 0
        self.cached = 0
        self.errors = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.usd = 0.0

    def add(self, r: LLMResult) -> None:
        self.calls += 1
        self.cached += int(r.cached)
        self.errors += int(r.error is not None)
        if not r.cached:
            self.tokens_in += r.tokens_in
            self.tokens_out += r.tokens_out
            self.usd += r.usd

    def summary(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "cached": self.cached,
            "errors": self.errors,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "usd": round(self.usd, 4),
        }


class DiskCache:
    """One JSON file per call under cache_dir/<2 hex>/<hash>.json. Safe for concurrent writers."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        p = self._path(key)
        if p.exists():
            try:
                return json.loads(p.read_text())
            except json.JSONDecodeError:
                return None
        return None

    def put(self, key: str, value: dict) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(value))
        tmp.replace(p)


def call_key(spec: ModelSpec, messages: list[dict], sample: int) -> str:
    payload = {
        "provider": spec.provider,
        "model": spec.model or spec.name,
        "temperature": spec.temperature,
        "max_tokens": spec.max_tokens,
        "extra": spec.extra,
        "messages": messages,
        "sample": sample,  # repeat index: same prompt, independent draw
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


ScriptedAgent = Callable[[list[dict], dict], str]


class LLMClient:
    """Async client with cache, retries, per-model concurrency and a cost meter."""

    def __init__(
        self,
        cache_dir: str | Path,
        scripted: dict[str, ScriptedAgent] | None = None,
        max_retries: int = 5,
        timeout_s: float = 120.0,
    ) -> None:
        self.cache = DiskCache(cache_dir)
        self.scripted = scripted or {}
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.meters: dict[str, Meter] = {}
        self._sems: dict[str, asyncio.Semaphore] = {}
        self._http = None

    def meter(self, name: str) -> Meter:
        return self.meters.setdefault(name, Meter())

    def _sem(self, spec: ModelSpec) -> asyncio.Semaphore:
        if spec.name not in self._sems:
            self._sems[spec.name] = asyncio.Semaphore(spec.concurrency)
        return self._sems[spec.name]

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()

    async def complete(
        self, spec: ModelSpec, messages: list[dict], sample: int = 0, context: dict | None = None
    ) -> LLMResult:
        key = call_key(spec, messages, sample)
        hit = self.cache.get(key)
        if hit is not None and hit.get("error") is None:
            r = LLMResult(**{**hit, "cached": True})
            self.meter(spec.name).add(r)
            return r
        async with self._sem(spec):
            r = await self._call_with_retries(spec, messages, sample, context or {})
        if r.error is None:
            self.cache.put(key, {**r.__dict__, "cached": False})
        self.meter(spec.name).add(r)
        return r

    async def _call_with_retries(
        self, spec: ModelSpec, messages: list[dict], sample: int, context: dict
    ) -> LLMResult:
        last = "unknown"
        for attempt in range(self.max_retries):
            t0 = time.monotonic()
            try:
                if spec.provider == "scripted":
                    text = self.scripted[spec.name](messages, {**context, "sample": sample})
                    return LLMResult(text, 0, 0, 0.0, time.monotonic() - t0, False)
                if spec.provider == "openai":
                    text, ti, to = await self._openai(spec, messages)
                elif spec.provider == "anthropic":
                    text, ti, to = await self._anthropic(spec, messages)
                else:
                    raise ValueError(f"unknown provider {spec.provider}")
                usd = ti / 1e6 * spec.price_in + to / 1e6 * spec.price_out
                return LLMResult(text, ti, to, usd, time.monotonic() - t0, False)
            except Exception as e:  # noqa: BLE001 - retry any transport/provider error
                last = f"{type(e).__name__}: {e}"[:500]
                status = getattr(getattr(e, "response", None), "status_code", None)
                if status in (400, 401, 403, 404):
                    break  # not retryable
                await asyncio.sleep(min(60, 2**attempt + random.random()))
        return LLMResult("", 0, 0, 0.0, 0.0, False, error=last)

    def _client(self):
        if httpx is None:
            raise RuntimeError("httpx not installed; run inside the repo's uv environment")
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=self.timeout_s)
        return self._http

    async def _openai(self, spec: ModelSpec, messages: list[dict]) -> tuple[str, int, int]:
        base = os.environ.get(spec.base_url_env, "https://api.openai.com/v1").rstrip("/")
        key = os.environ[spec.api_key_env]
        body: dict[str, Any] = {"model": spec.model, "messages": messages}
        if spec.max_tokens:
            body["max_completion_tokens" if spec.extra.get("new_tokens_param") else "max_tokens"] = spec.max_tokens
        if spec.temperature is not None:
            body["temperature"] = spec.temperature
        body.update({k: v for k, v in spec.extra.items() if k not in ("new_tokens_param", "batch_format")})
        resp = await self._client().post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}", "api-key": key},
            json=body,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"].get("content") or ""
        usage = data.get("usage") or {}
        return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

    async def _anthropic(self, spec: ModelSpec, messages: list[dict]) -> tuple[str, int, int]:
        base = os.environ.get(spec.base_url_env, "https://api.anthropic.com").rstrip("/")
        key = os.environ[spec.api_key_env]
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        conv = [m for m in messages if m["role"] != "system"]
        body: dict[str, Any] = {"model": spec.model, "max_tokens": spec.max_tokens, "messages": conv}
        if system:
            body["system"] = system
        if spec.temperature is not None:
            body["temperature"] = spec.temperature
        body.update(spec.extra)
        resp = await self._client().post(
            f"{base}/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            json=body,
        )
        resp.raise_for_status()
        data = resp.json()
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage") or {}
        return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


def parse_json_reply(text: str) -> dict | None:
    """Pull the last JSON object out of a model reply (models sometimes wrap it in prose/fences)."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    end = text.rfind("}")
    while end != -1:
        start = text.rfind("{", 0, end)
        while start != -1:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                start = text.rfind("{", 0, start)
        end = text.rfind("}", 0, end)
    return None
