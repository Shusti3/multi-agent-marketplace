"""Async LLM access for BearClaw MVP experiments.

One interface for every provider we use:
  - "openai"    : any OpenAI-compatible chat endpoint (OpenAI, Azure OpenAI v1 endpoint,
                  Gemini's OpenAI-compatible endpoint, Ollama, vLLM). Set base_url + api_key env.
  - "anthropic" : Anthropic Messages API.
  - "scripted"  : no network. A ScriptedAgent decides (used for dry runs and estimator checks).

Every call is cached on disk by sha256(model spec + messages + sample index), so a rerun of the
same config never pays twice, and every call is metered (tokens, USD, latency). With call_log set,
every call also appends one JSON line of telemetry (read it with `python -m bcmvp.telemetry`).
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os
import random
import sqlite3
import time
import weakref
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
    rpm: float | None = None  # requests per minute cap (free tiers: e.g. 15); None = no cap
    reasoning: str | None = None  # the reasoning setting this model runs with, stated in the config
    # (design fix 3: confirmatory runs must pin it; the actual API parameter goes in `extra`)


@dataclass
class LLMResult:
    text: str
    tokens_in: int
    tokens_out: int
    usd: float
    latency_s: float
    cached: bool
    error: str | None = None
    attempts: int = 1  # tries made (1 = no retry)
    status: int | None = None  # HTTP status of the last try (None for scripted agents and transport errors)
    logprobs: list | None = None  # [[token, logprob], ...] of the FIRST output token, only when the model
    # spec asks for them (extra: {logprobs: true, top_logprobs: n}) and the provider returns them (lab probe mode)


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
    """Call cache in one SQLite file (cache_dir/cache.sqlite, WAL), keyed by call_key().

    One file per call (the first layout) cost a stat, a mkdir, a write and a rename per call on the
    event loop and left 100k+ small files. Writes are committed every `commit_every` puts, on
    flush()/close() and at interpreter exit; LLMClient also flushes within a second of a put. So a
    hard kill loses at most the last second of calls, and another process never waits long for the
    write lock. Entries of the first layout (cache_dir/<2 hex>/<hash>.json) are still read, so an
    existing cache keeps its hits.
    """

    def __init__(self, cache_dir: str | Path, commit_every: int = 500) -> None:
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.dir / "cache.sqlite", timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (k TEXT PRIMARY KEY, v TEXT NOT NULL) WITHOUT ROWID")
        self.db.commit()
        self.commit_every, self._pending = commit_every, 0
        self._fin = weakref.finalize(self, self.db.commit)  # commit what is pending if nobody closes us
        self._legacy = {p.name for p in self.dir.iterdir() if p.is_dir() and len(p.name) == 2}

    def get(self, key: str) -> dict | None:
        row = self.db.execute("SELECT v FROM calls WHERE k = ?", (key,)).fetchone()
        try:
            if row is not None:
                return json.loads(row[0])
            if key[:2] in self._legacy:
                p = self.dir / key[:2] / f"{key}.json"
                if p.exists():
                    return json.loads(p.read_text())
        except json.JSONDecodeError:
            pass
        return None

    def put(self, key: str, value: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO calls (k, v) VALUES (?, ?)", (key, json.dumps(value)))
        self._pending += 1
        if self._pending >= self.commit_every:
            self.flush()

    def flush(self) -> None:
        self.db.commit()
        self._pending = 0

    def close(self) -> None:
        self.flush()
        self._fin.detach()
        self.db.close()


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


# httpcore's connection pool rescans its connections on every request start and end (and once more
# per idle connection), so one httpx client slows down sharply as its open requests grow. Measured
# with httpcore 1.0.9 against a local server that answers in 0.5 s (python -m bcmvp.bench
# --provider http): 114 calls/s at 64 open requests, 85 at 256, 25 at 1,000. The client therefore
# spreads requests over several httpx clients with at most this many open requests each (they
# share one TLS context): 124, 458 and 661 calls/s at the same three levels.
HTTP_PER_CLIENT = 8

ScriptedAgent = Callable[[list[dict], dict], str]  # may also be an async function (bench: a sleeping agent)


class LLMClient:
    """Async client with cache, retries, per-model concurrency and a cost meter."""

    def __init__(
        self,
        cache_dir: str | Path,
        scripted: dict[str, ScriptedAgent] | None = None,
        max_retries: int = 5,
        timeout_s: float = 120.0,
        call_log: str | Path | None = None,
    ) -> None:
        self.cache = DiskCache(cache_dir)
        # telemetry: one buffered append-only handle for the whole run, one JSON line per call
        self.run_id = time.strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"
        self._log = None
        if call_log is not None:
            Path(call_log).parent.mkdir(parents=True, exist_ok=True)
            self._log = open(call_log, "a", buffering=1 << 16)
        self.scripted = scripted or {}
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.meters: dict[str, Meter] = {}
        self._sems: dict[str, asyncio.Semaphore] = {}
        self._pace_locks: dict[str, asyncio.Lock] = {}
        self._pace_next: dict[str, float] = {}
        self._https: list = []       # httpx clients, see HTTP_PER_CLIENT
        self._tls = None
        self._http_load: list[int] = []  # open requests per client
        self._flush_due = None  # timer handle: commit the cache within a second of a put

    def meter(self, name: str) -> Meter:
        return self.meters.setdefault(name, Meter())

    async def _pace(self, spec: ModelSpec) -> None:
        """Space request starts to respect spec.rpm (one lock per model; cache hits never wait)."""
        if not spec.rpm:
            return
        lock = self._pace_locks.setdefault(spec.name, asyncio.Lock())
        async with lock:
            gap = 60.0 / spec.rpm
            now = time.monotonic()
            wait = self._pace_next.get(spec.name, now) - now
            if wait > 0:
                await asyncio.sleep(wait)
            self._pace_next[spec.name] = max(now, self._pace_next.get(spec.name, now)) + gap

    def _sem(self, spec: ModelSpec) -> asyncio.Semaphore:
        if spec.name not in self._sems:
            self._sems[spec.name] = asyncio.Semaphore(spec.concurrency)
        return self._sems[spec.name]

    async def aclose(self) -> None:
        for http in self._https:
            await http.aclose()
        self._https, self._http_load = [], []
        self._flush_cache()
        if self._log is not None:
            self._log.close()
            self._log = None

    def _flush_cache(self) -> None:
        if self._flush_due is not None:
            self._flush_due.cancel()
            self._flush_due = None
        self.cache.flush()

    def _record(self, spec: ModelSpec, key: str, r: LLMResult, t0: float) -> None:
        self.meter(spec.name).add(r)
        if self._log is not None:
            self._log.write(json.dumps({
                "ts": round(time.time(), 3), "run_id": self.run_id, "model": spec.name, "provider": spec.provider,
                "key": key, "cached": r.cached, "latency_s": round(r.latency_s, 4),
                "total_s": round(time.monotonic() - t0, 4),  # queue wait + all tries + backoff
                "tokens_in": r.tokens_in, "tokens_out": r.tokens_out, "usd": 0.0 if r.cached else r.usd,
                "attempts": 0 if r.cached else r.attempts, "status": r.status, "error": r.error}) + "\n")

    async def complete(
        self, spec: ModelSpec, messages: list[dict], sample: int = 0, context: dict | None = None
    ) -> LLMResult:
        t0 = time.monotonic()
        key = call_key(spec, messages, sample)
        hit = self.cache.get(key)
        if hit is not None and hit.get("error") is None:
            r = LLMResult(**{**hit, "cached": True})
            self._record(spec, key, r, t0)
            return r
        async with self._sem(spec):
            await self._pace(spec)
            r = await self._call_with_retries(spec, messages, sample, context or {})
        if r.error is None:
            self.cache.put(key, {**r.__dict__, "cached": False})
            if self._flush_due is None:
                self._flush_due = asyncio.get_running_loop().call_later(1.0, self._flush_cache)
        self._record(spec, key, r, t0)
        return r

    async def _call_with_retries(
        self, spec: ModelSpec, messages: list[dict], sample: int, context: dict
    ) -> LLMResult:
        last, status, attempt = "unknown", None, 0
        for attempt in range(1, self.max_retries + 1):
            t0 = time.monotonic()
            try:
                if spec.provider == "scripted":
                    text = self.scripted[spec.name](messages, {**context, "sample": sample})
                    if inspect.isawaitable(text):
                        text = await text
                    return LLMResult(text, 0, 0, 0.0, time.monotonic() - t0, False, attempts=attempt)
                if spec.provider == "openai":
                    out = await self._openai(spec, messages)
                elif spec.provider == "anthropic":
                    out = await self._anthropic(spec, messages)
                else:
                    raise ValueError(f"unknown provider {spec.provider}")
                text, ti, to = out[:3]
                usd = ti / 1e6 * spec.price_in + to / 1e6 * spec.price_out
                return LLMResult(text, ti, to, usd, time.monotonic() - t0, False, attempts=attempt, status=200,
                                 logprobs=out[3] if len(out) > 3 else None)
            except EmptyReply as e:
                last, status = f"EmptyReply: {e}"[:500], 200
                break
            except Exception as e:  # noqa: BLE001 - retry any transport/provider error
                last = f"{type(e).__name__}: {e}"[:500]
                resp = getattr(e, "response", None)
                status = getattr(resp, "status_code", None)
                if status in (400, 401, 403, 404) or attempt == self.max_retries:
                    break  # not retryable, or out of tries (no point sleeping before giving up)
                wait = min(60, 2 ** (attempt - 1) + random.random())
                try:  # honour Retry-After (seconds) on 429 / 503
                    wait = max(wait, min(60.0, float(resp.headers.get("retry-after"))))
                except (AttributeError, TypeError, ValueError):
                    pass
                await asyncio.sleep(wait)
        return LLMResult("", 0, 0, 0.0, 0.0, False, error=last, attempts=attempt, status=status)

    async def _post(self, url: str, headers: dict, body: dict) -> dict:
        """POST on the first httpx client that has a free slot (keeps few connections warm)."""
        if httpx is None:
            raise RuntimeError("httpx not installed; run inside the repo's uv environment")
        i = next((k for k, n in enumerate(self._http_load) if n < HTTP_PER_CLIENT), None)
        if i is None:
            self._tls = self._tls or httpx.create_ssl_context()
            self._https.append(httpx.AsyncClient(timeout=self.timeout_s, verify=self._tls, limits=httpx.Limits(
                max_connections=HTTP_PER_CLIENT, max_keepalive_connections=HTTP_PER_CLIENT, keepalive_expiry=60)))
            self._http_load.append(0)
            i = len(self._https) - 1
        self._http_load[i] += 1
        try:
            resp = await self._https[i].post(url, headers=headers, json=body)
            resp.raise_for_status()
            return resp.json()
        finally:
            self._http_load[i] -= 1

    async def _openai(self, spec: ModelSpec, messages: list[dict]) -> tuple[str, int, int]:
        base = os.environ.get(spec.base_url_env, "https://api.openai.com/v1").rstrip("/")
        key = os.environ[spec.api_key_env]
        body: dict[str, Any] = {"model": spec.model, "messages": messages}
        if spec.max_tokens:
            body["max_completion_tokens" if spec.extra.get("new_tokens_param") else "max_tokens"] = spec.max_tokens
        if spec.temperature is not None:
            body["temperature"] = spec.temperature
        body.update({k: v for k, v in spec.extra.items() if k not in ("new_tokens_param", "batch_format")})
        data = await self._post(f"{base}/chat/completions", {"Authorization": f"Bearer {key}", "api-key": key}, body)
        text = data["choices"][0]["message"].get("content") or ""
        if not text.strip():
            raise EmptyReply(f"finish_reason={data['choices'][0].get('finish_reason')}")
        usage = data.get("usage") or {}
        ti, to = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        if not spec.extra.get("logprobs"):
            return text, ti, to
        try:  # top alternatives of the first output token; absent when the provider ignores the request
            top = data["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            return text, ti, to, [[t["token"], float(t["logprob"])] for t in top]
        except (KeyError, IndexError, TypeError):
            return text, ti, to, None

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
        body.update({k: v for k, v in spec.extra.items() if k not in ("new_tokens_param", "batch_format")})
        data = await self._post(f"{base}/v1/messages", {"x-api-key": key, "anthropic-version": "2023-06-01"}, body)
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        if not text.strip():
            raise EmptyReply(f"stop_reason={data.get('stop_reason')}")
        usage = data.get("usage") or {}
        return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))


class EmptyReply(RuntimeError):
    """The provider answered 200 but with no text (token cap hit, or all tokens spent on reasoning).
    Not retried (it would repeat) and never cached as a success."""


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
