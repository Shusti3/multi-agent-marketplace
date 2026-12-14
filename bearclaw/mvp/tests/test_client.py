"""LLM client plumbing: call log + telemetry, retries, cache layouts, bounded concurrency. No network."""
import asyncio
import json
from pathlib import Path

import pandas as pd

from bcmvp import telemetry
from bcmvp.core.llm import DiskCache, LLMClient, ModelSpec, call_key
from bcmvp.design.scenarios import load_world, q1_scenarios
from bcmvp.modules.choice import run_choices
from bcmvp.modules.scripted import SCRIPTED

ROOT = Path(__file__).resolve().parents[1]

MSG = [{"role": "user", "content": "hi"}]


class HTTPError(Exception):
    def __init__(self, status, headers=None):
        super().__init__(f"status {status}")
        self.response = type("R", (), {"status_code": status, "headers": headers or {}})()


def test_call_log_retries_and_telemetry(tmp_path, monkeypatch):
    slept = []

    async def fake_sleep(s):
        slept.append(s)

    monkeypatch.setattr("bcmvp.core.llm.asyncio.sleep", fake_sleep)
    fails = {"flaky": 2}

    def flaky(messages, ctx):  # fails twice with 429 (Retry-After 7 s), then answers
        if fails["flaky"]:
            fails["flaky"] -= 1
            raise HTTPError(429, {"retry-after": "7"})
        return '{"choice": "A"}'

    def denied(messages, ctx):
        raise HTTPError(401)

    def down(messages, ctx):
        raise HTTPError(503)

    log = tmp_path / "run" / "calls.jsonl"
    client = LLMClient(tmp_path / "cache", scripted={"flaky": flaky, "denied": denied, "down": down, "ok": lambda m, c: "{}"},
                       max_retries=3, call_log=log)

    async def go():
        spec = lambda n: ModelSpec(name=n, provider="scripted")  # noqa: E731
        r1 = await client.complete(spec("flaky"), MSG)
        r2 = await client.complete(spec("denied"), MSG)
        r3 = await client.complete(spec("down"), MSG)
        for s in range(5):
            await client.complete(spec("ok"), MSG, sample=s)
        for s in range(5):  # second pass: cache hits
            await client.complete(spec("ok"), MSG, sample=s)
        await client.aclose()
        return r1, r2, r3

    r1, r2, r3 = asyncio.run(go())
    assert (r1.error, r1.attempts) == (None, 3) and slept[:2] == [7.0, 7.0]   # Retry-After honoured
    assert (r2.attempts, r2.status) == (1, 401) and "401" in r2.error         # not retryable
    assert (r3.attempts, r3.status) == (3, 503) and len(slept) == 4           # no sleep after the last try
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(rows) == 13
    assert {"ts", "run_id", "model", "provider", "key", "cached", "latency_s", "total_s", "tokens_in", "tokens_out",
            "usd", "attempts", "status", "error"} <= set(rows[0])
    assert rows[0]["key"] == call_key(ModelSpec(name="flaky", provider="scripted"), MSG, 0)
    t = telemetry.summarize(telemetry.load(tmp_path / "run")).set_index("model")
    assert t.loc["ok", "calls"] == 10 and t.loc["ok", "cache_hit_rate"] == 0.5 and t.loc["ok", "error_rate"] == 0
    assert t.loc["flaky", "retry_rate"] == 1.0 and t.loc["flaky", "retries_per_call"] == 2.0
    assert t.loc["denied", "error_rate"] == 1.0 and t.loc["ALL", "calls"] == 13
    assert set(telemetry.errors(telemetry.load(tmp_path / "run"))["status"]) == {401, 503}


def test_telemetry_numbers():
    df = pd.DataFrame([
        {"ts": 10.0 + i, "run_id": "r", "model": "m", "cached": False, "latency_s": float(i + 1), "total_s": 1.0,
         "tokens_in": 600, "tokens_out": 20, "usd": 0.002, "attempts": 1, "status": 200, "error": None} for i in range(100)])
    r = telemetry.summarize(df).iloc[0]
    assert r["calls"] == 100 and r["window_s"] == 100.0 and r["calls_per_s"] == 1.0
    assert (r["latency_p50_s"], r["latency_p95_s"], r["latency_p99_s"]) == (50.5, 95.05, 99.01)
    assert r["tokens_per_s"] == 620.0 and abs(r["usd"] - 0.2) < 1e-9 and r["usd_per_1k_calls"] == 2.0


def test_cache_persists_and_reads_first_layout(tmp_path):
    c = DiskCache(tmp_path)
    c.put("ab" + "0" * 62, {"text": "new"})
    c.close()
    old = "cd" + "1" * 62  # first layout: one JSON file per call under <2 hex>/<hash>.json
    (tmp_path / "cd").mkdir()
    (tmp_path / "cd" / f"{old}.json").write_text(json.dumps({"text": "old"}))
    c2 = DiskCache(tmp_path)
    assert c2.get("ab" + "0" * 62) == {"text": "new"} and c2.get(old) == {"text": "old"} and c2.get("ef" + "2" * 62) is None
    assert not list(tmp_path.glob("ab/*"))  # no per-call files are written any more


def test_runner_is_bounded_and_lazy(tmp_path):
    scen = q1_scenarios(load_world(ROOT / "worlds" / "supplements.yaml"), 300, seed=4)
    state = {"now": 0, "peak": 0, "tasks": 0}

    async def slow(messages, ctx):
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        state["tasks"] = max(state["tasks"], len(asyncio.all_tasks()))
        await asyncio.sleep(0.002)
        state["now"] -= 1
        return SCRIPTED["scripted-q1"](messages, ctx)

    client = LLMClient(tmp_path / "cache", scripted={"slow": slow})
    spec = ModelSpec(name="slow", provider="scripted", concurrency=16)
    rows = asyncio.run(run_choices(client, scen, [spec], 2, tmp_path / "d.jsonl"))
    assert len(rows) == 300 * 2 * 5 and client.meter("slow").calls == 600
    assert state["peak"] == 16          # the pool is used fully and never exceeded
    assert state["tasks"] <= 16 + 2     # workers, not one task per call
    assert len((tmp_path / "d.jsonl").read_text().splitlines()) == 3000


def test_cache_commits_without_close(tmp_path):
    """A caller that never closes the client must not lose results: timer flush, and commit at exit."""
    async def go():
        client = LLMClient(tmp_path, scripted={"ok": lambda m, c: "{}"})
        await client.complete(ModelSpec(name="ok", provider="scripted"), MSG)
        key = call_key(ModelSpec(name="ok", provider="scripted"), MSG, 0)
        assert DiskCache(tmp_path).get(key) is None      # not committed yet: another connection cannot see it
        await asyncio.sleep(1.1)
        assert DiskCache(tmp_path).get(key) is not None  # the timer flushed it
        await client.complete(ModelSpec(name="ok", provider="scripted"), MSG, sample=1)
        return call_key(ModelSpec(name="ok", provider="scripted"), MSG, 1)

    key = asyncio.run(go())
    import gc
    gc.collect()                                          # client dropped without aclose(): the finalizer commits
    assert DiskCache(tmp_path).get(key) is not None


def test_http_path_against_local_server(tmp_path, monkeypatch):
    """The real httpx path (provider "openai") against a local OpenAI-shaped server: no LLM API involved."""
    import multiprocessing

    from bcmvp import bench
    from bcmvp.core import llm

    q = multiprocessing.Queue()
    srv = multiprocessing.Process(target=bench._serve, args=(q, 0.02), daemon=True)
    srv.start()
    try:
        monkeypatch.setenv("T_URL", f"http://127.0.0.1:{q.get(timeout=10)}")
        monkeypatch.setenv("T_KEY", "x")
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        spec = ModelSpec(name="local", provider="openai", model="m", base_url_env="T_URL", api_key_env="T_KEY",
                         price_in=1.0, price_out=10.0, concurrency=40)
        client = LLMClient(tmp_path / "cache", call_log=tmp_path / "run" / "calls.jsonl")
        peak = {"clients": 0}

        async def go():
            async def one(s):
                r = await client.complete(spec, MSG, sample=s)
                peak["clients"] = max(peak["clients"], len(client._https))
                return r
            rs = await asyncio.gather(*[one(s) for s in range(200)])
            await client.aclose()
            return rs

        rs = asyncio.run(go())
    finally:
        srv.terminate()
    assert all(r.error is None and r.status == 200 and r.text == bench.REPLY and r.tokens_in == 600 for r in rs)
    assert peak["clients"] == 40 // llm.HTTP_PER_CLIENT  # requests are spread over small httpx clients
    t = telemetry.summarize(telemetry.load(tmp_path / "run")).iloc[0]
    assert t["calls"] == 200 and t["error_rate"] == 0 and t["tokens_in"] == 200 * 600 and t["latency_p50_s"] >= 0.02
    assert abs(t["usd"] - 200 * (600 * 1.0 + 20 * 10.0) / 1e6) < 1e-9
