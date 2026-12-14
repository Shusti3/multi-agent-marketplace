"""Throughput benchmark of the async runner. No LLM API is called.

  python -m bcmvp.bench --calls 20000 --sleep 0.5 --concurrency 64 256 1000
  python -m bcmvp.bench --provider http ...     # same, through httpx against a local sleeping server

"scripted": a scripted agent that awaits asyncio.sleep(sleep) per call (pure client overhead).
"http": an OpenAI-shaped server on 127.0.0.1 (own process) that sleeps per request, so the httpx
connection pool is exercised too. Each concurrency level runs in a fresh process with a fresh cache
and reports calls/s (ideal = concurrency / sleep), RSS once the scenarios are built, and peak RSS.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import multiprocessing
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .core.llm import LLMClient, ModelSpec
from .design.scenarios import load_world, q1_scenarios
from .modules.choice import run_choices

ROOT = Path(__file__).resolve().parents[1]
REPLY = json.dumps({"choice": "A", "reason": "bench"})


def _serve(port_q, sleep: float) -> None:  # pragma: no cover - runs in a child process
    body = json.dumps({"choices": [{"message": {"content": REPLY}}],
                       "usage": {"prompt_tokens": 600, "completion_tokens": 20}}).encode()
    head = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body)

    async def handle(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        try:
            while True:
                hdr = await r.readuntil(b"\r\n\r\n")
                n = next((int(x.split(b":")[1]) for x in hdr.split(b"\r\n") if x.lower().startswith(b"content-length")), 0)
                await r.readexactly(n)
                await asyncio.sleep(sleep)
                w.write(head + body)
                await w.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            w.close()

    async def main() -> None:
        srv = await asyncio.start_server(handle, "127.0.0.1", 0, backlog=4096)
        port_q.put(srv.sockets[0].getsockname()[1])
        await srv.serve_forever()

    asyncio.run(main())


async def _one(calls: int, sleep: float, concurrency: int, provider: str) -> dict:
    async def sleeper(messages, context) -> str:
        await asyncio.sleep(sleep)
        return REPLY

    scen = q1_scenarios(load_world(ROOT / "worlds" / "supplements.yaml"), calls, seed=99)
    spec = ModelSpec(name="bench", provider="scripted" if provider == "scripted" else "openai", model="bench",
                     base_url_env="BENCH_BASE_URL", api_key_env="BENCH_KEY", concurrency=concurrency)
    with tempfile.TemporaryDirectory() as tmp:
        kw = {"call_log": Path(tmp) / "calls.jsonl"} if "call_log" in inspect.signature(LLMClient).parameters else {}
        client = LLMClient(Path(tmp) / "cache", scripted={"bench": sleeper}, **kw)
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # mostly the scenario objects
        t0 = time.monotonic()
        try:  # like bcmvp.run: rows go to disk only (collect=False) where the runner supports it
            kw = {"collect": False} if "collect" in inspect.signature(run_choices).parameters else {}
            await run_choices(client, scen, [spec], 1, Path(tmp) / "decisions.jsonl", **kw)
        finally:
            await client.aclose()
        secs = time.monotonic() - t0
        m = client.meter("bench").summary()
    return {"provider": provider, "calls": m["calls"], "errors": m["errors"], "concurrency": concurrency,
            "seconds": round(secs, 2), "calls_per_s": round(m["calls"] / secs, 1), "ideal_calls_per_s": round(concurrency / sleep, 1),
            "rss_before_run_mb": round(rss0, 1),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=20000)
    ap.add_argument("--sleep", type=float, default=0.5)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[64, 256, 1000])
    ap.add_argument("--provider", choices=["scripted", "http"], default="scripted")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        print(json.dumps(asyncio.run(_one(a.calls, a.sleep, a.concurrency[0], a.provider))))
        return
    env = dict(os.environ)
    srv = None
    if a.provider == "http":
        q = multiprocessing.Queue()
        srv = multiprocessing.Process(target=_serve, args=(q, a.sleep), daemon=True)
        srv.start()
        env.update({"BENCH_BASE_URL": f"http://127.0.0.1:{q.get(timeout=10)}", "BENCH_KEY": "x",
                    "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
    try:
        for c in a.concurrency:
            out = subprocess.check_output([sys.executable, "-m", "bcmvp.bench", "--one", "--calls", str(a.calls), "--sleep",
                                           str(a.sleep), "--concurrency", str(c), "--provider", a.provider], cwd=ROOT, env=env, text=True)
            print(out.strip().splitlines()[-1], flush=True)
    finally:
        if srv is not None:
            srv.terminate()


if __name__ == "__main__":
    main()
