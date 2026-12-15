"""Offline tests for bedrock_proxy.py: a fake Bedrock records what the proxy sends.

Run from bearclaw/infra/aws:  python -m pytest -q tests
Needs aiohttp, botocore, pytest (the VM's proxy venv has them). No network, no AWS account.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bedrock_proxy as bp  # noqa: E402

FAKE_ENV = {"AWS_ACCESS_KEY_ID": "AKIDEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret-example",
            "AWS_REGION": "us-east-1"}


class FakeBedrock:
    """Answers like Bedrock and keeps every request it saw."""

    def __init__(self) -> None:
        self.seen: list[dict] = []
        self.status = 200
        self.headers: dict = {}

    async def handle(self, request: web.Request) -> web.Response:
        body = await request.read()
        self.seen.append({"path": request.raw_path, "headers": dict(request.headers),
                          "body": json.loads(body) if body else None})
        if self.status != 200:
            return web.json_response({"message": "Too many requests"}, status=self.status, headers=self.headers)
        if request.raw_path.startswith("/openai/"):
            return web.json_response({"choices": [{"message": {"content": "Offer B"}, "finish_reason": "stop"}],
                                      "usage": {"prompt_tokens": 11, "completion_tokens": 3}})
        return web.json_response({"content": [{"type": "text", "text": "Offer A"}], "stop_reason": "end_turn",
                                  "usage": {"input_tokens": 13, "output_tokens": 2}})


@pytest.fixture
def env(monkeypatch, tmp_path):
    for k, v in FAKE_ENV.items():
        monkeypatch.setenv(k, v)
    for k in ("AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


async def _serve(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}"


async def _with_proxy(fake: FakeBedrock, tmp: Path, mode: str = "invoke"):
    up = web.Application()
    up.router.add_route("POST", "/{tail:.*}", fake.handle)
    up_runner, up_url = await _serve(up)
    cfg = bp.Config({**FAKE_ENV, "BC_BEDROCK_ENDPOINT": up_url, "BC_PROXY_LOG": str(tmp / "usage.jsonl"),
                     "BC_ANTHROPIC_MODE": mode})
    px_runner, px_url = await _serve(bp.make_app(cfg))
    return up_runner, px_runner, px_url


def run(coro):
    return asyncio.run(coro)


def test_anthropic_to_invoke_moves_model_and_adds_version():
    model, body = bp.anthropic_to_invoke(
        {"model": "us.anthropic.claude-sonnet-5-5", "max_tokens": 10, "stream": False,
         "messages": [{"role": "user", "content": "hi"}], "system": "s"}, "beta-a, beta-b")
    assert model == "us.anthropic.claude-sonnet-5-5"
    assert "model" not in body and "stream" not in body
    assert body["anthropic_version"] == "bedrock-2023-05-31"
    assert body["anthropic_beta"] == ["beta-a", "beta-b"]
    assert body["system"] == "s" and body["max_tokens"] == 10


def test_anthropic_without_model_is_rejected():
    with pytest.raises(ValueError):
        bp.anthropic_to_invoke({"messages": []}, None)


def test_openai_route_forwards_body_and_signs(env):
    async def go():
        fake = FakeBedrock()
        up, px, url = await _with_proxy(fake, env)
        body = {"model": "us.openai.gpt-6-sol", "messages": [{"role": "user", "content": "x"}],
                "max_completion_tokens": 50}
        async with aiohttp.ClientSession() as s:
            async with s.post(f"{url}/openai/v1/chat/completions", json=body,
                              headers={"Authorization": "Bearer lab-dummy", "api-key": "lab-dummy"}) as r:
                status, data = r.status, await r.json()
        await px.cleanup()
        await up.cleanup()
        return fake, status, data

    fake, status, data = run(go())
    assert status == 200 and data["choices"][0]["message"]["content"] == "Offer B"
    seen = fake.seen[0]
    assert seen["path"] == "/openai/v1/chat/completions"
    assert seen["body"] == {"model": "us.openai.gpt-6-sol", "messages": [{"role": "user", "content": "x"}],
                            "max_completion_tokens": 50}
    auth = seen["headers"]["Authorization"]
    assert auth.startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
    assert "/us-east-1/bedrock/aws4_request" in auth
    assert "lab-dummy" not in json.dumps(seen["headers"])  # the lab's dummy key never leaves the VM
    assert "X-Amz-Date" in seen["headers"]
    log = [json.loads(x) for x in (env / "usage.jsonl").read_text().splitlines()]
    assert log[0]["tokens_in"] == 11 and log[0]["tokens_out"] == 3 and log[0]["status"] == 200


def test_anthropic_route_becomes_invoke_with_encoded_model(env):
    async def go():
        fake = FakeBedrock()
        up, px, url = await _with_proxy(fake, env)
        body = {"model": "anthropic.claude-x-v1:0", "max_tokens": 20, "system": "sys",
                "messages": [{"role": "user", "content": "x"}]}
        async with aiohttp.ClientSession() as s:
            async with s.post(f"{url}/anthropic/v1/messages", json=body,
                              headers={"x-api-key": "lab-dummy", "anthropic-version": "2023-06-01"}) as r:
                status, data = r.status, await r.json()
        await px.cleanup()
        await up.cleanup()
        return fake, status, data

    fake, status, data = run(go())
    assert status == 200 and data["content"][0]["text"] == "Offer A"
    seen = fake.seen[0]
    assert seen["path"] == "/model/anthropic.claude-x-v1%3A0/invoke"  # colon encoded once, not twice
    assert seen["body"]["anthropic_version"] == "bedrock-2023-05-31" and "model" not in seen["body"]
    assert seen["body"]["system"] == "sys"
    assert seen["headers"]["Authorization"].startswith("AWS4-HMAC-SHA256")


def test_anthropic_messages_mode_keeps_native_path(env):
    async def go():
        fake = FakeBedrock()
        up, px, url = await _with_proxy(fake, env, mode="messages")
        async with aiohttp.ClientSession() as s:
            async with s.post(f"{url}/anthropic/v1/messages",
                              json={"model": "us.anthropic.claude-sonnet-5-5", "max_tokens": 5,
                                    "messages": [{"role": "user", "content": "x"}]}) as r:
                status = r.status
        await px.cleanup()
        await up.cleanup()
        return fake, status

    fake, status = run(go())
    assert status == 200
    assert fake.seen[0]["path"] == "/anthropic/v1/messages"
    assert fake.seen[0]["body"]["model"] == "us.anthropic.claude-sonnet-5-5"
    assert fake.seen[0]["headers"]["anthropic-version"] == "2023-06-01"


def test_throttle_passes_status_and_retry_after(env):
    async def go():
        fake = FakeBedrock()
        fake.status, fake.headers = 429, {"Retry-After": "7"}
        up, px, url = await _with_proxy(fake, env)
        async with aiohttp.ClientSession() as s:
            async with s.post(f"{url}/openai/v1/chat/completions", json={"model": "m", "messages": []}) as r:
                out = r.status, r.headers.get("Retry-After")
        await px.cleanup()
        await up.cleanup()
        return out

    assert run(go()) == (429, "7")


def test_stream_and_bad_json_are_refused(env):
    async def go():
        fake = FakeBedrock()
        up, px, url = await _with_proxy(fake, env)
        async with aiohttp.ClientSession() as s:
            async with s.post(f"{url}/openai/v1/chat/completions", json={"model": "m", "stream": True}) as r:
                a = r.status
            async with s.post(f"{url}/anthropic/v1/messages", data=b"not json",
                              headers={"Content-Type": "application/json"}) as r:
                b = r.status
        await px.cleanup()
        await up.cleanup()
        return fake, a, b

    fake, a, b = run(go())
    assert (a, b) == (400, 400) and fake.seen == []


def test_unreachable_upstream_is_502_not_a_hang(env):
    async def go():
        cfg = bp.Config({**FAKE_ENV, "BC_BEDROCK_ENDPOINT": "http://127.0.0.1:9",  # discard port: refused
                         "BC_PROXY_LOG": str(env / "u.jsonl"), "BC_PROXY_TIMEOUT": "5"})
        px, url = await _serve(bp.make_app(cfg))
        async with aiohttp.ClientSession() as s:
            async with s.post(f"{url}/openai/v1/chat/completions", json={"model": "m", "messages": []}) as r:
                st = r.status
        await px.cleanup()
        return st

    assert run(go()) == 502


def test_lab_llm_client_works_through_the_proxy_unchanged(env, monkeypatch):
    """The real lab client (bcmvp/core/llm.py) talks to the proxy with both providers, unmodified."""
    mvp = Path(__file__).resolve().parents[3] / "mvp"
    if not (mvp / "bcmvp" / "core" / "llm.py").exists():
        pytest.skip("lab code not in this checkout")
    sys.path.insert(0, str(mvp))
    from bcmvp.core.llm import LLMClient, ModelSpec

    async def go():
        fake = FakeBedrock()
        up, px, url = await _with_proxy(fake, env)
        monkeypatch.setenv("BEDROCK_OPENAI_BASE_URL", f"{url}/openai/v1")
        monkeypatch.setenv("BEDROCK_ANTHROPIC_BASE_URL", f"{url}/anthropic")
        monkeypatch.setenv("BEDROCK_PROXY_KEY", "unused")
        client = LLMClient(env / "cache", max_retries=1)
        gpt = ModelSpec(name="gpt", provider="openai", model="us.openai.gpt-6-sol",
                        base_url_env="BEDROCK_OPENAI_BASE_URL", api_key_env="BEDROCK_PROXY_KEY",
                        price_in=1.0, price_out=2.0, extra={"new_tokens_param": True})
        claude = ModelSpec(name="claude", provider="anthropic", model="us.anthropic.claude-sonnet-5-5",
                           base_url_env="BEDROCK_ANTHROPIC_BASE_URL", api_key_env="BEDROCK_PROXY_KEY")
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "pick"}]
        a = await client.complete(gpt, msgs)
        b = await client.complete(claude, msgs)
        await client.aclose()
        await px.cleanup()
        await up.cleanup()
        return fake, a, b

    fake, a, b = run(go())
    assert a.error is None and a.text == "Offer B" and (a.tokens_in, a.tokens_out) == (11, 3)
    assert abs(a.usd - (11 * 1.0 + 3 * 2.0) / 1e6) < 1e-12
    assert b.error is None and b.text == "Offer A" and (b.tokens_in, b.tokens_out) == (13, 2)
    assert fake.seen[0]["body"]["max_completion_tokens"] == 600
    assert fake.seen[1]["path"] == "/model/us.anthropic.claude-sonnet-5-5/invoke"
    assert fake.seen[1]["body"]["system"] == "sys"
