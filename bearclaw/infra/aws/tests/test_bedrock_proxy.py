"""Offline tests for the model gate (bedrock_proxy.py). A fake upstream records what the gate sends.

Run from bearclaw/infra/aws:  python -m pytest -q tests
Needs aiohttp, botocore, pyyaml, pytest (the VM's proxy venv has them). No network, no AWS account,
no real key: every upstream is a local fake server, and the AWS keys are the documented examples.

What is pinned here is the fail-closed contract: nothing reaches a provider unless the model is on
the allowlist, the request has an output cap within the listed one, an operator armed a budget,
the stop file is absent, and the worst case of the call fits under every cap.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import bedrock_proxy as bp  # noqa: E402

FAKE_ENV = {"AWS_ACCESS_KEY_ID": "AKIDEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret-example",
            "AWS_REGION": "us-east-1"}

GPT, CLAUDE, GEM, AZ = "us.openai.gpt-6-sol", "us.anthropic.claude-sonnet-5-5", "gemini-3-pro", "bc-strong"


def allow_dict(**over) -> dict:
    d = {"region": "us-east-1", "caps": {"daily_usd": 25, "total_usd": 100},
         "models": [
             {"id": GPT, "route": "openai", "price_in": 1.0, "price_out": 2.0, "max_output_tokens": 600,
              "reasoning": ["none", "low"], "rpm": 6000, "concurrency": 8},
             {"id": CLAUDE, "route": "anthropic", "price_in": 3.0, "price_out": 15.0, "max_output_tokens": 600,
              "rpm": 6000},
             {"id": GEM, "route": "gemini", "price_in": 1.25, "price_out": 10.0, "max_output_tokens": 600,
              "rpm": 6000},
             {"id": AZ, "route": "azure", "price_in": 1.0, "price_out": 4.0, "max_output_tokens": 600,
              "rpm": 6000}]}
    d.update(over)
    return d


class FakeUpstream:
    """Answers like Bedrock, Gemini and Azure, and keeps every request it saw."""

    def __init__(self) -> None:
        self.seen: list[dict] = []
        self.status = 200
        self.headers: dict = {}
        self.usage = True
        self.delay = 0.0

    async def handle(self, request: web.Request) -> web.Response:
        body = await request.read()
        self.seen.append({"path": request.raw_path, "headers": dict(request.headers),
                          "body": json.loads(body) if body else None})
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.status != 200:
            return web.json_response({"message": "Too many requests"}, status=self.status, headers=self.headers)
        if "/invoke" in request.raw_path or request.raw_path.startswith("/anthropic/"):
            out = {"content": [{"type": "text", "text": "Offer A"}], "stop_reason": "end_turn"}
            if self.usage:
                out["usage"] = {"input_tokens": 13, "output_tokens": 2}
            return web.json_response(out)
        out = {"choices": [{"message": {"content": "Offer B"}, "finish_reason": "stop"}]}
        if self.usage:
            out["usage"] = {"prompt_tokens": 11, "completion_tokens": 3}
        return web.json_response(out)


@pytest.fixture
def env(monkeypatch, tmp_path):
    for k, v in FAKE_ENV.items():
        monkeypatch.setenv(k, v)
    for k in ("AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


def arm(tmp: Path, budget: float = 5.0, ttl: float = 3600, label: str = "t") -> None:
    (tmp / "arm.json").write_text(json.dumps({"budget_usd": budget, "expires": time.time() + ttl,
                                              "label": label, "armed_at": time.time()}))


async def _serve(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}"


def gate_env(tmp: Path, up_url: str, **extra) -> dict:
    return {**FAKE_ENV, "BC_BEDROCK_ENDPOINT": up_url, "BC_GEMINI_ENDPOINT": up_url,
            "BC_AZURE_ENDPOINT": up_url, "GEMINI_API_KEY": "gem-test-key", "AZURE_OPENAI_API_KEY": "az-test-key",
            "BC_PROXY_LOG": str(tmp / "usage.jsonl"), "BC_ARM_FILE": str(tmp / "arm.json"),
            "BC_STOP_FILE": str(tmp / "STOP"), "BC_SPEND_STATE": str(tmp / "spend.json"), **extra}


class Harness:
    """Fake upstream + gate, both on local ports."""

    def __init__(self, tmp: Path, allow: dict | None = None, **env_extra) -> None:
        self.tmp, self.allow, self.env_extra = tmp, allow or allow_dict(), env_extra
        self.fake = FakeUpstream()

    async def __aenter__(self) -> "Harness":
        up = web.Application()
        up.router.add_route("POST", "/{tail:.*}", self.fake.handle)
        self.up_runner, up_url = await _serve(up)
        cfg = bp.Config(gate_env(self.tmp, up_url, **self.env_extra))
        self.app = bp.make_app(cfg, bp.Allowlist.from_dict(self.allow))
        self.px_runner, self.url = await _serve(self.app)
        self.http = aiohttp.ClientSession()
        return self

    async def __aexit__(self, *a) -> None:
        await self.http.close()
        await self.px_runner.cleanup()
        await self.up_runner.cleanup()

    async def post(self, path: str, body, headers: dict | None = None) -> tuple[int, dict]:
        kw = {"json": body} if not isinstance(body, bytes) else {"data": body}
        async with self.http.post(f"{self.url}{path}", headers=headers or {}, **kw) as r:
            try:
                return r.status, await r.json(content_type=None)
            except ValueError:
                return r.status, {}

    async def get(self, path: str) -> dict:
        async with self.http.get(f"{self.url}{path}") as r:
            return await r.json()

    def log(self) -> list[dict]:
        p = self.tmp / "usage.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def oa(model: str = GPT, **kw) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": "x"}], "max_completion_tokens": 50, **kw}


def an(model: str = CLAUDE, **kw) -> dict:
    return {"model": model, "max_tokens": 20, "system": "sys", "messages": [{"role": "user", "content": "x"}], **kw}


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------- allowlist validation (fail closed at start)

@pytest.mark.parametrize("bad, msg", [
    ({"region": ""}, "region"),
    ({"caps": {"daily_usd": 0, "total_usd": 100}}, "caps"),
    ({"caps": {"daily_usd": 5}}, "caps"),
    ({"models": []}, "no models"),
    ({"models": [{"id": "m", "route": "openai", "price_in": 0, "price_out": 1, "max_output_tokens": 5}]}, "> 0"),
    ({"models": [{"id": "m", "route": "openai", "price_in": 1, "price_out": 1, "max_output_tokens": 0}]}, "> 0"),
    ({"models": [{"id": "m", "route": "bogus", "price_in": 1, "price_out": 1, "max_output_tokens": 5}]}, "route"),
    ({"models": [{"id": "m", "route": "openai", "price_in": 1, "price_out": 1, "max_output_tokens": 5}] * 2},
     "twice"),
])
def test_allowlist_refuses_anything_incomplete(bad, msg):
    with pytest.raises(ValueError, match=msg):
        bp.Allowlist.from_dict(allow_dict(**bad))


def test_allowlist_needs_a_price_key():
    with pytest.raises(KeyError):
        bp.Allowlist.from_dict(allow_dict(models=[{"id": "m", "route": "openai", "price_out": 1,
                                                   "max_output_tokens": 5}]))


def test_shipped_allowlist_file_is_valid():
    al = bp.Allowlist.load(HERE / "models.allow.yaml")
    assert al.models and al.daily_usd > 0 and al.total_usd >= al.daily_usd
    assert all(r.max_output_tokens <= 4000 for r in al.models.values())


def test_shipped_allowlist_is_credit_only():
    """Owner's rule: nothing may be billed to the card. Marketplace models (Claude, GPT-6) and
    Gemini (Google billing) must not be callable through the gate, even if AWS grants access."""
    al = bp.Allowlist.load(HERE / "models.allow.yaml")
    for mid, r in al.models.items():
        assert r.route == "openai", mid
        assert not any(k in mid for k in ("anthropic", "claude", "gpt-6", "gemini")), mid


def test_gate_does_not_start_without_allowlist(env):
    with pytest.raises(SystemExit):
        bp.make_app(bp.Config({**FAKE_ENV}))


def test_gate_refuses_region_mismatch(env):
    with pytest.raises(ValueError, match="region"):
        bp.Gate(bp.Config({**FAKE_ENV, "AWS_REGION": "eu-west-1", "BC_SPEND_STATE": str(env / "s.json")}),
                bp.Allowlist.from_dict(allow_dict()))


# ---------------------------------------------------------------- pure request checks

def test_anthropic_to_invoke_moves_model_and_adds_version():
    model, body = bp.anthropic_to_invoke(
        {"model": CLAUDE, "max_tokens": 10, "stream": False,
         "messages": [{"role": "user", "content": "hi"}], "system": "s"}, "beta-a, beta-b")
    assert model == CLAUDE and "model" not in body and "stream" not in body
    assert body["anthropic_version"] == "bedrock-2023-05-31"
    assert body["anthropic_beta"] == ["beta-a", "beta-b"]


def test_anthropic_without_model_is_rejected():
    with pytest.raises(ValueError):
        bp.anthropic_to_invoke({"messages": []}, None)


@pytest.mark.parametrize("body, reason", [
    ({"messages": []}, "no_output_cap"),
    ({"max_tokens": 601}, "output_cap"),
    ({"max_completion_tokens": 50, "max_tokens": 5000}, "output_cap"),   # the larger spelling counts
    ({"max_tokens": "lots"}, "output_cap"),
    ({"max_tokens": 50, "n": 3}, "n_choices"),
    ({"max_tokens": 50, "reasoning_effort": "high"}, "reasoning"),
    ({"max_tokens": 50, "reasoning": {"effort": "high"}}, "reasoning"),
    ({"max_tokens": 50, "stream": True}, "stream"),
])
def test_check_request_refusals(body, reason):
    rule = bp.Allowlist.from_dict(allow_dict()).models[GPT]
    with pytest.raises(bp.GateError) as e:
        bp.check_request(rule, "openai", body)
    assert e.value.reason == reason and e.value.status == 403


def test_check_request_allows_listed_reasoning_and_refuses_thinking():
    al = bp.Allowlist.from_dict(allow_dict())
    assert bp.check_request(al.models[GPT], "openai", {"max_tokens": 50, "reasoning_effort": "low"}) == 50
    with pytest.raises(bp.GateError, match="thinking"):
        bp.check_request(al.models[CLAUDE], "anthropic", {"max_tokens": 50, "thinking": {"type": "enabled"}})
    with pytest.raises(bp.GateError) as e:
        bp.check_request(al.models[CLAUDE], "openai", {"max_tokens": 50})
    assert e.value.reason == "wrong_route"


def test_usage_of_needs_both_numbers():
    assert bp.usage_of("openai", {"usage": {"prompt_tokens": 1, "completion_tokens": 2}}) == (1, 2)
    assert bp.usage_of("anthropic", {"usage": {"input_tokens": 1, "output_tokens": 2}}) == (1, 2)
    assert bp.usage_of("openai", {"usage": {"prompt_tokens": 1}}) is None
    assert bp.usage_of("openai", {}) is None


# ---------------------------------------------------------------- locked until armed, stop file, caps

def test_not_armed_refuses_and_nothing_leaves(env):
    async def go():
        async with Harness(env) as h:
            st, data = await h.post("/openai/v1/chat/completions", oa())
            return h, st, data
    h, st, data = run(go())
    assert st == 403 and data["error"]["reason"] == "not_armed" and h.fake.seen == []
    assert h.log()[0]["reason"] == "not_armed"


def test_expired_or_zero_arm_is_no_arm(env):
    async def go():
        async with Harness(env) as h:
            arm(env, ttl=-1)
            a = await h.post("/openai/v1/chat/completions", oa())
            arm(env, budget=0)
            b = await h.post("/openai/v1/chat/completions", oa())
            (env / "arm.json").write_text("{not json")
            c = await h.post("/openai/v1/chat/completions", oa())
            return h, a, b, c
    h, a, b, c = run(go())
    assert all(x[0] == 403 and x[1]["error"]["reason"] == "not_armed" for x in (a, b, c))
    assert h.fake.seen == []


def test_oversized_body_is_refused_before_anything_leaves(env):
    async def go():
        arm(env)
        async with Harness(env) as h:
            big = an(messages=[{"role": "user", "content": "x" * (bp.MAX_BODY_BYTES + 10)}])
            st, _ = await h.post("/anthropic/v1/messages", big)
            return st, list(h.fake.seen), h.log()
    st, seen, log = run(go())
    assert st == 413 and seen == []
    assert not log or all(r.get("status") != 200 for r in log)


def test_model_not_on_allowlist_is_refused_even_when_armed(env):
    async def go():
        async with Harness(env) as h:
            arm(env)
            return h, await h.post("/openai/v1/chat/completions", oa("us.openai.gpt-6-astra"))
    h, (st, data) = run(go())
    assert st == 403 and data["error"]["reason"] == "not_allowlisted" and h.fake.seen == []


def test_stop_file_refuses_everything(env):
    async def go():
        async with Harness(env) as h:
            arm(env)
            (env / "STOP").write_text("")
            return h, await h.post("/openai/v1/chat/completions", oa())
    h, (st, data) = run(go())
    assert st == 403 and data["error"]["reason"] == "stopped" and h.fake.seen == []


def test_armed_budget_is_a_hard_wall_counting_in_flight_worst_case(env):
    """Budget 0.0012 USD. Each call's worst case ~= 50 out x 2/1M + input/3 x 1/1M ~= 0.000135.
    Actual cost is 11 x 1/1M + 3 x 2/1M = 0.000017, so after refusals there is no overspend."""
    async def go():
        async with Harness(env) as h:
            arm(env, budget=0.0012)
            results = await asyncio.gather(*[h.post("/openai/v1/chat/completions", oa()) for _ in range(40)])
            spend = await h.get("/spend")
            return h, results, spend
    h, results, spend = run(go())
    ok = [r for r in results if r[0] == 200]
    refused = [r for r in results if r[0] == 403]
    assert ok and refused and all(r[1]["error"]["reason"] == "spend_cap" for r in refused)
    assert len(h.fake.seen) == len(ok)
    assert spend["armed_spent"] <= 0.0012 and spend["in_flight_reserved"] == 0


def test_daily_and_total_caps_survive_a_restart(env):
    state = {"total_usd": 99.9999, "days": {}, "models": {}, "armed_spent": 0.0, "armed_id": None}
    (env / "spend.json").write_text(json.dumps(state))

    async def go():
        async with Harness(env) as h:
            arm(env, budget=50)
            return h, await h.post("/openai/v1/chat/completions", oa())
    h, (st, data) = run(go())
    assert st == 403 and "total cap" in data["error"]["message"] and h.fake.seen == []


def test_calls_in_flight_when_the_gate_dies_are_charged_at_next_start(env):
    """The reservation is on disk before the call leaves; a crash cannot make a paid call free."""
    (env / "spend.json").write_text(json.dumps({"total_usd": 1.0, "days": {}, "models": {}, "armed_spent": 0.0,
                                                "armed_id": None, "inflight_usd": 0.25}))
    led = bp.Ledger(env / "spend.json")
    assert abs(led.state["total_usd"] - 1.25) < 1e-12 and led.day_usd() == 0.25
    assert led.state["inflight_usd"] == 0 and led.state["unsettled_charged_usd"] == 0.25
    assert json.loads((env / "spend.json").read_text())["inflight_usd"] == 0


def test_reservation_is_written_before_the_call_and_cleared_after(env):
    async def go():
        async with Harness(env) as h:
            h.fake.delay = 0.5
            arm(env)
            task = asyncio.create_task(h.post("/openai/v1/chat/completions", oa()))
            await asyncio.sleep(0.25)
            during = json.loads((env / "spend.json").read_text())["inflight_usd"]
            await task
            after = json.loads((env / "spend.json").read_text())["inflight_usd"]
            return during, after
    during, after = run(go())
    assert during > 0 and after == 0


def test_corrupt_spend_state_stops_the_gate(env):
    (env / "spend.json").write_text("{broken")
    with pytest.raises(ValueError):
        bp.Ledger(env / "spend.json")


def test_hebrew_input_is_not_underestimated():
    rule = bp.ModelRule(id="m", route="openai", price_in=1.0, price_out=1.0, max_output_tokens=1)
    text = "הצעה ג היא הטובה ביותר עבורי " * 100
    raw = json.dumps({"messages": [{"role": "user", "content": text}]}, ensure_ascii=False).encode()
    est_tokens = (rule.worst_usd(len(raw), 0)) * 1e6
    assert est_tokens >= len(text) / 2          # at least 1 token per 2 Hebrew letters


def test_new_arm_starts_its_own_counter(env):
    async def go():
        async with Harness(env) as h:
            arm(env, label="a")
            await h.post("/openai/v1/chat/completions", oa())
            first = (await h.get("/spend"))["armed_spent"]
            arm(env, label="b")
            await h.post("/openai/v1/chat/completions", oa())
            second = await h.get("/spend")
            return first, second
    first, second = run(go())
    assert first > 0 and abs(second["armed_spent"] - first) < 1e-12
    assert abs(second["total_usd"] - 2 * first) < 1e-9


# ---------------------------------------------------------------- charging

def test_actual_cost_is_charged_from_usage(env):
    async def go():
        async with Harness(env) as h:
            arm(env)
            await h.post("/openai/v1/chat/completions", oa())
            await h.post("/anthropic/v1/messages", an())
            return h, await h.get("/spend")
    h, s = run(go())
    want = (11 * 1.0 + 3 * 2.0) / 1e6 + (13 * 3.0 + 2 * 15.0) / 1e6
    assert abs(s["total_usd"] - want) < 1e-6
    assert s["models"][GPT]["calls"] == 1 and s["models"][CLAUDE]["tokens_out"] == 2
    log = h.log()
    assert log[0]["tokens_in"] == 11 and log[0]["usd"] > 0


def test_reply_without_usage_is_charged_the_worst_case(env):
    async def go():
        async with Harness(env) as h:
            h.fake.usage = False
            arm(env)
            st, _ = await h.post("/openai/v1/chat/completions", oa())
            return h, st, await h.get("/spend")
    h, st, s = run(go())
    assert st == 200
    assert s["models"][GPT]["usd"] >= 50 * 2.0 / 1e6           # at least the full output cap
    assert h.log()[0]["reason"] == "no_usage_charged_worst"


def test_lost_upstream_is_502_and_charged_worst(env):
    async def go():
        cfg = bp.Config(gate_env(env, "http://127.0.0.1:9", BC_PROXY_TIMEOUT="5"))  # discard port: refused
        px, url = await _serve(bp.make_app(cfg, bp.Allowlist.from_dict(allow_dict())))
        arm(env)
        async with aiohttp.ClientSession() as s:
            async with s.post(f"{url}/openai/v1/chat/completions", json=oa()) as r:
                st = r.status
            async with s.get(f"{url}/spend") as r:
                sp = await r.json()
        await px.cleanup()
        return st, sp
    st, sp = run(go())
    assert st == 502 and sp["models"][GPT]["usd"] > 0 and sp["in_flight_reserved"] == 0


def test_throttle_passes_status_and_retry_after_and_charges_nothing(env):
    async def go():
        async with Harness(env) as h:
            h.fake.status, h.fake.headers = 429, {"Retry-After": "7"}
            arm(env)
            async with h.http.post(f"{h.url}/openai/v1/chat/completions", json=oa()) as r:
                out = r.status, r.headers.get("Retry-After")
            return out, await h.get("/spend")
    out, s = run(go())
    assert out == (429, "7") and s["total_usd"] == 0 and s["in_flight_reserved"] == 0


# ---------------------------------------------------------------- transport per route

def test_openai_route_forwards_body_and_signs(env):
    async def go():
        async with Harness(env) as h:
            arm(env)
            st, data = await h.post("/openai/v1/chat/completions", oa(),
                                    {"Authorization": "Bearer lab-dummy", "api-key": "lab-dummy"})
            return h, st, data
    h, st, data = run(go())
    assert st == 200 and data["choices"][0]["message"]["content"] == "Offer B"
    seen = h.fake.seen[0]
    assert seen["path"] == "/openai/v1/chat/completions" and seen["body"] == oa()
    auth = seen["headers"]["Authorization"]
    assert auth.startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
    assert "/us-east-1/bedrock/aws4_request" in auth
    assert "lab-dummy" not in json.dumps(seen["headers"])     # the lab's dummy key never leaves the VM


def test_anthropic_route_becomes_invoke_with_encoded_model(env):
    model = "anthropic.claude-x-v1:0"
    allow = allow_dict()
    allow["models"].append({"id": model, "route": "anthropic", "price_in": 1, "price_out": 1,
                            "max_output_tokens": 100, "rpm": 6000})

    async def go():
        async with Harness(env, allow) as h:
            arm(env)
            st, data = await h.post("/anthropic/v1/messages", an(model),
                                    {"x-api-key": "lab-dummy", "anthropic-version": "2023-06-01"})
            return h, st, data
    h, st, data = run(go())
    assert st == 200 and data["content"][0]["text"] == "Offer A"
    seen = h.fake.seen[0]
    assert seen["path"] == "/model/anthropic.claude-x-v1%3A0/invoke"   # colon encoded once, not twice
    assert seen["body"]["anthropic_version"] == "bedrock-2023-05-31" and "model" not in seen["body"]
    assert seen["headers"]["Authorization"].startswith("AWS4-HMAC-SHA256")
    assert "lab-dummy" not in json.dumps(seen["headers"])


def test_anthropic_messages_mode_keeps_native_path(env):
    async def go():
        async with Harness(env, BC_ANTHROPIC_MODE="messages") as h:
            arm(env)
            st, _ = await h.post("/anthropic/v1/messages", an())
            return h, st
    h, st = run(go())
    assert st == 200 and h.fake.seen[0]["path"] == "/anthropic/v1/messages"
    assert h.fake.seen[0]["headers"]["anthropic-version"] == "2023-06-01"


def test_gemini_and_azure_get_the_gate_key_not_the_lab_key(env):
    async def go():
        async with Harness(env) as h:
            arm(env)
            a = await h.post("/gemini/chat/completions", oa(GEM), {"Authorization": "Bearer lab-dummy"})
            b = await h.post("/azure/chat/completions", oa(AZ), {"api-key": "lab-dummy"})
            return h, a, b
    h, a, b = run(go())
    assert a[0] == 200 and b[0] == 200
    g, z = h.fake.seen
    assert g["path"] == "/chat/completions" and g["headers"]["Authorization"] == "Bearer gem-test-key"
    assert z["headers"]["api-key"] == "az-test-key"
    assert "lab-dummy" not in json.dumps(g["headers"]) + json.dumps(z["headers"])


def test_missing_provider_key_is_refused_before_reserving(env):
    async def go():
        async with Harness(env, GEMINI_API_KEY="") as h:
            arm(env)
            return h, await h.post("/gemini/chat/completions", oa(GEM))
    h, (st, data) = run(go())
    assert st == 403 and data["error"]["reason"] == "no_key" and h.fake.seen == []


def test_bad_json_and_wrong_route_are_refused(env):
    async def go():
        async with Harness(env) as h:
            arm(env)
            a = await h.post("/anthropic/v1/messages", b"not json", {"Content-Type": "application/json"})
            b = await h.post("/anthropic/v1/messages", an(GPT))
            c = await h.post("/openai/v1/chat/completions", [1, 2])
            return h, a, b, c
    h, a, b, c = run(go())
    assert a[0] == 400 and b[1]["error"]["reason"] == "wrong_route" and c[0] == 400 and h.fake.seen == []


def test_pacer_spaces_calls_for_one_model(env):
    allow = allow_dict()
    allow["models"][0]["rpm"] = 600            # one call per 0.1 s

    async def go():
        async with Harness(env, allow) as h:
            arm(env)
            t0 = time.monotonic()
            await asyncio.gather(*[h.post("/openai/v1/chat/completions", oa()) for _ in range(5)])
            return time.monotonic() - t0
    assert run(go()) >= 0.38


def test_health_reports_lock_state(env):
    async def go():
        async with Harness(env) as h:
            a = await h.get("/health")
            arm(env)
            b = await h.get("/health")
            return a, b
    a, b = run(go())
    assert a["armed"] is False and b["armed"] is True and GPT in a["models"]


# ---------------------------------------------------------------- the real lab client through the gate

def test_lab_llm_client_works_through_the_gate_unchanged(env, monkeypatch):
    """The real lab client (bcmvp/core/llm.py) talks to the gate with both providers, unmodified,
    and a gate refusal is a 403 that the lab client does not retry."""
    mvp = Path(__file__).resolve().parents[3] / "mvp"
    if not (mvp / "bcmvp" / "core" / "llm.py").exists():
        pytest.skip("lab code not in this checkout")
    sys.path.insert(0, str(mvp))
    from bcmvp.core.llm import LLMClient, ModelSpec

    async def go():
        async with Harness(env) as h:
            monkeypatch.setenv("BEDROCK_OPENAI_BASE_URL", f"{h.url}/openai/v1")
            monkeypatch.setenv("BEDROCK_ANTHROPIC_BASE_URL", f"{h.url}/anthropic")
            monkeypatch.setenv("BEDROCK_PROXY_KEY", "unused")
            client = LLMClient(env / "cache", max_retries=3)
            gpt = ModelSpec(name="gpt", provider="openai", model=GPT, base_url_env="BEDROCK_OPENAI_BASE_URL",
                            api_key_env="BEDROCK_PROXY_KEY", price_in=1.0, price_out=2.0,
                            extra={"new_tokens_param": True})
            claude = ModelSpec(name="claude", provider="anthropic", model=CLAUDE,
                               base_url_env="BEDROCK_ANTHROPIC_BASE_URL", api_key_env="BEDROCK_PROXY_KEY")
            msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "pick"}]
            locked = await client.complete(gpt, msgs)              # not armed yet
            seen_locked = len(h.fake.seen)
            arm(env)
            a = await client.complete(gpt, msgs, sample=1)
            b = await client.complete(claude, msgs)
            await client.aclose()
            return h, locked, seen_locked, a, b
    h, locked, seen_locked, a, b = run(go())
    assert locked.error is not None and "403" in locked.error and seen_locked == 0
    assert len([x for x in h.log() if x["reason"] == "not_armed"]) == 1     # refused once, not retried
    assert a.error is None and a.text == "Offer B" and (a.tokens_in, a.tokens_out) == (11, 3)
    assert b.error is None and b.text == "Offer A" and (b.tokens_in, b.tokens_out) == (13, 2)
    assert h.fake.seen[0]["body"]["max_completion_tokens"] == 600
    assert h.fake.seen[1]["path"] == f"/model/{CLAUDE}/invoke"


def test_every_lab_vm_config_model_passes_the_real_allowlist(env, monkeypatch):
    """Each model entry of the lab's configs/vm_*.yaml, built by the lab's own loader and sent by the
    real lab client, passes the gate with the allowlist we ship (models.allow.yaml), and the fields
    the lab relies on reach the provider unchanged (Claude: output_config.effort, no thinking;
    GPT: max_completion_tokens and reasoning_effort)."""
    mvp = Path(__file__).resolve().parents[3] / "mvp"
    cfgs = sorted((mvp / "configs").glob("vm_*.yaml")) if (mvp / "configs").exists() else []
    if not cfgs:
        pytest.skip("lab VM configs not in this checkout")
    import yaml
    sys.path.insert(0, str(mvp))
    from bcmvp.core.llm import LLMClient
    from bcmvp.lab.run import model_specs
    allow = yaml.safe_load((HERE / "models.allow.yaml").read_text())
    for m in allow["models"]:
        m["rpm"], m["concurrency"] = 6000, 8                  # no pacing waits in a unit test
    entries = {}
    for c in cfgs:
        for m in (yaml.safe_load(c.read_text()).get("models") or []):
            entries.setdefault(m["name"], m)
    assert entries, "no model entries in configs/vm_*.yaml"

    async def go():
        async with Harness(env, allow=allow, GEMINI_API_KEY="gem-test-key") as h:
            monkeypatch.setenv("BEDROCK_OPENAI_BASE_URL", f"{h.url}/openai/v1")
            monkeypatch.setenv("BEDROCK_ANTHROPIC_BASE_URL", f"{h.url}/anthropic")
            monkeypatch.setenv("GEMINI_OPENAI_BASE_URL", f"{h.url}/gemini")
            monkeypatch.setenv("BEDROCK_PROXY_KEY", "dummy")
            monkeypatch.setenv("GEMINI_API_KEY", "dummy")
            arm(env)
            client = LLMClient(env / "cache", max_retries=1)
            msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "pick"}]
            out = {}
            for spec in model_specs(list(entries.values())):
                out[spec.name] = await client.complete(spec, msgs)
            await client.aclose()
            return h, out
    h, out = run(go())
    bad = {k: r.error for k, r in out.items() if r.error is not None}
    assert not bad, f"gate refused lab VM models: {bad}; log: {h.log()}"
    seen = [(s["body"].get("model") or s["path"], s["body"]) for s in h.fake.seen]
    claude = [b for p, b in seen if "anthropic" in p]
    assert claude and all(b.get("output_config") == {"effort": "low"} and "thinking" not in b for b in claude)
    # Several entries may share one GPT id (e.g. gpt-sol at "low" and gpt-sol-minimal for question
    # 1.5): every GPT body keeps its cap, and each entry's reasoning setting arrives unchanged.
    gpt = [b for p, b in seen if p == "us.openai.gpt-6-sol"]
    want = {(e.get("reasoning_effort") or (e.get("extra") or {}).get("reasoning_effort"))
            for e in entries.values() if e.get("model") == "us.openai.gpt-6-sol"}
    assert gpt and all(b["max_completion_tokens"] == 3000 for b in gpt)
    assert {b.get("reasoning_effort") for b in gpt} >= {w for w in want if w} >= {"low"}
