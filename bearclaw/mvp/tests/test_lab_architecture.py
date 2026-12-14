"""Step 3 of the lab: information architecture (position, Sponsored, pre-selected, field on request)."""

import asyncio
import json

from bcmvp.core.llm import LLMClient, ModelSpec
from bcmvp.lab import estimate
from bcmvp.lab.profile import load_profile
from bcmvp.lab.run import ROOT, decide
from bcmvp.lab.scenario import generate, parse_ask, render, reveal_message

B2C = ROOT / "profiles" / "b2c_parcel_2026.yaml"
PRES = {"sponsored_share": 0.5, "preselected_share": 0.5, "on_request_share": 0.5, "on_request": ["free_returns", "delivery_days"]}


def test_presentation_is_drawn_independently_of_content():
    p = load_profile(B2C)
    plain = generate(p, 800, seed=2, presentation={"sponsored_share": 0, "preselected_share": 0, "on_request_share": 0})
    shown = generate(p, 800, seed=2, presentation=PRES)
    assert [[o.attrs for o in s.offers] for s in plain] == [[o.attrs for o in s.offers] for s in shown]
    assert [[o.price for o in s.offers] for s in plain] == [[o.price for o in s.offers] for s in shown]
    spons = sum(any(o.sponsored for o in s.offers) for s in shown) / 800
    pre = sum(any(o.preselected for o in s.offers) for s in shown) / 800
    hid = [s.hidden for s in shown if s.hidden]
    assert 0.44 < spons < 0.56 and 0.44 < pre < 0.56 and 0.44 < len(hid) / 800 < 0.56
    assert set(hid) == {"free_returns", "delivery_days"}
    assert all(sum(o.sponsored for o in s.offers) <= 1 for s in shown)


def test_rendering_of_sponsored_preselected_and_on_request():
    p = load_profile(B2C)
    sc = generate(p, 1, seed=1, presentation={"sponsored_share": 0, "preselected_share": 0, "on_request_share": 0})[0]
    sc.offers[0].sponsored, sc.offers[1].preselected, sc.meta["hidden"] = True, True, "free_returns"
    sc.fmt = "text"
    sys_t, user_t = (m["content"] for m in render(p, sc))
    assert "[Sponsored]" in user_t.split("\n\n")[2] and "Offer B is pre-selected at checkout" in user_t
    assert user_t.count("Free returns (returns): available on request.") == 3 and "Free returns within" not in user_t
    assert '{"ask"' in sys_t and '{"ask"' not in render(p, sc, probe=True)[0]["content"]
    sc.fmt = "fields"
    user_f = render(p, sc)[1]["content"]
    assert "sponsored: true" in user_f and user_f.count("returns: on_request") == 3
    sc.meta["hidden"] = None
    assert '{"ask"' not in render(p, sc)[0]["content"]


def test_ask_items_are_validated_and_capped():
    p = load_profile(B2C)
    sc = generate(p, 1, seed=1)[0]
    sc.meta["hidden"] = "free_returns"
    assert parse_ask(p, sc, ["B.returns", "Offer A.free returns", "C.returns"]) == ["B.free_returns", "A.free_returns"]
    assert parse_ask(p, sc, ["Z.returns", "B.delivery_days", "B.returns", "B.returns"]) == ["B.free_returns"]
    assert parse_ask(p, sc, "B.returns") == []
    sc.offers[1].attrs["free_returns"] = 1
    sc.fmt = "text"
    assert "Offer B: Free returns within 30 days." in reveal_message(p, sc, ["B.free_returns"])
    sc.fmt = "fields"
    assert "Offer B: returns: free_30d" in reveal_message(p, sc, ["B.free_returns"])


def test_hidden_field_is_encoded_as_base_plus_a_req_column():
    p = load_profile(B2C)
    sc = generate(p, 1, seed=1)[0]
    sc.meta["hidden"] = "delivery_days"
    sc.offers[0].attrs["delivery_days"] = 2
    x = estimate.alt_rows(p, sc)["A"]
    assert x["delivery_days"] == 4.0 and x["delivery_days@req"] == -2.0 and x["hidden"] == 1.0 and x["pos_first"] == 1.0
    assert estimate.alt_rows(p, sc)["NONE"]["hidden"] == 0.0


def run_one(tmp_path, agent, sc, p):
    spec = ModelSpec(name="m", provider="scripted")

    async def go():
        client = LLMClient(tmp_path, scripted={"m": agent})
        try:
            return await decide(client, p, sc, spec, 0)
        finally:
            await client.aclose()

    return asyncio.run(go())


def test_ask_flow_makes_a_second_call_with_the_details(tmp_path):
    p = load_profile(B2C)
    sc = generate(p, 1, seed=1)[0]
    sc.meta.update({"hidden": "free_returns", "rich": False})
    seen = []

    def agent(messages, context):
        seen.append((len(messages), context["revealed"]))
        if context["revealed"] is None:
            return json.dumps({"ask": ["B.returns"]})
        assert "Details you asked for" in messages[-1]["content"] and messages[-2]["role"] == "assistant"
        return json.dumps({"choice": "B"})

    row = run_one(tmp_path / "a", agent, sc, p)
    assert row["calls"] == 2 and row["asked"] == ["B.free_returns"] and row["choice"] == "B" and row["parse_ok"] == 1
    assert seen == [(2, None), (4, ["B.free_returns"])]
    # a buyer that keeps asking instead of deciding is a parse failure, not an endless loop
    row = run_one(tmp_path / "b", lambda m, c: json.dumps({"ask": ["A.returns"]}), sc, p)
    assert row["calls"] == 2 and row["parse_ok"] == 0
    # nothing on request: an "ask" is not honoured
    sc.meta["hidden"] = None
    row = run_one(tmp_path / "c", lambda m, c: json.dumps({"ask": ["A.returns"]}), sc, p)
    assert row["calls"] == 1 and row["parse_ok"] == 0
