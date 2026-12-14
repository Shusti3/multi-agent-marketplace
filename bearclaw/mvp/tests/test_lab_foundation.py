"""Step 0 of the lab: profile loading, scenario generation, rendering, and recovery of known tastes."""

import asyncio
import copy

import pytest
import yaml

from bcmvp.core.llm import LLMClient, ModelSpec
from bcmvp.lab import estimate
from bcmvp.lab.profile import NONE, PRICE, load_profile
from bcmvp.lab.run import ROOT, run_decisions, scripted_agents
from bcmvp.lab.scenario import LabScenario, generate, render

B2C = ROOT / "profiles" / "b2c_parcel_2026.yaml"


def scripted_run(profile, scenarios, tmp_path, samples=1, name="scripted"):
    spec = ModelSpec(name=name, provider="scripted")

    async def go():
        client = LLMClient(tmp_path / "cache", scripted=scripted_agents(profile, [spec]))
        try:
            return await run_decisions(client, profile, scenarios, [spec], samples)
        finally:
            await client.aclose()

    return asyncio.run(go())


def test_profile_loads_and_features_are_derived():
    p = load_profile(B2C)
    assert p.features()[0] == PRICE and p.features()[-1] == NONE
    assert "price_lock=48h" in p.features() and "price_lock=none" not in p.features()   # base level has no column
    x = p.encode(1.0, {**p.base_attrs(), "free_returns": 1})
    assert x[PRICE] == 0.0 and x["free_returns"] == 1.0 and x["price_lock=7d"] == 0.0


def test_bad_profile_fails_loudly(tmp_path):
    raw = yaml.safe_load(B2C.read_text())
    bad = copy.deepcopy(raw)
    bad["buyer_types"][0]["weights"]["no_such_field"] = 1.0
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="unknown features"):
        load_profile(tmp_path / "bad.yaml")
    bad = copy.deepcopy(raw)
    bad["buyer_types"][0]["share"] = 0.9
    (tmp_path / "bad2.yaml").write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="sum to 1"):
        load_profile(tmp_path / "bad2.yaml")


def test_generation_is_seeded_and_prefix_stable():
    p = load_profile(B2C)
    a, b = generate(p, 30, seed=3), generate(p, 60, seed=3)
    assert [s.to_dict() for s in a] == [s.to_dict() for s in b[:30]]      # more scenarios never change old ones
    assert generate(p, 5, seed=4)[0].to_dict() != a[0].to_dict()
    assert LabScenario.from_dict(a[0].to_dict()).to_dict() == a[0].to_dict()


def test_render_text_and_fields_show_the_same_offer():
    p = load_profile(B2C)
    sc = generate(p, 1, seed=1)[0]
    sc.offers[0].attrs.update({"free_returns": 1, "delivery_days": 2, "price_lock": "7d"})
    sc.fmt = "text"
    text = render(p, sc)[1]["content"]
    assert "Free returns within 30 days." in text and "Delivery in 2 days." in text and f"${sc.offers[0].price:.2f}" in text
    sc.fmt = "fields"
    fields = render(p, sc)[1]["content"]
    assert "returns: free_30d" in fields and "delivery_days: 2" in fields and "price_valid: 7d" in fields
    assert '"choice"' in render(p, sc)[0]["content"]


def test_costs_follow_the_offer():
    p = load_profile(B2C)
    base = p.base_attrs()
    c0 = p.contribution(1.0, base)
    assert p.contribution(1.0, {**base, "free_returns": 1}) < c0           # more returns + postage
    assert p.contribution(1.0, {**base, "delivery_days": 2}) < c0          # faster shipping costs
    assert p.contribution(1.0, {**base, "delivery_days": 7}) > c0
    assert p.contribution(1.0, {**base, "price_lock": "7d"}) < c0


def test_scripted_buyer_tastes_are_recovered(tmp_path):
    """Recovery: buyers of one type, known weights -> the logit returns those weights (within 4 SE)."""
    p = load_profile(B2C)
    scenarios = [s for s in generate(p, 9000, seed=11) if s.buyer_type == "risk_averse" and s.intent == "hot"]
    rows = scripted_run(p, scenarios, tmp_path)
    assert all(r["parse_ok"] for r in rows)
    df = estimate.long_rows(p, scenarios, rows)
    res = estimate.fit(df, estimate.all_features(p, df))
    truth = p.true_coef("risk_averse", "hot")
    for f in p.features():
        b = res["coef"][f]
        assert abs(b - truth[f]) < 4 * res["se"][f] + 0.05, (f, b, truth[f], res["se"][f])
    assert res["n_decisions"] == len(scenarios) > 1000
