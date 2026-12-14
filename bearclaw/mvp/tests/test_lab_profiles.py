"""Step 8 of the lab: market profiles (B2B and 2030 as profile files), hard rules, one counter, survival table."""

import asyncio
import copy
import json

import pytest
import yaml

from bcmvp.core.llm import LLMClient, ModelSpec
from bcmvp.lab import estimate, recovery, survival
from bcmvp.lab.profile import PRICE, load_profile
from bcmvp.lab.run import ROOT, decide
from bcmvp.lab.scenario import generate, parse_counter, render, with_price

PROFILES = ROOT / "profiles"
B2C, B2C30 = PROFILES / "b2c_parcel_2026.yaml", PROFILES / "b2c_parcel_2030.yaml"
B2B, B2B30 = PROFILES / "b2b_packaging_2026.yaml", PROFILES / "b2b_packaging_2030.yaml"
PLAIN = {"sponsored_share": 0.0, "preselected_share": 0.0, "on_request_share": 0.0}


def one_decision(tmp_path, profile, sc, agent):
    """Run lab.run.decide with a scripted agent function; returns (row, the agent's call log)."""
    calls = []

    def wrapped(messages, context):
        calls.append((messages, dict(context)))
        return agent(messages, context)

    async def go():
        client = LLMClient(tmp_path / "cache", scripted={"m": wrapped})
        try:
            return await decide(client, profile, sc, ModelSpec(name="m", provider="scripted"), 0)
        finally:
            await client.aclose()

    return asyncio.run(go()), calls


def test_a_2030_profile_is_the_same_market_with_only_the_switches_moved():
    now, then = load_profile(B2C), load_profile(B2C30)
    assert [a.name for a in now.attributes] == [a.name for a in then.attributes]
    assert [(t.name, t.share, t.weights) for t in now.buyer_types] == [(t.name, t.share, t.weights) for t in then.buyer_types]
    assert now.capabilities != then.capabilities and then.capabilities["channel_fee"] > 0 and then.capabilities["negotiation"]
    b2b, b2b30 = load_profile(B2B), load_profile(B2B30)
    assert [a.name for a in b2b.attributes] == [a.name for a in b2b30.attributes] and b2b.policy == b2b30.policy
    assert (b2b.capabilities["buyer_engine"], b2b30.capabilities["buyer_engine"]) == ("llm_policy", "decision_model")
    # the channel fee is a cost of every sale: same offer, lower contribution
    attrs = {a.name: a.base for a in now.attributes}
    assert abs(now.contribution(1.0, attrs) - then.contribution(1.0, attrs) - then.capabilities["channel_fee"]) < 1e-9


def test_policy_rules_are_checked_and_shown_only_to_a_rule_bound_buyer():
    p = load_profile(B2B)
    ok = {"net_days": 30, "lead_time_days": 14, "qty_break": 0, "quote_validity": "7", "approved_vendor": 0}
    assert p.policy_fail(1.0, ok) == []
    assert p.policy_fail(1.0, {**ok, "net_days": 0}) == ["min_terms"]
    assert p.policy_fail(1.0, {**ok, "net_days": 0, "lead_time_days": 28}) == ["min_terms", "max_lead"]
    sc = generate(p, 1, seed=1)[0]
    assert p.enforces_policy() and "Purchasing policy you must follow: Payment terms must be net 30" in render(p, sc)[0]["content"]
    free = copy.deepcopy(p)
    free.capabilities["buyer_engine"] = "llm"                 # a free LLM is not told the policy
    assert not free.enforces_policy() and "Purchasing policy" not in render(free, sc)[0]["content"]
    assert not load_profile(B2C).enforces_policy()            # no policy in the consumer profile
    # a field the policy needs is never put on request (a rule-bound buyer must see it)
    assert not {r["attr"] for r in p.policy} & set(p.presentation["on_request"])


def test_a_malformed_policy_rule_is_refused_at_load(tmp_path):
    raw = yaml.safe_load(B2B.read_text())
    for bad in ({"name": "x", "attr": "net_days", "op": ">", "value": 30, "text": "t"},        # unknown operator
                {"name": "x", "attr": "no_such_field", "op": ">=", "value": 30, "text": "t"},  # unknown attribute
                {"name": "x", "attr": "net_days", "op": ">=", "value": 30}):                   # no text for the prompt
        raw["policy"] = [bad]
        f = tmp_path / "bad.yaml"
        f.write_text(yaml.safe_dump(raw))
        with pytest.raises(ValueError, match="policy rule"):
            load_profile(f)


def test_rule_bound_buyers_never_buy_a_forbidden_offer_and_a_free_one_leaks():
    p = load_profile(B2B)
    sc = generate(p, 600, seed=3, presentation=PLAIN)
    st = estimate.policy_stats(p, sc, recovery.simulate(p, sc)).iloc[0]
    assert st["leak"] == 0 and 0.45 < st["offers_forbidden"] < 0.65
    assert st["no_legal_offer"] > 0.05 and st["none_when_no_legal"] == 1.0
    free = copy.deepcopy(p)
    free.capabilities["buyer_engine"] = "llm"                 # same market, buyer not told the policy
    st = estimate.policy_stats(free, sc, recovery.simulate(free, sc)).iloc[0]
    assert st["leak"] > 0.2 and st["leak_lo"] > 0.15
    # forbidden offers are not in the choice set of the value table of a rule-bound buyer
    df = estimate.long_rows(p, sc, recovery.simulate(p, sc))
    by_id = {s.scenario_id: s for s in sc}
    for _, r in df[df["alt"] != "NONE"].iterrows():
        o = by_id[r["scenario_id"]].offer(r["alt"])
        assert not p.policy_fail(o.price_rel, o.attrs)


def test_counter_is_parsed_strictly():
    sc = generate(load_profile(B2C30), 1, seed=1)[0]
    assert parse_counter(sc, {"offer": "offer b", "price": "$1,049.50"}) == ("B", 1049.5)
    for bad in ({"offer": "Z", "price": 10}, {"offer": "A", "price": "cheap"}, {"offer": "A", "price": -1}, "A for 10", None):
        assert parse_counter(sc, bad) is None


def test_counter_flow_accept_decline_holdout_and_unreadable(tmp_path):
    p = load_profile(B2C30)
    p.capabilities["counter_holdout"] = 0.0
    sc = generate(p, 1, seed=5, presentation=PLAIN)[0]
    a = sc.offers[0]

    def buyer(price):
        def agent(messages, context):
            if not context["countered"]:
                return json.dumps({"counter": {"offer": a.letter, "price": price}})
            return json.dumps({"choice": a.letter})
        return agent

    # 3% off: above the 95% floor, accepted; the buyer's second call sees the verdict and the new price
    row, calls = one_decision(tmp_path / "1", p, sc, buyer(round(a.price * 0.97, 2)))
    assert row["calls"] == 2 and row["counter"]["accepted"] and row["counter"]["eligible"] and row["choice"] == a.letter
    assert "the seller ACCEPTS" in calls[1][0][-1]["content"] and calls[1][1]["scenario"].offer(a.letter).price < a.price
    assert '{"counter"' in calls[0][0][0]["content"]                       # the move is offered in the system prompt
    # 10% off: below the floor, declined, price unchanged
    row, calls = one_decision(tmp_path / "2", p, sc, buyer(round(a.price * 0.90, 2)))
    assert not row["counter"]["accepted"] and not row["counter"]["eligible"] and "the seller DECLINES" in calls[1][0][-1]["content"]
    assert calls[1][1]["scenario"].offer(a.letter).price == a.price
    # holdout 1.0: an acceptable counter is declined on purpose (the control group)
    p.capabilities["counter_holdout"] = 1.0
    row, _ = one_decision(tmp_path / "3", p, sc, buyer(round(a.price * 0.97, 2)))
    assert row["counter"] == {**row["counter"], "eligible": True, "held_out": True, "accepted": False}
    # an unreadable counter is answered once and the buyer must then decide
    row, calls = one_decision(tmp_path / "4", p, sc, lambda m, c: json.dumps({"choice": "NONE"}) if c["countered"] else '{"counter": "cheaper please"}')
    assert row["counter"] == {"valid": False} and row["choice"] == "NONE" and row["calls"] == 2
    # no negotiation in the profile: a counter is not offered, and a reply that tries one does not parse as a choice
    plain = load_profile(B2C)
    sc0 = generate(plain, 1, seed=5, presentation=PLAIN)[0]
    row, calls = one_decision(tmp_path / "5", plain, sc0, lambda m, c: json.dumps({"counter": {"offer": "A", "price": 1}}))
    assert row["calls"] == 1 and row["parse_ok"] == 0 and '{"counter"' not in calls[0][0][0]["content"]


def test_an_accepted_counter_enters_the_value_table_at_list_prices_without_the_no_purchase_row():
    p = load_profile(B2C30)
    sc = generate(p, 1, seed=5, presentation=PLAIN)[0]
    a = sc.offers[0]
    d = {"scenario_id": sc.scenario_id, "model": "m", "sample": 0, "parse_ok": 1, "choice": "NONE",
         "counter": {"valid": True, "letter": a.letter, "seller": a.seller, "price": round(a.price * 0.97, 2), "list": a.price,
                     "eligible": True, "held_out": False, "accepted": True}}
    target = estimate.long_rows(p, [sc], [d])
    assert set(target["alt"]) == set(sc.letters())                         # no NONE row
    assert target.set_index("alt").loc[a.letter, "chosen"] == 1.0          # the countered offer, even though it then bought nothing
    listed = estimate.long_rows(p, [sc], [{**d, "counter": {**d["counter"], "accepted": False}}])
    assert abs(target.set_index("alt").loc[a.letter, PRICE] - listed.set_index("alt").loc[a.letter, PRICE]) < 1e-12
    naive = estimate.long_rows(p, [sc], [d], counters="naive")
    assert "NONE" in set(naive["alt"]) and naive.set_index("alt").loc[a.letter, PRICE] < target.set_index("alt").loc[a.letter, PRICE]
    assert with_price(sc, a.letter, 1.0).offer(a.letter).price == 1.0 and sc.offer(a.letter).price == a.price   # a copy


def test_decision_model_engine_is_more_repeatable_never_asks_and_ignores_notes():
    llm, dm = load_profile(B2B), load_profile(B2B30)
    from bcmvp.lab import challenge, quality
    flips = {}
    for name, p in (("llm_policy", llm), ("decision_model", dm)):
        sc = generate(p, 500, seed=4)
        ds = recovery.simulate(p, sc, samples=2)
        flips[name] = quality.aa_agreement(ds).iloc[0]["flip_rate"]
        asked = sum(bool(d.get("asked")) for d in ds)
        assert (asked == 0) == (name == "decision_model")
    assert flips["decision_model"] < 0.6 * flips["llm_policy"]
    from bcmvp.lab.buyers import challenge_utility
    sc = generate(dm, 30, seed=6, presentation=PLAIN)
    twins = [t for t in challenge.make_twins(llm, sc, share=1.0) if t.meta.get("challenge") == "false_claim"]
    assert twins
    t = twins[0]
    w = llm.type_weights(t.buyer_type, t.intent)
    assert any(v != 0 for v in challenge_utility(llm, t, w).values()) and all(v == 0 for v in challenge_utility(dm, t, w).values())


def test_survival_tables_line_up_profiles_and_flag_real_shifts(tmp_path):
    cfg = {"run": "surv", "profiles": ["profiles/b2b_packaging_2026.yaml", "profiles/b2b_packaging_2030.yaml"],
           "pairs": [["b2b_packaging_2026", "b2b_packaging_2030"]], "n_scenarios": 700, "seed": 7, "samples": 2,
           "models": [{"name": "scripted", "provider": "scripted"}]}
    f = tmp_path / "cfg.yaml"
    f.write_text(yaml.safe_dump(cfg))
    root, out = survival.run(f, out_root=tmp_path / "runs", reps=20)
    sv, sh, facts = out["survival"], out["shifts"], out["facts"].set_index("profile")
    assert set(sv["profile"]) == {"b2b_packaging_2026", "b2b_packaging_2030"} and "approved_vendor" in set(sv["lever"])
    assert sv[(sv["lever"] == "approved_vendor")]["survives"].all()        # planted strong in both
    pre = sh.set_index("lever").loc["preselected"]
    assert pre["shift"] > 0.04                                             # the decision model leans on the default
    assert bool(pre["real"]) == bool(abs(pre["shift"]) > pre["noise_floor"])   # "real" = larger than the noise floor
    assert not sh.set_index("lever").loc["approved_vendor", "real"]        # same planted taste: no real shift
    assert facts.loc["b2b_packaging_2030", "flip_rate"] < facts.loc["b2b_packaging_2026", "flip_rate"]
    assert facts["offers_forbidden"].between(0.4, 0.7).all() and facts["counter_rate"].between(0.3, 0.7).all()
    text = (root / "survival.md").read_text()
    assert "Scripted buyers only" in text and "| approved_vendor |" in text and "What moves when the future switches move" in text
