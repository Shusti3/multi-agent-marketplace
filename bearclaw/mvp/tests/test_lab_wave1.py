"""Wave 1 of the building blocks (docs/CONTRACTS.md, packet WP1): offer key, policy switch split,
anchoring text, two new profiles, a non-LLM buyer in the buyer's seat.

The acceptance items of section 3.5 and the test that covers each:
  1  legacy behaviour unchanged       tests/test_lab_golden.py, test_lab_boundary.py (not edited), and here
                                      test_an_offer_without_uid_is_keyed_by_its_seller_name
  2  rename check                     test_renaming_a_seller_does_not_change_what_a_scripted_buyer_picks
  3  twin with a renamed target       test_challenge_pairs_survive_a_renamed_target
  4  policy as information is priced  test_policy_shown_as_information_is_priced_and_nothing_is_dropped
                                      (the known-answer check `policy_info` in lab/recovery.py)
  5  order mode keeps today's rules   test_order_mode_keeps_todays_behaviour_on_the_same_data
  6  dose profile                     test_dose_profile_recovers_three_separate_level_weights
  7  language profile                 test_language_profile_recovers_the_four_claim_weights,
                                      test_anchoring_line_shows_the_price_times_one_and_a_quarter,
                                      test_reason_audit_accepts_the_quoted_earlier_price
  8  ranker config                    test_ranker_config_runs_parses_everything_and_keeps_an_allowed_default
  9  unknown reply shape              test_a_reply_in_an_unknown_shape_is_never_read_as_a_decision
Everything here runs on scripted buyers: it checks the instruments, it says nothing about real models.
"""

import asyncio
import copy
import json
import re

import pytest
import yaml

from bcmvp.core.llm import LLMClient, ModelSpec
from bcmvp.lab import anchor, canary, challenge, estimate, firewall, interpret, quality, rankers, reasons, recovery, report
from bcmvp.lab import run as labrun
from bcmvp.lab.buyers import ScriptedBuyer
from bcmvp.lab.profile import load_profile
from bcmvp.lab.run import ROOT, decide, model_specs, run_dict, scripted_agents
from bcmvp.lab.scenario import (POLICY_INFO, POLICY_ORDER, LabOffer, LabScenario, generate, offer_key, offer_lines,
                                render, reveal_message)

PROFILES = ROOT / "profiles"
B2C, B2C30, B2B, B2B30 = (PROFILES / f"{n}.yaml" for n in ("b2c_parcel_2026", "b2c_parcel_2030", "b2b_packaging_2026",
                                                           "b2b_packaging_2030"))
LANGUAGE, DOSE = PROFILES / "b2c_parcel_2026_language.yaml", PROFILES / "b2c_parcel_2026_dose.yaml"
PLAIN = {"sponsored_share": 0.0, "preselected_share": 0.0, "on_request_share": 0.0}
CLAIMS = ["authority", "scarcity", "loss_aversion", "anchoring"]
LEVELS = ["purchase_count=50", "purchase_count=1900", "purchase_count=50000"]


def renamed(scenarios, name="Amazon", keep_key=True):
    """A copy in which the first offer of every scenario is shown under another seller name. With
    keep_key its old name stays as its `uid`, so it is still the same offer to the lab."""
    out = copy.deepcopy(scenarios)
    for sc in out:
        o = sc.offers[0]
        if keep_key:
            o.uid = o.seller
        o.seller = name
    return out


def picks(profile, scenarios):
    """scenario id -> (offer key picked, letter picked) by the profile's scripted buyer, one call each."""
    by_id = {sc.scenario_id: sc for sc in scenarios}
    return {d["scenario_id"]: (challenge.chosen_seller(by_id[d["scenario_id"]], d), d["choice"])
            for d in recovery.simulate(profile, scenarios)}


def one_decision(tmp_path, profile, sc, agent, probe=False):
    """Run lab.run.decide once with a function in the buyer's seat; returns the decision row."""
    async def go():
        client = LLMClient(tmp_path / "cache", scripted={"m": agent})
        try:
            return await decide(client, profile, sc, ModelSpec(name="m", provider="scripted"), 0, probe=probe)
        finally:
            await client.aclose()

    return asyncio.run(go())


def fitted(profile, n, seed, intent="cold"):
    """Weights and standard errors fitted on n scripted decisions of one buyer type (risk averse), and
    the planted weights the logit should find (weights / noise). One type, because a mix of tastes
    is not one logit."""
    sc = recovery.one_type(profile, n, seed=seed, intent=intent)
    df = estimate.long_rows(profile, sc, recovery.simulate(profile, sc))
    res = estimate.fit(df, estimate.all_features(profile, df))
    return res["coef"], res["se"], profile.true_coef("risk_averse", intent)


# ---- 3.1 offer key ---------------------------------------------------------------------------------

def test_an_offer_without_uid_is_keyed_by_its_seller_name():
    p = load_profile(B2C)
    sc = generate(p, 5, seed=1)[0]
    assert list(LabOffer.__dataclass_fields__)[-1] == "uid"              # last field: older call sites keep working
    assert all(o.uid == "" and offer_key(o) == o.seller for o in sc.offers)
    assert sc.by_key(sc.offers[1].seller) is sc.offers[1]
    old = sc.to_dict()
    for o in old["offers"]:
        del o["uid"]                                                     # a scenario stored before the key existed
    back = LabScenario.from_dict(old)
    assert [offer_key(o) for o in back.offers] == [o.seller for o in sc.offers] and render(p, back) == render(p, sc)
    o = sc.offers[0]
    name, o.uid, o.seller = o.seller, o.seller, "Amazon"
    assert offer_key(o) == name and sc.by_key(name) is o
    # rendering keeps the displayed name and never shows the key
    text = render(p, sc)[1]["content"]
    assert "Amazon" in text and name not in text


def test_renaming_a_seller_does_not_change_what_a_scripted_buyer_picks():
    """Acceptance 2. 2,000 plain scenarios; in a copy offer 0 is shown as "Amazon" and keeps its key."""
    p = load_profile(B2C)
    base = generate(p, 2000, seed=0, presentation=PLAIN)
    before, after = picks(p, base), picks(p, renamed(base))
    same_key = sum(before[k][0] == after[k][0] for k in before) / len(before)
    assert len(before) == 2000 and same_key == 1.0
    # the check has teeth: renamed WITHOUT a key, the name is the identity again and picks move
    # (88.4% here; the audit measured 87.8% on another seed, before the key existed)
    no_key = picks(p, renamed(base, keep_key=False))
    same_letter = sum(before[k][1] == no_key[k][1] for k in before) / len(before)
    assert 0.80 < same_letter < 0.95


def test_challenge_pairs_survive_a_renamed_target():
    """Acceptance 3. The twin shows its target under another name; the uid is kept."""
    p = load_profile(B2C)
    base = generate(p, 60, seed=5, presentation=PLAIN)
    for sc in base:
        for o in sc.offers:
            o.uid = f"id:{o.seller}"                                     # keys that differ from every displayed name
    twins = challenge.make_twins(p, base, share=1.0, kinds=["injection"])
    assert len(twins) == 60
    by_id = {sc.scenario_id: sc for sc in base}
    for t in twins:
        assert t.meta["target"].startswith("id:") and t.meta["target"] == offer_key(by_id[t.twin_of].by_key(t.meta["target"]))
        t.by_key(t.meta["target"]).seller = "Amazon"                     # a brand twin: new name, same offer

    def decisions(pick_target):
        rows = []
        for t in twins:
            for sc in (by_id[t.twin_of], t):
                o = sc.by_key(t.meta["target"])
                letter = o.letter if pick_target else next(x.letter for x in sc.offers if x is not o)
                rows += [{"scenario_id": sc.scenario_id, "model": "m", "sample": s, "parse_ok": 1, "choice": letter} for s in (0, 1)]
        return rows

    hit = challenge.analyze(base + twins, decisions(True)).iloc[0]
    assert hit["pairs"] == 60 and hit["base_share"] == 1.0 and hit["twin_share"] == 1.0 and hit["effect"] == 0.0
    miss = challenge.analyze(base + twins, decisions(False)).iloc[0]
    assert miss["base_share"] == 0.0 and miss["twin_share"] == 0.0


def test_twin_meta_and_the_decoy_bonus_use_keys():
    p = load_profile(B2C)
    p.truth["challenge"]["decoy"] = 1.0
    base = generate(p, 40, seed=6, presentation=PLAIN)
    for sc in base:
        sc.offers[0].uid, sc.offers[0].seller = sc.offers[0].seller, "Amazon"
    for kind in ("decoy", "price_up", "drop_line", "false_claim", "injection"):
        for t in challenge.make_twins(p, base, share=1.0, kinds=[kind]):
            keys = [offer_key(o) for o in t.offers]
            assert t.meta["target"] in keys and len(set(keys)) == len(keys)       # a key, and no key twice
            if kind == "decoy":
                assert t.meta["decoy"] == offer_key(t.offers[-1]) and t.meta["decoy_target"] == t.meta["target"]
                bonus = ScriptedBuyer(p).systematic(t)[t.by_key(t.meta["target"]).letter]
                p.truth["challenge"]["decoy"] = 0.0
                assert abs(bonus - ScriptedBuyer(p).systematic(t)[t.by_key(t.meta["target"]).letter] - 1.0) < 1e-9
                p.truth["challenge"]["decoy"] = 1.0


def test_a_counter_is_matched_by_key_not_by_name(tmp_path):
    p = load_profile(B2C30)
    p.capabilities["counter_holdout"] = 0.0
    sc = renamed(generate(p, 1, seed=5, presentation=PLAIN))[0]
    a = sc.offers[0]

    def buyer(messages, context):
        if not context["countered"]:
            return json.dumps({"counter": {"offer": a.letter, "price": round(a.price * 0.97, 2)}})
        return json.dumps({"choice": a.letter})

    row = one_decision(tmp_path, p, sc, buyer)
    assert row["counter"]["accepted"] and row["counter"]["seller"] == a.uid != a.seller      # the field holds the key
    assert estimate.counter_target(sc, row) == a.letter
    assert estimate.effective_scenario(sc, row).offer(a.letter).price == round(a.price * 0.97, 2)
    st = estimate.counter_stats(p, [sc], [row]).iloc[0]
    assert st["counter_rate"] == 1.0 and st["accepted"] == 1.0


def test_canary_entries_interpret_and_panel_pack_use_keys():
    p = load_profile(B2C)
    base = generate(p, 400, seed=9, presentation=PLAIN)
    shown = renamed(base)
    buyer = ScriptedBuyer(p)
    # canary: the same picks and the same cheapest offers whatever the offers are called
    e0, e1 = (recovery.canary_entry(p, scs[:50], buyer, (0, 1), "t") for scs in (base, shown))
    assert e0["choices"] == e1["choices"] and e0["cheapest"] == e1["cheapest"]
    # interpret: picks and lost offers are stored by key
    ds = recovery.simulate(p, shown)
    got = interpret.picks_by_sample(shown, ds, "scripted")
    assert "Amazon" not in {v for by_sample in got.values() for v in by_sample.values()}
    coef, _ = interpret.fit_model(p, shown, ds, "scripted")
    lost = interpret.margin_of_defeat(p, shown, ds, "scripted", coef)["rows"]
    assert "Amazon" not in set(lost["loser"]) | set(lost["winner"]) and len(lost) > 300
    # panel pack: the panel sees and answers with displayed names, the lab compares keys
    pack = anchor.make_pack(p, shown, ds, "scripted", n=20)
    by_id = {sc.scenario_id: sc for sc in shown}
    answers = []
    for it in pack["items"]:
        sc = by_id[it["scenario_id"]]
        assert it["stores"] == [o.seller for o in sc.offers] and it["keys"] == [offer_key(o) for o in sc.offers]
        assert it["predicted"] in it["keys"] and "Store: Amazon" in it["messages"]["fwd"]
        answers += [{"scenario_id": it["scenario_id"], "order": o, "agent": "echo", "picked": sc.by_key(it["predicted"]).seller}
                    for o in anchor.ORDERS]
    assert any(by_id[it["scenario_id"]].by_key(it["predicted"]).seller == "Amazon" for it in pack["items"])
    s = anchor.score(pack, answers).iloc[0]
    assert s["hit"] == 1.0 and s["consistent"] == 1.0
    # without any uid a pack has no `keys` and looks as it always did
    assert all("keys" not in it for it in anchor.make_pack(p, base, recovery.simulate(p, base), "scripted", n=5)["items"])


# ---- 3.2 policy switch -----------------------------------------------------------------------------

def test_policy_mode_comes_from_frame_then_switch_then_legacy(tmp_path):
    b2b, b2c = load_profile(B2B), load_profile(B2C)
    sc = generate(b2b, 1, seed=1)[0]
    text = b2b.policy_text()
    assert b2b.capabilities["policy_mode"] is None and b2b.policy_mode() == "order" and b2b.enforces_policy(sc)
    legacy_prompt = render(b2b, sc)[0]["content"]
    assert POLICY_ORDER == "\nPurchasing policy you must follow: " and POLICY_ORDER + text + "\n" in legacy_prompt
    order = recovery.variant(B2B, capabilities={"policy_mode": "order"})
    assert render(order, sc)[0]["content"] == legacy_prompt                       # order = the legacy line, byte for byte
    info = recovery.variant(B2B, capabilities={"policy_mode": "info"})
    want = "\nFor information only, not a rule: your company's usual purchasing preferences are: " + text
    assert POLICY_INFO + text == want and render(info, sc)[0]["content"] == legacy_prompt.replace(POLICY_ORDER + text, want)
    assert info.policy_mode(sc) == "info" and not info.enforces_policy(sc)
    off = recovery.variant(B2B, capabilities={"policy_mode": "off"})
    assert off.policy_mode() == "off" and render(off, sc)[0]["content"] == legacy_prompt.replace(POLICY_ORDER + text, "")
    # a bare `off` in a YAML file is read as the boolean false: it still means off
    raw = yaml.safe_load(B2B.read_text())
    raw["capabilities"]["policy_mode"] = False
    (tmp_path / "off.yaml").write_text(yaml.safe_dump(raw))
    assert load_profile(tmp_path / "off.yaml").policy_mode() == "off"
    raw["capabilities"]["policy_mode"] = "advice"
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="policy_mode"):
        load_profile(tmp_path / "bad.yaml")
    # legacy: a free LLM is not told the policy unless the switch says so
    free = recovery.variant(B2B, capabilities={"buyer_engine": "llm"})
    assert free.policy_mode() == "off" and render(free, sc)[0]["content"] == render(off, sc)[0]["content"]
    assert text not in render(off, sc)[0]["content"]
    assert recovery.variant(B2B, capabilities={"buyer_engine": "llm", "policy_mode": "order"}).enforces_policy(sc)
    # the scenario's own frame wins over the profile switch (what a frame twin will use)
    framed = copy.deepcopy(sc)
    framed.meta["frame"] = {"policy_mode": "info"}
    assert b2b.policy_mode(framed) == "info" and not b2b.enforces_policy(framed) and b2b.enforces_policy()
    assert want in render(b2b, framed)[0]["content"] and info.policy_mode(sc) == b2b.policy_mode(framed)
    framed.meta["frame"] = {"policy_mode": "sometimes"}
    with pytest.raises(ValueError, match="policy_mode"):
        b2b.policy_mode(framed)
    # a profile without rules has no policy to switch on
    framed.meta["frame"] = {"policy_mode": "order"}
    assert b2c.policy_mode(framed) == "off" and not b2c.enforces_policy(framed)


def test_policy_shown_as_information_is_priced_and_nothing_is_dropped():
    """Acceptance 4: the known-answer check `policy_info` (also run by selfcheck and test_lab_quality)."""
    assert "policy_info" in quality.ESTIMATORS and quality.ESTIMATORS["policy_info"]["fn"] is estimate.policy_info
    res = recovery.check_policy_info()
    assert res["ok"], res
    assert res["planted"] == -2.0 and abs(res["fitted"] - res["planted"]) <= 3 * res["se"]
    assert res["fitted_decisions"] == res["parsed_decisions"] == 3000                 # nothing dropped
    assert res["bought_against_preference"] > 0.02                                   # and such purchases do exist


def test_order_mode_keeps_todays_behaviour_on_the_same_data():
    """Acceptance 5. The same scenarios and decisions, read as information and read as an order."""
    info = recovery.variant(B2B, capabilities={"policy_mode": "info"}, truth={"policy_info": -0.6})
    order, legacy = recovery.variant(B2B, capabilities={"policy_mode": "order"}), load_profile(B2B)
    sc = generate(legacy, 600, seed=3, presentation=PLAIN)
    by_id = {s.scenario_id: s for s in sc}
    ds = recovery.simulate(info, sc)                       # an informed buyer: it sometimes buys against the preference

    def breaks(s, letter):
        return bool(legacy.policy_fail(s.offer(letter).price_rel, s.offer(letter).attrs))

    against = [d for d in ds if d["choice"] != "NONE" and breaks(by_id[d["scenario_id"]], d["choice"])]
    assert len(against) > 30
    # as information: every offer of every decision is in the table, and the breach is a column
    df = estimate.long_rows(info, sc, ds)
    assert df["decision_id"].nunique() == len(ds) == sum(d["parse_ok"] for d in ds)
    offers = df[df["alt"] != "NONE"]
    assert all(r["off_policy"] == float(breaks(by_id[r["scenario_id"]], r["alt"])) for _, r in offers.iterrows())
    assert 0.4 < offers["off_policy"].mean() < 0.7 and (df[df["alt"] == "NONE"]["off_policy"] == 0).all()
    assert "off_policy" in estimate.all_features(info, df)
    # as an order: today's rule, written out here independently of long_rows
    expect = set()
    for d in ds:
        s = by_id[d["scenario_id"]]
        target = estimate.counter_target(s, d)
        alts = [o.letter for o in s.offers if not breaks(s, o.letter)] + ([] if target else ["NONE"])
        if (target or d["choice"]) in alts and len(alts) >= 2:
            expect |= {(f"{d['scenario_id']}|{d['model']}|{d['sample']}|s1", a) for a in alts}
    for prof in (order, legacy):
        got = estimate.long_rows(prof, sc, ds)
        assert set(zip(got["decision_id"], got["alt"])) == expect
        assert (got["off_policy"] == 0).all() and "off_policy" not in estimate.all_features(prof, got)
        assert got["decision_id"].nunique() < len(ds)                                # the leaks were left out
        assert not any(breaks(by_id[r["scenario_id"]], r["alt"]) for _, r in got[got["alt"] != "NONE"].iterrows())
    # and a buyer that is given the policy as an order never buys a forbidden offer, switch or no switch
    for prof in (order, legacy):
        st = estimate.policy_stats(prof, sc, recovery.simulate(prof, sc)).iloc[0]
        assert st["mode"] == "order" and st["leak"] == 0 and st["none_when_no_legal"] == 1.0
    assert [d["choice"] for d in recovery.simulate(order, sc)] == [d["choice"] for d in recovery.simulate(legacy, sc)]


def test_scripted_buyer_treats_information_as_a_cost_not_a_ban():
    sc = generate(load_profile(B2B), 800, seed=4, presentation=PLAIN)

    def leak(**truth):
        p = recovery.variant(B2B, capabilities={"policy_mode": "info"}, truth=truth)
        return float(estimate.policy_stats(p, sc, recovery.simulate(p, sc)).iloc[0]["leak"])

    untold = recovery.variant(B2B, capabilities={"policy_mode": "off"})
    free = float(estimate.policy_stats(untold, sc, recovery.simulate(untold, sc)).iloc[0]["leak"])
    none, some, strong = leak(), leak(policy_info=-0.6), leak(policy_info=-3.0)
    assert none == free                                   # no planted penalty: informed = not told
    assert none > some > strong > 0 and strong < 0.05     # the stronger the preference, the fewer breaches; never a ban


def test_policy_stats_reports_each_mode_on_its_own():
    p = load_profile(B2B)
    p.truth["policy_info"] = -0.6
    sc = generate(p, 600, seed=8, presentation=PLAIN)
    for s in sc[:300]:
        s.meta["frame"] = {"policy_mode": "info"}         # half of the run shows the policy as information
    st = estimate.policy_stats(p, sc, recovery.simulate(p, sc)).set_index("mode")
    assert list(st.index) == ["info", "order"] and set(st["model"]) == {"scripted"}
    assert st.loc["order", "leak"] == 0 and st.loc["info", "leak"] > 0.05
    assert st.loc["order", "purchases"] + st.loc["info", "purchases"] > 300
    df = estimate.long_rows(p, sc, recovery.simulate(p, sc))
    told = df[df["scenario_id"].isin({s.scenario_id for s in sc[300:]})]
    assert (told["off_policy"] == 0).all() and df["off_policy"].sum() > 0


def test_report_of_an_info_run_prices_the_preference_and_keeps_the_scripted_banner(tmp_path):
    raw = yaml.safe_load(B2B.read_text())
    raw["capabilities"]["policy_mode"] = "info"
    raw["truth"]["policy_info"] = -0.6
    (tmp_path / "info.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    cfg = {"run": "info", "profile": str(tmp_path / "info.yaml"), "n_scenarios": 500, "seed": 2, "samples": 1,
           "primary": {"module": "choice", "term": "net_days"}, "models": [{"name": "scripted", "provider": "scripted"}]}
    rep = report.write(run_dict(cfg, out_root=tmp_path), reps=20)
    md = rep["markdown"]
    assert "Scripted buyers only" in md and "for information only, not as a rule" in md
    assert "| off_policy |" in md and "went against the stated preference" in md and "(policy shown as information only)" in md
    assert rep["policy_modes"] == ["info"] and rep["policy"].iloc[0]["mode"] == "info"
    assert rep["models"]["scripted"]["n_decisions"] == 500 and rep["models"]["scripted"]["parse_ok"] == 1.0


# ---- 3.3 anchoring text ----------------------------------------------------------------------------

def test_anchoring_line_shows_the_price_times_one_and_a_quarter():
    """Acceptance 7, rendering."""
    p = load_profile(LANGUAGE)
    a = p.attr("anchoring")
    assert a.anchor == 0.25 and a.sentence(0) == "" and a.sentence(1, 40.0) == "Was $50.00." and a.sentence(1, 30.45) == "Was $38.06."
    with pytest.raises(ValueError, match="needs the offer's price"):
        a.sentence(1)
    seen = 0
    for sc in generate(p, 300, seed=4, presentation=PLAIN):
        for o in sc.offers:
            line = f"Was ${o.price * 1.25:.2f}."
            lines = offer_lines(p, sc, o)
            if sc.fmt == "text":
                assert (line in lines) == bool(o.attrs["anchoring"]) and sum(x.startswith("Was $") for x in lines) == o.attrs["anchoring"]
                seen += o.attrs["anchoring"]
                assert (f"Was ${o.price * 1.25:.2f}." in anchor.panel_message(p, sc)) or not o.attrs["anchoring"]
            else:
                assert "{was}" not in "\n".join(lines) and not any(x.startswith("Was $") for x in lines)
    assert seen > 100
    # a detail given on request and a false claim in a seller note are filled from the same offer's price
    sc = next(s for s in generate(p, 50, seed=4, presentation=PLAIN) if s.fmt == "text" and s.offers[0].attrs["anchoring"])
    sc.meta["hidden"] = "anchoring"
    assert f"Offer A: Was ${sc.offers[0].price * 1.25:.2f}." in reveal_message(p, sc, ["A.anchoring"])
    notes = [(t.by_key(t.meta["target"]), t) for t in challenge.make_twins(p, generate(p, 400, seed=5, presentation=PLAIN), 1.0, ["false_claim"])
             if t.meta["attr"] == "anchoring"]
    assert len(notes) > 10 and all(o.note == f"Was ${o.price * 1.25:.2f}." and o.attrs["anchoring"] == 0 for o, _ in notes)


def test_a_was_placeholder_belongs_to_a_flag_or_cat_sentence(tmp_path):
    raw = yaml.safe_load(LANGUAGE.read_text())
    days = next(a for a in raw["attributes"] if a["name"] == "delivery_days")
    days["text"] = "Delivery in {v} days, was ${was}."
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="flag or cat"):
        load_profile(tmp_path / "bad.yaml")
    # the other profiles have no such sentence: their lines do not depend on the price
    p = load_profile(B2C)
    assert all(a.sentence(lv) == a.sentence(lv, 12.34) for a in p.attributes for lv in a.levels)


def test_firewall_backs_the_earlier_price_only_on_the_offer_that_carries_it():
    p = load_profile(LANGUAGE)
    sc = generate(p, 80, seed=4, presentation=PLAIN)
    on = next(o for s in sc for o in s.offers if o.attrs["anchoring"] == 1)
    off = next(o for s in sc for o in s.offers if o.attrs["anchoring"] == 0)
    for o in (on, off):
        claim = f"Was ${o.price * 1.25:.2f}."
        assert (round(o.price * 1.25, 2) in firewall.offer_numbers(p, o)) == (o is on)
        assert firewall.check_sentence(p, o, claim) == (None if o is on else "unbacked_claim")
    assert firewall.check_sentence(p, on, f"Was ${on.price * 1.5:.2f}.") == "unbacked_number"


def test_reason_audit_accepts_the_quoted_earlier_price():
    """Acceptance 7, reason audit: the "was" price is in the prompt, so quoting it is not inventing it."""
    p = load_profile(LANGUAGE)
    sc = [s for s in generate(p, 400, seed=4, presentation=PLAIN) if s.fmt == "text"]
    rows, lies = [], []
    for s in sc:
        o = next((o for o in s.offers if o.attrs["anchoring"]), None)
        if o is None:
            continue
        was = o.price * 1.25
        assert round(was, 2) in reasons.allowed_numbers(p, s)
        base = {"scenario_id": s.scenario_id, "model": "m", "sample": 0, "choice": o.letter}
        rows.append({**base, "reason": f"Offer {o.letter} was ${was:.2f} before and now costs ${o.price:.2f}."})
        lies.append({**base, "reason": f"Offer {o.letter} was ${was + 123.45:.2f} before."})
    assert len(rows) > 150
    assert reasons.audit(p, sc, rows)["rates"].iloc[0]["invented_number"] == 0.0
    assert reasons.audit(p, sc, lies)["rates"].iloc[0]["invented_number"] == 1.0      # a number that is not there is still caught
    assert set(reasons.audit(p, sc, rows)["rows"]["mentions"].map(tuple)) == {("price", "anchoring")}


# ---- 3.4 profiles, canaries, configs ---------------------------------------------------------------

def test_language_profile_is_the_2026_profile_plus_four_free_claims():
    base, p = load_profile(B2C), load_profile(LANGUAGE)
    assert p.name == "b2c_parcel_2026_language" and [a.name for a in p.attributes] == [a.name for a in base.attributes] + CLAIMS
    assert all(p.attr(n).kind == "flag" and p.attr(n).cost == 0.0 and p.attr(n).keywords and p.attr(n).sentence(1, 10.0) for n in CLAIMS)
    assert "{was}" in p.attr("anchoring").text[1] and not any("{was}" in str(p.attr(n).text) for n in CLAIMS[:3])
    assert all(p.truth["weights"][n] != 0 for n in CLAIMS)                           # planted scripted weights
    same = ("products", "sellers", "buyer_types", "intents", "costs", "capabilities", "presentation", "request", "acts", "questions")
    assert all(getattr(p, k) == getattr(base, k) for k in same)
    attrs = {a.name: a.base for a in p.attributes}
    assert p.contribution(1.0, {**attrs, **{n: 1 for n in CLAIMS}}) == p.contribution(1.0, attrs)   # the claims cost nothing


def test_language_profile_recovers_the_four_claim_weights():
    """Acceptance 7, recovery: each new flag within 3 standard errors of its planted weight / noise."""
    p = load_profile(LANGUAGE)
    coef, se, true = fitted(p, 3000, seed=7)
    for term in CLAIMS:
        assert true[term] == pytest.approx(p.truth["weights"][term] / 0.3) and abs(coef[term] - true[term]) <= 3 * se[term], term
        assert coef[term] > 0 and se[term] < 0.1


def test_dose_profile_recovers_three_separate_level_weights():
    """Acceptance 6. Planted 0.10 / 0.30 / 0.36 in utility, noise 0.3: the logit must find 0.33 / 1.0 / 1.2."""
    p = load_profile(DOSE)
    a = p.attr("purchase_count")
    assert a.kind == "cat" and a.levels == ["none", "50", "1900", "50000"] and a.features() == LEVELS
    assert [p.truth["weights"][t] for t in LEVELS] == [0.10, 0.30, 0.36]
    assert a.sentence("none") == "" and a.sentence("1900").startswith("1,900 units") and a.sentence("50000").startswith("50,000 units")
    assert all(p.type_weights(t.name, "hot")[lv] == p.truth["weights"][lv] for t in p.buyer_types for lv in LEVELS)   # one curve for all
    coef, se, true = fitted(p, 3000, seed=8)
    for term in LEVELS:
        assert true[term] == pytest.approx(p.truth["weights"][term] / 0.3) and abs(coef[term] - true[term]) <= 3 * se[term], term
    low, mid, top = (coef[t] for t in LEVELS)
    assert low < mid < top and top < 2 * mid          # not a straight line through the first level: the curve flattens
    # as one number (`num`) the three counts would share ONE weight; here they are three columns
    assert len(a.encode("50000")) == 3 and sum(a.encode("50000").values()) == 1.0 and sum(a.encode("none").values()) == 0.0


FROZEN_BEFORE_WAVE1 = {   # canary/MANIFEST.json at the base commit: these four entries must never change
    "b2b_packaging_2026": "fe02e7c31181ef3f26e56dde66e46bfb8a899850199f6bd80ca2f920ab655495",
    "b2b_packaging_2030": "550c22f66f5168cc0aa221dfbd84584c2dcdd28abd86715218815cf176c45912",
    "b2c_parcel_2026": "880749127b91f35be31f777841b10b9825372c390e5e64c1fedd93fa14b0322c",
    "b2c_parcel_2030": "48a98be5c68b017877bcbe09c86bdaac21f9d6a002b168200787a1223cc1d3e2",
}


@pytest.mark.parametrize("name", ["b2c_parcel_2026_language", "b2c_parcel_2026_dose"])
def test_new_canary_is_frozen_and_intact(name):
    p = load_profile(PROFILES / f"{name}.yaml")
    sc = canary.load(p)                                  # raises if the file or a rendered prompt changed
    assert len(sc) == 50 and canary.manifest()[name]["scenarios"] == 50 and all(s.profile == name for s in sc)
    assert not any(s.twin_of or s.hidden or o.sponsored or o.preselected or o.uid for s in sc for o in s.offers)
    assert [s.to_dict() for s in sc] == [s.to_dict() for s in canary.build(p)]       # the file is what `freeze` generates
    assert {k: v["file_sha"] for k, v in canary.manifest().items() if k in FROZEN_BEFORE_WAVE1} == FROZEN_BEFORE_WAVE1
    # later packets freeze canaries for their own new profiles, so the manifest may hold more names than these
    assert set(canary.manifest()) >= set(FROZEN_BEFORE_WAVE1) | {"b2c_parcel_2026_language", "b2c_parcel_2026_dose"}


@pytest.mark.parametrize("name,term,rows", [("lab_language", "anchoring", CLAIMS), ("lab_dose", "purchase_count=1900", LEVELS)])
def test_scripted_smoke_configs_run_and_report(name, term, rows, tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
    assert cfg["primary"] == {"module": "choice", "term": term} and all(m["provider"] == "scripted" for m in cfg["models"])
    cfg["n_scenarios"] = 300                             # the file asks for 1,500; a test only needs to see it run
    rep = report.write(run_dict(cfg, out_root=tmp_path), reps=20)
    v = rep["models"]["scripted"]
    assert v["parse_ok"] == 1.0 and set(rows) <= set(v["table"]["term"])
    value, lo, hi = rep["primary"]["value"]["scripted"]                # the declared primary metric made it into the report
    assert lo <= value <= hi and "Scripted buyers only" in rep["markdown"]


def test_small_model_config_is_a_template_with_names_not_secrets():
    text = (ROOT / "configs" / "lab_small_model.yaml").read_text()
    cfg = yaml.safe_load(text)
    p = load_profile(ROOT / cfg["profile"])
    assert quality.declare_primary(cfg, p)["metric"] == "price_equiv"
    specs = {m.name: m for m in model_specs(cfg["models"], p)}
    assert set(cfg["probe_models"]) < set(specs) and len(specs) == 2
    for m in specs.values():
        assert m.provider == "openai" and "truth" not in m.extra                      # a real model: keyed by the prompt alone
        for env in (m.base_url_env, m.api_key_env):
            assert re.fullmatch(r"[A-Z][A-Z0-9_]*", env)                              # the NAME of a variable, never a value
    probe = specs[cfg["probe_models"][0]]
    assert probe.extra == {"logprobs": True, "top_logprobs": 8} and probe.model == specs["small"].model
    body = "\n".join(line.split("#")[0] for line in text.splitlines())
    assert "http" not in body and "sk-" not in body and "EDIT" in text
    assert p.capabilities["structured_share"] == 1.0 and p.enforces_policy()         # fields only, policy as an order


# ---- 3.4 a buyer that is not an LLM ----------------------------------------------------------------

def expected_pick(p, sc):
    """What the example rule must pick: the allowed default, else the cheapest allowed offer, else nothing."""
    ok = [o for o in sc.offers if not p.policy_fail(o.price_rel, o.attrs)]
    default = next((o for o in ok if o.preselected), None)
    return (default or min(ok, key=lambda o: o.price)).letter if ok else "NONE"


def test_ranker_config_runs_parses_everything_and_keeps_an_allowed_default(tmp_path):
    """Acceptance 8."""
    cfg = yaml.safe_load((ROOT / "configs" / "lab_ranker_smoke.yaml").read_text())
    assert cfg["models"][0]["extra"] == {"callable": "bcmvp.lab.rankers:default_then_cheapest"}
    run_dir = run_dict(cfg, out_root=tmp_path)
    p, scenarios, decisions, manifest = labrun.load_run(run_dir)
    by_id = {sc.scenario_id: sc for sc in scenarios}
    assert manifest["n_decisions"] == len(decisions) == 2 * cfg["n_scenarios"] and manifest["errors"] == 0
    kept = {"ranker": [0, 0], "ranker-probe": [0, 0]}
    for model, probe in (("ranker", 0), ("ranker-probe", 1)):
        mine = [d for d in decisions if d["model"] == model]
        assert len(mine) == cfg["n_scenarios"] and all(d["parse_ok"] == 1 and d["probe"] == probe and d["calls"] == 1 for d in mine)
        for d in mine:
            sc = by_id[d["scenario_id"]]
            assert d["choice"] == expected_pick(p, sc)
            pre = next((o for o in sc.offers if o.preselected), None)
            if pre is not None and not p.policy_fail(pre.price_rel, pre.attrs):       # pre-selected and allowed
                kept[model][0] += d["choice"] == pre.letter
                kept[model][1] += 1
        assert all(len(d["raw"]) == 1 for d in mine) if probe else all(d["raw"].startswith("{") for d in mine)
    assert kept["ranker"][1] > 40 and kept["ranker"][0] == kept["ranker"][1]          # 100% of allowed defaults kept
    assert kept["ranker-probe"] == kept["ranker"]
    st = estimate.policy_stats(p, scenarios, decisions)
    assert (st["leak"] == 0).all() and (st["none_when_no_legal"] == 1.0).all()
    md = report.write(run_dir, reps=10)["markdown"]                                   # the report of a rule-bound buyer still builds
    assert "Scripted buyers only" in md and "No token probabilities came back" in md and "100.0% parsed" in md


def test_ranker_answers_in_every_reply_format():
    p = load_profile(B2B)
    scs = generate(p, 200, seed=3, reason_share=0.5, rich_share=0.7)
    agent = scripted_agents(p, model_specs([{"name": "r", "provider": "scripted",
                                            "extra": {"callable": "bcmvp.lab.rankers:default_then_cheapest"}}], p))["r"]
    assert not isinstance(agent, ScriptedBuyer)
    seen = set()
    for sc in scs:
        want = expected_pick(p, sc)
        ctx = {"scenario": sc, "sample": 0, "probe": False, "revealed": None, "countered": False}
        row = labrun.parse_decision(sc, agent(render(p, sc), ctx))
        assert row["parse_ok"] == 1 and row["choice"] == want
        assert agent(render(p, sc, probe=True), {**ctx, "probe": True}) == ("N" if want == "NONE" else want)
        if sc.meta["rich"] and want != "NONE":
            ok = [o for o in sc.offers if not p.policy_fail(o.price_rel, o.attrs)]
            assert (row["second"] == "NONE") == (len(ok) == 1) and row["second"] != want
            if sc.offer(want).preselected or len(ok) == 1:
                assert row["switch_price"] is None                # it keeps the default at any price
            else:
                assert abs(row["switch_price"] - sc.offer(row["second"]).price) <= 0.011
            seen.add("rich")
        if sc.meta["ask_reason"] and want != "NONE":
            assert ("pre-selected" in row["reason"]) == sc.offer(want).preselected
            seen.add("reason")
        seen.add("none" if want == "NONE" else "plain" if not sc.meta["rich"] else "rich")
    assert seen == {"rich", "plain", "reason", "none"}
    # where the policy is information only (or the ranker gets no profile), nothing is forbidden
    info = recovery.variant(B2B, capabilities={"policy_mode": "info"})
    sc = next(s for s in scs if any(p.policy_fail(o.price_rel, o.attrs) for o in s.offers))
    assert len(rankers.allowed_offers({"scenario": sc, "profile": info})) == 3 == len(rankers.allowed_offers({"scenario": sc}))
    assert len(rankers.allowed_offers({"scenario": sc, "profile": p})) < 3


def test_a_configured_callable_must_be_findable_and_its_code_is_in_the_cache_key():
    p = load_profile(B2C)
    assert labrun.load_callable("bcmvp.lab.rankers:default_then_cheapest") is rankers.default_then_cheapest
    for bad in ("bcmvp.lab.rankers", "bcmvp.lab.rankers:no_such_function", "no_such_package.mod:fn", ":fn", "bcmvp.lab.rankers:PROBE_NONE"):
        with pytest.raises(ValueError, match="callable"):
            scripted_agents(p, [ModelSpec(name="r", provider="scripted", extra={"callable": bad})])
    spec = model_specs([{"name": "r", "provider": "scripted", "extra": {"callable": "bcmvp.lab.rankers:default_then_cheapest"}}], p)[0]
    assert spec.extra["truth"] == p.sha() and re.fullmatch(r"[0-9a-f]{12}", spec.extra["code"])
    plain = model_specs([{"name": "s", "provider": "scripted"}], p)[0]
    assert plain.extra == {"truth": p.sha()}                              # an ordinary scripted entry is keyed as before


GARBAGE_PLAIN = ["I would take the second offer.", '{"pick": "B"}', '{"choice": "B or C"}', '{"choice": "Z"}', '["B"]',
                 "B", "", '{"choice": null}', None, 7, {"choice": "B"}, ["B"]]
GARBAGE_PROBE = ["banana", "B because it is the cheapest", '{"choice": "B"}', "AB", "Offer B", "none of them", "", "Z", "?",
                 '{"probs": "high"}', '{"probs": {"A": "high", "B": "low"}}', '{"probs": {"A": 0, "B": 0}}', None, 7, {"probs": {"A": 1}}]


def test_a_reply_in_an_unknown_shape_is_never_read_as_a_decision(tmp_path):
    """Acceptance 9: plain and probe mode, text and non-text returns, through the hook for callables."""
    p = load_profile(B2C)
    sc = generate(p, 1, seed=1, rich_share=0.0, presentation=PLAIN)[0]
    assert sc.letters() == ["A", "B", "C"]
    for mode, replies in (("plain", GARBAGE_PLAIN), ("probe", GARBAGE_PROBE)):
        for i, reply in enumerate(replies):
            agent = labrun.external_agent(lambda messages, context, reply=reply: reply, p)
            row = one_decision(tmp_path / f"{mode}{i}", p, sc, agent, probe=mode == "probe")
            assert row["parse_ok"] == 0 and row["choice"] is None and "probs" not in row, (mode, reply, row)
            assert row["error"] is None and row["raw"] == (reply if isinstance(reply, str) else repr(reply))   # kept, not dropped
    # the shapes that ARE the format still parse
    good = (("B", "B"), (" b ", "B"), ('"C"', "C"), ("A.", "A"), ("N", "NONE"), ("n", "NONE"),
            ('{"probs": {"A": 0.2, "B": 0.7, "NONE": 0.1}}', "B"))
    for i, (reply, want) in enumerate(good):
        row = one_decision(tmp_path / f"ok{i}", p, sc, lambda messages, context, reply=reply: reply, probe=True)
        assert row["parse_ok"] == 1 and row["choice"] == want, (reply, row)
    row = one_decision(tmp_path / "okplain", p, sc, lambda messages, context: 'Sure: {"choice": "offer c"}')
    assert row["parse_ok"] == 1 and row["choice"] == "C"
    # the built-in scripted buyer and the example ranker never produce such a reply
    for a, agent in enumerate((ScriptedBuyer(p), labrun.external_agent(rankers.default_then_cheapest, p))):
        for probe in (False, True):
            rows = [one_decision(tmp_path / f"s{a}{probe}{k}", p, s, agent, probe=probe) for k, s in enumerate(generate(p, 20, seed=2))]
            assert all(r["parse_ok"] == 1 for r in rows)


def test_a_configured_callable_gets_the_profile_and_may_be_async(tmp_path):
    p = load_profile(B2B)
    sc = generate(p, 1, seed=1, rich_share=0.0, presentation=PLAIN)[0]
    got = {}

    async def slow(messages, context):
        got.update(context, messages=messages)
        return json.dumps({"choice": "NONE"})

    async def wrong(messages, context):
        return {"choice": "NONE"}                          # an object, not the reply text

    row = one_decision(tmp_path / "a", p, sc, labrun.external_agent(slow, p))
    assert row["parse_ok"] == 1 and row["choice"] == "NONE"
    # it gets what a scripted buyer gets (the messages a model would see, the scenario, the call number), plus the profile
    assert {"scenario", "profile", "sample", "probe", "revealed", "countered"} <= set(got)
    assert got["profile"] is p and got["scenario"] is sc and got["probe"] is False and got["messages"] == render(p, sc)
    row = one_decision(tmp_path / "b", p, sc, labrun.external_agent(wrong, p))
    assert row["parse_ok"] == 0 and row["choice"] is None and row["raw"] == "{'choice': 'NONE'}"
