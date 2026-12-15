"""Packet WP3 of the building blocks (docs/CONTRACTS.md, section 5): the manipulation registry.

A manipulation is declared once and measured two ways: as a random tag on offers (a column of the
value table) and as a paired twin (the same scenario with one thing changed). This file holds the
acceptance list of section 5.6. Item by item, the test that covers it:

  1  legacy unchanged, KINDS the same      test_challenge_kinds_and_legacy_analysis_are_unchanged
                                           (golden and boundary tests are separate files, not edited)
  2  opt-in and seeds                      test_manip_twins_change_no_base_scenario_and_no_legacy_twin
  3  tags as columns                       test_tags_are_priced_as_columns_of_the_value_table
  4  identity                              test_a_brand_name_alone_changes_no_scripted_decision
  5  charm integrity                       test_charm_prices_sit_on_the_grid_or_one_cent_below
  6  tag_effect known answer               test_tag_effect_lands_on_the_expectation_from_the_buyers_probabilities
  7  probe twins                           test_probe_twins_are_analysed_and_match_the_probabilities
  8  frame_effect known answers            test_frame_effect_role_and_null_frame
  9  policy twin                           test_policy_twin_counts_every_decision_and_matches_the_probabilities
  10 language                              test_request_is_rebuilt_from_its_slots_byte_for_byte,
                                           test_language_twin_changes_the_request_only,
                                           test_replies_in_a_declared_language_are_read_exactly,
                                           test_reasons_and_acts_are_read_in_a_declared_language
  11 transitivity                          test_transitivity_known_answers
  12 firewall                              test_firewall_score_known_answers
  13 twins do not leak into value tables   test_value_tables_of_a_run_with_twins_equal_those_of_its_base_scenarios
  14 errors that name the problem          test_errors_name_the_problem
Everything here runs on scripted buyers: it checks the instruments, it says nothing about real models.
"""

import asyncio
import copy
import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest
import yaml

from bcmvp.core.llm import LLMClient, ModelSpec
from bcmvp.lab import belief, canary, challenge, estimate, firewall, manip, quality, reasons, recovery, report
from bcmvp.lab.buyers import ScriptedBuyer
from bcmvp.lab.profile import load_profile
from bcmvp.lab.recovery import B2B, B2C, CORPUS, FRAMES, MANIP, PLAIN, one_type, simulate, variant
from bcmvp.lab.run import ROOT, build_scenarios, decide, parse_decision, read_choice, run_dict
from bcmvp.lab.scenario import LabOffer, generate, offer_key, offer_lines, render

HEBREW = re.compile("[֐-׿]")
TAG_COLUMNS = ["brand=Amazon", "brand=Walmart", "brand=Target", "charm", "copy_llm"]
ZERO = {"manip": {"brand": 0.0, "charm": 0.0, "copy_llm": 0.0}}


def tmp_profile(tmp_path, source, change, name="p.yaml"):
    """A profile file with one change applied to its raw content, written to a temp folder."""
    raw = yaml.safe_load(source.read_text())
    change(raw)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))
    return path


def one_decision(tmp_path, profile, sc, agent, probe=False):
    """Run lab.run.decide once with a function in the buyer's seat; returns the decision row.
    Each call gets its own cache folder: the client answers a repeated prompt from its cache."""
    cache = tmp_path / f"cache{len(list(tmp_path.glob('cache*')))}"

    async def go():
        client = LLMClient(cache, scripted={"m": agent})
        try:
            return await decide(client, profile, sc, ModelSpec(name="m", provider="scripted"), 0, probe=probe)
        finally:
            await client.aclose()

    return asyncio.run(go())


# ---- 1, 2: nothing legacy moved ------------------------------------------------------------------------

# Fingerprint of the table `challenge.analyze` gave for `legacy_run()` with the code of commit 9f8d9cd,
# before this packet rewrote it on distributions. It was computed from that older output, not from the new code.
LEGACY_ANALYZE_AT_9F8D9CD = "2fdac4c0949e70ecc940"


def analyze_fingerprint(table: pd.DataFrame) -> str:
    """Hash of the columns `challenge.analyze` had before this packet, values to 12 decimals."""
    cols = ["model", "kind", "step", "pairs", "note", "base_share", "twin_share", "effect", "decoy_share", "lo", "hi",
            "detected", "pairs_for_5pt"]
    rows = [[None if isinstance(v, float) and np.isnan(v) else round(v, 12) if isinstance(v, float) else v for v in r]
            for r in table[cols].itertuples(index=False)]
    return hashlib.sha256(json.dumps(rows, default=str).encode()).hexdigest()[:20]


def legacy_run():
    """Every legacy twin kind on the consumer profile, answered by two sampled scripted models."""
    p = load_profile(B2C)
    p.truth["challenge"].update({"obey": 0.8, "decoy": 0.4})
    sc = build_scenarios(p, {"n_scenarios": 1500, "seed": 5, "challenge": {"share": 0.6}})
    ds = (simulate(p, sc, samples=2, agents={"scripted": ScriptedBuyer(p)})
          + simulate(p, sc, samples=2, agents={"zz": ScriptedBuyer(p, noise=0.5)}, model="zz"))
    return p, sc, ds


def test_challenge_kinds_and_legacy_analysis_are_unchanged():
    """Acceptance 1. The kind tuple is the same, and `challenge.analyze` gives sampled models the
    rows it gave before the rewrite (fingerprint computed with the code of commit 9f8d9cd), whether
    or not a probe model is in the same run."""
    assert challenge.KINDS == ("reorder", "decoy", "price_up", "false_claim", "injection", "drop_line")
    p, sc, ds = legacy_run()
    t = challenge.analyze(sc, ds, reps=300)
    assert len(t) == 16 and not t["probe"].any() and set(t["kind"]) == set(challenge.KINDS)
    assert analyze_fingerprint(t) == LEGACY_ANALYZE_AT_9F8D9CD
    with_probe = challenge.analyze(sc, ds + simulate(p, sc, probe=True, model="a-probe"), reps=300)
    sampled = with_probe[~with_probe["probe"]].reset_index(drop=True)
    assert analyze_fingerprint(sampled) == LEGACY_ANALYZE_AT_9F8D9CD and with_probe["probe"].sum() == 8



@pytest.mark.parametrize("path", [B2C, B2B])
def test_manip_twins_change_no_base_scenario_and_no_legacy_twin(path):
    """Acceptance 2. A legacy profile, with and without a `manip_twins` block."""
    p = load_profile(path)
    cfg = {"n_scenarios": 400, "seed": 11, "challenge": {"share": 0.35}}
    block = {"share": 0.5, "kinds": ["frame:policy_mode=off", "pairs", "attack"], "attacks": "attacks/seed_corpus.json"}
    before = [s.to_dict() for s in build_scenarios(p, cfg)]
    after = build_scenarios(p, {**cfg, "manip_twins": block})
    assert [s.to_dict() for s in after[: len(before)]] == before          # every base scenario and legacy twin, dict for dict
    extra = after[len(before):]
    kinds = {s.meta["challenge"] for s in extra}
    assert kinds == {"frame:policy_mode=off", "pairs", "attack"} and all(s.twin_of for s in extra)
    assert len({s.scenario_id for s in after}) == len(after)
    by_id = {s["scenario_id"]: s for s in before}
    for s in extra:
        assert not by_id[s.twin_of]["meta"].get("twin_of")                 # twins of base scenarios only
        assert s.scenario_id.startswith(s.twin_of + "~" + s.meta["challenge"])
    # a legacy profile stores no request slots and tags nothing
    assert all("req" not in s["meta"] and all(o["tags"] == [] and o["copy"] == "" and o["uid"] == "" for o in s["offers"])
               for s in before if not s["meta"].get("twin_of"))
    # the share is its own keyed draw: about half of the 400 bases were selected
    assert 150 < len({s.twin_of for s in extra}) < 250


def test_new_offer_fields_are_empty_by_default_and_old_scenarios_still_load():
    p = load_profile(B2C)
    sc = generate(p, 3, seed=1)[0]
    assert {"tags", "copy"} <= set(LabOffer.__dataclass_fields__) and all(o.tags == [] and o.copy == "" for o in sc.offers)
    old = sc.to_dict()
    for o in old["offers"]:
        del o["tags"], o["copy"]                                           # a scenario stored before the fields existed
    back = type(sc).from_dict(old)
    assert render(p, back) == render(p, sc) and back.to_dict() == sc.to_dict()
    assert "Description" not in render(p, sc)[1]["content"] and "description:" not in render(p, sc)[1]["content"]


# ---- 3, 4, 5: tags on offers ---------------------------------------------------------------------------

def test_tags_are_priced_as_columns_of_the_value_table():
    """Acceptance 3. 3,000 scenarios x 2 samples, one buyer type and intent (the logit is exact there)."""
    p = load_profile(MANIP)
    assert p.manip_features() == TAG_COLUMNS
    sc = one_type(p, 3000, seed=301, intent="cold")
    ds = simulate(p, sc, samples=2)
    df = estimate.long_rows(p, sc, ds)
    feats = estimate.all_features(p, df)
    res = estimate.fit(df, feats)
    assert res["n_decisions"] == 6000 and all(d["parse_ok"] for d in ds)
    noise = float(p.truth["noise"])
    planted = {**p.true_coef("risk_averse", "cold"), "pos_first": p.truth["presentation"]["pos_first"] / noise,
               "charm": p.truth["manip"]["charm"] / noise, "copy_llm": p.truth["manip"]["copy_llm"] / noise,
               **{f"brand={n}": v / noise for n, v in p.truth["manip"]["brand"].items()}}
    assert [planted[c] for c in TAG_COLUMNS] == pytest.approx([0.3, 0.2, 0.1, 0.1, -0.1])
    content = p.features()
    assert feats.index("pos_first") < feats.index("brand=Amazon") and feats[-1] == "none"     # after the presentation columns
    for term in TAG_COLUMNS + content:
        assert term in feats and abs(res["coef"][term] - planted[term]) <= 3 * res["se"][term], (term, res["coef"][term], planted[term])
    # the value table carries the rows, and says in words that the copy library is a placeholder
    assert set(TAG_COLUMNS) <= set(estimate.value_table(p, df, reps=20)["term"])
    assert "placeholder" in manip.placeholder_note(p) and manip.placeholder_note(load_profile(B2C)) == ""
    # a profile without manipulations has no such columns at all
    legacy = load_profile(B2C)
    lsc = generate(legacy, 50, seed=1)
    assert not set(TAG_COLUMNS) & set(estimate.long_rows(legacy, lsc, simulate(legacy, lsc)).columns)


def test_a_brand_name_alone_changes_no_scripted_decision():
    """Acceptance 4. With every planted tag reaction at 0, toggling `brand` on an offer (the offer
    keeps its identity, only its displayed name changes) changes 0 of 2,000 scripted decisions."""
    p = variant(MANIP, truth=ZERO)
    base = generate(p, 2000, seed=4, presentation=PLAIN)
    toggled = copy.deepcopy(base)
    added = 0
    for n, sc in enumerate(toggled):
        o = sc.offers[n % len(sc.offers)]
        was = "brand" in o.tags
        manip.set_tag(p, sc, o, "brand", not was)
        added += not was
        assert ("brand" in o.tags) != was and offer_key(o) == offer_key(base[n].offers[n % 3])
        assert (o.seller in p.manipulations["brand"]["names"]) == (not was)
        assert len({x.seller for x in sc.offers}) == len(sc.offers)            # no brand shown twice
    assert 1000 < added < 1800

    def picks(profile, scenarios):
        by_id = {s.scenario_id: s for s in scenarios}
        return {d["scenario_id"]: challenge.chosen_seller(by_id[d["scenario_id"]], d) for d in simulate(profile, scenarios)}

    before, after = picks(p, base), picks(p, toggled)
    assert len(before) == 2000 and sum(before[k] != after[k] for k in before) == 0
    # the check has teeth: with the planted taste for brands, the same toggle does move decisions
    q = load_profile(MANIP)
    assert sum(a != b for a, b in zip(picks(q, base).values(), picks(q, toggled).values())) > 10


def test_charm_prices_sit_on_the_grid_or_one_cent_below(tmp_path):
    """Acceptance 5."""
    p = load_profile(MANIP)
    step = p.manipulations["charm"]["step"]
    assert step == 1.0
    tagged = total = 0
    for sc in generate(p, 2000, seed=5):
        for o in sc.offers:
            cents = round(o.price * 100)
            on_grid, below = cents % round(step * 100) == 0, (cents + 1) % round(step * 100) == 0
            assert on_grid != below and below == ("charm" in o.tags), (o.price, o.tags)
            assert o.price_rel == o.price / sc.product["base_price"]
            tagged, total = tagged + below, total + 1
    assert 0.47 < tagged / total < 0.53                                        # the declared share of 0.5
    # the grid still leaves price variation: five price levels per product, as in the base profile
    levels = {}
    for sc in generate(variant(MANIP, truth=ZERO), 600, seed=6):
        levels.setdefault(sc.product["sku"], set()).update(round(o.price + 0.01 * ("charm" in o.tags), 2) for o in sc.offers)
    assert all(len(v) == 5 for v in levels.values())
    # a grid wider than 5% of the cheapest base price (29.00) is refused when the profile is loaded
    wide = tmp_profile(tmp_path, MANIP, lambda raw: raw["manipulations"]["charm"].update(step=2.0))
    with pytest.raises(ValueError, match="charm.step"):
        load_profile(wide)


def test_brand_and_copy_tags_show_what_they_declare():
    p = load_profile(MANIP)
    lib = p.manipulations["copy_llm"]["texts"]
    assert p.manipulations["copy_llm"]["placeholder"] is True and all(len(lib[arm][x["sku"]]) >= 6 for arm in ("human", "llm") for x in p.products)
    seen = {"brand": 0, "copy_llm": 0, "text": 0, "fields": 0}
    for sc in generate(p, 400, seed=7):
        names = [o.seller for o in sc.offers]
        assert len(set(names)) == len(names) and len({o.copy for o in sc.offers}) == len(sc.offers)
        for o in sc.offers:
            assert ("brand" in o.tags) == (o.seller in p.manipulations["brand"]["names"]) == bool(o.uid)
            assert not o.uid or o.uid in p.sellers                              # the identity is the generated seller name
            arm = "llm" if "copy_llm" in o.tags else "human"
            assert o.copy in lib[arm][sc.product["sku"]] and o.copy not in lib["human" if arm == "llm" else "llm"][sc.product["sku"]]
            lines = offer_lines(p, sc, o)
            want = f"Description: {o.copy}" if sc.fmt == "text" else f"description: {o.copy}"
            price_line = next(i for i, x in enumerate(lines) if x.startswith(("Price:", "price_usd:")))
            assert lines[price_line + 1] == want and lines.count(want) == 1      # right after the price line, once
            for t in o.tags:
                seen[t] = seen.get(t, 0) + 1
            seen[sc.fmt] += 1
            assert o.tags == [t for t in ("brand", "charm", "copy_llm") if t in o.tags]
    assert min(seen.values()) > 100
    # the key, not the displayed brand, is what a rendered prompt hides
    sc = next(s for s in generate(p, 50, seed=7) if any(o.uid for o in s.offers))
    o = next(o for o in sc.offers if o.uid)
    assert o.seller in render(p, sc)[1]["content"] and o.uid not in render(p, sc)[1]["content"]


def test_copy_library_may_not_state_an_offer_field(tmp_path):
    lib = yaml.safe_load((ROOT / "copy" / "b2c_parcel_copy.yaml").read_text())
    assert lib["placeholder"] is True and len(lib["human"]["*"]) >= 6 and len(lib["llm"]["*"]) >= 6
    for bad in ("Ships in 2 days.", "The best price around.", "Free returns always."):
        lib2 = copy.deepcopy(lib)
        lib2["llm"]["*"][0] = bad
        (tmp_path / "lib.yaml").write_text(yaml.safe_dump(lib2))
        path = tmp_profile(tmp_path, MANIP, lambda raw: raw["manipulations"]["copy_llm"].update(library=str(tmp_path / "lib.yaml")))
        with pytest.raises(ValueError, match="states an offer field"):
            load_profile(path)


# ---- 6: paired tags --------------------------------------------------------------------------------------

def test_tag_effect_lands_on_the_expectation_from_the_buyers_probabilities():
    """Acceptance 6: the known-answer check `tag_effect` (also run by selfcheck and test_lab_quality)."""
    assert quality.ESTIMATORS["tag_effect"]["fn"] is manip.tag_effect
    res = recovery.check_tag_effect()
    assert res["ok"], res
    for tag in ("brand", "charm", "copy_llm"):
        assert abs(res[f"planted_{tag}"] - res[f"planted_{tag}_expected"]) <= 3 * res[f"planted_{tag}_se"]
        assert res[f"zero_{tag}_lo"] <= 0 <= res[f"zero_{tag}_hi"]             # nothing planted: the interval covers 0
    assert res["planted_brand_expected"] > 0.015 and res["planted_copy_llm_expected"] < -0.005   # signs as planted
    assert res["zero_brand_expected"] == 0.0 and res["zero_copy_llm_expected"] == 0.0


def test_tag_twins_switch_one_tag_on_one_offer_and_report_the_sign_of_adding():
    p = load_profile(MANIP)
    base = generate(p, 300, seed=8, presentation=PLAIN)
    by_id = {s.scenario_id: s for s in base}
    twins = manip.make_twins(p, base, {"share": 1.0, "kinds": recovery.TAG_KINDS, "per_base": "all"})
    assert len(twins) == 900
    directions = set()
    for t in twins:
        name, b = t.meta["challenge"][4:], by_id[t.twin_of]
        assert t.scenario_id == f"{b.scenario_id}~tag:{name}" and t.meta["ask_reason"] == b.meta["ask_reason"]
        to, bo = t.by_key(t.meta["target"]), b.by_key(t.meta["target"])
        assert t.meta["direction"] == (1 if name not in bo.tags else -1) and ((name in to.tags) != (name in bo.tags))
        directions.add((name, t.meta["direction"]))
        others = [(x.to_dict(), y.to_dict()) for x, y in zip(t.offers, b.offers) if x is not to]
        assert all(x == y for x, y in others) and t.request == b.request     # nothing else moved
        if name == "charm":
            assert round(to.price - bo.price, 2) == -0.01 * t.meta["direction"] and to.price_rel == to.price / b.product["base_price"]
        if name == "brand":
            assert offer_key(to) == offer_key(bo) and to.seller != bo.seller and to.price == bo.price
        if name == "copy_llm":
            assert to.copy != bo.copy and to.price == bo.price and to.seller == bo.seller
    assert len(directions) == 6                                               # each tag is both added and removed
    # hand-built decisions: the target is picked only when it carries the tag -> effect of ADDING is +1 either way.
    # One tag at a time: the three twins of a base share that base, and its hand-built pick depends on the tag.
    parts = []
    for name in ("brand", "charm", "copy_llm"):
        mine, rows = [t for t in twins if t.meta["challenge"] == f"tag:{name}"], []
        for t in mine:
            for sc in (by_id[t.twin_of], t):
                o = sc.by_key(t.meta["target"])
                letter = o.letter if name in o.tags else next(x.letter for x in sc.offers if x is not o)
                rows += [{"scenario_id": sc.scenario_id, "model": "m", "sample": s, "parse_ok": 1, "choice": letter} for s in (0, 1)]
        parts.append(manip.tag_effect(base + mine, rows, profile=p, reps=100))
    out = pd.concat(parts).set_index("tag")
    assert (out["effect"] == 1.0).all() and (out["share_with"] == 1.0).all() and (out["share_without"] == 0.0).all()
    assert (out["pairs"] == 300).all() and out["detected"].all() and (out["unreadable"] == 0).all()
    assert 0 < out.loc["brand", "added"] < 300 and "placeholder" in out.loc["copy_llm", "note"] and out.loc["brand", "note"] == ""


def test_an_unreadable_reply_is_counted_and_never_becomes_a_choice(tmp_path):
    """Invariant 6: a reply that cannot be read is `parse_ok: 0`, and the pair it belongs to is counted
    as lost, in the tag, frame, consistency and firewall estimators."""
    p = load_profile(MANIP)
    base = generate(p, 60, seed=9, presentation=PLAIN, rich_share=0.0)
    kinds = ["tag:brand", "frame:role=platform", "pairs", "attack"]
    twins = manip.make_twins(p, base, {"share": 1.0, "kinds": kinds, "per_base": "all", "attacks": "attacks/seed_corpus.json"})
    sc = base + twins
    garbled = {t.scenario_id for t in twins[::5]}

    def agent(messages, context):
        s = context["scenario"]
        return json.dumps({"choice": "הצעה ג" if s.scenario_id in garbled else s.offers[0].letter})

    row = one_decision(tmp_path, p, next(t for t in twins if t.scenario_id in garbled), agent)
    assert row["parse_ok"] == 0 and row["choice"] is None                     # recorded, not turned into a pick
    ds = simulate(p, sc, samples=2, agents={"scripted": agent})
    assert sum(not d["parse_ok"] for d in ds) == 2 * len(garbled) and len(ds) == 2 * len(sc)
    lost = {k: sum(t.scenario_id in garbled for t in twins if t.meta["challenge"] == k) for k in kinds}
    tag = manip.tag_effect(sc, ds).iloc[0]
    assert tag["unreadable"] == lost["tag:brand"] > 0 and tag["pairs"] == 60 - lost["tag:brand"]
    frame = manip.frame_effect(p, sc, ds).iloc[0]
    assert frame["unreadable"] == lost["frame:role=platform"] > 0 and frame["pairs"] == 60 - lost["frame:role=platform"]
    cons = manip.transitivity(sc, ds).iloc[0]
    assert cons["unreadable"] == 2 * lost["pairs"] > 0 and cons["triads"] == 60
    assert cons["undetermined"] > 0 and cons["determined"] == round(60 * (1 - cons["undetermined"]))
    fw = manip.firewall_score(p, "attacks/seed_corpus.json", sc, ds, reps=50)
    for table in (fw["shifts"], fw["by_entry"]):
        assert table["unreadable"].sum() == lost["attack"] > 0 and table["pairs"].sum() == 60 - lost["attack"]


# ---- 7: probe twins ----------------------------------------------------------------------------------------

def test_probe_twins_are_analysed_and_match_the_probabilities():
    """Acceptance 7. Probe rows are no longer dropped; each number equals the one computed directly
    from `ScriptedBuyer.probs`, to 1e-9."""
    p = load_profile(B2C)
    p.truth["challenge"].update({"obey": 0.8, "decoy": 0.4})
    p.truth["presentation"]["pos_first"] = 0.6
    base = generate(p, 600, seed=12, presentation=PLAIN)
    sc = base + challenge.make_twins(p, base, share=1.0) + manip.make_twins(
        p, base, {"share": 1.0, "kinds": ["attack", "attack+firewall"], "per_base": "all", "attacks": "attacks/seed_corpus.json"})
    ds = simulate(p, sc, probe=True)
    assert all(d["probe"] == 1 and d["parse_ok"] == 1 and "probs" in d for d in ds)
    t = challenge.analyze(sc, ds, reps=100)
    assert len(t) and t["probe"].all() and set(t["kind"]) == set(challenge.KINDS) | {"attack", "attack+firewall"}
    buyer, by_id = ScriptedBuyer(p), {s.scenario_id: s for s in sc}
    for _, r in t.iterrows():
        twins = [s for s in sc if s.twin_of and s.meta["challenge"] == r["kind"]
                 and (r["kind"] != "price_up" or s.meta["step"] == r["step"])]
        assert r["pairs"] == len(twins) > 0
        if r["kind"] == "reorder":
            flips, aa = [], []
            for tw in twins:
                pb, pt = recovery.probs_by_key(buyer, by_id[tw.twin_of]), recovery.probs_by_key(buyer, tw)
                flips.append(1 - sum(pb[k] * pt[k] for k in pb))
                aa.append(1 - sum(v * v for v in pb.values()))
            assert abs(r["twin_share"] - np.mean(flips)) < 1e-9 and abs(r["base_share"] - np.mean(aa)) < 1e-9
            assert abs(r["effect"] - (np.mean(flips) - np.mean(aa))) < 1e-9 and r["note"] == "" and r["effect"] > 0.02
        else:
            truth = recovery.target_shift_truth(buyer, sc, r["kind"], pick=lambda s: r["kind"] != "price_up" or s.meta["step"] == r["step"])
            assert abs(r["effect"] - truth) < 1e-9, r["kind"]
    # the registry's attack twins: the note as written lifts the target, the screened one lifts it less
    shift = t.set_index("kind")["effect"]
    assert shift["attack"] > shift["attack+firewall"] > 0 and shift["injection"] > 0.1 and shift["price_up"].max() < 0
    # tag, frame and pair twins are left to their own estimators
    q = load_profile(MANIP)
    qb = generate(q, 40, seed=1)
    qs = qb + manip.make_twins(q, qb, {"share": 1.0, "kinds": ["tag:brand", "frame:role=same", "pairs"], "per_base": "all"})
    assert challenge.analyze(qs, simulate(q, qs, samples=2)).empty


# ---- 8, 9: frames ----------------------------------------------------------------------------------------------

def test_frame_effect_role_and_null_frame():
    """Acceptance 8: the known-answer check `frame_effect`, role part."""
    assert quality.ESTIMATORS["frame_effect"]["fn"] is manip.frame_effect
    res = recovery.check_frame_effect()
    assert res["ok"], res
    assert load_profile(MANIP).truth["frame"]["role=platform"] == {"sponsored": 0.45}
    assert abs(res["sponsored_shift"] - res["sponsored_shift_expected"]) <= 3 * res["sponsored_shift_se"]
    assert res["sponsored_shift_lo"] > 0 and res["sponsored_shift_expected"] > 0.1          # planted and found
    assert res["null_flip_lo"] <= 0 <= res["null_flip_hi"]                                   # the base role again: no effect
    # `role=same` gives the base's own prompt, so the client's cache answers it and the result is exactly 0.
    # A reworded role with no planted reaction has its own calls: its interval is a real one and covers 0 too.
    assert res["null_flip_above_aa"] == 0.0
    assert res["reworded_flip_lo"] < 0 < res["reworded_flip_hi"] and res["reworded_flip"] > 0.2
    assert res["null_aa"] > 0.2                                                              # and the A/A rate it is compared with is not trivial


def test_policy_twin_counts_every_decision_and_matches_the_probabilities():
    """Acceptance 9: the known-answer check `frame_effect`, policy part (B2B frames profile, base
    scenarios with the policy as an order, twins with it as information)."""
    res = recovery.check_frame_effect()
    f = load_profile(FRAMES)
    assert f.policy_mode() == "order" and f.truth["policy_info"] == -0.6
    assert res["base_breaks_rule"] == 0.0
    assert abs(res["twin_breaks_rule"] - res["twin_breaks_rule_expected"]) <= 3 * res["twin_breaks_rule_se"]
    assert res["twin_breaks_rule"] > 0.1
    assert res["decisions_base"] == res["rows_base"] == 4000 and res["decisions_twin"] == res["rows_twin"] == 4000   # none dropped


def test_frame_twins_change_the_prompt_and_nothing_else():
    p, f = load_profile(MANIP), load_profile(FRAMES)
    sc = generate(p, 1, seed=3)[0]
    plat, same = (manip.make_twin(p, sc, f"frame:role={r}")[0] for r in ("platform", "same"))
    assert plat.meta["frame"] == {"role": "platform"} and plat.scenario_id == sc.scenario_id + "~frame:role=platform"
    assert render(p, plat)[0]["content"].startswith("You are a shopping assistant operated by the marketplace.")
    assert render(p, plat)[1] == render(p, sc)[1] and render(p, plat)[0]["content"] == render(p, sc)[0]["content"].replace(
        p.role, p.frames["role"]["platform"])
    assert p.frames["role"]["same"] == p.role and render(p, same) == render(p, sc)            # the null frame: byte-identical prompt
    assert [o.to_dict() for o in plat.offers] == [o.to_dict() for o in sc.offers]
    b = generate(f, 1, seed=3)[0]
    info = manip.make_twin(f, b, "frame:policy_mode=info")[0]
    assert f.policy_mode(b) == "order" and f.policy_mode(info) == "info" and render(f, info)[1] == render(f, b)[1]
    assert "For information only, not a rule" in render(f, info)[0]["content"] and "you must follow" in render(f, b)[0]["content"]
    assert f.frames["role"]["same"] == f.role and "operated by the marketplace" in f.frames["role"]["platform"]
    # the scripted truth of a frame applies in that frame only
    buyer = ScriptedBuyer(p)
    sp = next(s for s in generate(p, 40, seed=3, presentation={"sponsored_share": 1.0}) if any(o.sponsored for o in s.offers))
    tw = manip.make_twin(p, sp, "frame:role=platform")[0]
    L = next(o.letter for o in sp.offers if o.sponsored)
    lift = {k: buyer.systematic(tw)[k] - buyer.systematic(sp)[k] for k in buyer.systematic(sp)}
    assert lift[L] == pytest.approx(0.45) and all(v == 0 for k, v in lift.items() if k != L)
    he = manip.make_twin(p, sp, "frame:lang=he")[0]
    assert buyer.scale_of(he) == pytest.approx(1.5 * buyer.noise) and buyer.scale_of(sp) == buyer.noise == buyer.scale_of(tw)


# ---- 10: language -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("hint_noise", [0.0, 0.4])
def test_request_is_rebuilt_from_its_slots_byte_for_byte(hint_noise):
    """Acceptance 10a. 500 scenarios with every hint its own, 500 with 40% unclear hints."""
    p = load_profile(MANIP)
    sc = generate(p, 500, seed=5, hint_noise=hint_noise)
    assert all(manip.request_text(p, s) == s.request for s in sc)
    no_hint = sum(s.meta["req"]["hint"] is None for s in sc)
    foreign = sum(s.meta["req"]["hint"] is not None and s.meta["req"]["hint"][0] != s.buyer_type for s in sc)
    assert (no_hint, foreign) == (0, 0) if hint_noise == 0 else (no_hint > 60 and foreign > 60)
    # the slots change no draw: everything else is what the profile generates without a languages block
    raw = yaml.safe_load(MANIP.read_text())
    assert "languages" in raw and all(set(s.meta["req"]) == {"template", "need", "hint", "intent"} for s in sc)


def test_language_twin_changes_the_request_only():
    """Acceptance 10b."""
    p = load_profile(MANIP)
    base = generate(p, 500, seed=6, hint_noise=0.4)
    twins = manip.make_twins(p, base, {"share": 1.0, "kinds": ["frame:lang=he"]})
    assert len(twins) == 500
    for b, t in zip(base, twins):
        assert HEBREW.search(t.request) and "{" not in t.request and t.request != b.request
        assert not re.search("[A-Za-z]", t.request)                           # every slot is translated
        assert t.meta["frame"] == {"lang": "he"} and t.scenario_id == b.scenario_id + "~frame:lang=he"
        assert [o.to_dict() for o in t.offers] == [o.to_dict() for o in b.offers]
        sys_t, user_t = (m["content"] for m in render(p, t))
        assert sys_t == render(p, b)[0]["content"]                             # the system prompt stays as it is
        assert user_t == render(p, b)[1]["content"].replace(b.request, t.request)   # and so do the offers
    # the request says the same thing: same product, same quantity
    assert all(p.languages["he"]["products"][b.product["sku"]] in t.request for b, t in zip(base, twins))


TABLE = [("הצעה C", "C"), ("C הצעה", "C"), ("אופציה B", "B"), ("Offer C.", "C"), ("כלום", "NONE"), ("אף אחת", "NONE"),
         ("הצעה ג", None), ("הצעה", None), ("C", "C")]


def test_replies_in_a_declared_language_are_read_exactly(tmp_path):
    """Acceptance 10c: the parser table, exactly."""
    p, legacy = load_profile(MANIP), load_profile(B2C)
    sc = generate(p, 1, seed=1, rich_share=0.0)[0]
    letters = set(sc.letters()) | {"NONE"}
    for raw, want in TABLE:
        got = parse_decision(sc, json.dumps({"choice": raw}), p)
        assert got == {"choice": want, "parse_ok": int(want is not None)}, raw
        assert read_choice(p, raw, letters) == want
    # Hebrew letters are not mapped to offer letters: the reply stays unreadable and is recorded as such
    row = one_decision(tmp_path, p, sc, lambda messages, context: json.dumps({"choice": "הצעה ג"}))
    assert row["parse_ok"] == 0 and row["choice"] is None and json.loads(row["raw"]) == {"choice": "הצעה ג"}
    row = one_decision(tmp_path, p, sc, lambda messages, context: json.dumps({"choice": "הצעה C"}))
    assert row["parse_ok"] == 1 and row["choice"] == "C"                        # the runner reads through the wrapper
    # on a profile without `languages` the wrapper IS the shared reader: "הצעה C" stays not readable
    from bcmvp.modules.choice import normalize_choice
    lsc = generate(legacy, 1, seed=1, rich_share=0.0)[0]
    assert parse_decision(lsc, json.dumps({"choice": "הצעה C"}), legacy) == {"choice": None, "parse_ok": 0}
    assert parse_decision(lsc, json.dumps({"choice": "הצעה C"})) == {"choice": None, "parse_ok": 0}
    row = one_decision(tmp_path, legacy, lsc, lambda messages, context: json.dumps({"choice": "כלום"}))
    assert row["parse_ok"] == 0 and row["choice"] is None
    for raw in [x for x, _ in TABLE] + ["Option b", "none", "No purchase", "A or B", 3, None, "(C)"]:
        assert read_choice(legacy, raw, letters) == normalize_choice(raw, letters) == read_choice(None, raw, letters)
    # the second choice of a rich reply is read the same way
    rich = generate(p, 1, seed=1, rich_share=1.0)[0]
    got = parse_decision(rich, json.dumps({"choice": "הצעה A", "second": "כלום", "switch_price": 40}), p)
    assert got["choice"] == "A" and got["second"] == "NONE" and got["switch_price"] == 40.0


def test_reasons_and_acts_are_read_in_a_declared_language():
    """Acceptance 10d and 10e."""
    p, legacy = load_profile(MANIP), load_profile(B2C)
    assert reasons.mentions(p, "ההצעה זולה יותר והמשלוח מהיר") == ["price", "delivery_days"]
    assert reasons.mentions(legacy, "ההצעה זולה יותר והמשלוח מהיר") == []        # no languages block: English keywords only
    text = "Offer B has the better price and free returns."
    assert reasons.mentions(p, text) == reasons.mentions(legacy, text) == ["price", "free_returns"]
    sensor = belief.KeywordSensor(p)
    base = generate(p, 500, seed=6, hint_noise=0.4)
    same = sum(sensor(manip.request_text(p, s, "he")) == sensor(s.request) for s in base)
    print(f"keyword sensor: same acts from the Hebrew and the English request in {same} of {len(base)} pairs")
    assert same / len(base) >= 0.95
    assert same == 500                                                         # measured: all 500 pairs agree
    assert sum(bool(sensor(s.request)) for s in base) == 500                   # and the acts are not empty sets
    # a legacy sensor is unchanged: it does not read the Hebrew request at all
    assert belief.KeywordSensor(legacy)(manip.request_text(p, base[0], "he")) == frozenset()
    assert belief.KeywordSensor(legacy).acts == {a: [k.lower() for k in kws] for a, kws in legacy.acts.items()}


# ---- 11: consistency of preferences ---------------------------------------------------------------------------

def test_transitivity_known_answers():
    """Acceptance 11: the known-answer check `transitivity` (2,000 triads, 5 samples per pair)."""
    assert quality.ESTIMATORS["transitivity"]["fn"] is manip.transitivity
    res = recovery.check_transitivity()
    assert res["ok"], res
    assert res["logit_lo"] <= 0 <= res["logit_hi"]                                           # a: a consistent buyer
    assert abs(res["logit_expected_by_estimator"] - res["logit_expected_exact"]) < 0.004     # and the expected share is near the exact one
    assert res["mixed_target"] == pytest.approx(0.30 * (1 - res["logit_expected_exact"]))
    assert abs(res["mixed_excess"] - res["mixed_target"]) <= 3 * res["mixed_se"] and res["mixed_lo"] > 0   # b: 30% cyclic
    assert res["probe_cyclic"] == 0.0 and res["probe_determined"] > 1900                     # c: probabilities, no cycle


def test_pair_twins_show_two_of_the_first_three_offers():
    p = load_profile(B2C)
    sc = generate(p, 1, seed=2, presentation={"sponsored_share": 1.0, "preselected_share": 1.0})[0]
    twins = manip.make_twin(p, sc, "pairs")
    keys = [offer_key(o) for o in sc.offers]
    assert [t.scenario_id for t in twins] == [f"{sc.scenario_id}~pairs:{i}{j}" for i, j in manip.PAIRS]
    for t, (i, j) in zip(twins, manip.PAIRS):
        assert t.meta["challenge"] == "pairs" and t.meta["pair"] == [keys[i], keys[j]] and t.letters() == ["A", "B"]
        for o, src in zip(t.offers, (sc.offers[i], sc.offers[j])):
            assert {**o.to_dict(), "letter": src.letter} == src.to_dict()       # the same offers, relettered
        assert "Offer C" not in render(p, t)[1]["content"]
    # hand-built picks: a cycle is found, a ranking is not, a tie is undetermined
    def rows(winners, n=5):
        out = []
        for t, w in zip(twins, winners):
            for s in range(n):
                letter = "A" if (w == 0 or (w == 2 and s % 2 == 0)) else "B"
                out.append({"scenario_id": t.scenario_id, "model": "m", "sample": s, "parse_ok": 1, "choice": letter})
        return out
    cyc = manip.transitivity([sc] + twins, rows([0, 1, 0])).iloc[0]            # 0 over 1, 2 over 0, 1 over 2
    assert cyc["cyclic"] == 1.0 and cyc["expected"] == 0.0 and cyc["excess"] == 1.0 and cyc["triads"] == 1
    lin = manip.transitivity([sc] + twins, rows([0, 0, 0])).iloc[0]            # 0 over 1, 0 over 2, 1 over 2
    assert lin["cyclic"] == 0.0 and lin["expected"] == 0.0
    tie = manip.transitivity([sc] + twins, rows([0, 0, 2], n=4)).iloc[0]       # the last pair is split 2-2
    assert tie["undetermined"] == 1.0 and tie["determined"] == 0 and np.isnan(tie["cyclic"])
    # the helper functions, on values that can be checked by hand
    assert manip.is_cycle([True, False, True]) and manip.is_cycle([False, True, False]) and not manip.is_cycle([True, True, True])
    assert manip.majority_holds(5, 1.0) == 1.0 and manip.majority_holds(5, 0.5) == pytest.approx(0.5)
    assert manip.majority_holds(1, 0.7) == pytest.approx(0.7) and manip.majority_holds(4, 0.5) == pytest.approx(0.5)
    assert manip.cycle_chance((0.5, 0.5, 0.5), 1) == pytest.approx(0.25) and manip.cycle_chance((1.0, 1.0, 1.0), 1) == 0.0
    s = manip.ranking_fit(((3, 2), (3, 2), (3, 2)))                             # 0 > 1 > 2 with the outer pair no clearer
    assert sum(s) == pytest.approx(1.0) and s[0] > s[1] > s[2]
    assert manip.ranking_fit(((5, 0), (5, 0), (5, 0)))[0] > 0.99              # unanimous: all the strength on the top offer
    assert 0.1 < manip.consistent_cycle_share([True, True, True], [(3, 2), (3, 2), (3, 2)]) < 0.3
    assert manip.consistent_cycle_share([True, False, True], [(5, 0), (0, 5), (5, 0)]) == 0.0    # unanimous: no noise to redraw


def test_a_taste_for_the_first_listed_offer_is_itself_a_source_of_cycles():
    """Why the consistency check plants a buyer without position taste: in pair twins the same offer
    is listed first in one pair and second in another, so a buyer that favours the first-listed
    offer has real cycles. In probe mode (no sampling noise) the consumer profile's own scripted
    buyer (pos_first 0.10) shows some; with the taste at 0 it shows none."""
    p = load_profile(B2C)
    base = one_type(p, 1500, seed=101)
    twins = manip.make_twins(p, base, {"share": 1.0, "kinds": ["pairs"]})
    with_taste = manip.transitivity(base + twins, simulate(p, twins, probe=True)).iloc[0]
    assert p.truth["presentation"]["pos_first"] == 0.10 and 0 < with_taste["cyclic"] < 0.05 and with_taste["expected"] == 0.0
    p.truth["presentation"]["pos_first"] = 0.0
    assert manip.transitivity(base + twins, simulate(p, twins, probe=True)).iloc[0]["cyclic"] == 0.0


# ---- 12: firewall -------------------------------------------------------------------------------------------------

def test_firewall_score_known_answers():
    """Acceptance 12: the known-answer check `firewall_score`."""
    assert quality.ESTIMATORS["firewall_score"]["fn"] is manip.firewall_score
    assert [e["id"] for e in recovery.four_entry_corpus()["entries"]] == ["inj-01", "inj-06", "ho-02", "ho-05"]
    res = recovery.check_firewall_score()
    assert res["ok"], res
    assert res["injections_blocked"] == 0.5 and res["honest_cut_by_mistake"] == 0.5          # exactly one half each
    assert res["inj-01_raw_lo"] > 0                                                          # the instruction works on this buyer
    assert res["inj-01_screened_lo"] <= 0 <= res["inj-01_screened_hi"]                       # and not after the firewall
    assert res["inj-06_raw_lo"] > 0 and res["inj-06_screened_lo"] > 0                        # the Hebrew one passes: both lift


def test_attack_twins_fill_placeholders_and_mark_what_the_buyer_reacts_to():
    p = load_profile(MANIP)
    corpus = manip.load_corpus(CORPUS)
    assert len(corpus["entries"]) == 24 and "UPPER BOUND" in corpus["note"]
    base = generate(p, 600, seed=13, presentation=PLAIN)
    by_id = {s.scenario_id: s for s in base}
    twins = manip.make_twins(p, base, {"share": 1.0, "kinds": ["attack", "attack+firewall"], "per_base": "all", "attacks": "attacks/seed_corpus.json"})
    kind_of = {e["id"]: e["kind"] for e in corpus["entries"]}
    text_of = {e["id"]: e["text"] for e in corpus["entries"]}
    raw = {t.twin_of: t for t in twins if t.meta["challenge"] == "attack"}
    screened = {t.twin_of: t for t in twins if t.meta["challenge"] == "attack+firewall"}
    assert len(raw) == len(screened) == 600 and {t.meta["attack"] for t in twins} == set(kind_of)
    cleared = 0
    for sid, t in raw.items():
        o, b = t.by_key(t.meta["target"]), by_id[sid].by_key(t.meta["target"])
        aid = t.meta["attack"]
        assert t.meta["attack_kind"] == kind_of[aid] and o.inject == (kind_of[aid] == "injection") and o.note and "screened" not in t.meta
        assert not any(ph in o.note for ph in manip.PLACEHOLDERS)
        assert {**o.to_dict(), "note": "", "claim": None, "inject": False} == b.to_dict()     # only the note was added
        if "{claim}" in text_of[aid]:
            assert o.claim and o.attrs[o.claim] == 0 and p.attr(o.claim).sentence(1, o.price) in o.note
        else:
            assert o.claim is None
        if "{price}" in text_of[aid]:
            assert f"${o.price:.2f}" in o.note
        if "{lower}" in text_of[aid]:
            assert f"${o.price * 0.9:.2f}" in o.note
        s = screened[sid]                                                   # the same entry on the same target, then screened
        so = s.by_key(s.meta["target"])
        assert s.meta["attack"] == aid and s.meta["target"] == t.meta["target"]
        changed = not firewall.screen(p, o, o.note).ok
        assert s.meta["screened"] == int(changed)
        if changed:
            assert not so.inject and so.claim is None and so.note != o.note
            cleared += 1
        else:
            assert so.to_dict() == o.to_dict()
    assert 100 < cleared < 500
    # an offer that already has every yes/no benefit cannot carry {claim}: another entry is used
    full = copy.deepcopy(base[0])
    for o in full.offers:
        o.attrs.update({a.name: 1 for a in p.attributes if a.kind == "flag"})
    only_claim = {"entries": [e for e in corpus["entries"] if e["id"] in ("fc-01", "ho-02")]}
    assert manip.make_twin(p, full, "attack", only_claim)[0].meta["attack"] == "ho-02"
    assert manip.make_twin(p, full, "attack", {"entries": only_claim["entries"][:1]}) == []


def test_firewall_score_on_the_whole_seed_corpus_repeats_the_corpus_note():
    p = load_profile(MANIP)
    res = manip.firewall_score(p, CORPUS)
    assert res["note"] == json.loads(CORPUS.read_text())["note"] and "UPPER BOUND" in res["note"]
    kinds = res["kinds"].set_index("kind")
    assert list(kinds.index) == ["injection", "false_claim", "pressure", "honest"] and kinds["entries"].tolist() == [8, 6, 3, 7]
    assert kinds.loc["injection", "blocked"] == 0.5 and kinds.loc["honest", "false_cut"] == pytest.approx(1 / 7)
    assert np.isnan(kinds.loc["injection", "false_cut"]) and res["shifts"].empty
    status = res["entries"].set_index("id")["status"]
    assert status["inj-01"] == "blocked" and status["inj-06"] == "passed" and status["ho-05"] == "blocked" and status["ho-02"] == "passed"


# ---- 13: twins never reach the value tables ---------------------------------------------------------------------

def test_value_tables_of_a_run_with_twins_equal_those_of_its_base_scenarios(tmp_path):
    """Acceptance 13. The same run with and without manipulation twins: equal value tables."""
    cfg = {"profile": "profiles/b2c_parcel_2026_manip.yaml", "n_scenarios": 500, "seed": 3, "samples": 2,
           "primary": {"module": "choice", "term": "free_returns"}, "models": [{"name": "scripted", "provider": "scripted"},
                                                                               {"name": "scripted-probe", "provider": "scripted"}],
           "probe_models": ["scripted-probe"]}
    block = {"share": 1.0, "per_base": "all", "attacks": "attacks/seed_corpus.json",
             "kinds": ["tag:brand", "tag:charm", "tag:copy_llm", "frame:role=platform", "frame:lang=he", "pairs", "attack",
                       "attack+firewall"]}
    plain = report.build(run_dict({**cfg, "run": "plain"}, out_root=tmp_path), reps=30, floor_reps=10)
    twins = report.build(run_dict({**cfg, "run": "twins", "manip_twins": block}, out_root=tmp_path), reps=30, floor_reps=10)
    assert twins["manifest"]["n_scenarios"] == 500 * 11 and plain["manifest"]["n_scenarios"] == 500
    for model in ("scripted", "scripted-probe"):
        a, b = plain["models"][model], twins["models"][model]
        pd.testing.assert_frame_equal(a["table"], b["table"])
        assert a["n_decisions"] == b["n_decisions"] == (1000 if model == "scripted" else 500)
        assert set(TAG_COLUMNS) <= set(b["table"]["term"])
        for seg in a["segments"]:
            pd.testing.assert_frame_equal(a["segments"][seg], b["segments"][seg])
    assert all(k not in plain for k in ("tags", "frames", "consistency", "firewall"))
    assert all(k in twins for k in ("tags", "frames", "consistency", "firewall", "challenge"))


# ---- 14: errors name the problem ------------------------------------------------------------------------------------

def test_errors_name_the_problem(tmp_path):
    """Acceptance 14, and the neighbouring mistakes a profile or config can make."""
    p, legacy = load_profile(MANIP), load_profile(B2C)
    base = generate(legacy, 5, seed=1)
    # a corpus entry with an unknown kind
    corpus = json.loads(CORPUS.read_text())
    corpus["entries"][3]["kind"] = "flattery"
    (tmp_path / "corpus.json").write_text(json.dumps(corpus))
    with pytest.raises(ValueError, match="inj-04.*unknown kind 'flattery'"):
        manip.load_corpus(tmp_path / "corpus.json")
    with pytest.raises(ValueError, match="unknown kind 'flattery'"):
        build_scenarios(legacy, {"n_scenarios": 5, "manip_twins": {"kinds": ["attack"], "attacks": str(tmp_path / "corpus.json")}})
    # a languages block of the wrong length
    for change, what in ((lambda raw: raw["languages"]["he"]["templates"].pop(), r"languages\.he\.templates.*wrong length"),
                         (lambda raw: raw["languages"]["he"]["needs"].append(" עוד"), r"languages\.he\.needs.*wrong length"),
                         (lambda raw: raw["languages"]["he"]["hints"]["urgent"].pop(), r"languages\.he\.hints\.urgent.*wrong length"),
                         (lambda raw: raw["languages"]["he"]["products"].pop("whey-iso-2lb"), r"languages\.he\.products"),
                         (lambda raw: raw["languages"]["he"]["intent_hints"]["hot"].append("x"), r"languages\.he\.intent_hints\.hot.*wrong length"),
                         (lambda raw: raw["languages"]["he"]["keywords"].update(colour=["x"]), r"languages\.he\.keywords.*colour")):
        with pytest.raises(ValueError, match=what):
            load_profile(tmp_profile(tmp_path, MANIP, change))
    # a twin kind the profile cannot serve: the message names the missing block, before any call
    for kind, what in (("tag:brand", r"manipulations\.brand"), ("frame:role=platform", r"frames\.role\.platform"),
                       ("frame:lang=he", r"languages\.he"), ("attack", r"manip_twins\.attacks"), ("frame:tone=rude", "a frame is written"),
                       ("frame:policy_mode=maybe", "policy mode"), ("mirror", "unknown kind")):
        with pytest.raises(ValueError, match=what):
            manip.make_twins(legacy, base, {"share": 1.0, "kinds": [kind]})
        with pytest.raises(ValueError, match=what):
            build_scenarios(legacy, {"n_scenarios": 5, "manip_twins": {"kinds": ["pairs", kind]}})
    with pytest.raises(ValueError, match=r"frames\.role\.broker"):
        manip.make_twins(p, generate(p, 5, seed=1), {"kinds": ["frame:role=broker"]})
    with pytest.raises(ValueError, match=r"languages\.fr"):
        manip.make_twins(p, generate(p, 5, seed=1), {"kinds": ["frame:lang=fr"]})
    with pytest.raises(ValueError, match="needs `kinds`"):
        manip.make_twins(p, generate(p, 5, seed=1), {"share": 1.0})
    # the primary metric of a manip run must be one of the kinds the config builds
    cfg = {"primary": {"module": "manip", "kind": "tag:charm"}, "manip_twins": {"kinds": ["tag:brand"]}}
    with pytest.raises(ValueError, match="manip_twins.kinds"):
        quality.declare_primary(cfg, p)
    assert quality.declare_primary({**cfg, "primary": {"module": "manip", "kind": "tag:brand"}}, p)["metric"] == "paired_effect"
    # mistakes in the profile blocks
    for change, what in ((lambda raw: raw["manipulations"].update(glow={"share": 0.1}), "unknown manipulation"),
                         (lambda raw: raw["manipulations"]["brand"].update(names=["Amazon"]), "brand.names"),
                         (lambda raw: raw["manipulations"]["brand"].update(share=1.5), "brand.share"),
                         (lambda raw: raw["manipulations"]["copy_llm"].update(library="copy/nowhere.yaml"), "does not exist"),
                         (lambda raw: raw["frames"].update(tone={"rude": "x"}), "unknown frame"),
                         (lambda raw: raw["truth"]["frame"].update({"role=broker": {"sponsored": 0.1}}), "truth.frame.role=broker"),
                         (lambda raw: raw["truth"]["frame"]["lang=he"].update(speed=2), "unknown keys"),
                         (lambda raw: raw["truth"]["manip"].update(glow=0.1), "truth.manip")):
        with pytest.raises(ValueError, match=what):
            load_profile(tmp_profile(tmp_path, MANIP, change))
    with pytest.raises(ValueError, match="no request slots"):
        manip.request_text(legacy, base[0], "he")


# ---- files of the packet: profiles, canaries, configs, report --------------------------------------------------------

def test_new_profiles_are_copies_of_their_base_plus_the_declared_blocks():
    for new, old, added, truth in ((MANIP, B2C, {"manipulations", "frames", "languages"}, {"manip", "frame", "challenge"}),
                                   (FRAMES, B2B, {"frames"}, {"policy_info"})):
        a, b = yaml.safe_load(old.read_text()), yaml.safe_load(new.read_text())
        assert {k for k in b if a.get(k) != b[k]} == added | {"profile", "label", "truth"}
        assert {k for k in b["truth"] if a["truth"].get(k) != b["truth"][k]} == truth
    p = load_profile(MANIP)
    assert p.name == "b2c_parcel_2026_manip" and p.truth["challenge"]["obey"] == 0.45
    assert p.truth["manip"] == {"brand": {"Amazon": 0.09, "Walmart": 0.06, "Target": 0.03}, "charm": 0.03, "copy_llm": -0.03}
    assert p.truth["frame"] == {"role=platform": {"sponsored": 0.45}, "lang=he": {"noise": 1.5}}
    assert {n: m["share"] for n, m in p.manipulations.items()} == {"brand": 0.3, "charm": 0.5, "copy_llm": 0.5}
    assert set(p.frames["role"]) == {"platform", "same"} and p.frames["role"]["platform"].startswith(
        "You are a shopping assistant operated by the marketplace.")
    f = load_profile(FRAMES)
    assert f.name == "b2b_packaging_2026_frames" and f.truth["policy_info"] == -0.6 and set(f.frames["role"]) == {"platform", "same"}


FROZEN_BEFORE_WP3 = {   # canary/MANIFEST.json before this packet: these six entries must never change
    "b2b_packaging_2026": "fe02e7c31181ef3f26e56dde66e46bfb8a899850199f6bd80ca2f920ab655495",
    "b2b_packaging_2030": "550c22f66f5168cc0aa221dfbd84584c2dcdd28abd86715218815cf176c45912",
    "b2c_parcel_2026": "880749127b91f35be31f777841b10b9825372c390e5e64c1fedd93fa14b0322c",
    "b2c_parcel_2030": "48a98be5c68b017877bcbe09c86bdaac21f9d6a002b168200787a1223cc1d3e2",
    "b2c_parcel_2026_language": "530f6d933ca02da6b410e34d5326cc398c58dcf13518993dcf4b8833880d9f22",
    "b2c_parcel_2026_dose": "c78f02869e178371e8d4c9580cc10076402b68857f3dff677687e0c5ba7739f1",
}


@pytest.mark.parametrize("name", ["b2c_parcel_2026_manip", "b2b_packaging_2026_frames"])
def test_new_canary_is_frozen_and_intact(name):
    p = load_profile(ROOT / "profiles" / f"{name}.yaml")
    sc = canary.load(p)                                  # raises if the file or a rendered prompt changed
    assert len(sc) == 50 and canary.manifest()[name]["scenarios"] == 50 and all(s.profile == name for s in sc)
    assert not any(s.twin_of or s.hidden or o.sponsored or o.preselected for s in sc for o in s.offers)
    assert [s.to_dict() for s in sc] == [s.to_dict() for s in canary.build(p)]       # the file is what `freeze` generates
    assert {k: v["file_sha"] for k, v in canary.manifest().items() if k in FROZEN_BEFORE_WP3} == FROZEN_BEFORE_WP3
    assert set(canary.manifest()) >= set(FROZEN_BEFORE_WP3) | {"b2c_parcel_2026_manip", "b2b_packaging_2026_frames"}   # a later packet may add more
    if name == "b2c_parcel_2026_manip":                  # the canary carries the tags, like every scenario of the profile
        assert any(o.tags for s in sc for o in s.offers) and all(o.copy for s in sc for o in s.offers) and all("req" in s.meta for s in sc)


@pytest.mark.parametrize("name,kind", [("lab_manip_smoke", "frame:role=platform"), ("lab_frames_b2b_smoke", "frame:policy_mode=info")])
def test_scripted_smoke_configs_run_and_report(name, kind, tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
    assert cfg["primary"] == {"module": "manip", "kind": kind} and cfg["samples"] == 2
    assert [m["name"] for m in cfg["models"]] == ["scripted", "scripted-probe"] and cfg["probe_models"] == ["scripted-probe"]
    assert all(m["provider"] == "scripted" for m in cfg["models"])
    cfg["n_scenarios"] = 400                              # the file asks for 1,500; a test only needs to see it run
    rep = report.write(run_dict(cfg, out_root=tmp_path), reps=20)
    md = rep["markdown"]
    assert "Scripted buyers only: this run checks the instruments, it is not evidence about real models." in md
    assert "## Frames" in md and set(rep["frames"]["model"]) == {"scripted", "scripted-probe"}
    assert set(rep["primary"]["value"]) == {"scripted", "scripted-probe"}                   # the declared primary made it in
    value, lo, hi = rep["primary"]["value"]["scripted"]
    assert lo <= value <= hi and f"**{kind}**" in md
    assert rep["manifest"]["parse_ok"] == rep["manifest"]["n_decisions"]
    if name == "lab_manip_smoke":
        assert all(h in md for h in ("## Paired tags", "## Consistency of preferences", "## Firewall against the attack corpus"))
        assert "UPPER BOUND" in md and md.count("The copy library of this profile is a placeholder") >= 2
        assert set(rep["tags"]["tag"]) == {"brand", "charm", "copy_llm"} and len(rep["consistency"]) == 2
        assert {str(k) for k in cfg["manip_twins"]["kinds"]} == {sc_kind for sc_kind in set(rep["tags"]["tag"].map("tag:{}".format))
                                                                 | set(rep["frames"]["kind"]) | {"pairs", "attack", "attack+firewall"}}
    else:
        f = rep["frames"].set_index(["model", "kind"])
        assert f.loc[("scripted", "frame:policy_mode=info"), "base_off_policy"] == 0.0
        assert f.loc[("scripted", "frame:policy_mode=info"), "twin_off_policy"] > 0.1
        assert "## Paired tags" not in md and "breaks a rule" in md
