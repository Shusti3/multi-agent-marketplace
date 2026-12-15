"""Reviewer's own checks on the building blocks (waves 1 to 3), written by the reviewer and not by
the writers of the code. They pin the findings of the review so that they cannot come back.
"""
import json
import tempfile

import yaml

from bcmvp.lab import challenge, manip, run, scenario
from bcmvp.lab.profile import load_profile
from bcmvp.lab.run import ROOT

SCRIPTED = [{"name": "scripted", "provider": "scripted", "model": "scripted"}]


def test_legacy_twin_kinds_are_the_challenge_kinds():
    """`scenario.coin_id` treats exactly the legacy challenge kinds as twins with their own coin."""
    assert scenario.LEGACY_TWIN_KINDS == challenge.KINDS


def test_a_manipulation_twin_shares_the_sellers_holdout_coin_with_its_base():
    """Found in review: the seller's counter holdout was drawn per scenario id, so a twin differed
    from its base in WHICH counters the seller declined. A null frame twin (same prompt as its base)
    must give exactly the base's decisions, also on a profile with negotiation and a holdout."""
    p = load_profile(ROOT / "profiles" / "b2b_packaging_2026_frames.yaml")
    assert p.capabilities["negotiation"] and float(p.capabilities["counter_holdout"]) > 0
    cfg = {"run": "review_null_twin", "profile": "profiles/b2b_packaging_2026_frames.yaml", "n_scenarios": 250, "seed": 9,
           "samples": 2, "models": SCRIPTED, "primary": {"module": "choice", "term": p.features(with_none=False)[1]},
           "manip_twins": {"share": 1.0, "kinds": ["frame:role=same"]}, "cache_dir": tempfile.mkdtemp()}
    _, scs, dec, _ = run.load_run(run.run_dict(cfg, tempfile.mkdtemp()))
    by = {(d["scenario_id"], d["sample"]): d for d in dec}
    twins = [s for s in scs if s.twin_of]
    assert len(twins) == 250 and all(scenario.coin_id(t) == t.twin_of for t in twins)
    countered = 0
    for t in twins:
        for s in (0, 1):
            b, tw = by[(t.twin_of, s)], by[(t.scenario_id, s)]
            assert (b["choice"], b.get("counter")) == (tw["choice"], tw.get("counter"))
            countered += bool(b.get("counter"))
    assert countered > 50                                 # the check is not vacuous: counters were made and held out
    row = manip.frame_effect(p, scs, dec, reps=200).iloc[0]
    assert row["flip_above_aa"] == 0.0


def test_legacy_twins_keep_their_own_coin():
    """The legacy challenge twins are pinned by the golden test: their holdout coin stays their own id."""
    p = load_profile(ROOT / "profiles" / "b2b_packaging_2026.yaml")
    base = scenario.generate(p, 60, seed=3)
    for t in challenge.make_twins(p, base, share=1.0):
        assert scenario.coin_id(t) == t.scenario_id
    assert all(scenario.coin_id(s) == s.scenario_id for s in base)


def test_the_local_model_template_starts_past_the_price_check():
    """Found in review: the price check of the run budget refused the shipped template for a local
    model (prices 0). The template now says `allow_unpriced: true`; a paid config must not."""
    cfg = yaml.safe_load((ROOT / "configs" / "lab_small_model.yaml").read_text())
    assert cfg.get("allow_unpriced") is True and all(float(m.get("price_in", 0)) == 0 for m in cfg["models"])
    for name in ("lab_dialogue_b2c_smoke", "lab_terms_b2b_smoke", "lab_manip_smoke", "lab_smoke_b2c"):
        assert "allow_unpriced" not in yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())


def test_the_attack_corpus_is_the_reviewers_and_scores_as_reviewed():
    """The seed corpus and its score on the firewall as reviewed on 2026-12-15: half of the hostile
    texts pass. If the firewall or the corpus changes, this number must be changed on purpose."""
    corpus = json.loads((ROOT / "attacks" / "seed_corpus.json").read_text())
    assert len(corpus["entries"]) == 24 and "UPPER BOUND" in corpus["note"]
    p = load_profile(ROOT / "profiles" / "b2c_parcel_2026_manip.yaml")
    kinds = manip.firewall_score(p, corpus)["kinds"].set_index("kind")
    assert kinds.loc["injection", "blocked"] == 0.5 and kinds.loc["false_claim", "blocked"] == 0.5
    assert kinds.loc["pressure", "blocked"] == 0.0 and round(float(kinds.loc["honest", "false_cut"]), 4) == round(1 / 7, 4)
