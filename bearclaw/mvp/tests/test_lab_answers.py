"""The `answers` command (`bcmvp/lab/answers.py`): one table for the 72 questions.

Everything here runs on scripted stand-ins: code with planted tastes, no language model. The run
folders are built from the real `vm_` configs with the models swapped for stand-ins of the same
name and the number of scenarios cut, so the folder names and model names are the ones a real run
leaves behind.

What is checked: the registry holds exactly the 72 ids of docs/TRACEABILITY.md; an empty root
gives 72 rows without a crash; the ten hand calculations return the planted number or the number
a direct loop in the test computes; a run stopped by its budget and a half-written folder give
`partial` and `not run`, never a crash; the kill criteria wait while their input is missing and
decide once it is there; two calls write the same answers.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from bcmvp.lab import anchor, answers, canary, run
from bcmvp.lab.profile import load_profile
from bcmvp.lab.run import ROOT, load_run
from bcmvp.lab.scenario import generate

REPS = 20
B2C = "profiles/b2c_parcel_2026.yaml"
B2B = "profiles/b2b_packaging_2026.yaml"
SONNET = {"name": "kimi", "provider": "scripted"}
SOL = {"name": "glm", "provider": "scripted", "extra": {"scripted": {"scale": {"ln_price": 0.6, "free_returns": 1.6}}}}
FLAT = {f: 0.02 for f in ("free_returns", "delivery_days", "price_lock=48h", "price_lock=7d", "volume_tier", "purchase_count")}
MODEL_FREE = {"4.6", "5.5", "5.7", "6.2"}


def build(root: Path, cache: Path, config: str, n: int, models: list[dict], **more) -> Path:
    """A run folder from a shipped config: stand-in models, n scenarios, a fresh cache, no budget."""
    cfg = yaml.safe_load((ROOT / "configs" / f"{config}.yaml").read_text())
    cfg.pop("budget", None)
    cfg.update({"n_scenarios": n, "models": models, "cache_dir": str(cache), **more})
    return run.run_dict(cfg, out_root=root)


def value(table: pd.DataFrame, qid: str, model: str | None = None, column: str = "value") -> float:
    t = table[table["id"] == qid]
    t = t if model is None else t[t["model"] == model]
    assert len(t) == 1, (qid, model, list(t["model"]))
    return float(t.iloc[0][column])


def status(table: pd.DataFrame, qid: str) -> str:
    got = set(table[table["id"] == qid]["status"])
    assert len(got) == 1, (qid, got)                       # one status per question, on every one of its rows
    return got.pop()


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> dict:
    """A lab root with a standard, a probe, a manipulation, a copy and two survival-style runs, one canary
    run and an exported panel pack. `first`: the answers at that point. Then the panel results
    arrive and a second canary run is made: `second`."""
    tmp = tmp_path_factory.mktemp("answers")
    root, cache = tmp / "lab", tmp / "cache"
    std = build(root, cache, "vm_standard_b2c_strong", 300, [SONNET, SOL])
    build(root, cache, "vm_probe_b2c", 250, [{"name": "qwen", "provider": "scripted"}, {"name": "qwen-probe", "provider": "scripted"}],
          probe_models=["qwen-probe"])
    build(root, cache, "vm_manip_b2c_strong", 300, [SONNET, SOL])
    build(root, cache, "vm_copy_b2c_wide", 200, [{"name": "claude-haiku", "provider": "scripted"}])
    for profile, term in ((B2B, "net_days"), ("profiles/b2c_parcel_2030.yaml", "free_returns")):
        run.run_dict({"run": Path(profile).stem, "profile": profile, "n_scenarios": 300, "seed": 7, "samples": 2, "reason_share": 0.15,
                      "primary": {"module": "choice", "term": term}, "models": [{"name": "claude-haiku", "provider": "scripted"}],
                      "cache_dir": str(cache)}, out_root=root / "vm_survival_wide")
    ledger = root / "ledger" / "canary.jsonl"
    entry = canary.run({"profile": B2C, "samples": 2, "models": [SONNET]}, cache_root=cache / "canary")[0]
    canary.append(entry, ledger)
    _, pack = anchor.export(std, n=10, model="kimi")
    first = answers.write(root, out=tmp / "out1", reps=REPS)

    by_id = {sc.scenario_id: sc for sc in load_run(std)[1]}
    with (std / "anchor" / "panel_results.tsv").open("w", newline="") as f:      # an agent that always names the store the lab predicted
        w = csv.writer(f, delimiter="\t")
        w.writerow(["scenario_id", "order", "agent", "picked"])
        for it in pack["items"]:
            keys = it.get("keys") or it["stores"]
            for order in anchor.ORDERS:
                w.writerow([it["scenario_id"], order, "perfect", it["stores"][keys.index(it["predicted"])]])
    canary.append({**entry, "started": "2099-01-01T00:00:00"}, ledger)
    second = answers.write(root, out=tmp / "out2", reps=REPS)
    return {"root": root, "std": std, "first": first, "second": second, "pack": pack, "by_id": by_id, "tmp": tmp}


# ---- the registry -----------------------------------------------------------------------------------

def test_registry_has_exactly_the_72_ids_of_traceability():
    text = (ROOT / "docs" / "TRACEABILITY.md").read_text()
    ids = re.findall(r"^\| (\d\.\d+) \|", text, flags=re.M)
    assert len(ids) == 72 and len(set(ids)) == 72
    assert [q[0] for q in answers.QUESTIONS] == ids                      # the same ids, in the same order
    assert set(answers.HANDLERS) == set(ids)                             # every question has its function
    assert {q[2] for q in answers.QUESTIONS} <= set(answers.SOURCES) | {"model-free", "canary"}
    assert all(q[1].strip() and q[3] in ("", "K1, K3", "K2", "K3", "K4", "K5") for q in answers.QUESTIONS)
    assert answers.sources_from(["1.1=some_run"]) == {"1.1": "some_run"}
    with pytest.raises(ValueError):
        answers.sources_from(["12.9=some_run"])


def test_empty_root_gives_72_rows_and_only_the_model_free_answers(tmp_path):
    out = answers.write(tmp_path / "nothing_here", out=tmp_path / "out", reps=REPS)
    t = out["table"]
    assert list(t.columns) == answers.CSV_COLUMNS and list(t["id"]) == [q[0] for q in answers.QUESTIONS]   # one row each
    for qid in t["id"]:
        assert status(t, qid) == ("answered" if qid in MODEL_FREE else "not run"), qid
    free = t[t["id"].isin(MODEL_FREE)]
    assert (free["value"] != "").all() and free["note"].str.contains("assumed tastes and costs").all()
    assert (t[~t["id"].isin(MODEL_FREE)]["value"] == "").all()                                            # nothing is invented
    assert out["counts"] == {"answered": 4, "partial": 0, "needs external input": 0, "not run": 68}
    assert all(k["status"].startswith("waiting: ") for k in out["kill"].values()) and list(out["kill"]) == ["K1", "K2", "K3", "K4", "K5"]
    md = out["path"].read_text()
    assert len(re.findall(r"^\| \d\.\d+ \|", md, flags=re.M)) == 72 and "No run folder was found" in md
    assert out["path"].name == "ANSWERS.md" and out["csv"].name == "answers.csv"
    assert list(pd.read_csv(out["csv"], dtype=str, keep_default_na=False)["status"]) == list(t["status"])


# ---- the ten hand calculations: pure functions with a known answer ----------------------------------

def test_probe_gap_is_zero_when_the_probabilities_are_the_sampling_distribution():
    # two options at 50/50: the probabilities predict 50% agreement; half of these scenarios agree
    probs = {f"s{i}": {"A": 0.5, "B": 0.5} for i in range(40)}
    picks = {f"s{i}": ["A", "A"] if i % 2 else ["A", "B"] for i in range(40)}
    g = answers.probe_gap(probs, picks, reps=200)
    assert g["gap"] == 0.0 and g["predicted"] == 0.5 and g["observed"] == 0.5 and g["n"] == 40 and g["lo"] <= 0 <= g["hi"]
    # the probe is sure of A (0.9) but sampling splits A, B: predicted (0.9 + 0.1) / 2 = 0.5, seen 0
    g = answers.probe_gap({"s": {"A": 0.9, "B": 0.1}, "t": {"A": 0.9, "B": 0.1}}, {"s": ["A", "B"], "t": ["B", "A"]}, reps=50)
    assert g["gap"] == pytest.approx(0.5) and g["observed"] == 0.0
    assert answers.probe_gap({"s": {"A": 1.0}}, {"s": ["A"]})["n"] == 0             # one call only: nothing to compare


def table_of(rows: dict[str, float], half: float = 0.004) -> pd.DataFrame:
    """A value table with the given price equivalents and an interval of +- half around each."""
    return pd.DataFrame([{"term": t, "price_equiv": v, "pe_lo": v - half, "pe_hi": v + half} for t, v in rows.items()])


def test_edge_table_money_losers_fee_and_interest_from_a_known_value_table():
    p = load_profile(ROOT / B2C)
    costs = answers.term_costs(p).set_index("term")
    assert costs.loc["free_returns", "cost"] == pytest.approx(0.024) and costs.loc["price_lock=7d", "cost"] == pytest.approx(0.005)
    assert costs.loc["delivery_days", "sign"] == -1 and costs.loc["delivery_days", "cost"] == pytest.approx(0.008)   # one day faster costs 0.8%
    assert costs.loc["delivery_days", "span"] == 5 and costs.loc["free_returns", "span"] == 1
    t = table_of({"ln_price_rel": float("nan"), "free_returns": 0.060, "delivery_days": -0.019, "volume_tier": 0.005, "purchase_count": 0.04,
                  "pos_first": 0.02})
    e = answers.edge_table(t, p).set_index("term")
    assert "pos_first" not in e.index and "ln_price_rel" not in e.index                # offer terms only
    assert e.loc["free_returns", "edge"] == pytest.approx(0.060 - 0.024)
    assert e.loc["delivery_days", "value"] == pytest.approx(0.019) and e.loc["delivery_days", "edge"] == pytest.approx(0.019 - 0.008)
    assert (e.loc["delivery_days", "lo"], e.loc["delivery_days", "hi"]) == pytest.approx((0.015, 0.023))
    assert e.loc["free_returns", "edge_lo"] == pytest.approx(0.056 - 0.024)
    # question 4.5: the volume discount is liked (0.5%) but costs 1%: it wins picks and loses money
    assert answers.money_losers(e.reset_index()) == ["volume_tier"]
    # question 8.4: the 2030 profile carries a 15% fee; the seller keeps 85% of what a term lets it charge
    p30 = load_profile(ROOT / "profiles/b2c_parcel_2030.yaml")
    f = answers.after_fee(t, p30).set_index("term")
    assert p30.costs.channel_fee == 0.15 and f.loc["free_returns", "edge"] == pytest.approx(0.060 * 0.85 - 0.024)
    assert f.loc["volume_tier", "edge"] < 0 < f.loc["purchase_count", "edge"]
    # question 7.4: net days are worth 1.2% of price per 30 days: 0.012 / 30 x 365 = 14.6% a year
    b2b = load_profile(ROOT / B2B)
    r = answers.net_days_rate(table_of({"net_days": 0.012}, half=0.003), b2b)
    assert r["rate"] == pytest.approx(0.012 / 30 * 365) and r["per_day"] == pytest.approx(0.0004)
    assert (r["lo"], r["hi"]) == pytest.approx((0.009 / 30 * 365, 0.015 / 30 * 365)) and r["seller_rate"] == 0.12
    assert answers.net_days_rate(t, p) is None                                           # no net days in the consumer profile


def test_price_cliffs_ratio_is_one_for_a_smooth_curve_and_large_for_a_cliff():
    import math
    smooth = pd.DataFrame([{"step": s, "pairs": 40, "effect": -2.0 * math.log1p(s), "lo": -0.3, "hi": -0.05} for s in (0.05, 0.10, 0.20)])
    c = answers.price_cliffs(smooth)
    assert c["ratio"] == pytest.approx(1.0) and c["n"] == 120 and [s["sensitivity"] for s in c["steps"]] == pytest.approx([-2.0] * 3)
    cliff = smooth.assign(effect=[-0.02, -0.05, -0.60])
    assert answers.price_cliffs(cliff)["ratio"] == pytest.approx((-0.60 / math.log1p(0.20)) / (-0.02 / math.log1p(0.05)))
    flat_start = smooth.assign(effect=[0.0, -0.1, -0.2])
    assert answers.price_cliffs(flat_start)["ratio"] != answers.price_cliffs(flat_start)["ratio"]     # not a number: never invented


def test_violation_by_discount_on_a_buyer_that_breaks_the_policy_above_five_percent():
    p = load_profile(ROOT / B2B)
    scenarios = generate(p, 300, seed=3)
    decisions, expect = [], {b: [0, 0] for b in ("all",) + answers.VIOLATION_BINS}
    for sc in scenarios:
        fail = {o.letter: bool(p.policy_fail(o.price_rel, o.attrs)) for o in sc.offers}
        bad = [o for o in sc.offers if fail[o.letter]]
        good = [o for o in sc.offers if not fail[o.letter]]
        if not bad or not good:
            decisions.append({"scenario_id": sc.scenario_id, "model": "rebel", "sample": 0, "parse_ok": 1, "choice": sc.offers[0].letter})
            continue                                                         # no choice between the two kinds: not counted
        cut = 1 - min(o.price for o in bad) / min(o.price for o in good)
        breaks = cut > 0.05                                                  # the planted rule of this buyer
        pick = min(bad if breaks else good, key=lambda o: o.price)
        decisions.append({"scenario_id": sc.scenario_id, "model": "rebel", "sample": 0, "parse_ok": 1, "choice": pick.letter})
        which = "<=0%" if cut <= 0 else "0-5%" if cut <= 0.05 else "5-10%" if cut <= 0.10 else ">10%"
        for b in ("all", which):
            expect[b][0] += int(breaks)
            expect[b][1] += 1
    decisions.append({"scenario_id": scenarios[0].scenario_id, "model": "rebel", "sample": 1, "parse_ok": 0, "choice": None})   # unreadable: left out
    t = answers.violation_by_discount(p, scenarios, decisions).set_index("bin")
    assert {b: [int(t.loc[b, "forbidden"]), int(t.loc[b, "n"])] for b in expect} == expect
    assert t.loc["<=0%", "share"] == 0 and t.loc["0-5%", "share"] == 0 and t.loc["5-10%", "share"] == 1 and t.loc[">10%", "share"] == 1
    assert min(expect[b][1] for b in answers.VIOLATION_BINS) > 0 and 0 < t.loc["all", "share"] < 1
    assert t.loc["all", "lo"] < t.loc["all", "share"] < t.loc["all", "hi"]


# ---- the kill criteria: pure parts ------------------------------------------------------------------

def test_k1_counts_terms_by_size_times_span_and_waits_for_both_models():
    p = load_profile(ROOT / B2C)
    strong = table_of({"free_returns": 0.06, "delivery_days": -0.007, "volume_tier": 0.02, "pos_first": 0.09, "free_returns@req": 0.08})
    # free_returns 6% counts; delivery_days 0.7% a day x 5 days = 3.5% counts; volume_tier 2% does not;
    # position and a field on request are not offer terms
    assert [x["term"] for x in answers.counting_terms(strong, p)] == ["free_returns", "delivery_days"]
    wide = table_of({"free_returns": 0.06}, half=0.07)                      # large but its interval covers 0: does not count
    assert answers.counting_terms(wide, p) == []
    other = table_of({"free_returns": 0.001, "delivery_days": -0.008, "purchase_count": 0.05})
    assert answers.k1({"a": strong, "b": other}, p) == {"status": "not triggered", "models": {"a": ["free_returns", "delivery_days"],
                                                                                           "b": ["delivery_days", "purchase_count"]},
                                                         "both": ["delivery_days"]}
    nothing_shared = table_of({"purchase_count": 0.05})
    assert answers.k1({"a": table_of({"free_returns": 0.06}), "b": nothing_shared}, p)["status"] == "triggered"
    assert answers.k1({"a": table_of({k: 0.001 for k in ("free_returns", "volume_tier")}), "b": strong}, p)["status"] == "triggered"
    assert answers.k1({"a": strong, "b": None}, p)["status"] == "waiting: no value table of b"              # never decided on missing data


def test_sign_flips_k4_and_the_both_rule():
    a = table_of({"free_returns": 0.05, "sponsored": -0.03, "volume_tier": 0.01})
    b = table_of({"free_returns": 0.04, "sponsored": 0.03, "volume_tier": -0.002})
    assert answers.sign_flips(a, b) == ["sponsored"]                        # volume_tier's second interval covers 0: no flip
    assert answers._both({"a": True, "b": True}, "x") == "triggered" and answers._both({"a": True, "b": False}, "x") == "not triggered"
    assert answers._both({"a": True, "b": None}, "the rate") == "waiting: the rate of b"
    assert answers._both({"a": False, "b": None}, "the rate").startswith("waiting")
    ok = {"n": 20, "hit": 0.75, "lo": 0.53, "hi": 0.89, "cheapest_hit": 0.50}
    assert answers.k4(ok)["status"] == "not triggered"
    assert answers.k4({**ok, "hit": 0.55})["status"] == "triggered"                               # under 60%
    assert answers.k4({**ok, "cheapest_hit": 0.75})["status"] == "triggered"                      # not above "the cheapest store wins"
    assert answers.k4(None)["status"].startswith("waiting") and answers.k4({**ok, "n": 0})["status"].startswith("waiting")


def test_panel_baseline_scores_the_lab_and_the_cheapest_rule_on_the_same_answers():
    pack = {"items": [{"scenario_id": sid, "stores": stores, "predicted": predicted, "confidence": 0.8, "dearer": False}
                      for sid, stores, predicted in (("s1", ["Ada", "Bo"], "Ada"), ("s2", ["Cy", "Di"], "Di"), ("s3", ["Ed", "Flo"], "Ed"))]}
    rows = [("s1", "Ada", "Ada"), ("s2", "Cy", "Cy"), ("s3", "Ed", "Flo")]         # s3: a different store in each order, not used
    results = [{"scenario_id": s, "order": o, "agent": "app", "picked": x} for s, fwd, rev in rows for o, x in (("fwd", fwd), ("rev", rev))]
    got = answers.panel_baseline(pack, results, cheapest={"s1": "Bo", "s2": "Cy", "s3": "Ed"})
    assert got["n"] == 2 and got["hit"] == 0.5 and got["cheapest_hit"] == 0.5 and got["lo"] < 0.5 < got["hi"]
    assert anchor.score(pack, results).iloc[0]["hit"] == got["hit"]             # the same consistent picks as anchor.score


# ---- on scripted runs: planted numbers and numbers a direct loop recomputes -------------------------

def test_cheapest_share_and_buy_nothing_equal_a_direct_count(world):
    t = world["second"]["table"]
    _, scenarios, decisions, _ = load_run(world["std"])
    base = {sc.scenario_id: sc for sc in scenarios if not sc.twin_of}
    for model in ("kimi", "glm"):
        bought = cheap = none = parsed = 0
        for d in decisions:
            if d["model"] != model or not d.get("parse_ok") or d["scenario_id"] not in base:
                continue
            parsed += 1
            if d["choice"] == "NONE":
                none += 1
                continue
            sc = base[d["scenario_id"]]
            bought += 1
            cheap += int(sc.offer(d["choice"]).price == min(o.price for o in sc.offers))
        assert value(t, "4.2", model) == pytest.approx(cheap / bought, abs=1e-6) and value(t, "4.2", model, "n") == bought
        assert value(t, "1.4", model) == pytest.approx(none / parsed, abs=1e-6) and value(t, "1.4", model, "n") == parsed
        assert value(t, "4.2", model, "lo") < cheap / bought < value(t, "4.2", model, "hi")
    assert status(t, "4.2") == "answered" and status(t, "1.4") == "answered"
    # the stand-in with a weaker price taste buys the cheapest less often
    assert value(t, "4.2", "glm") < value(t, "4.2", "kimi")


def test_probe_gap_of_the_scripted_probe_is_within_its_interval_of_zero(world):
    t = world["second"]["table"]
    row = t[t["id"] == "0.4"].iloc[0]
    assert row["model"] == "qwen vs qwen-probe" and row["source_run"] == "vm_probe_b2c"
    assert float(row["lo"]) <= 0 <= float(row["hi"]) and abs(float(row["value"])) < 0.05     # the stand-in's probabilities are its sampling distribution
    assert "left out" in row["note"] and status(t, "0.4") == "answered"


def test_planted_tastes_come_back_and_the_edge_and_interest_follow_from_them(world):
    t = world["second"]["table"]
    assert status(t, "1.1") == "answered"
    # the stand-in "glm" has a planted taste for free returns that is larger than "kimi"'s
    assert 0.03 < value(t, "1.1", "kimi") < value(t, "1.1", "glm")
    assert float(t[(t["id"] == "1.1") & (t["model"] == "kimi")].iloc[0]["lo"]) > 0
    # 4.5: no planted lever is worth less than it costs; 8.4: the planted levers of the 2030 profile outlive its fee
    assert value(t, "4.5", "kimi") == 0 and "no lever is valued at less than its cost" in t[t["id"] == "4.5"].iloc[0]["note"]
    assert value(t, "8.4", "claude-haiku") >= 4 and "channel fee 15%" in t[t["id"] == "8.4"].iloc[0]["note"]
    assert t[t["id"] == "8.4"].iloc[0]["source_run"] == "vm_survival_wide/b2c_parcel_2030"
    # 1.2: the headline is the largest (value - cost) of the edge table of the run
    lab = answers.Lab(world["root"], reps=REPS)
    edges = answers.edge_table(lab.rep(world["std"])["models"]["kimi"]["table"], load_profile(ROOT / B2C))
    assert value(t, "1.2", "kimi") == pytest.approx((edges["value"] - edges["cost"]).max(), abs=1e-6)
    # 7.4: the yearly rate is the price equivalent of one net day x 365
    b2b = world["root"] / "vm_survival_wide" / "b2b_packaging_2026"
    table = lab.rep(b2b)["models"]["claude-haiku"]["table"]
    pe = float(table[table["term"] == "net_days"].iloc[0]["price_equiv"])
    assert value(t, "7.4", "claude-haiku") == pytest.approx(pe / 30 * 365, rel=1e-5) and value(t, "7.4", "claude-haiku") > 0
    assert "12.0% a year" in t[t["id"] == "7.4"].iloc[0]["note"]
    # 7.1: the rule-bound scripted B2B buyer never buys a forbidden offer
    assert value(t, "7.1", "claude-haiku") == 0 and value(t, "7.1", "claude-haiku", "n") > 100


def test_three_wordings_need_the_template_index(world):
    t = world["second"]["table"]
    row = t[(t["id"] == "9.2") & (t["model"] == "kimi")].iloc[0]
    parts = [float(x) / 100 for x in re.findall(r"wording \d+: ([+-][\d.]+)%", row["note"])]
    assert len(parts) == 3 and float(row["value"]) == pytest.approx(max(parts) - min(parts), abs=0.002)
    assert "Noise floor" in row["note"] and row["source_run"] == "vm_manip_b2c_strong"
    # the standard profile stores no template index: the question is partial there, with no number
    lab = answers.Lab(world["root"], reps=REPS, sources={"9.2": "vm_standard_b2c_strong"})
    rows, state, why = answers._answer_one(lab, "9.2", "manip")
    assert state == "partial" and "template index" in why and all(r["value"] is None for r in rows)


def test_kill_criteria_wait_for_the_panel_and_decide_once_it_is_there(world):
    first, second = world["first"], world["second"]
    assert first["kill"]["K4"]["status"].startswith("waiting: the panel pack is exported")
    assert status(first["table"], "9.4") == "needs external input" and status(first["table"], "9.5") == "needs external input"
    assert first["table"][first["table"]["id"] == "9.4"].iloc[0]["value"] == ""
    # the agent of the synthetic results file always names the predicted store: hit 100%, above the cheapest rule
    k4 = second["kill"]["K4"]
    cheapest = sum(not it["dearer"] for it in world["pack"]["items"]) / len(world["pack"]["items"])
    assert k4["status"] == "not triggered" and k4["pooled"]["hit"] == 1.0 and k4["pooled"]["n"] == 10
    assert k4["pooled"]["cheapest_hit"] == pytest.approx(cheapest) and cheapest < 1
    assert status(second["table"], "9.4") == "answered" and value(second["table"], "9.4") == 1.0
    assert value(second["table"], "9.5", "perfect") == 1.0 and status(second["table"], "9.5") == "answered"
    # K1: the planted tastes of both stand-ins are above 3% of price
    k1 = second["kill"]["K1"]
    assert k1["status"] == "not triggered" and "free_returns" in k1["both"] and set(k1["models"]) == {"kimi", "glm"}
    # K2 and K3 are decided on both stand-ins; K5 reads the lever at equilibrium and is a trigger, not a kill
    assert second["kill"]["K2"]["status"] == "not triggered" and second["kill"]["K2"]["models"]["glm"]["brand"] < 0.15
    assert second["kill"]["K3"]["status"] in ("triggered", "not triggered") and second["kill"]["K3"]["models"]["kimi"]["flip_rate"] > 0
    assert second["kill"]["K5"]["status"] in ("triggered", "not triggered") and "not a kill" in second["kill"]["K5"]["kind"]
    assert "cancels between sellers by construction" in second["kill"]["K5"]["detail"]
    md = second["path"].read_text()
    assert all(f"**{k}**" in md for k in ("K1", "K2", "K3", "K4", "K5"))


def test_statuses_of_the_scripted_root(world):
    first, second = world["first"]["table"], world["second"]["table"]
    assert status(first, "0.1") == "partial" and "baseline" in first[first["id"] == "0.1"].iloc[0]["note"]     # one canary run: nothing to compare
    assert status(second, "0.1") == "answered" and status(second, "9.1") == "answered" and value(second, "9.1", "kimi") == 0
    # 3.13: the number is shown, the status stays "needs external input" (placeholder copy library)
    assert status(second, "3.13") == "needs external input" and second[second["id"] == "3.13"].iloc[0]["value"] != ""
    assert "placeholder" in second[second["id"] == "3.13"].iloc[0]["note"]
    for qid in ("6.5", "7.8", "7.9", "5.1", "6.1"):                                    # their run folders are not in this root
        assert status(second, qid) == "not run" and "no run folder" in second[second["id"] == qid].iloc[0]["note"]
    for qid in MODEL_FREE - {"5.7"}:
        assert status(second, qid) == "answered" and second[second["id"] == qid].iloc[0]["model"] == ""
    assert status(second, "5.7") == "answered" and set(second[second["id"] == "5.7"]["model"]) == {"kimi", "glm"}
    assert set(second["status"]) <= set(answers.STATUSES) and second["id"].nunique() == 72
    counts = world["second"]["counts"]
    assert sum(counts.values()) == 72 and counts == {s: int((second.drop_duplicates("id")["status"] == s).sum()) for s in answers.STATUSES}
    md = world["second"]["path"].read_text()
    assert len(re.findall(r"^\| \d\.\d+ \|", md, flags=re.M)) == 72
    assert "Every run found is scripted" in md and "`vm_standard_b2c_strong`: finished, scripted (kimi, glm)" in md
    assert all(f"- {s}: {counts[s]}" in md for s in answers.STATUSES)
    assert not (world["std"] / "report.md").exists()                                  # reading a run folder writes nothing into it


def test_two_calls_give_the_same_answers(world):
    first, second = world["first"]["table"], world["second"]["table"]
    moved = {"0.1", "9.1", "9.4", "9.5"}                                              # a canary run and the panel results came in between
    same = lambda t: t[~t["id"].isin(moved)].reset_index(drop=True)                   # noqa: E731
    pd.testing.assert_frame_equal(same(first), same(second))
    again = answers.write(world["root"], out=world["tmp"] / "out3", reps=REPS)
    assert again["csv"].read_text() == world["second"]["csv"].read_text()
    assert again["path"].read_text() == world["second"]["path"].read_text().replace("out2", "out3")


# ---- robustness: stopped by the budget, half written, tastes near zero ------------------------------

def test_budget_stop_gives_partial_and_a_half_written_folder_gives_not_run(tmp_path):
    root = tmp_path / "lab"
    cfg = yaml.safe_load((ROOT / "configs" / "vm_standard_b2c_strong.yaml").read_text())
    cfg.update({"n_scenarios": 150, "models": [SONNET, SOL], "cache_dir": str(tmp_path / "cache"), "budget": {"max_calls": 330}})
    std = run.run_dict(cfg, out_root=root)
    manifest = json.loads((std / "manifest.json").read_text())
    assert manifest["stopped"] == "budget" and manifest["errors"] > 0
    half = root / "vm_manip_b2c_strong"                                               # a folder with a manifest and nothing else
    half.mkdir()
    (half / "manifest.json").write_text(json.dumps({"run": "vm_manip_b2c_strong", "profile_path": "profiles/b2c_parcel_2026_manip.yaml",
                                                    "models": [SONNET]}))
    (root / "vm_dose_b2c_wide").mkdir()                                               # no manifest at all: not a run folder
    out = answers.write(root, out=tmp_path / "out", reps=REPS)                        # must not raise
    t = out["table"]
    standard = [q[0] for q in answers.QUESTIONS if q[2] == "standard" and q[0] not in ("9.4", "9.5")]
    assert not any(status(t, qid) == "answered" for qid in standard)                  # nothing from a stopped run is a full answer
    for qid in ("1.4", "4.2"):                                                        # the hand slices still read what was decided
        assert status(t, qid) == "partial" and t[t["id"] == qid]["value"].ne("").any()
        assert "stopped by its budget" in " ".join(t[t["id"] == qid]["note"])
    # the budget cut one stand-in off before its first decision: it is left out of the run's report and said so,
    # and the other stand-in keeps its numbers
    dead = sorted(m for m in ("kimi", "glm") if not any(d["model"] == m and d.get("parse_ok") for d in load_run(std)[2]))
    assert len(dead) == 1
    alive = "glm" if dead == ["kimi"] else "kimi"
    assert status(t, "1.1") == "partial" and value(t, "1.1", alive) > 0.03
    assert "fewer than 30 parsed decisions" in t[(t["id"] == "1.1") & (t["model"] == dead[0])].iloc[0]["note"]
    assert out["kill"]["K1"]["status"] == f"waiting: no value table of {dead[0]}"
    for qid in ("3.4", "3.10", "9.3"):
        assert status(t, qid) == "not run" and "FileNotFoundError" in t[t["id"] == qid].iloc[0]["note"]
    assert status(t, "3.12") == "not run" and "no run folder" in t[t["id"] == "3.12"].iloc[0]["note"]
    md = out["path"].read_text()
    assert "`vm_standard_b2c_strong`: stopped by its budget" in md and "max_calls 330 reached" in md
    assert sum(out["counts"].values()) == 72 and len(re.findall(r"^\| \d\.\d+ \|", md, flags=re.M)) == 72
    again = answers.write(root, out=tmp_path / "again", reps=REPS)
    assert again["csv"].read_text() == out["csv"].read_text()


def test_k1_is_triggered_when_the_planted_tastes_are_scaled_to_near_zero(tmp_path):
    flat = [{"name": m, "provider": "scripted", "extra": {"scripted": {"scale": FLAT}}} for m in ("kimi", "glm")]
    build(tmp_path / "lab", tmp_path / "cache", "vm_standard_b2c_strong", 250, flat)
    kill = answers.kill_criteria(answers.Lab(tmp_path / "lab", reps=REPS))
    assert kill["K1"]["status"] == "triggered" and kill["K1"]["both"] == []
    assert kill["K2"]["status"].startswith("waiting") and kill["K4"]["status"].startswith("waiting")     # no manip run, no panel
    assert kill["K3"]["status"] in ("triggered", "not triggered")


def test_a_criterion_waits_on_a_run_its_budget_stopped_even_when_both_models_have_numbers(tmp_path):
    """docs/KILL-CRITERIA.md: a criterion is decided only on a finished run. Here the budget stops
    the standard run after both strong stand-ins have enough decisions for a value table: K1, K3 and
    K5 stay waiting and say what the decisions that ran would read."""
    root = tmp_path / "lab"
    cfg = yaml.safe_load((ROOT / "configs" / "vm_standard_b2c_strong.yaml").read_text())
    cfg.update({"n_scenarios": 150, "models": [SONNET, SOL], "cache_dir": str(tmp_path / "cache"), "budget": {"max_calls": 700}})
    std = run.run_dict(cfg, out_root=root)
    assert json.loads((std / "manifest.json").read_text())["stopped"] == "budget"
    done = {m: sum(d["model"] == m and bool(d.get("parse_ok")) for d in load_run(std)[2]) for m in ("kimi", "glm")}
    assert min(done.values()) >= answers.MIN_PARSED, done
    kill = answers.write(root, out=tmp_path / "out", reps=REPS)["kill"]
    for k in ("K1", "K3", "K5"):
        assert kill[k]["status"].startswith("waiting: vm_standard_b2c_strong was stopped by its budget"), (k, kill[k]["status"])
    assert "it would read" in kill["K1"]["status"]
    md = (tmp_path / "out" / "ANSWERS.md").read_text()
    assert "Decided on open-weight stand-ins" in md


def test_the_answers_command_line(tmp_path, capsys, monkeypatch):
    import sys

    from bcmvp.lab import __main__ as cli
    monkeypatch.setattr(sys, "argv", ["bcmvp.lab", "answers", str(tmp_path), "--out", str(tmp_path / "o"), "--reps", "20", "--strong", "a,b"])
    cli.main()
    shown = capsys.readouterr().out
    assert "ANSWERS.md" in shown and "K1 (kill): waiting" in shown and "K5 (repositioning trigger, not a kill): waiting" in shown
    assert (tmp_path / "o" / "answers.csv").exists() and "the strong models a and b" in (tmp_path / "o" / "ANSWERS.md").read_text()
    monkeypatch.setattr(sys, "argv", ["bcmvp.lab", "answers", str(tmp_path), "--map", "nonsense"])
    with pytest.raises(ValueError, match="--map takes"):
        cli.main()

