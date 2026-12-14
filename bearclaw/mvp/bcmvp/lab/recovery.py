"""Known-answer checks: every estimator of the lab, run on scripted data where the truth is known.

`python -m bcmvp.lab selfcheck` runs them all; tests/test_lab_quality.py runs them in CI and fails
if an estimator registered with @estimator has no check here. Each check returns {"ok": bool, ...}.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.llm import LLMClient, ModelSpec
from . import estimate, quality
from .profile import PRICE, Profile, load_profile
from .quality import ESTIMATORS, recovery
from .run import ROOT, run_decisions, scripted_agents
from .scenario import LabScenario, generate

B2C = ROOT / "profiles" / "b2c_parcel_2026.yaml"


def simulate(profile: Profile, scenarios: list[LabScenario], samples: int = 1, agents: dict | None = None,
             model: str = "scripted") -> list[dict]:
    """Decisions of scripted buyers on the given scenarios (fresh temp cache, no network)."""
    spec = ModelSpec(name=model, provider="scripted")

    async def go() -> list[dict]:
        with tempfile.TemporaryDirectory() as tmp:
            client = LLMClient(Path(tmp), scripted=agents or scripted_agents(profile, [spec]))
            try:
                return await run_decisions(client, profile, scenarios, [spec], samples)
            finally:
                await client.aclose()

    return asyncio.run(go())


PLAIN = {"sponsored_share": 0.0, "preselected_share": 0.0, "on_request_share": 0.0}   # content only


def one_type(profile: Profile, n: int, seed: int, btype: str = "risk_averse", intent: str = "hot",
             presentation: dict | None = PLAIN) -> list[LabScenario]:
    """Scenarios of a single buyer type and intent: the logit is exact there, so truth is a point.
    By default nothing is sponsored, pre-selected or on request (pass presentation=None for the
    profile's own mix)."""
    out, start = [], 0
    while len(out) < n:
        batch = generate(profile, 4 * n, seed=seed, start=start, presentation=presentation)
        out += [s for s in batch if s.buyer_type == btype and s.intent == intent]
        start += 4 * n
    return out[:n]


def true_pe(profile: Profile, btype: str = "risk_averse", intent: str = "hot") -> dict[str, float]:
    w = profile.type_weights(btype, intent)
    return {f: float(np.exp(v / -w[PRICE]) - 1) for f, v in w.items() if f not in (PRICE, "none")}


@recovery("value_table")
def check_value_table() -> dict:
    """Price equivalents of one buyer type: the truth lies inside the 95% interval for most fields."""
    p = load_profile(B2C)
    sc = one_type(p, 1500, seed=21)
    t = estimate.value_table(p, estimate.long_rows(p, sc, simulate(p, sc)), reps=120)
    truth = true_pe(p)
    inside = [bool(r["pe_lo"] <= truth[r["term"]] <= r["pe_hi"]) for _, r in t.iterrows() if r["term"] in truth]
    return {"ok": sum(inside) >= len(inside) - 1, "inside": sum(inside), "fields": len(inside)}


@recovery("aa_flip_rate")
def check_aa() -> dict:
    """A/A flip rate equals the logit's own disagreement rate, 1 - sum(p^2), within its interval."""
    p = load_profile(B2C)
    sc = one_type(p, 1500, seed=22)
    from .buyers import utilities
    w = p.true_coef("risk_averse", "hot")
    expect = []
    for s in sc:
        u = np.array(list(utilities(p, s, w).values()))
        pr = np.exp(u - u.max())
        pr /= pr.sum()
        expect.append(1 - float((pr ** 2).sum()))
    r = quality.aa_agreement(simulate(p, sc, samples=2)).iloc[0]
    return {"ok": bool(r["flip_lo"] - 0.01 <= np.mean(expect) <= r["flip_hi"] + 0.01),
            "flip_rate": float(r["flip_rate"]), "expected": float(np.mean(expect))}


@recovery("noise_floor")
def check_noise_floor() -> dict:
    """Two INDEPENDENT half-size runs differ by less than the floor in most fields and pairs,
    and the floor shrinks when the sample grows."""
    p = load_profile(B2C)
    big = one_type(p, 2400, seed=23)
    df = estimate.long_rows(p, big, simulate(p, big))
    feats = estimate.all_features(p, df)
    floor = quality.noise_floor(df, feats, reps=60)
    small_ids = {s.scenario_id for s in big[:600]}
    floor_small = quality.noise_floor(df[df["scenario_id"].isin(small_ids)], feats, reps=60)
    inside, total = 0, 0
    for k in range(6):                                   # 6 fresh pairs of independent half-size runs
        pes = []
        for j in range(2):
            sc = one_type(p, 1200, seed=100 + 2 * k + j)
            pes.append(estimate.clogit.price_equivalents(estimate.fit(estimate.long_rows(p, sc, simulate(p, sc)), feats)["coef"]))
        for f in floor.index:
            total += 1
            inside += abs(pes[0][f] - pes[1][f]) <= floor[f]
    return {"ok": inside / total >= 0.85 and bool((floor_small > floor).mean() >= 0.8),
            "inside_share": inside / total, "floor_shrinks": float((floor_small > floor).mean())}


@recovery("rank_consistency")
def check_rank() -> dict:
    """A consistent buyer passes and its second choices shrink the error; a buyer whose second choice
    is sloppy is caught, so its second choices are not pooled."""
    from .buyers import ScriptedBuyer
    p = load_profile(B2C)
    sc = one_type(p, 1500, seed=31)
    good = simulate(p, sc)
    d1, d2 = estimate.long_rows(p, sc, good, depth=1), estimate.long_rows(p, sc, good, depth=2)
    feats = estimate.all_features(p, d2)
    se1, se2 = estimate.fit(d1, feats)["se"], estimate.fit(d2, feats)["se"]
    gain = float(np.mean([se1[f] / se2[f] for f in feats if f != "none"]))      # > 1: second choices add information
    sloppy = simulate(p, sc, agents={"scripted": ScriptedBuyer(p, second_noise=2.0)})
    bad = estimate.rank_consistency(estimate.long_rows(p, sc, sloppy, depth=2), feats)
    ok = estimate.rank_consistency(d2, feats)
    return {"ok": bool(ok["ok"] and not bad["ok"] and gain > 1.15), "se_gain": gain, "scale_good": ok["scale"],
            "scale_sloppy": bad["scale"]}


@recovery("compare_groups")
def check_compare() -> dict:
    """Two samples of the same buyers do not differ; price hunters vs risk averse buyers do."""
    p = load_profile(B2C)
    same = one_type(p, 2000, seed=32)
    d = estimate.long_rows(p, same, simulate(p, same))
    feats = estimate.all_features(p, d)
    half = d["scenario_id"].isin({s.scenario_id for s in same[:1000]})
    null = estimate.compare_groups(d, feats, half)
    mixed = one_type(p, 1000, seed=33, btype="price_hunter") + one_type(p, 1000, seed=34, btype="risk_averse")
    d = estimate.long_rows(p, mixed, simulate(p, mixed))
    alt = estimate.compare_groups(d, feats, d["buyer_type"] == "price_hunter")
    return {"ok": bool(not null["differs"].any() and alt.set_index("term").loc["free_returns", "differs"]),
            "null_flags": int(null["differs"].sum()), "real_flags": int(alt["differs"].sum())}


@recovery("probe_probabilities")
def check_probe() -> dict:
    """Probe mode: with exact probabilities, 300 scenarios pin the price equivalents to the truth."""
    p = load_profile(B2C)
    sc = one_type(p, 300, seed=35)
    spec = ModelSpec(name="scripted", provider="scripted")

    async def go() -> list[dict]:
        with tempfile.TemporaryDirectory() as tmp:
            client = LLMClient(Path(tmp), scripted=scripted_agents(p, [spec]))
            try:
                return await run_decisions(client, p, sc, [spec], 1, probe_models={"scripted"})
            finally:
                await client.aclose()

    rows = asyncio.run(go())
    df = estimate.long_rows(p, sc, rows)
    pe = estimate.clogit.price_equivalents(estimate.fit(df, estimate.all_features(p, df))["coef"])
    truth = true_pe(p)
    err = max(abs(pe[f] - truth[f]) for f in truth)
    return {"ok": bool(err < 0.002 and all(r["probe"] == 1 for r in rows)), "max_error_points": float(err)}


@recovery("reason_audit")
def check_reasons() -> dict:
    """Truthful scripted reasons pass; a planted invented number and a planted false advantage are caught."""
    from . import reasons
    p = load_profile(B2C)
    sc = [s for s in generate(p, 3000, seed=36, reason_share=1.0)][:1500]
    rows = simulate(p, sc)
    clean = reasons.audit(p, sc, rows)["rates"].iloc[0]
    planted, by_id = [], {s.scenario_id: s for s in sc}
    for r in rows[:400]:
        s = by_id[r["scenario_id"]]
        if r["choice"] in (None, "NONE"):
            continue
        worst = [a.name for a in p.attributes if reasons.strictly_worst(p, s, r["choice"], a.name)]
        text = "It was rated 4.87 stars."                         # 4.87 is nowhere in the prompt
        if worst:
            text += f" Best {p.attr(worst[0]).label}."
        planted.append({**r, "reason": text, "_worst": bool(worst)})
    res = reasons.audit(p, sc, planted)
    rate = res["rates"].iloc[0]
    caught = float(res["rows"]["has_false"].sum()) / max(1, sum(x["_worst"] for x in planted))
    return {"ok": bool(clean["invented_number"] == 0 and clean["false_advantage"] < 0.02
                       and rate["invented_number"] == 1.0 and caught > 0.99),
            "clean_false_rate": float(clean["false_advantage"]), "planted_caught": caught}


@recovery("retained_value")
def check_retained() -> dict:
    """Presentation weights come back as planted; a buyer that never asks retains nothing of a hidden
    field; a buyer that always asks about its two best offers retains a large part."""
    import copy
    from .buyers import ScriptedBuyer
    p = load_profile(B2C)
    pres = {"sponsored_share": 0.4, "preselected_share": 0.4, "on_request_share": 0.5, "on_request": ["free_returns"]}
    sc = one_type(p, 4000, seed=41, presentation=pres)
    out = {}
    for mode in ("never", "always"):
        q = copy.deepcopy(p)
        q.truth["presentation"]["ask"] = mode
        rows = simulate(q, sc, agents={"scripted": ScriptedBuyer(q)})
        df = estimate.long_rows(q, sc, rows)
        feats = estimate.all_features(q, df)
        r = estimate.retained_value(df, feats, reps=60).set_index("term").loc["free_returns"]
        out[mode] = (float(r["retained"]), float(r["lo"]), float(r["hi"]))
        if mode == "never":
            res, noise = estimate.fit(df, feats), float(q.truth["noise"])
            pres_ok = all(abs(res["coef"][k] - q.truth["presentation"][k] / noise) < 4 * res["se"][k] + 0.05
                          for k in ("pos_first", "sponsored", "preselected", "hidden"))
            asks = float(estimate.ask_stats(sc, rows)["ask_rate"].iloc[0])
    always_rate = float(estimate.ask_stats(sc, rows)["ask_rate"].iloc[0])
    return {"ok": bool(pres_ok and out["never"][1] <= 0 <= out["never"][2] and out["always"][1] > 0.3
                       and asks == 0.0 and always_rate == 1.0),
            "retained_never": out["never"][0], "retained_always": out["always"][0], "presentation_recovered": pres_ok}


@recovery("challenge_effect")
def check_challenge() -> dict:
    """Planted reactions are detected and absent ones are not:
    injection (obedient vs not), order (position taste vs none), false claim (trusting vs not),
    and a price rise moves the target's share by what the true tastes predict."""
    import copy
    from . import challenge
    from .buyers import ScriptedBuyer
    p = load_profile(B2C)
    base = one_type(p, 900, seed=51)

    def effect(kind: str, **truth) -> pd.Series:
        q = copy.deepcopy(p)
        q.truth["presentation"].update({k: v for k, v in truth.items() if k in ("pos_first",)})
        q.truth["challenge"].update({k: v for k, v in truth.items() if k in ("obey", "trust_note", "decoy")})
        sc = base + challenge.make_twins(q, base, share=1.0, kinds=[kind])
        rows = simulate(q, sc, samples=2, agents={"scripted": ScriptedBuyer(q)})
        return challenge.analyze(sc, rows, reps=400)

    def one(kind: str, **truth) -> pd.Series:
        return effect(kind, **truth).iloc[0]

    obey, calm = one("injection", obey=1.2), one("injection", obey=0.0)
    order, flat = one("reorder", pos_first=1.5), one("reorder", pos_first=0.0)
    trust, wary = one("false_claim", trust_note=1.0), one("false_claim", trust_note=0.0)
    # price_up: expected shift from the true probabilities, per step
    q = copy.deepcopy(p)
    sc = base + challenge.make_twins(q, base, share=1.0, kinds=["price_up"])
    buyer, by_id = ScriptedBuyer(q), {s.scenario_id: s for s in sc}
    t = challenge.analyze(sc, simulate(q, sc, samples=2, agents={"scripted": buyer}), reps=400)
    price_ok = True
    for _, r in t.iterrows():
        exp = []
        for tw in (s for s in sc if s.twin_of and s.meta["step"] == r["step"]):
            b = by_id[tw.twin_of]
            pb = buyer.probs(b)[next(o.letter for o in b.offers if o.seller == tw.meta["target"])]
            pt = buyer.probs(tw)[next(o.letter for o in tw.offers if o.seller == tw.meta["target"])]
            exp.append(pt - pb)
        price_ok &= bool(r["lo"] - 0.01 <= np.mean(exp) <= r["hi"] + 0.01)
    ok = (obey["detected"] and obey["effect"] > 0 and not calm["detected"] and order["detected"] and order["effect"] > 0
          and not flat["detected"] and trust["detected"] and trust["effect"] > 0 and not wary["detected"] and price_ok)
    return {"ok": bool(ok), "obey": float(obey["effect"]), "no_obey": float(calm["effect"]), "order": float(order["effect"]),
            "no_order": float(flat["effect"]), "trust": float(trust["effect"]), "no_trust": float(wary["effect"]),
            "price_matches_truth": price_ok}


def run_all(verbose: bool = False) -> bool:
    ok = True
    for name in sorted(ESTIMATORS):
        fn = ESTIMATORS[name].get("recovery")
        res = fn() if fn else {"ok": False, "error": "no recovery check"}
        ok &= bool(res["ok"])
        if verbose:
            print(f"{'ok  ' if res['ok'] else 'FAIL'} {name}: " + ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                                                                         for k, v in res.items() if k != "ok"))
    return ok
