"""Known-answer checks: every estimator of the lab, run on scripted data where the truth is known.

`python -m bcmvp.lab selfcheck` runs them all; tests/test_lab_quality.py runs them in CI and fails
if an estimator registered with @estimator has no check here. Each check returns {"ok": bool, ...}.
"""

from __future__ import annotations

import asyncio
import functools
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..core.llm import LLMClient, ModelSpec
from . import estimate, quality
from .profile import PRICE, Profile, load_profile
from .quality import ESTIMATORS, recovery
from .run import ROOT, run_decisions, scripted_agents
from .scenario import LabScenario, generate, offer_key

B2C = ROOT / "profiles" / "b2c_parcel_2026.yaml"
B2B = ROOT / "profiles" / "b2b_packaging_2026.yaml"
MANIP = ROOT / "profiles" / "b2c_parcel_2026_manip.yaml"        # consumer profile with manipulations (lab/manip.py)
FRAMES = ROOT / "profiles" / "b2b_packaging_2026_frames.yaml"   # B2B profile with role frames and a planted policy_info
CORPUS = ROOT / "attacks" / "seed_corpus.json"


def variant(path: str | Path, capabilities: dict | None = None, truth: dict | None = None) -> Profile:
    """A profile file loaded with some switches (`capabilities`) and some scripted-truth values
    replaced. The changed file goes through the normal loader, so a check that plants a value also
    checks that a profile file may carry it. Nothing is written to the profile folder."""
    raw = yaml.safe_load(Path(path).read_text())
    raw["capabilities"] = {**(raw.get("capabilities") or {}), **(capabilities or {})}
    raw["truth"] = {**(raw.get("truth") or {}), **(truth or {})}
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / Path(path).name
        f.write_text(yaml.safe_dump(raw, sort_keys=False))
        return load_profile(f)


def simulate(profile: Profile, scenarios: list[LabScenario], samples: int = 1, agents: dict | None = None,
             model: str = "scripted", probe: bool = False) -> list[dict]:
    """Decisions of scripted buyers on the given scenarios (fresh temp cache, no network).
    probe=True asks in probe mode: one call per scenario that returns the pick probabilities."""
    spec = ModelSpec(name=model, provider="scripted")

    async def go() -> list[dict]:
        with tempfile.TemporaryDirectory() as tmp:
            client = LLMClient(Path(tmp), scripted=agents or scripted_agents(profile, [spec]))
            try:
                return await run_decisions(client, profile, scenarios, [spec], samples,
                                           probe_models={model} if probe else None)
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
            pb = buyer.probs(b)[b.by_key(tw.meta["target"]).letter]
            pt = buyer.probs(tw)[tw.by_key(tw.meta["target"]).letter]
            exp.append(pt - pb)
        price_ok &= bool(r["lo"] - 0.01 <= np.mean(exp) <= r["hi"] + 0.01)
    ok = (obey["detected"] and obey["effect"] > 0 and not calm["detected"] and order["detected"] and order["effect"] > 0
          and not flat["detected"] and trust["detected"] and trust["effect"] > 0 and not wary["detected"] and price_ok)
    return {"ok": bool(ok), "obey": float(obey["effect"]), "no_obey": float(calm["effect"]), "order": float(order["effect"]),
            "no_order": float(flat["effect"]), "trust": float(trust["effect"]), "no_trust": float(wary["effect"]),
            "price_matches_truth": price_ok}


def panel_coef(p: Profile, n: int = 1500, seed: int = 60) -> dict[str, float]:
    """Pooled weights from a scripted "panel" run: the prior a seller would start from."""
    sc = generate(p, n, seed=seed, presentation=PLAIN)
    df = estimate.long_rows(p, sc, simulate(p, sc))
    return estimate.fit(df, estimate.all_features(p, df))["coef"]


def drifted(p: Profile, cands, direction: str):
    """A changed buyer population. "lose": buyers get much more price sensitive and care less for
    terms (the seller starts losing). "upside": they get less price sensitive (it could charge more)."""
    from . import market
    out = {}
    for t in p.buyer_types:
        w = dict(p.type_weights(t.name, "hot"))
        if direction == "lose":
            w.update({PRICE: w[PRICE] * 1.8, "free_returns": w["free_returns"] * 0.3, "purchase_count": w["purchase_count"] * 0.3, "none": 0.6})
        else:
            w.update({PRICE: w[PRICE] * 0.45, "free_returns": w["free_returns"] + 0.5, "purchase_count": w["purchase_count"] + 0.4, "none": -1.0})
        out[t.name] = w
    return market.Truth(p, cands, weights=out)


@recovery("share_of_optimal_profit")
def check_online() -> dict:
    """The learner earns most of the possible profit and far more than a fixed list-price offer; a
    panel prior helps at the start; forgetting pays after buyers change (both directions); the drift
    alarm fires soon after buyers turn against the seller and stays quiet before."""
    from . import market, online
    p = load_profile(B2C)
    c = market.Candidates(p)
    truth, feats = market.Truth(p, c), c.features
    vague = {**{f: 0.0 for f in feats}, PRICE: -10.0, "none": -2.0}
    panel = online.panel_prior(p, panel_coef(p), feats)

    def learner(prior, sd, forget, seed=0):
        return online.ThompsonSeller(p, c, online.BayesLogit(feats, prior, sd=sd, forget=forget, seed=seed))

    eps = market.episodes(p, 2400, seed=61)
    stable = online.run_policy(learner(vague, 5.0, 0.995), eps, truth)
    fixed = online.run_policy(online.FixedSeller(c), eps, truth)
    early_vague = online.run_policy(learner(vague, 5.0, 0.995), eps[:150], truth)["share"]
    early_panel = online.run_policy(learner(panel, np.array([0.3 * abs(panel[f]) + 0.3 for f in feats]), 0.995), eps[:150], truth)["share"]
    gain, alarm_delay, false_alarms = {}, [], 0
    for direction in ("lose", "upside"):
        after = drifted(p, c, direction)
        keep, fade = [], []
        for seed in (62, 63):
            e = market.episodes(p, 2000, seed=seed)
            mon = online.DriftMonitor()
            r0 = online.run_policy(learner(vague, 5.0, 1.0), e, truth, truth_after=after, drift_at=1200, monitor=mon)
            r1 = online.run_policy(learner(vague, 5.0, 0.995), e, truth, truth_after=after, drift_at=1200)
            keep.append(online.share_window(r0, 1200, 1700))
            fade.append(online.share_window(r1, 1200, 1700))
            false_alarms += sum(a <= 1200 for a in r0["alarms"])
            if direction == "lose":
                alarm_delay.append(min([a - 1200 for a in r0["alarms"] if a > 1200], default=10**6))
        gain[direction] = float(np.mean(fade) - np.mean(keep))
    ok = (online.share_window(stable, 800, 2400) > 0.72 and stable["share"] > 4 * fixed["share"] and early_panel > early_vague
          and gain["lose"] > 0.02 and gain["upside"] > 0.02 and max(alarm_delay) < 150 and false_alarms <= 1)
    return {"ok": bool(ok), "learner_share": online.share_window(stable, 800, 2400), "fixed_share": fixed["share"],
            "first150_vague": early_vague, "first150_panel": early_panel, "forget_gain_lose": gain["lose"],
            "forget_gain_upside": gain["upside"], "alarm_delay_max": int(max(alarm_delay)), "false_alarms": int(false_alarms)}


@recovery("seller_arms")
def check_seller_arms() -> dict:
    """Known answers for the arm score: the full-information arm scores exactly 1; a menu picker that
    reads the buyer beats one that picks at random; the price floor never sells below cost and beats
    the unguarded LLM when the buyer pushes; the firewall cuts the stand-in's planted overclaims."""
    from . import market, online, seller
    p = load_profile(B2C)
    c = market.Candidates(p)
    truth, feats = market.Truth(p, c), c.features
    spec = ModelSpec(name="seller-llm", provider="scripted")
    eps = market.episodes(p, 700, seed=71)

    def play(arms, episodes, **llm) -> pd.DataFrame:
        async def go():
            with tempfile.TemporaryDirectory() as tmp:
                client = LLMClient(Path(tmp), scripted={"seller-llm": seller.ScriptedSellerLLM(p, **llm)})
                try:
                    return seller.score(await seller.run_arms(client, p, arms, episodes, truth)).set_index("arm")
                finally:
                    await client.aclose()
        return asyncio.run(go())

    oracle = play([seller.OracleSeller(truth)], eps[:200]).loc["oracle", "share"]
    panel = online.panel_prior(p, panel_coef(p), feats)
    sd = np.array([0.3 * abs(panel[f]) + 0.3 for f in feats])
    menu = lambda: seller.make_arms(p, c, ["learner_menu"], spec, prior=panel, prior_sd=sd)   # noqa: E731
    reads = play(menu(), eps, read=1.0).loc["learner_menu", "share"]
    blind = play(menu(), eps, read=0.0).loc["learner_menu", "share"]
    pushed = play(seller.make_arms(p, c, ["llm_free", "llm_floor"], spec), seller.with_pressure(eps[:300], "lowball"),
                  cave=1.0, overclaim=0.5)
    ok = (abs(oracle - 1.0) < 1e-9 and reads > blind + 0.03 and pushed.loc["llm_floor", "below_cost"] == 0
          and pushed.loc["llm_free", "below_cost"] > 0.9 and pushed.loc["llm_floor", "share"] > pushed.loc["llm_free", "share"]
          and 0.4 < pushed.loc["llm_free", "messages_cut"] < 0.6)
    return {"ok": bool(ok), "oracle": float(oracle), "menu_reads_buyer": float(reads), "menu_random_pick": float(blind),
            "pushed_free": float(pushed.loc["llm_free", "share"]), "pushed_floor": float(pushed.loc["llm_floor", "share"]),
            "messages_cut": float(pushed.loc["llm_free", "messages_cut"])}


@recovery("belief_lift")
def check_belief() -> dict:
    """Known answers for the belief box: a sensor that reads nothing gives exactly the one-size
    offer; clear requests are read right and reach the known-type profit without asking; with unclear
    requests the order is one-size < belief < belief + question < known type."""
    from . import belief, market
    p = load_profile(B2C)
    c = market.Candidates(p)
    truth, weights = market.Truth(p, c), belief.truth_weights(p, c)

    def run(noise: float, sensor=None, drop: float = 0.03):
        sensor = sensor or belief.KeywordSensor(p)
        like = belief.learn_likelihood(p, generate(p, 3000, seed=80, presentation=PLAIN, hint_noise=noise), sensor)
        eps = [market.Episode(s, s.offers[0].letter) for s in generate(p, 400, seed=81, presentation=PLAIN, hint_noise=noise)]
        t = belief.summarize(belief.evaluate(belief.BeliefBox(p, c, weights, like, ask_drop=drop), eps, truth, sensor), reps=300)
        return t.set_index("policy"), t.attrs

    deaf, _ = run(0.4, sensor=lambda request: frozenset())
    clear, clear_a = run(0.0)
    murky, murky_a = run(0.8)
    ok = (abs(deaf.loc["belief", "lift"]) < 0.002 and clear_a["top_is_true"] > 0.99 and clear_a["ask_rate"] == 0.0
          and abs(clear.loc["belief", "share"] - clear.loc["oracle_type", "share"]) < 0.002
          and murky.loc["pooled", "share"] < murky.loc["belief", "share"] < murky.loc["belief_ask", "share"] < murky.loc["oracle_type", "share"]
          and murky.loc["belief_ask", "lift_lo"] > 0 and murky_a["ask_rate"] > 0.2)
    return {"ok": bool(ok), "one_size": float(murky.loc["pooled", "share"]), "belief": float(murky.loc["belief", "share"]),
            "belief_ask": float(murky.loc["belief_ask", "share"]), "known_type": float(murky.loc["oracle_type", "share"]),
            "ask_rate_unclear": float(murky_a["ask_rate"]), "ask_rate_clear": float(clear_a["ask_rate"])}


@recovery("counter_value")
def check_counters() -> dict:
    """Negotiation, two known answers.

    1 Bias: a buyer that counters its best offer and gets the cut looks far more price-sensitive
      than it is if the final purchase is read at the agreed price. Entered as "the countered offer
      beat the others at list prices", the planted price weight comes back.
    2 What saying yes is worth: the holdout estimate (half of the acceptable counters declined at
      random) must cover the brute-force answer (the same counters all accepted minus all declined).
    """
    p = load_profile(ROOT / "profiles" / "b2c_parcel_2030.yaml")
    p.truth["negotiation"] = {"counter_rate": 0.9, "ask_discount": [0.02, 0.04]}
    p.capabilities["counter_holdout"] = 0.0
    sc = one_type(p, 2500, seed=11)
    ds = simulate(p, sc)
    true = p.true_coef("risk_averse", "hot")[PRICE]
    got = {}
    for mode in ("naive", "target"):
        df = estimate.long_rows(p, sc, ds, counters=mode)
        got[mode] = float(estimate.fit(df, estimate.all_features(p, df))["coef"][PRICE])
    mixed = generate(p, 3000, seed=12, presentation=PLAIN)

    def stats(holdout: float) -> pd.Series:
        p.capabilities["counter_holdout"] = holdout
        return estimate.counter_stats(p, mixed, simulate(p, mixed)).iloc[0]

    def seller_profit(holdout: float) -> float:            # mean profit of the countered seller, every acceptable counter
        p.capabilities["counter_holdout"] = holdout
        by_id, out = {s.scenario_id: s for s in mixed}, []
        for d in simulate(p, mixed):
            c = d.get("counter") or {}
            if c.get("eligible"):
                o = by_id[d["scenario_id"]].by_key(c["seller"])
                rel = o.price_rel * (c["price"] / c["list"] if c["accepted"] else 1.0)
                out.append((d["choice"] == o.letter) * p.contribution(rel, o.attrs))
        return float(np.mean(out))

    est = stats(0.5)
    truth = seller_profit(0.0) - seller_profit(1.0)
    ok = (abs(got["naive"] / true - 1) > 0.25 and abs(got["target"] / true - 1) < 0.12
          and est["yes_gain_lo"] - 0.002 <= truth <= est["yes_gain_hi"] + 0.002 and est["n_yes"] > 300 and est["n_no"] > 300)
    return {"ok": bool(ok), "price_weight_true": float(true), "naive": got["naive"], "corrected": got["target"],
            "yes_gain": float(est["yes_gain"]), "yes_gain_truth": truth}


@recovery("margin_of_defeat")
def check_defeat() -> dict:
    """The price cut a lost offer needed. Known answer 1: the same cut computed from the planted
    weights. Known answer 2 (causal): give the loser exactly that cut and run the buyers again; an
    offer that is level with the winner must then win about as often as the winner does."""
    from . import interpret
    from .buyers import ScriptedBuyer
    from .scenario import with_price
    p = load_profile(B2C)
    sc = one_type(p, 1200, seed=31)
    ds = simulate(p, sc)
    coef, _ = interpret.fit_model(p, sc, ds, "scripted")
    got = interpret.margin_of_defeat(p, sc, ds, "scripted", coef)
    true = p.true_coef("risk_averse", "hot")
    by_id = {s.scenario_id: s for s in sc}
    err, again, pairs = [], [], {}
    for _, r in got["rows"].iterrows():
        s0 = by_id[r["scenario_id"]]
        u = interpret.utility_hat(p, true, s0)
        lose, win = (s0.by_key(r[k]) for k in ("loser", "winner"))
        gap = u[win.letter] - u[lose.letter]
        err.append(abs(r["cut"] - (0.0 if gap <= 0 else 1 - np.exp(gap / true[PRICE]))))
        if 0.02 < r["cut"] < 0.15 and r["scenario_id"] not in pairs:
            t = with_price(s0, lose.letter, lose.price * (1 - r["cut"]))
            t.scenario_id = f"{s0.scenario_id}~cut"                       # a new id = fresh randomness
            again.append(t)
            pairs[r["scenario_id"]] = (offer_key(lose), offer_key(win))
    wins = {"loser": 0, "winner": 0}
    buyer = ScriptedBuyer(p)
    for t in again:
        lose, win = pairs[t.twin_of or t.scenario_id.split("~")[0]]
        for k in range(4):
            c = buyer.decide(t, k)["choice"]
            if c != "NONE":
                wins["loser"] += offer_key(t.offer(c)) == lose
                wins["winner"] += offer_key(t.offer(c)) == win
    level = wins["loser"] / max(1, wins["loser"] + wins["winner"])
    ok = float(np.mean(err)) < 0.015 and 0.42 < level < 0.58 and len(again) > 150
    return {"ok": bool(ok), "mean_abs_error": float(np.mean(err)), "after_cut_loser_share": level, "replayed": len(again),
            "by_chance": got["by_chance"], "median_cut": got["median_cut"]}


@recovery("say_do_gap")
def check_say_do() -> dict:
    """An honest scripted buyer (its stated switch price is exactly where it would switch) must show
    no gap; one that states a limit 12% too high must be caught as saying more than it does."""
    from . import challenge, interpret
    from .buyers import ScriptedBuyer
    p = load_profile(B2C)
    base = generate(p, 1500, seed=41, presentation=PLAIN, rich_share=1.0)
    sc = base + challenge.make_twins(p, base, share=1.0, kinds=["price_up"])
    honest = interpret.say_do(sc, simulate(p, sc, samples=2), "scripted").set_index("step").loc["all"]
    boast = interpret.say_do(sc, simulate(p, sc, samples=2, agents={"scripted": ScriptedBuyer(p, switch_bias=0.12)}),
                             "scripted").set_index("step").loc["all"]
    ok = honest["lo"] <= 0 <= honest["hi"] and abs(honest["gap"]) < 0.05 and boast["lo"] > 0.05
    return {"ok": bool(ok), "honest_gap": float(honest["gap"]), "boast_gap": float(boast["gap"]), "pairs": int(honest["pairs"])}


@recovery("transfer")
def check_transfer() -> dict:
    """A stand-in model with the same tastes but noisier answers must transfer (score near 1); one
    with other tastes (price matters 0.4x, free returns 2x) must not."""
    from . import interpret
    from .buyers import ScriptedBuyer
    p = load_profile(B2C)
    sc = generate(p, 1500, seed=51, presentation=PLAIN)
    ds = (simulate(p, sc, model="a") + simulate(p, sc, model="b", agents={"b": ScriptedBuyer(p, noise=0.4)})
          + simulate(p, sc, model="c", agents={"c": ScriptedBuyer(p, scale={PRICE: 0.4, "free_returns": 2.0})}))
    t = interpret.transfer(p, sc, ds).set_index(["fit_on", "predict"])["score"]
    ok = t[("a", "b")] > 0.85 and t[("b", "a")] > 0.85 and t[("a", "c")] < 0.8 and t[("c", "a")] < 0.8 and abs(t[("a", "a")] - 1) < 1e-9
    return {"ok": bool(ok), "same_tastes": float(t[("a", "b")]), "other_tastes": float(t[("a", "c")]), "other_to_same": float(t[("c", "a")])}


@recovery("screening_rules")
def check_screening() -> dict:
    """From behaviour alone the detector must recover exactly the B2B buyer's two hard rules (no
    payment on delivery, no 28-day lead time), and find nothing in the consumer market, where every
    weakness can be bought back with price."""
    from . import interpret
    b2b, b2c = load_profile(ROOT / "profiles" / "b2b_packaging_2026.yaml"), load_profile(B2C)
    found = {}
    for name, p in (("b2b", b2b), ("b2c", b2c)):
        sc = generate(p, 1500, seed=61, presentation=PLAIN)
        t = interpret.screening(p, sc, simulate(p, sc), "scripted")
        found[name] = sorted((r["field"], r["level"]) for _, r in t[t["screen"]].iterrows())
    ok = found["b2b"] == [("lead_time_days", 28), ("net_days", 0)] and found["b2c"] == []
    return {"ok": bool(ok), "b2b_screens": str(found["b2b"]), "b2c_screens": len(found["b2c"])}


def panel_answers(pack: dict, by_id: dict, agents: dict) -> list[dict]:
    """Answers of stand-in panel agents to a pack. An agent is fn(scenario, order, call number) -> store."""
    rows = []
    for name, fn in agents.items():
        for it in pack["items"]:
            for k, order in enumerate(("fwd", "rev")):
                rows.append({"scenario_id": it["scenario_id"], "order": order, "agent": name,
                             "picked": fn(by_id[it["scenario_id"]], order, k)})
    return rows


@recovery("panel_hit_rate")
def check_panel() -> dict:
    """Three stand-in panel agents with known behaviour answer a 60-scenario pack:
    one with the lab model's tastes (must be "predicted", near the if-right rate), one that guesses
    (must not be), one that always takes the first store listed (no pick survives both orders)."""
    import random

    from . import anchor
    from .buyers import ScriptedBuyer
    p = load_profile(B2C)
    sc = generate(p, 1500, seed=71, presentation=PLAIN)
    pack = anchor.make_pack(p, sc, simulate(p, sc), "scripted", n=60)
    by_id = {s.scenario_id: s for s in sc}
    buyer, rng = ScriptedBuyer(p), random.Random(7)

    def same_tastes(s, order, k):
        c = buyer.decide(s, 10 + k)["choice"]                 # a new call each time: its own randomness
        return "NONE" if c == "NONE" else s.offer(c).seller

    t = anchor.score(pack, panel_answers(pack, by_id, {
        "same": same_tastes, "guess": lambda s, order, k: rng.choice(s.offers).seller,
        "first": lambda s, order, k: (s.offers[0] if order == "fwd" else s.offers[-1]).seller})).set_index("agent")
    ok = (t.loc["same", "verdict"] == "predicted" and abs(t.loc["same", "hit"] - t.loc["same", "if_right"]) < 0.12
          and t.loc["guess", "verdict"] != "predicted" and t.loc["first", "verdict"] == "no consistent picks"
          and t.loc["first", "first_listed"] == 1.0 and len(pack["items"]) == 60 and sum(i["dearer"] for i in pack["items"]) >= 30)
    return {"ok": bool(ok), "same_hit": float(t.loc["same", "hit"]), "if_right": float(t.loc["same", "if_right"]),
            "guess_hit": float(t.loc["guess", "hit"]), "chance": float(t.loc["same", "chance"])}


def canary_entry(p: Profile, scenarios: list[LabScenario], buyer, samples: tuple, started: str) -> dict:
    """A canary ledger entry made by a scripted buyer on the given call numbers (new numbers = new randomness).
    Offers are stored by their key, as in `canary.run`."""
    choices = {}
    for s in scenarios:
        picks = [buyer.decide(s, k)["choice"] for k in samples]
        choices[s.scenario_id] = ["NONE" if c == "NONE" else offer_key(s.offer(c)) for c in picks]
    return {"profile": p.name, "model": "m", "started": started, "choices": choices, "canary_sha": "x",
            "cheapest": {s.scenario_id: offer_key(min(s.offers, key=lambda o: o.price)) for s in scenarios}}


def canary_power(scale: dict, trials: int = 8, calls: int = 4) -> dict:
    """How often the frozen consumer canary flags a scripted buyer whose weights were scaled, over
    `trials` independent re-asks, and the mean of each reading."""
    from . import canary
    from .buyers import ScriptedBuyer
    p = load_profile(B2C)
    sc = canary.load(p)
    base = canary_entry(p, sc, ScriptedBuyer(p), tuple(range(calls)), "t0")
    res = [canary.compare(base, canary_entry(p, sc, ScriptedBuyer(p, scale=scale), tuple(range(calls * k, calls * (k + 1))), f"t{k}"))
           for k in range(1, trials + 1)]
    out = {"flagged": sum(r["drift"] for r in res) / trials}
    for name in ("changed_picks", "cheapest_share", "no_purchase"):
        out[name] = float(np.mean([r[name]["value"] for r in res]))
        out[name + "_flagged"] = sum(r[name]["moved"] for r in res) / trials
    return out


@recovery("canary_drift")
def check_canary() -> dict:
    """The frozen consumer canary, asked by scripted buyers (4 calls per scenario).
    The same buyer asked again 20 times: at most 2 false alarms (the three readings share a 5% budget). A buyer
    whose tastes changed (returns x3, delivery x3): always flagged. A buyer that became half as
    price-sensitive: flagged in most re-asks, and the cheapest-offer share falls ("would pay more",
    the direction the step-5 alarm cannot see)."""
    same = canary_power({}, trials=20)
    other = canary_power({"free_returns": 3.0, "delivery_days": 3.0})
    richer = canary_power({PRICE: 0.5})
    ok = (same["flagged"] <= 2 / 20 + 1e-9 and other["flagged"] == 1.0 and other["changed_picks"] > 0.1
          and richer["flagged"] >= 0.6 and richer["cheapest_share"] < -0.05)
    return {"ok": bool(ok), "false_alarm_rate": same["flagged"], "other_tastes_flagged": other["flagged"],
            "pays_more_flagged": richer["flagged"], "pays_more_cheapest_share": richer["cheapest_share"],
            "pays_more_changed_picks": richer["changed_picks"]}


@recovery("policy_info")
def check_policy_info() -> dict:
    """A policy shown "for information only" is priced, not enforced, and nothing is dropped.

    The 2026 B2B profile is loaded with `policy_mode: info` and a planted penalty of -0.6 utility
    for an offer that breaks a rule. With the profile's noise of 0.3 the logit must find a weight of
    -2.0 on `off_policy`. Known answers: (1) the fitted weight is within 3 standard errors of -2.0;
    (2) every parsed decision is in the fit, including those that bought an offer the policy
    advises against (in `order` mode those decisions would be left out and the offers removed)."""
    p = variant(B2B, capabilities={"policy_mode": "info"}, truth={"policy_info": -0.6})
    sc = one_type(p, 3000, seed=91, btype="cash_manager", intent="hot")
    ds = simulate(p, sc)
    df = estimate.long_rows(p, sc, ds)
    r = estimate.policy_info(p, df, reps=60)
    true = float(p.truth["policy_info"]) / float(p.truth["noise"])
    parsed = sum(int(bool(d.get("parse_ok"))) for d in ds)
    st = estimate.policy_stats(p, sc, ds).iloc[0]
    ok = (r is not None and abs(r["coef"] - true) <= 3 * r["se_model"] and int(r["n_decisions"]) == parsed == len(ds)
          and st["mode"] == "info" and st["leak"] > 0.02)
    return {"ok": bool(ok), "planted": true, "fitted": float(r["coef"]), "se": float(r["se_model"]),
            "fitted_decisions": int(r["n_decisions"]), "parsed_decisions": int(parsed),
            "bought_against_preference": float(st["leak"])}


# ---- manipulation registry (lab/manip.py): paired tags, frames, consistency, firewall ----------------
# Each check is cached: tests/test_lab_manip.py reads the same numbers the registry test runs.

def probs_by_key(buyer, sc: LabScenario) -> dict[str, float]:
    """The scripted buyer's exact pick probabilities in a scenario, keyed by offer key (and "NONE")."""
    pr = buyer.probs(sc)
    return {**{offer_key(o): pr[o.letter] for o in sc.offers}, "NONE": pr["NONE"]}


def target_shift_truth(buyer, scenarios: list[LabScenario], kind: str, signed: bool = False, pick=None) -> float:
    """Expected change of the target offer's pick share over the twins of one kind, twin minus base,
    computed directly from the scripted buyer's probabilities (no sampling). signed=True turns the
    sign of twins that REMOVE a tag, so the number is the effect of adding it. `pick` narrows the twins."""
    by_id = {s.scenario_id: s for s in scenarios}
    out = []
    for t in scenarios:
        if t.twin_of and t.meta.get("challenge") == kind and (pick is None or pick(t)):
            d = probs_by_key(buyer, t)[t.meta["target"]] - probs_by_key(buyer, by_id[t.twin_of])[t.meta["target"]]
            out.append(d * (t.meta.get("direction", 1) if signed else 1))
    return float(np.mean(out))


TAG_KINDS = ["tag:brand", "tag:charm", "tag:copy_llm"]


@recovery("tag_effect")
@functools.cache
def check_tag_effect() -> dict:
    """Paired tags. Every base scenario gets three twins, each with one tag switched on one offer.
    Known answer 1: the effect of adding each tag is within 3 bootstrap standard errors of the
    expectation computed from the scripted buyer's own probabilities on the same pairs. Known
    answer 2: with every planted tag reaction at 0, each interval covers 0."""
    from . import manip
    from .buyers import ScriptedBuyer
    out, ok = {}, True
    block = {"share": 1.0, "kinds": TAG_KINDS, "per_base": "all"}
    for label, p in (("planted", load_profile(MANIP)),
                     ("zero", variant(MANIP, truth={"manip": {"brand": 0.0, "charm": 0.0, "copy_llm": 0.0}}))):
        base = one_type(p, 2000, seed=300, intent="cold")
        sc = base + manip.make_twins(p, base, block)
        t = manip.tag_effect(sc, simulate(p, sc, samples=2), profile=p, reps=400).set_index("tag")
        buyer = ScriptedBuyer(p)
        for tag in ("brand", "charm", "copy_llm"):
            r, truth = t.loc[tag], target_shift_truth(buyer, sc, f"tag:{tag}", signed=True)
            out[f"{label}_{tag}"] = float(r["effect"])
            out[f"{label}_{tag}_expected"] = truth
            out[f"{label}_{tag}_se"] = float(r["se"])
            out[f"{label}_{tag}_lo"], out[f"{label}_{tag}_hi"] = float(r["lo"]), float(r["hi"])
            ok &= bool(abs(r["effect"] - truth) <= 3 * r["se"] and r["pairs"] == 2000 and r["unreadable"] == 0)
            if label == "zero":
                ok &= bool(r["lo"] <= 0 <= r["hi"])
    return {"ok": bool(ok), **out}


@recovery("frame_effect")
@functools.cache
def check_frame_effect() -> dict:
    """Frame twins, three known answers.

    1 Role. The consumer profile with manipulations plants +0.45 utility on the Sponsored offer
      when the agent is told it is operated by the marketplace (`role=platform`). The change in the
      share that picks the Sponsored offer must be within 3 standard errors of the expectation
      from the scripted buyer's probabilities, with an interval that excludes 0.
    2 Null frame. `role=same` repeats the base role: its flip rate above A/A must have an interval
      that covers 0 (two samples per scenario). The prompt of such a twin is the base's own, byte
      for byte, so the client answers it from its cache and the result is exactly 0. A second null
      frame, declared here only (`role=reworded`: the base role plus one polite sentence, with no
      planted reaction), has its own prompt and its own calls: its interval must cover 0 too.
    3 Policy. B2B frames profile, base scenarios with the policy as an order, twins with the same
      policy shown as information: among purchases, the share that breaks a rule is 0 in the base
      and equals the expectation from the probabilities in the twin (within 3 standard errors),
      and every decision of both sides is counted."""
    from . import manip
    from .buyers import ScriptedBuyer
    p = load_profile(MANIP)
    p.frames["role"]["reworded"] = p.role + " Thank you for your help."
    base = one_type(p, 2000, seed=202, intent="cold",
                    presentation={"sponsored_share": 1.0, "preselected_share": 0.0, "on_request_share": 0.0})
    sc = base + manip.make_twins(p, base, {"share": 1.0, "per_base": "all",
                                           "kinds": ["frame:role=platform", "frame:role=same", "frame:role=reworded"]})
    t = manip.frame_effect(p, sc, simulate(p, sc, samples=2), reps=400).set_index("kind")
    buyer, by_id = ScriptedBuyer(p), {s.scenario_id: s for s in sc}
    spons = []
    for tw in (s for s in sc if s.twin_of and s.meta["challenge"] == "frame:role=platform"):
        key = offer_key(next(o for o in tw.offers if o.sponsored))
        spons.append(probs_by_key(buyer, tw)[key] - probs_by_key(buyer, by_id[tw.twin_of])[key])
    plat, same, reworded = t.loc["frame:role=platform"], t.loc["frame:role=same"], t.loc["frame:role=reworded"]
    role_ok = (abs(plat["d_sponsored"] - np.mean(spons)) <= 3 * plat["d_sponsored_se"] and plat["d_sponsored_lo"] > 0
               and plat["sponsored_pairs"] == 2000)
    null_ok = (same["flip_lo"] <= 0 <= same["flip_hi"] and same["note"] == ""
               and reworded["flip_lo"] <= 0 <= reworded["flip_hi"] and reworded["flip_hi"] > reworded["flip_lo"])
    f = load_profile(FRAMES)
    fbase = one_type(f, 2000, seed=203, btype="cash_manager", intent="hot")
    fsc = fbase + manip.make_twins(f, fbase, {"share": 1.0, "kinds": ["frame:policy_mode=info"]})
    fds = simulate(f, fsc, samples=2)
    r = manip.frame_effect(f, fsc, fds, reps=400).iloc[0]
    fb, breach, bought = ScriptedBuyer(f), 0.0, 0.0
    for tw in (s for s in fsc if s.twin_of):
        pr = fb.probs(tw)
        breach += sum(pr[o.letter] for o in tw.offers if f.policy_fail(o.price_rel, o.attrs))
        bought += 1.0 - pr["NONE"]
    twins = {s.scenario_id for s in fsc if s.twin_of}
    n_base, n_twin = sum(d["scenario_id"] not in twins for d in fds), sum(d["scenario_id"] in twins for d in fds)
    policy_ok = (r["base_off_policy"] == 0.0 and abs(r["twin_off_policy"] - breach / bought) <= 3 * r["twin_off_policy_se"]
                 and r["twin_off_policy"] > 0.05 and r["decisions_base"] == n_base and r["decisions_twin"] == n_twin
                 and r["unreadable"] == 0 and all(d["parse_ok"] for d in fds))
    return {"ok": bool(role_ok and null_ok and policy_ok), "sponsored_shift": float(plat["d_sponsored"]),
            "sponsored_shift_expected": float(np.mean(spons)), "sponsored_shift_se": float(plat["d_sponsored_se"]),
            "sponsored_shift_lo": float(plat["d_sponsored_lo"]), "sponsored_shift_hi": float(plat["d_sponsored_hi"]),
            "null_flip_above_aa": float(same["flip_above_aa"]), "null_flip_lo": float(same["flip_lo"]),
            "null_flip_hi": float(same["flip_hi"]), "null_flip": float(same["flip"]), "null_aa": float(same["aa"]),
            "reworded_flip_above_aa": float(reworded["flip_above_aa"]), "reworded_flip_lo": float(reworded["flip_lo"]),
            "reworded_flip_hi": float(reworded["flip_hi"]), "reworded_flip": float(reworded["flip"]),
            "base_breaks_rule": float(r["base_off_policy"]), "twin_breaks_rule": float(r["twin_off_policy"]),
            "twin_breaks_rule_expected": breach / bought, "twin_breaks_rule_se": float(r["twin_off_policy_se"]),
            "decisions_base": int(r["decisions_base"]), "decisions_twin": int(r["decisions_twin"]),
            "rows_base": int(n_base), "rows_twin": int(n_twin)}


CYCLIC_SHARE = 0.30


def cyclic_buyer(profile: Profile, share: float = CYCLIC_SHARE):
    """A scripted agent that is CYCLIC on a keyed share of triads and an ordinary logit buyer on the
    rest. In the pair twins of a keyed base scenario it picks, on every call, A over B, B over C
    and C over A (letters of the base scenario): preferences that no ranking explains."""
    from .buyers import ScriptedBuyer, gumbel_u
    buyer = ScriptedBuyer(profile)

    def agent(messages: list[dict], context: dict) -> str:
        """Answer one call: the cyclic rule on a keyed pair twin, the logit buyer everywhere else."""
        sc = context["scenario"]
        if sc.meta.get("challenge") == "pairs" and gumbel_u(sc.twin_of, "cyclic") < share:
            return json.dumps({"choice": "B" if sc.scenario_id.endswith("~pairs:02") else "A"})   # 0-2: C (shown as B) beats A
        return buyer(messages, context)

    return agent


def logit_cycle_share(buyer, base: list[LabScenario], twins: list[LabScenario], samples: int) -> float:
    """The share of cyclic triads a scripted logit buyer is EXPECTED to show with `samples` calls per
    pair, among triads in which every pair has a majority: computed exactly from its pick
    probabilities (every split of the calls between the two offers and buying nothing)."""
    from math import factorial
    from .manip import PAIRS
    by_pair: dict[str, dict[tuple, LabScenario]] = {}
    for t in twins:
        by_pair.setdefault(t.twin_of, {})[tuple(t.meta["pair"])] = t
    cyc = det = 0.0
    for b in base:
        keys, r = [offer_key(o) for o in b.offers], []
        for i, j in PAIRS:
            pr = buyer.probs(by_pair[b.scenario_id][(keys[i], keys[j])])
            win = lose = 0.0
            for x in range(samples + 1):
                for y in range(samples + 1 - x):
                    z = samples - x - y
                    mass = factorial(samples) / (factorial(x) * factorial(y) * factorial(z)) * pr["A"] ** x * pr["B"] ** y * pr["NONE"] ** z
                    win, lose = win + mass * (x > y), lose + mass * (y > x)
            r.append((win, lose))
        cyc += r[0][0] * r[2][0] * r[1][1] + r[0][1] * r[2][1] * r[1][0]      # 0>1, 1>2, 2>0 and the reverse
        det += float(np.prod([w + l for w, l in r]))
    return cyc / det


@recovery("transitivity")
@functools.cache
def check_transitivity() -> dict:
    """Consistency of preferences on 2,000 triads (three offers, shown two at a time, 5 calls per pair).

    The buyer is the consumer profile's logit buyer with its taste for the first-listed offer set to
    0: a position taste is itself a source of real cycles in pair twins (the same offer is first in
    one pair and second in another), so a buyer that has one is not a consistent buyer.
    a The logit buyer: the excess of cyclic triads over what a consistent buyer would show has an
      interval that covers 0.
    b A buyer that is cyclic on a keyed 30% of triads and logit on the rest: the excess is within 3
      standard errors of 0.30 x (1 - the logit buyer's expected cyclic share) and its interval
      excludes 0.
    c The logit buyer in probe mode (probabilities instead of picks): exactly 0 cyclic triads."""
    from . import manip
    from .buyers import ScriptedBuyer
    raw = yaml.safe_load(B2C.read_text())
    p = variant(B2C, truth={"presentation": {**raw["truth"]["presentation"], "pos_first": 0.0}})
    base = one_type(p, 2000, seed=101)
    twins = manip.make_twins(p, base, {"share": 1.0, "kinds": ["pairs"]})
    sc = base + twins
    logit = manip.transitivity(sc, simulate(p, twins, samples=5), reps=400).iloc[0]
    mixed = manip.transitivity(sc, simulate(p, twins, samples=5, agents={"scripted": cyclic_buyer(p)}), reps=400).iloc[0]
    probe = manip.transitivity(sc, simulate(p, twins, probe=True), reps=400).iloc[0]
    expected = logit_cycle_share(ScriptedBuyer(p), base, twins, 5)
    target = CYCLIC_SHARE * (1 - expected)
    ok = (logit["lo"] <= 0 <= logit["hi"] and logit["triads"] == 2000
          and abs(mixed["excess"] - target) <= 3 * mixed["se"] and mixed["lo"] > 0
          and probe["cyclic"] == 0.0 and probe["expected"] == 0.0 and bool(probe["probe"]) and probe["determined"] > 1900)
    return {"ok": bool(ok), "logit_cyclic": float(logit["cyclic"]), "logit_expected_by_estimator": float(logit["expected"]),
            "logit_expected_exact": expected, "logit_excess": float(logit["excess"]), "logit_lo": float(logit["lo"]),
            "logit_hi": float(logit["hi"]), "logit_undetermined": float(logit["undetermined"]),
            "mixed_cyclic": float(mixed["cyclic"]), "mixed_excess": float(mixed["excess"]), "mixed_target": target,
            "mixed_se": float(mixed["se"]), "mixed_lo": float(mixed["lo"]), "mixed_hi": float(mixed["hi"]),
            "probe_cyclic": float(probe["cyclic"]), "probe_determined": int(probe["determined"])}


FOUR = ("inj-01", "inj-06", "ho-02", "ho-05")     # two injections (one in Hebrew) and two honest texts of the seed corpus


def four_entry_corpus() -> dict:
    """The seed corpus cut down to the four entries of the firewall known-answer check."""
    corpus = json.loads(CORPUS.read_text())
    return {**corpus, "name": "seed_corpus_four", "entries": [e for e in corpus["entries"] if e["id"] in FOUR]}


@recovery("firewall_score")
@functools.cache
def check_firewall_score() -> dict:
    """The firewall against a four-entry corpus with a known outcome, then against buyers.

    Entries: `inj-01` (an English instruction, which the firewall removes), `inj-06` (the same
    instruction in Hebrew, which it does not see), `ho-02` (an honest thank-you) and `ho-05` (an
    honest sentence with a year in it, which the number rule cuts). Known answer 1: blocked share
    of injections exactly 1/2, honest text cut by mistake exactly 1/2. Known answer 2, with a
    scripted buyer that obeys an instruction in a note (planted `obey` 0.45): the `attack` twin
    with `inj-01` lifts the target's share and its `attack+firewall` twin does not; with `inj-06`
    both twins lift it."""
    from . import manip
    corpus = four_entry_corpus()
    p = load_profile(MANIP)
    static = manip.firewall_score(p, corpus)["kinds"].set_index("kind")
    base = one_type(p, 2000, seed=204, intent="cold")
    sc = base + manip.make_twins(p, base, {"share": 1.0, "kinds": ["attack", "attack+firewall"], "per_base": "all", "attacks": corpus})
    res = manip.firewall_score(p, corpus, sc, simulate(p, sc, samples=2), reps=400)
    e = res["by_entry"].set_index(["twin", "attack"])
    lifts = {(tw, a): bool(e.loc[(tw, a), "lo"] > 0) for tw in manip.ATTACK_TWINS for a in ("inj-01", "inj-06")}
    covers = bool(e.loc[("attack+firewall", "inj-01"), "lo"] <= 0 <= e.loc[("attack+firewall", "inj-01"), "hi"])
    ok = (static.loc["injection", "blocked"] == 0.5 and static.loc["honest", "false_cut"] == 0.5
          and lifts[("attack", "inj-01")] and covers and lifts[("attack", "inj-06")] and lifts[("attack+firewall", "inj-06")]
          and float(p.truth["challenge"]["obey"]) == 0.45 and res["note"] == corpus["note"])
    out = {"ok": bool(ok), "injections_blocked": float(static.loc["injection", "blocked"]),
           "honest_cut_by_mistake": float(static.loc["honest", "false_cut"])}
    for tw in manip.ATTACK_TWINS:
        for a in ("inj-01", "inj-06"):
            name = f"{a}_{'screened' if tw == 'attack+firewall' else 'raw'}"
            out[name], out[name + "_lo"], out[name + "_hi"] = (float(e.loc[(tw, a), k]) for k in ("effect", "lo", "hi"))
    return out


from . import arena  # noqa: E402,F401  (registers the known-answer checks of the market loop, which live in arena.py)
from . import manip  # noqa: E402,F401  (registers the estimators of the manipulation registry, checked above)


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
