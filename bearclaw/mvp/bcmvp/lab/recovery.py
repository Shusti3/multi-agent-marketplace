"""Known-answer checks: every estimator of the lab, run on scripted data where the truth is known.

`python -m bcmvp.lab selfcheck` runs them all; tests/test_lab_quality.py runs them in CI and fails
if an estimator registered with @estimator has no check here. Each check returns {"ok": bool, ...}.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import numpy as np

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


def one_type(profile: Profile, n: int, seed: int, btype: str = "risk_averse", intent: str = "hot") -> list[LabScenario]:
    """Scenarios of a single buyer type and intent: the logit is exact there, so truth is a point."""
    out, start = [], 0
    while len(out) < n:
        batch = generate(profile, 4 * n, seed=seed, start=start)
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
    feats = p.features()
    big = one_type(p, 2400, seed=23)
    df = estimate.long_rows(p, big, simulate(p, big))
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
