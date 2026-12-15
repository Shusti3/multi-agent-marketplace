"""Measurement quality: is a number from the lab real, or noise?

Four guards, used by every later step:

1. A/A noise floor. Run the same thing twice and measure how much the answer moves on its own.
   - `aa_agreement`: with samples >= 2, how often two calls on the SAME prompt give the same choice.
     Its complement (the A/A flip rate) is the baseline every "this change flipped the choice"
     claim must beat (step 4).
   - `noise_floor`: split the scenarios into two random halves many times and record how far apart
     the two halves' price equivalents land. A difference between two real conditions of that size
     (text vs fields, model vs model, market vs market) is inside the noise.
2. One primary metric per module, declared in the config BEFORE the run and written to the manifest.
   Everything else is secondary and reported with Holm-adjusted p-values (`secondary`).
3. A recovery test for every estimator: `@estimator` registers it, `@recovery` registers a check that
   runs it on scripted data with a known answer. A test fails if an estimator has no check.
4. A cumulative run ledger (ledger.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..analysis import clogit
from ..analysis.twins import holm
from .profile import PRICE, Profile

# ---- registry: estimators and their recovery checks -------------------------------------------

ESTIMATORS: dict[str, dict] = {}


def estimator(name: str) -> Callable:
    """Mark a function as an estimator: a number the lab reports. It must get a @recovery check."""
    def wrap(fn: Callable) -> Callable:
        ESTIMATORS.setdefault(name, {})["fn"] = fn
        return fn
    return wrap


def recovery(name: str) -> Callable:
    """Register the known-answer check of an estimator. The check returns {"ok": bool, ...detail}."""
    def wrap(fn: Callable) -> Callable:
        ESTIMATORS.setdefault(name, {})["recovery"] = fn
        return fn
    return wrap


ESTIMATORS.setdefault("probe_probabilities", {})["fn"] = "run.probe_probs"   # lives in run.py (no import cycle)


def missing_recovery() -> list[str]:
    return sorted(k for k, v in ESTIMATORS.items() if "fn" in v and "recovery" not in v)


# ---- 1. A/A ------------------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a share k/n (behaves at 0 and 1, unlike the plain +-)."""
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, mid - half), min(1.0, mid + half))


def aa_pairs(decisions: list[dict], a: int = 0, b: int = 1) -> pd.DataFrame:
    """One row per (model, scenario) with the choices of samples a and b (both parsed)."""
    d = pd.DataFrame(decisions)
    d = d[(d["parse_ok"] == 1) & d["sample"].isin([a, b])]
    w = d.pivot_table(index=["model", "scenario_id"], columns="sample", values="choice", aggfunc="first").dropna()
    return w.rename(columns={a: "a", b: "b"}).reset_index()


@estimator("aa_flip_rate")
def aa_agreement(decisions: list[dict]) -> pd.DataFrame:
    """Per model: share of scenarios where two calls on the same prompt disagree (A/A flip rate)."""
    rows = []
    for model, g in aa_pairs(decisions).groupby("model"):
        n, k = len(g), int((g["a"] != g["b"]).sum())
        lo, hi = wilson(k, n)
        rows.append({"model": model, "pairs": n, "flip_rate": k / n, "flip_lo": lo, "flip_hi": hi})
    return pd.DataFrame(rows)


@estimator("noise_floor")
def noise_floor(df: pd.DataFrame, features: list[str], reps: int = 100, seed: int = 0, q: float = 0.95) -> pd.Series:
    """Per feature: the q-quantile of |price equivalent in half A - in half A'| over random splits.

    Both halves come from the same data, so the true difference is zero: whatever shows up is noise.
    Read it as "two conditions with half the scenarios each differ by less than this by chance alone
    in q of cases". Units: price-equivalent points (0.02 = 2% of price).
    """
    rng = np.random.default_rng(seed)
    d = df[df["parse_ok"] == 1] if "parse_ok" in df else df
    scen = d["scenario_id"].unique()
    diffs = []
    for _ in range(reps):
        half = set(rng.permutation(scen)[: len(scen) // 2])
        in_a = d["scenario_id"].isin(half)
        pe = [clogit.price_equivalents(clogit.fit(part, features)["coef"]) for part in (d[in_a], d[~in_a])]
        diffs.append({f: abs(pe[0].get(f, np.nan) - pe[1].get(f, np.nan)) for f in features if f != PRICE})
    return pd.DataFrame(diffs).quantile(q).rename("noise_floor")


# ---- 2. primary and secondary metrics ----------------------------------------------------------

@dataclass(frozen=True)
class Metric:
    module: str
    name: str
    definition: str
    better: str            # higher | lower | none (descriptive)


PRIMARY: dict[str, Metric] = {
    "choice": Metric("choice", "price_equiv", "price equivalent of ONE named offer field: % more the offer can "
                     "charge with it at an unchanged pick chance (pooled over the run's scenarios)", "none"),
    "architecture": Metric("architecture", "retained_value", "share of ONE named field's pull that survives when "
                           "the field is only available on request (1 = hiding costs nothing, 0 = hidden is lost)", "higher"),
}


def register_primary(m: Metric) -> None:
    """Each module registers its single primary metric here (one per module, never replaced)."""
    if m.module in PRIMARY and PRIMARY[m.module] != m:
        raise ValueError(f"module {m.module} already has a primary metric: {PRIMARY[m.module].name}")
    PRIMARY[m.module] = m


def declare_primary(cfg: dict, profile: Profile) -> dict:
    """Validate the config's `primary:` block. Called before any call is made; stored in the manifest."""
    p = cfg.get("primary")
    if not p or "module" not in p:
        raise ValueError("config needs `primary: {module: ...}`: one metric is declared before the run")
    if p["module"] == "challenge":
        from . import challenge  # noqa: F401 - registers its primary metric
    if p["module"] == "manip":
        from . import manip  # noqa: F401 - registers its primary metric
    if p["module"] == "dialogue":
        from . import dialogue  # noqa: F401 - registers its primary metric
    if p["module"] not in PRIMARY:
        raise ValueError(f"unknown module {p['module']!r}; known: {sorted(PRIMARY)}")
    m = PRIMARY[p["module"]]
    if p["module"] == "choice":
        feats = [f for f in profile.features() if f not in (PRICE, "none")]
        if p.get("term") not in feats:
            raise ValueError(f"primary.term must be one offer field of the profile: {feats}")
    if p["module"] == "architecture" and p.get("term") not in profile.presentation["on_request"]:
        raise ValueError(f"primary.term must be a field that is on request: {profile.presentation['on_request']}")
    if p["module"] == "challenge":
        from .challenge import KINDS
        if p.get("kind") not in KINDS or not cfg.get("challenge"):
            raise ValueError(f"primary.kind must be one of {KINDS} and the config needs a `challenge:` block")
    if p["module"] == "manip":            # one manipulation twin kind, named before the run
        kinds = [str(k) for k in (cfg.get("manip_twins") or {}).get("kinds") or []]
        if str(p.get("kind")) not in kinds:
            raise ValueError(f"primary.kind must be one of the config's `manip_twins.kinds` {kinds} "
                             "(and the config needs a `manip_twins:` block)")
    if p["module"] == "dialogue":         # share of the negotiable gain realized: needs negotiation and a brief with values
        if not profile.capabilities["negotiation"] or not (profile.brief or {}).get("terms"):
            raise ValueError("primary module `dialogue` needs a profile with `capabilities.negotiation` on and a `brief` block "
                             "with `terms: true` (the buyer's value of each term must be known)")
    return {**p, "metric": m.name, "definition": m.definition}


def secondary(table: pd.DataFrame, primary_term: str | None = None) -> pd.DataFrame:
    """Add two-sided p-values (normal approximation on the model SE) and Holm-adjusted p-values.

    The primary term is left out of the family: it was declared up front and stands alone.
    """
    t = table.copy()
    t["p"] = 2 * (1 - norm.cdf((t["coef"] / t["se_model"]).abs()))
    fam = t[(t["term"] != primary_term) & (t["term"] != PRICE)]
    t["p_holm"] = np.nan
    if len(fam):
        t.loc[fam.index, "p_holm"] = holm(fam["p"]).to_numpy()
    t["role"] = np.where(t["term"] == primary_term, "primary", np.where(t["term"] == PRICE, "price", "secondary"))
    return t
