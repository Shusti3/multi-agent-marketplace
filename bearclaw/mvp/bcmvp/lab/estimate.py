"""Estimation on lab data: long-format rows and the conditional logit (analysis.clogit).

`long_rows` turns (scenarios, decisions) into one row per alternative, the format clogit expects.
`value_table` gives, per attribute, the weight and its price equivalent: how much more (in % of
price) an offer can charge with that attribute at an unchanged chance of being picked, with a
scenario-cluster bootstrap interval.
"""

from __future__ import annotations

import pandas as pd

from ..analysis import clogit
from .profile import NONE, PRICE, Profile
from .quality import estimator
from .scenario import LabScenario


def alt_rows(profile: Profile, sc: LabScenario) -> dict[str, dict]:
    """Feature row of every alternative of a scenario, keyed by letter (and NONE)."""
    rows = {o.letter: profile.encode(o.price_rel, o.attrs) for o in sc.offers}
    rows["NONE"] = profile.none_row()
    return rows


def long_rows(profile: Profile, scenarios: list[LabScenario], decisions: list[dict]) -> pd.DataFrame:
    """One row per (decision, alternative). Decisions that failed to parse are kept with parse_ok=0."""
    by_id = {sc.scenario_id: sc for sc in scenarios}
    out = []
    for d in decisions:
        sc = by_id[d["scenario_id"]]
        alts = alt_rows(profile, sc)
        did = f"{d['scenario_id']}|{d['model']}|{d['sample']}"
        for alt, x in alts.items():
            out.append({"decision_id": did, "scenario_id": sc.scenario_id, "model": d["model"], "sample": d["sample"],
                        "alt": alt, "chosen": float(d.get("choice") == alt), "parse_ok": int(bool(d.get("parse_ok"))),
                        "buyer_type": sc.buyer_type, "intent": sc.intent, "fmt": sc.fmt, **x})
    return pd.DataFrame(out)


def usable(df: pd.DataFrame, features: list[str]) -> list[str]:
    """Features that vary in the data (a constant column cannot be estimated and breaks the fit)."""
    return [f for f in features if f in df and df[f].nunique() > 1]


def fit(df: pd.DataFrame, features: list[str]) -> dict:
    return clogit.fit(df, usable(df, features))


@estimator("value_table")
def value_table(profile: Profile, df: pd.DataFrame, reps: int = 200, seed: int = 0) -> pd.DataFrame:
    """Weight and price equivalent of every feature, with 95% cluster-bootstrap intervals."""
    t = clogit.summarize(df, usable(df, profile.features()), reps=reps, seed=seed)
    return t[t["term"] != NONE].reset_index(drop=True) if PRICE in t["term"].values else t
