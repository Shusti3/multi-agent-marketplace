"""Estimation on lab data: long-format rows and the conditional logit (analysis.clogit).

`long_rows` turns (scenarios, decisions) into one row per alternative, the format clogit expects.
`value_table` gives, per attribute, the weight and its price equivalent: how much more (in % of
price) an offer can charge with that attribute at an unchanged chance of being picked, with a
scenario-cluster bootstrap interval.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..analysis import clogit
from ..analysis.twins import holm
from .profile import NONE, PRICE, Profile
from .quality import estimator
from .scenario import LabScenario


PRESENTATION = ["pos_first", "sponsored", "preselected", "hidden"]
REQ = "@req"


def alt_rows(profile: Profile, sc: LabScenario) -> dict[str, dict]:
    """Feature row of every alternative of a scenario, keyed by letter (and NONE).

    Content columns come from the profile. Presentation columns (step 3):
      pos_first, sponsored, preselected   how the offer was shown;
      hidden                              the offer had a field that was only available on request;
      <column>@req                        the TRUE value of that field (relative to its base level)
                                          while it was on request. Its own column is set to base.
    So `<column>` measures the field when it is shown up front and `<column>@req` what is left of it
    when the buyer has to ask (whether or not it asked): their ratio is the value retained.
    """
    rows = {}
    for i, o in enumerate(sc.offers):
        attrs, req = o.attrs, {}
        if sc.hidden:
            a = profile.attr(sc.hidden)
            true_x, base_x = a.encode(o.attrs[a.name]), a.encode(a.base)
            req = {f"{c}{REQ}": true_x[c] - base_x[c] for c in true_x}
            attrs = {**attrs, a.name: a.base}
        rows[o.letter] = {**profile.encode(o.price_rel, attrs), "pos_first": float(i == 0),
                          "sponsored": float(o.sponsored), "preselected": float(o.preselected),
                          "hidden": float(bool(sc.hidden)), **req}
    rows["NONE"] = {**profile.none_row(), **{c: 0.0 for c in PRESENTATION}}
    return rows


def all_features(profile: Profile, df: pd.DataFrame) -> list[str]:
    """Content columns, then presentation columns that vary in the data, then the no-purchase flag."""
    req = sorted(c for c in df.columns if c.endswith(REQ))
    return usable(df, profile.features(with_none=False) + PRESENTATION + req + [NONE])


def long_rows(profile: Profile, scenarios: list[LabScenario], decisions: list[dict], depth: int = 1) -> pd.DataFrame:
    """One row per (decision, stage, alternative). Decisions that failed to parse keep parse_ok=0.

    depth=1: the first choice among all alternatives.
    depth=2 ("exploded" logit): adds a second stage, the second choice among what is left after
        removing the first. Under a logit this is a second independent observation from the same
        call. Only added when the first choice is an offer (a "second choice after buying nothing"
        is a forced purchase, a different question).
    Probe decisions carry probabilities: `chosen` is then the probability of each alternative (a
    fractional outcome; the logit likelihood takes it as is).
    """
    by_id = {sc.scenario_id: sc for sc in scenarios}
    out = []
    for d in decisions:
        sc = by_id[d["scenario_id"]]
        alts = alt_rows(profile, sc)
        did = f"{d['scenario_id']}|{d['model']}|{d['sample']}"
        base = {"scenario_id": sc.scenario_id, "model": d["model"], "sample": d["sample"],
                "parse_ok": int(bool(d.get("parse_ok"))), "buyer_type": sc.buyer_type, "intent": sc.intent,
                "fmt": sc.fmt, "rich": int(bool(sc.meta.get("rich"))), "probe": int(bool(d.get("probe")))}
        probs = d.get("probs")
        for alt, x in alts.items():
            y = float(probs[alt]) if probs else float(d.get("choice") == alt)
            out.append({**base, "decision_id": did + "|s1", "stage": 1, "alt": alt, "chosen": y, **x})
        first, second = d.get("choice"), d.get("second")
        if depth >= 2 and not probs and first not in (None, "NONE") and second in alts and second != first:
            for alt, x in alts.items():
                if alt != first:
                    out.append({**base, "decision_id": did + "|s2", "stage": 2, "alt": alt,
                                "chosen": float(second == alt), **x})
    df = pd.DataFrame(out)
    req = [c for c in df.columns if c.endswith(REQ)]
    df[req] = df[req].fillna(0.0)          # scenarios with nothing on request
    return df


def usable(df: pd.DataFrame, features: list[str]) -> list[str]:
    """Features that vary in the data (a constant column cannot be estimated and breaks the fit)."""
    return [f for f in features if f in df and df[f].nunique() > 1]


def fit(df: pd.DataFrame, features: list[str]) -> dict:
    return clogit.fit(df, usable(df, features))


@estimator("value_table")
def value_table(profile: Profile, df: pd.DataFrame, reps: int = 200, seed: int = 0) -> pd.DataFrame:
    """Weight and price equivalent of every feature, with 95% cluster-bootstrap intervals."""
    t = clogit.summarize(df, all_features(profile, df), reps=reps, seed=seed)
    return t[t["term"] != NONE].reset_index(drop=True) if PRICE in t["term"].values else t


@estimator("compare_groups")
def compare_groups(df: pd.DataFrame, features: list[str], in_a: pd.Series, labels: tuple[str, str] = ("a", "b")) -> pd.DataFrame:
    """Do two groups of decisions weigh the offer fields differently?

    Fits the logit in each group and tests every weight for a difference (z on the two model SEs,
    Holm-adjusted over the fields). Used for: rich vs plain reply format, text vs fields, first vs
    second choice, low vs high reasoning. `differs` = Holm p below 0.05.
    """
    feats = [f for f in usable(df[in_a], features) if f in usable(df[~in_a], features)]
    a, b = clogit.fit(df[in_a], feats), clogit.fit(df[~in_a], feats)
    rows = []
    for f in feats:
        se = float(np.hypot(a["se"][f], b["se"][f]))
        z = (a["coef"][f] - b["coef"][f]) / se if se > 0 else 0.0
        rows.append({"term": f, labels[0]: a["coef"][f], labels[1]: b["coef"][f], "diff": a["coef"][f] - b["coef"][f],
                     "z": z, "p": float(2 * (1 - norm.cdf(abs(z))))})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t["p"]).to_numpy()
    t["differs"] = t["p_holm"] < 0.05
    t.attrs["n"] = (a["n_decisions"], b["n_decisions"])
    return t


@estimator("rank_consistency")
def rank_consistency(df2: pd.DataFrame, features: list[str]) -> dict:
    """Is the second choice made with the same tastes as the first?

    In ranked-choice data the lower ranks are often noisier. If they are, pooling them biases the
    weights toward zero. This compares the stage-1 and stage-2 weights; `ok` False means: report
    first choices only. df2 = long_rows(..., depth=2).
    """
    t = compare_groups(df2, features, df2["stage"] == 1, labels=("first", "second"))
    t = t[t["term"] != NONE]
    scale = float((t["second"] * t["first"]).sum() / (t["first"] ** 2).sum())   # 1 = same sharpness
    return {"ok": bool(not t["differs"].any() and 0.75 <= scale <= 1.33), "scale": scale, "table": t}


def value_table_ranked(profile: Profile, scenarios: list[LabScenario], decisions: list[dict], reps: int = 200,
                       seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Value table that uses second choices when (and only when) they pass rank_consistency."""
    df2 = long_rows(profile, scenarios, decisions, depth=2)
    feats = all_features(profile, df2)
    check = rank_consistency(df2, feats) if (df2["stage"] == 2).any() else {"ok": False, "scale": float("nan")}
    data = df2 if check["ok"] else df2[df2["stage"] == 1]
    t = value_table(profile, data, reps=reps, seed=seed)
    t.attrs["depth"] = 2 if check["ok"] else 1
    return t, check


def segment_tables(profile: Profile, scenarios: list[LabScenario], decisions: list[dict], by: str = "buyer_type",
                   reps: int = 100, seed: int = 0) -> dict[str, tuple[pd.DataFrame, dict]]:
    """A value table per buyer segment (by = buyer_type or intent): what each kind of buyer pays for.

    This is where second choices earn their keep: inside one segment tastes are alike, the
    consistency check passes, and the second choice adds information to a small sample. Pooled over
    different buyer types the check fails (a mix of tastes is not one logit), so the pooled table
    stays on first choices.
    """
    out = {}
    for seg in sorted({getattr(sc, by) for sc in scenarios}):
        ids = {sc.scenario_id for sc in scenarios if getattr(sc, by) == seg}
        ds = [d for d in decisions if d["scenario_id"] in ids]
        if len(ds) >= 50:
            out[seg] = value_table_ranked(profile, [sc for sc in scenarios if sc.scenario_id in ids], ds, reps=reps, seed=seed)
    return out


@estimator("retained_value")
def retained_value(df: pd.DataFrame, features: list[str], reps: int = 200, seed: int = 0) -> pd.DataFrame:
    """Share of a field's pull that survives when the field is only available on request.

    For every column that has an `@req` twin: weight when on request / weight when shown up front.
    1 = hiding it costs nothing (buyers ask, or assume the best); 0 = a hidden field is a lost field.
    Interval: scenario-cluster bootstrap of the ratio.
    """
    cols = [f[: -len(REQ)] for f in features if f.endswith(REQ) and f[: -len(REQ)] in features]
    if not cols:
        return pd.DataFrame(columns=["term", "retained", "lo", "hi"])
    point = clogit.fit(df, features)["coef"]
    boot = clogit.cluster_bootstrap(df, features, reps=reps, seed=seed)
    rows = []
    for c in cols:
        r = boot[c + REQ] / boot[c]
        rows.append({"term": c, "retained": point[c + REQ] / point[c], "lo": float(r.quantile(0.025)), "hi": float(r.quantile(0.975))})
    return pd.DataFrame(rows)


def ask_stats(scenarios: list[LabScenario], decisions: list[dict]) -> pd.DataFrame:
    """Per model, on scenarios with a field on request: how often the buyer asked, how many items,
    and how often the offer it bought was one it had asked about."""
    hidden = {sc.scenario_id for sc in scenarios if sc.hidden}
    rows = []
    for model in sorted({d["model"] for d in decisions}):
        ds = [d for d in decisions if d["model"] == model and d["scenario_id"] in hidden and not d.get("probe")]
        asked = [d for d in ds if d.get("asked") is not None]
        bought = [d for d in asked if d.get("choice") not in (None, "NONE")]
        hit = [d for d in bought if any(x.split(".")[0] == d["choice"] for x in d["asked"])]
        if ds:
            rows.append({"model": model, "on_request": len(ds), "ask_rate": len(asked) / len(ds),
                         "items": float(np.mean([len(d["asked"]) for d in asked])) if asked else 0.0,
                         "bought_asked": len(hit) / len(bought) if bought else float("nan"),
                         "extra_calls": sum(d.get("calls", 1) - 1 for d in ds) / len(ds)})
    return pd.DataFrame(rows)
