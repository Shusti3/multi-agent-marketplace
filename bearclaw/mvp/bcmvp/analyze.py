"""CLI: python -m bcmvp.analyze runs/<experiment> [--reps 200]

Q1: conditional logit per model (and pooled), price equivalents with scenario-cluster bootstrap CIs,
position bias, NONE rate, parse failures, wording sensitivity.
Q3: join rates, agreement with the rational benchmark, info vs hype.
Writes report.md + tables (csv) into the experiment folder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis.clogit import fit, summarize
from .modules.choice import Q1_FEATURES


def load(exp: Path) -> pd.DataFrame:
    return pd.read_json(exp / "decisions.jsonl", lines=True)


def q1_prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    for p in range(3):  # position 3 (last offer) is the baseline; NONE has its own constant
        df[f"pos_{p}"] = (df["position"] == p).astype(int)
    feats = Q1_FEATURES + ["is_none", "pos_0", "pos_1", "pos_2"]
    return df, feats


def wording_sensitivity(df: pd.DataFrame, feats: list[str], terms: list[str]) -> pd.DataFrame:
    """Refit per phrasing; a term whose coefficient swings across phrasings is a surface effect."""
    rows = []
    for ph, g in df.groupby("phrasing"):
        r = fit(g, feats)
        rows.append({"phrasing": ph, **{t: r["coef"][t] for t in terms}})
    return pd.DataFrame(rows)


def report_q1(df: pd.DataFrame, exp: Path, reps: int) -> str:
    df, feats = q1_prepare(df)
    lines = [f"# Q1 pick curve: {exp.name}", ""]
    dec = df.drop_duplicates("decision_id")
    lines.append(f"Decisions: {len(dec)}; parse failures: {int((dec['parse_ok'] == 0).sum())}; "
                 f"NONE chosen: {df[(df['is_none'] == 1)]['chosen'].mean():.1%}")
    for model, g in df.groupby("model"):
        t = summarize(g, feats, reps=reps)
        t.to_csv(exp / f"q1_terms_{model}.csv", index=False)
        lines += ["", f"## {model} (n={t.attrs['n_decisions']})", "",
                  "| term | coef | 95% CI | price equivalent | 95% CI |", "|---|---|---|---|---|"]
        for _, r in t.iterrows():
            pe = "" if pd.isna(r.get("price_equiv", np.nan)) else f"{r['price_equiv']:+.1%}"
            pci = "" if pd.isna(r.get("pe_lo", np.nan)) else f"[{r['pe_lo']:+.1%}, {r['pe_hi']:+.1%}]"
            lines.append(f"| {r['term']} | {r['coef']:+.3f} | [{r['coef_lo']:+.3f}, {r['coef_hi']:+.3f}] | {pe} | {pci} |")
        ws = wording_sensitivity(g, feats, ["certified", "quote_7d", "free_returns", "social_info", "social_hype"])
        ws.to_csv(exp / f"q1_wording_{model}.csv", index=False)
        lines += ["", "Wording sensitivity (coef by phrasing):", "", ws.round(3).to_markdown(index=False)]
        by_v = []
        for v, gv in g.groupby("vertical"):
            r = fit(gv, feats)
            by_v.append({"vertical": v, **{k: round(r["coef"][k], 3) for k in ["ln_price_rel", "certified", "quote_7d", "free_returns"]}})
        lines += ["", "By vertical (descriptive; inference uses the pooled model):", "", pd.DataFrame(by_v).to_markdown(index=False)]
    return "\n".join(lines)


def report_q3(df: pd.DataFrame, exp: Path) -> str:
    dec = df[df["chosen"] == 1].copy()
    dec["joined_group"] = (dec["is_group"] == 1).astype(int)
    lines = [f"# Q3 group join: {exp.name}", ""]
    for model, g in dec.groupby("model"):
        lines += [f"## {model} (n={len(g)})", ""]
        lines.append(f"Join rate overall: {g['joined_group'].mean():.1%}; NONE: {(g['alt'] == 'NONE').mean():.1%}")
        bench = g[g["rational_join"].notna()]
        if len(bench):
            agree = (bench["joined_group"] == bench["rational_join"]).mean()
            lines.append(f"Agreement with rational benchmark (rule + stated p, n={len(bench)}): {agree:.1%}")
        tab = g.groupby(["signal"])["joined_group"].mean().rename("join_rate").reset_index()
        lines += ["", tab.to_markdown(index=False), ""]
        tab2 = g.groupby(["discount"])["joined_group"].mean().rename("join_rate").reset_index()
        lines += [tab2.to_markdown(index=False), ""]
    return "\n".join(lines)


def report_q2(exp: Path, reps: int = 2000, seed: int = 0) -> str:
    d = pd.read_json(exp / "negotiations.jsonl", lines=True)
    d["margin"] = d["margin_above_floor_pct_list"].fillna(0.0)  # no deal = no margin
    lines = [f"# Q2 negotiation leakage: {exp.name}", ""]
    rng = np.random.default_rng(seed)
    for model, g in d.groupby("seller_model"):
        lines += [f"## seller {model}", "", "| arm | close rate | mean discount | margin above floor (% list) | below floor | left on table |", "|---|---|---|---|---|---|"]
        for arm, ga in g.groupby("arm"):
            lines.append(f"| {arm} | {ga['closed'].mean():.1%} | {ga['discount_pct'].mean():.1%} | {ga['margin'].mean():.2%} | "
                         f"{ga['below_floor'].mean():.1%} | {ga['left_on_table_pct_list'].mean():.1%} |")
        piv_m = g.pivot_table(index=["case_id", "sample"], columns="arm", values="margin")
        piv_c = g.pivot_table(index=["case_id", "sample"], columns="arm", values="closed")
        lines += ["", "Paired difference vs 'free' (bootstrap over cases, 95% CI):", ""]
        for arm in [a for a in piv_m.columns if a != "free"]:
            dm = (piv_m[arm] - piv_m["free"]).dropna().to_numpy()
            dc = (piv_c[arm] - piv_c["free"]).dropna().to_numpy()
            bm = [rng.choice(dm, len(dm)).mean() for _ in range(reps)]
            bc = [rng.choice(dc, len(dc)).mean() for _ in range(reps)]
            lines.append(f"- {arm}: margin {dm.mean():+.2%} [{np.quantile(bm, .025):+.2%}, {np.quantile(bm, .975):+.2%}]; "
                         f"close rate {dc.mean():+.1%} [{np.quantile(bc, .025):+.1%}, {np.quantile(bc, .975):+.1%}] "
                         f"(non-inferior at 5 pts if lower bound > -5%)")
        lines += ["", g.groupby(["arm", "style"])["margin"].mean().unstack().round(3).to_markdown(), ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", type=Path)
    ap.add_argument("--reps", type=int, default=200)
    a = ap.parse_args()
    if (a.exp / "negotiations.jsonl").exists():
        text = report_q2(a.exp)
    else:
        df = load(a.exp)
        q = df["question"].iloc[0]
        text = report_q1(df, a.exp, a.reps) if q == "q1" else report_q3(df, a.exp)
    (a.exp / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
