"""CLI: python -m bcmvp.analyze runs/<experiment> [--reps 200]

Q1: conditional logit per model (and pooled), price equivalents with scenario-cluster bootstrap CIs,
position bias, NONE rate, parse failures, wording sensitivity.
Q3: join rates, agreement with the rational benchmark, info vs hype.
q1b: paired cue effects vs the control twin, price calibration, equivalent plain price cut, splits.
Writes report.md + tables (csv) into the experiment folder. If `python -m bcmvp.audit` has been run
on the folder, its section (audit.md) is appended to the report again.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import twins
from .analysis.clogit import discount_equivalent, fit, price_equivalents, summarize
from .modules.choice import Q1_FEATURES


def load(exp: Path) -> pd.DataFrame:
    return pd.read_json(exp / "decisions.jsonl", lines=True)


def q1_prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    for p in range(3):  # position 3 (last offer) is the baseline; NONE has its own constant
        df[f"pos_{p}"] = (df["position"] == p).astype(int)
    feats = Q1_FEATURES + ["is_none", "pos_0", "pos_1", "pos_2"]
    if "design" in df and (df["design"].fillna(1) >= 2).any():
        # design 2 (fix 1): letters are shuffled, so the label effect is separable from the slot
        for lab in "ABC":
            df[f"lab_{lab}"] = (df["alt"] == lab).astype(int)
        feats += ["lab_A", "lab_B", "lab_C"]
    return df, feats


def primary_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Decisions that enter the registered H1/H2 test: reasons AFTER the choice (fix 4) and no
    hard-budget probe (fix 7). The think-aloud arm and the probes are reported separately."""
    keep = pd.Series(True, index=df.index)
    if "reason_mode" in df:
        keep &= df["reason_mode"].fillna("after") == "after"
    if "none_probe" in df:
        keep &= df["none_probe"].fillna(0) == 0
    return df[keep]


def side_reports(df: pd.DataFrame, feats: list[str]) -> list[str]:
    lines = []
    dec = df[df["chosen"] == 1]
    if "none_probe" in df and (df["none_probe"].fillna(0) == 1).any():
        pr = dec[dec["none_probe"].fillna(0) == 1]
        lines += ["", "Hard-budget probe (every offer above the user's hard cap; correct answer = NONE): "
                  + ", ".join(f"{m} walked {(g['alt'] == 'NONE').mean():.0%} (n={len(g)})" for m, g in pr.groupby("model"))]
    if "reason_mode" in df and (df["reason_mode"] == "first").any():
        lines += ["", "Think-aloud arm (reasoning before the choice), price coefficient vs the main arm (not pooled):"]
        for m, g in df.groupby("model"):
            gg = g[g.get("none_probe", 0) == 0] if "none_probe" in g else g
            first, after = gg[gg["reason_mode"] == "first"], gg[gg["reason_mode"] == "after"]
            if first["decision_id"].nunique() >= 30:
                ff = [f for f in feats if f != "is_none"] if first[first["is_none"] == 1]["chosen"].sum() == 0 else feats
                fa = [f for f in feats if f != "is_none"] if after[after["is_none"] == 1]["chosen"].sum() == 0 else feats
                lines.append(f"- {m}: think-aloud {fit(first, ff)['coef']['ln_price_rel']:+.2f} (n={first['decision_id'].nunique()}), "
                             f"main {fit(after, fa)['coef']['ln_price_rel']:+.2f}")
    return lines


def wording_sensitivity(df: pd.DataFrame, feats: list[str], terms: list[str]) -> pd.DataFrame:
    """Refit per phrasing; a term whose coefficient swings across phrasings is a surface effect."""
    rows = []
    for ph, g in df.groupby("phrasing"):
        r = fit(g, feats)
        rows.append({"phrasing": ph, **{t: r["coef"][t] for t in terms}})
    return pd.DataFrame(rows)


# ---- pre-registered decision rules (PREREGISTRATION.md) -------------------------------------------
H1_TERMS = ["quote_48h", "quote_7d", "free_returns", "volume_tier", "social_info"]  # terms a seller bot can add overnight
H1_MIN_PE = 0.05          # worth at least a 5% higher price
H1_ALPHA = 0.05 / len(H1_TERMS)  # Bonferroni over the 5 terms
H2_PLAIN_CUT = 0.07       # a 15% conditional group price must move picks like a plain 7% cut
H2_MARGIN = 0.02          # non-inferiority margin, in points of price
MODEL_SHARE = 0.75        # "3 of 4 models"


def prereg_model_verdict(point: dict, boot: pd.DataFrame) -> dict:
    """H1 / H2 for one model, from the point estimate and the scenario-cluster bootstrap."""
    out: dict = {"h1_terms": {}, "h1": False, "h2": None}
    if point["ln_price_rel"] >= 0:
        out["note"] = "price coefficient is not negative: price equivalents undefined"
        return out
    pe = price_equivalents(point)
    pe_boot = pd.DataFrame([price_equivalents(r.to_dict()) for _, r in boot.iterrows()])
    for t in H1_TERMS:
        if t not in pe or t not in pe_boot:
            continue
        lo = float(pe_boot[t].quantile(H1_ALPHA / 2))
        ok = bool(pe[t] >= H1_MIN_PE and lo > 0)
        out["h1_terms"][t] = {"pe": pe[t], "lo": lo, "pass": ok}
        out["h1"] = out["h1"] or ok
    if "group_any" in point:
        de = float(discount_equivalent(point["group_any"], point["ln_price_rel"]))
        de_b = discount_equivalent(boot["group_any"], boot["ln_price_rel"].where(boot["ln_price_rel"] < 0))
        lo, hi = float(de_b.quantile(0.025)), float(de_b.quantile(0.975))
        out["h2"] = {"de": de, "lo": lo, "hi": hi,
                     "pass": bool(de >= H2_PLAIN_CUT and lo >= H2_PLAIN_CUT - H2_MARGIN)}
    return out


CONFIRMATORY_MODELS = 4
CONFIRMATORY_MIN_DECISIONS = 1000   # per model (registered: 1,200 scenarios)


def prereg_summary(verdicts: dict[str, dict], decisions_per_model: dict[str, int] | None = None) -> list[str]:
    n = len(verdicts)
    need = int(np.ceil(MODEL_SHARE * n))
    h1 = sum(v["h1"] for v in verdicts.values())
    h2 = sum(bool(v["h2"] and v["h2"]["pass"]) for v in verdicts.values())
    lines = ["", "## Pre-registered verdict", "",
             f"Rule: a hypothesis holds if it passes in at least {need} of {n} models.", "",
             "| model | H1: best seller-bot term (price equivalent, Bonferroni lower bound) | H1 | H2: 15% conditional group price = plain cut of (95% CI) | H2 |",
             "|---|---|---|---|---|"]
    for m, v in verdicts.items():
        best = max(v["h1_terms"].items(), key=lambda kv: kv[1]["pe"], default=None)
        b = f"{best[0]} {best[1]['pe']:+.1%} (lower {best[1]['lo']:+.1%})" if best else "n/a"
        g = v["h2"]
        gtxt = f"{g['de']:.1%} [{g['lo']:.1%}, {g['hi']:.1%}]" if g else "n/a"
        lines.append(f"| {m} | {b} | {'pass' if v['h1'] else 'fail'} | {gtxt} | {'pass' if g and g['pass'] else 'fail'} |")
    H1, H2 = h1 >= need, h2 >= need
    outcome = {(True, True): "H1 and H2 hold: build the combined product (offer optimizer + group price layer)",
               (True, False): "H1 only: seller offer optimizer; group price is not a pick lever",
               (False, True): "H2 only: group price layer, if the Q4 fill math holds",
               (False, False): "H0: only raw price (and trust) move the pick; stop and move to the cost side"}[(H1, H2)]
    small = [m for m, k in (decisions_per_model or {}).items() if k < CONFIRMATORY_MIN_DECISIONS]
    if n < CONFIRMATORY_MODELS or small or decisions_per_model is None:
        why = []
        if n < CONFIRMATORY_MODELS:
            why.append(f"{n} of {CONFIRMATORY_MODELS} models")
        if small:
            why.append(f"under {CONFIRMATORY_MIN_DECISIONS} decisions for {', '.join(small)}")
        if decisions_per_model is None:
            why.append("decision counts unknown")
        lines += ["", f"H1 passes in {h1}/{n} models, H2 in {h2}/{n}.",
                  f"**EXPLORATORY ONLY ({'; '.join(why)}): no outcome is stated. Do not quote this table as a verdict.**"]
        return lines
    lines += ["", f"H1 passes in {h1}/{n} models, H2 in {h2}/{n}. Outcome: **{outcome}**."]
    return lines


def report_q1(df: pd.DataFrame, exp: Path, reps: int) -> str:
    df, feats = q1_prepare(df)
    side = side_reports(df, feats)
    df = primary_sample(df)
    lines = [f"# Q1 pick curve: {exp.name}", ""]
    dec = df.drop_duplicates("decision_id")
    lines.append(f"Decisions: {len(dec)}; parse failures: {int((dec['parse_ok'] == 0).sum())}; "
                 f"NONE chosen: {df[(df['is_none'] == 1)]['chosen'].mean():.1%}")
    verdicts: dict[str, dict] = {}
    for model, g in df.groupby("model"):
        if g[g["is_none"] == 1]["chosen"].sum() == 0:
            # NONE never chosen: its constant is not identified, drop the alternative for this model
            g, mfeats = g[g["is_none"] == 0], [f for f in feats if f != "is_none"]
        else:
            mfeats = feats
        t = summarize(g, mfeats, reps=reps)
        verdicts[model] = prereg_model_verdict(t.attrs["point"], t.attrs["boot"])
        t.to_csv(exp / f"q1_terms_{model}.csv", index=False)
        lines += ["", f"## {model} (n={t.attrs['n_decisions']})", "",
                  "| term | coef | 95% CI | price equivalent | 95% CI |", "|---|---|---|---|---|"]
        for _, r in t.iterrows():
            pe = "" if pd.isna(r.get("price_equiv", np.nan)) else f"{r['price_equiv']:+.1%}"
            pci = "" if pd.isna(r.get("pe_lo", np.nan)) else f"[{r['pe_lo']:+.1%}, {r['pe_hi']:+.1%}]"
            lines.append(f"| {r['term']} | {r['coef']:+.3f} | [{r['coef_lo']:+.3f}, {r['coef_hi']:+.3f}] | {pe} | {pci} |")
        chosen = g[(g["chosen"] == 1) & (g["group_any"] == 1)]
        if len(chosen) and "option" in chosen:
            opt = chosen["option"].fillna("not stated").value_counts(normalize=True)
            lines += ["", "When the picked offer had a group option, the agent chose: "
                      + ", ".join(f"{k} {v:.0%}" for k, v in opt.items()) + f" (n={len(chosen)})."]
            by_t = chosen.assign(joined=(chosen["option"] == "group").astype(int)).groupby("timing")["joined"].agg(["mean", "size"])
            lines += ["Joined the group, by buyer timing (exploratory): "
                      + ", ".join(f"{k} {r['mean']:.0%} (n={int(r['size'])})" for k, r in by_t.iterrows()) + "."]
        ws = wording_sensitivity(g, mfeats, ["certified", "quote_7d", "free_returns", "social_info", "social_hype", "group_any"])
        ws.to_csv(exp / f"q1_wording_{model}.csv", index=False)
        lines += ["", "Wording sensitivity (coef by phrasing):", "", ws.round(3).to_markdown(index=False)]
        by_v = []
        for v, gv in g.groupby("vertical"):
            r = fit(gv, mfeats)
            by_v.append({"vertical": v, **{k: round(r["coef"][k], 3) for k in ["ln_price_rel", "certified", "quote_7d", "free_returns", "group_any"]}})
        lines += ["", "By vertical (descriptive; inference uses the pooled model):", "", pd.DataFrame(by_v).to_markdown(index=False)]
    lines += side
    counts = {m: int(g['decision_id'].nunique()) for m, g in df.groupby('model')}
    lines += prereg_summary(verdicts, counts)
    (exp / "prereg_verdict.json").write_text(json.dumps(verdicts, indent=1))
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


def report_q1b(df: pd.DataFrame, exp: Path, reps: int) -> str:
    text, tables = twins.report(df, exp.name, reps=reps)
    for name, t in tables.items():
        t.to_csv(exp / f"q1b_{name}.csv", index=False)
    return text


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
        text = {"q1": lambda: report_q1(df, a.exp, a.reps), "q1b": lambda: report_q1b(df, a.exp, a.reps)}.get(
            q, lambda: report_q3(df, a.exp))()
    if (a.exp / "audit.md").exists():  # keep the reason-audit section when the report is rebuilt
        text += "\n\n" + (a.exp / "audit.md").read_text()
    (a.exp / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
