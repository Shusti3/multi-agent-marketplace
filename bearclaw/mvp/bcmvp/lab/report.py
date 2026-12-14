"""Run report: the declared primary metric first, then everything else, each with its noise check.

`build` returns the numbers as a dict (also saved as report_data in the ledger entry) and
`write` saves report.md in the run folder. Later steps add their own sections here.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import estimate, quality
from .run import load_run


def _pct(v: float) -> str:
    return "n/a" if v is None or pd.isna(v) else f"{100 * v:+.1f}%"


def build(run_dir: str | Path, reps: int = 200, floor_reps: int = 60) -> dict:
    profile, scenarios, decisions, manifest = load_run(run_dir)
    df = estimate.long_rows(profile, scenarios, decisions)
    primary = manifest.get("primary") or {}
    out = {"run": manifest["run"], "profile": profile.name, "primary": dict(primary), "models": {}, "manifest": manifest}
    feats = estimate.usable(df, profile.features())
    for model, g in df.groupby("model"):
        t = quality.secondary(estimate.value_table(profile, g, reps=reps), primary.get("term"))
        floor = quality.noise_floor(g, feats, reps=floor_reps)
        t["noise_floor"] = t["term"].map(floor)
        out["models"][model] = {"table": t, "n_decisions": int(t.attrs.get("n_decisions", g["decision_id"].nunique())),
                                "parse_ok": float(g.groupby("decision_id")["parse_ok"].first().mean())}
    if manifest.get("samples", 1) >= 2:
        out["aa"] = quality.aa_agreement(decisions)
    if primary.get("module") == "choice":
        out["primary"]["value"] = {
            m: [float(r[k]) for k in ("price_equiv", "pe_lo", "pe_hi")]
            for m, v in out["models"].items() for _, r in v["table"][v["table"]["term"] == primary["term"]].iterrows()}
    return out


def markdown(rep: dict) -> str:
    m = rep["manifest"]
    lines = [f"# Lab report: {rep['run']}", "",
             f"Profile `{rep['profile']}` ({m.get('profile_sha')}), code {m.get('commit')}, "
             f"{m.get('n_scenarios')} scenarios x {m.get('samples')} sample(s), {m.get('n_decisions')} decisions, "
             f"${m.get('usd', 0)}.", ""]
    if all(x.get("provider") == "scripted" for x in m.get("models", [])):
        lines += ["**Scripted buyers only: this run checks the instruments, it is not evidence about real models.**", ""]
    p = rep["primary"]
    if p:
        lines += ["## Primary metric (declared before the run)", "", f"{p.get('definition')}", ""]
        for model, (v, lo, hi) in (p.get("value") or {}).items():
            lines.append(f"- `{model}`: **{p.get('term')}** is worth {_pct(v)} of price, 95% interval [{_pct(lo)}, {_pct(hi)}].")
        lines.append("")
    if "aa" in rep:
        lines += ["## A/A check (same prompt, two calls)", ""]
        for _, r in rep["aa"].iterrows():
            lines.append(f"- `{r['model']}`: the two calls disagree in {100 * r['flip_rate']:.1f}% of {int(r['pairs'])} "
                         f"scenarios [{100 * r['flip_lo']:.1f}%, {100 * r['flip_hi']:.1f}%]. Any claim that a change "
                         "flipped choices must beat this rate.")
        lines.append("")
    for model, v in rep["models"].items():
        t = v["table"]
        lines += [f"## Value of each offer field: `{model}`", "",
                  f"{v['n_decisions']} decisions, {100 * v['parse_ok']:.1f}% parsed. Price equivalent = % of price; "
                  "noise floor = how far two random halves of this same run land apart (95th percentile); "
                  "p (Holm) corrects the secondary fields for multiple looks.", "",
                  "| field | role | weight | price equivalent | 95% interval | noise floor | p (Holm) |", "|---|---|---|---|---|---|---|"]
        for _, r in t.iterrows():
            if r["role"] == "price":
                lines.append(f"| {r['term']} | price | {r['coef']:.2f} | | | | |")
                continue
            ph = "" if pd.isna(r["p_holm"]) else f"{r['p_holm']:.3f}"
            lines.append(f"| {r['term']} | {r['role']} | {r['coef']:.2f} | {_pct(r['price_equiv'])} | "
                         f"[{_pct(r['pe_lo'])}, {_pct(r['pe_hi'])}] | {_pct(r['noise_floor']).lstrip('+')} | {ph} |")
        lines.append("")
    return "\n".join(lines)


def write(run_dir: str | Path, reps: int = 200) -> dict:
    rep = build(run_dir, reps=reps)
    rep["markdown"] = markdown(rep)
    (Path(run_dir) / "report.md").write_text(rep["markdown"])
    return rep
