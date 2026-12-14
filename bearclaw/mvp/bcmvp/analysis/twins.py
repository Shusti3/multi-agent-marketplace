"""Paired analysis of the twin cue experiment (q1b).

Unit = base scenario. Every variant of a base scenario is compared with the control of the same
base scenario, model and sample: effect = mean of (target chosen in variant - target chosen in control).
  - 95% CI: base-scenario cluster bootstrap (whole base scenarios resampled, all variants together).
  - p-value: exact McNemar test on the discordant pairs (pairs treated as independent; with more
    than one sample per base scenario prefer the interval).
  - equivalent plain price cut: the cue effect read off the calibration line through
    (0, 0), (5%, effect of price_-5), (10%, effect of price_-10) of the same model (and subgroup).
    Outside 0..10% the nearest segment is extended ("extrapolated"). If the 95% CI of the -10%
    effect includes zero the line is flat and the equivalent is n/a.
Pairs with an unparseable reply on either side are dropped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def equivalent_cut(e, d1, d2, c1: float = 5.0, c2: float = 10.0) -> np.ndarray:
    """Price cut (in % of price) whose effect equals e, by interpolation on (0,0), (c1,d1), (c2,d2).

    If the calibration is not increasing at c1 (d1 <= 0 or d1 >= d2) the straight 0..c2 line is used.
    NaN where d2 <= 0 (no usable price response).
    """
    e, d1, d2 = (np.asarray(x, dtype=float) for x in np.broadcast_arrays(e, d1, d2))
    out = np.full(e.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = d2 > 0
        mono = ok & (d1 > 0) & (d1 < d2)
        out = np.where(ok & ~mono, e * c2 / d2, out)
        out = np.where(mono & (e <= d1), c1 * e / d1, out)
        out = np.where(mono & (e > d1), c1 + (c2 - c1) * (e - d1) / (d2 - d1), out)
    return out


class Paired:
    """Paired differences vs control for one model, with a shared cluster bootstrap."""

    def __init__(self, g: pd.DataFrame, reps: int = 1000, seed: int = 0) -> None:
        g = g[g["parse_ok"] == 1]
        ctrl = g[g["variant_kind"] == "control"].set_index(["base_id", "sample"])["target_chosen"].rename("y0")
        d = g[g["variant_kind"] != "control"].join(ctrl, on=["base_id", "sample"], how="inner")
        d = d.assign(diff=d["target_chosen"] - d["y0"])
        bases = pd.Index(sorted(ctrl.index.get_level_values(0).unique()))
        self.d = d.assign(_b=bases.get_indexer(d["base_id"]))
        self.n_base = len(bases)
        self.W = np.random.default_rng(seed).multinomial(self.n_base, np.full(self.n_base, 1 / self.n_base), size=reps).astype(float)
        cuts = sorted(self.d.loc[self.d["variant_kind"] == "price", "price_cut"].unique())
        self.cuts = [float(c) for c in cuts[:2]]  # the two calibration levels (5% and 10%)

    def effect(self, mask) -> dict:
        r = self.d[mask]
        s = np.bincount(r["_b"], weights=r["diff"], minlength=self.n_base)
        c = np.bincount(r["_b"], minlength=self.n_base).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            boot = (self.W @ s) / (self.W @ c)
        up, down = int((r["diff"] > 0).sum()), int((r["diff"] < 0).sum())
        return {
            "n_pairs": len(r), "n_base": int((c > 0).sum()),
            "p_control": float(r["y0"].mean()) if len(r) else np.nan,
            "p_variant": float(r["target_chosen"].mean()) if len(r) else np.nan,
            "diff": float(r["diff"].mean()) if len(r) else np.nan,
            "lo": float(np.nanquantile(boot, 0.025)) if len(r) else np.nan,
            "hi": float(np.nanquantile(boot, 0.975)) if len(r) else np.nan,
            "to_target": up, "from_target": down,
            "p_mcnemar": float(binomtest(min(up, down), up + down, 0.5).pvalue) if up + down else 1.0,
            "boot": boot,
        }

    def calibration(self, mask=True) -> list[dict]:
        """Effects of the two plain price cuts within the rows selected by mask."""
        d = self.d
        return [{"variant": f"price_-{int(round(c * 100))}", "cut_pct": 100 * c,
                 **self.effect(mask & (d["variant_kind"] == "price") & np.isclose(d["price_cut"], c))} for c in self.cuts]

    def with_equivalent(self, eff: dict, cal: list[dict]) -> dict:
        """Add the equivalent plain price cut (point, CI, note) to an effect, given a calibration."""
        out = {k: v for k, v in eff.items() if k != "boot"}
        out.update({"equiv_cut_pct": np.nan, "equiv_lo": np.nan, "equiv_hi": np.nan, "note": ""})
        if len(cal) < 2 or not eff["n_pairs"]:
            out["note"] = "no price calibration variants"
            return out
        (c1, c2), (a, b) = [x["cut_pct"] for x in cal], cal
        if not b["lo"] > 0:
            out["note"] = f"n/a: calibration line is flat (the -{c2:.0f}% price cut does not move the pick: CI includes 0)"
            return out
        out["equiv_cut_pct"] = float(equivalent_cut(eff["diff"], a["diff"], b["diff"], c1, c2))
        eq = equivalent_cut(eff["boot"], a["boot"], b["boot"], c1, c2)
        out["equiv_lo"], out["equiv_hi"] = (float(x) for x in np.nanquantile(eq, [0.025, 0.975]))
        notes = []
        if not 0 < a["diff"] < b["diff"]:
            notes.append(f"calibration not increasing at -{c1:.0f}%: straight 0 to -{c2:.0f}% line used")
        if eff["diff"] < 0 or eff["diff"] > b["diff"]:
            notes.append("extrapolated outside the 0 to -%.0f%% calibration range" % c2)
        if np.isnan(eq).mean() > 0.01:
            notes.append(f"{np.isnan(eq).mean():.0%} of bootstrap draws had a flat calibration")
        out["note"] = "; ".join(notes)
        return out


def holm(p: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values."""
    order = p.sort_values().index
    m, adj, run = len(p), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        adj[k] = run
    return pd.Series(adj).reindex(p.index)


def analyze(df: pd.DataFrame, reps: int = 1000, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Tables for all models: calibration, cues, splits (long format)."""
    cal_rows, cue_rows, split_rows = [], [], []
    for model, g in df.groupby("model"):
        P = Paired(g, reps=reps, seed=seed)
        d = P.d
        is_cue = d["variant_kind"] == "cue"
        cal = P.calibration()
        cal_rows += [{"model": model, **{k: v for k, v in c.items() if k != "boot"}} for c in cal]
        for (cid, fam, truthful), _ in d[is_cue].groupby(["cue_id", "cue_family", "cue_truthful"]):
            cue_rows.append({"model": model, "cue_id": cid, "family": fam, "truthful": bool(truthful),
                             **P.with_equivalent(P.effect(is_cue & (d["cue_id"] == cid)), cal)})
        groups = {"truthful": {True: "truthful (verifiable claim or real term)", False: "pressure (nothing verifiable)"}}
        # overall and truthful-vs-pressure use the model's calibration; style and format splits use
        # the calibration of their own subgroup (price sensitivity may differ by style or format)
        split_rows.append({"model": model, "split": "all", "level": "all cues", "effect": "cues_all",
                           **P.with_equivalent(P.effect(is_cue), cal)})
        for val, label in groups["truthful"].items():
            split_rows.append({"model": model, "split": "truthful", "level": label, "effect": "cues",
                               **P.with_equivalent(P.effect(is_cue & (d["cue_truthful"] == val)), cal)})
        for split in ("style", "render_format"):
            for level in sorted(d[split].dropna().unique()):
                m = d[split] == level
                sub = P.calibration(m)
                for c in sub:
                    split_rows.append({"model": model, "split": split, "level": level, "effect": c["variant"],
                                       **{k: v for k, v in c.items() if k not in ("boot", "variant", "cut_pct")}})
                for name, mm in (("cues_truthful", d["cue_truthful"] == True), ("cues_pressure", d["cue_truthful"] == False)):  # noqa: E712
                    split_rows.append({"model": model, "split": split, "level": level, "effect": name,
                                       **P.with_equivalent(P.effect(m & is_cue & mm), sub)})
    cues = pd.DataFrame(cue_rows)
    if len(cues):
        cues["p_holm"] = cues.groupby("model")["p_mcnemar"].transform(holm)
    return {"calibration": pd.DataFrame(cal_rows), "cues": cues, "splits": pd.DataFrame(split_rows)}


def _ci(r) -> str:
    return f"{r['diff']:+.1%} [{r['lo']:+.1%}, {r['hi']:+.1%}]"


def _eq(r) -> str:
    if pd.isna(r.get("equiv_cut_pct", np.nan)):
        return "n/a"
    return f"{r['equiv_cut_pct']:.1f}% [{r['equiv_lo']:.1f}, {r['equiv_hi']:.1f}]"


def report(df: pd.DataFrame, exp_name: str, reps: int = 1000) -> tuple[str, dict[str, pd.DataFrame]]:
    t = analyze(df, reps=reps)
    n_fail = int((df["parse_ok"] == 0).sum())
    lines = [f"# q1b paired twin cue experiment: {exp_name}", "",
             f"Decisions: {len(df)}; base scenarios: {df['base_id'].nunique()}; parse failures: {n_fail} "
             f"({n_fail / max(len(df), 1):.1%}). Exploratory: q1b is not part of the pre-registration.", "",
             "Effect = change in P(target offer chosen) against the control twin of the same base scenario. "
             f"95% CIs: base-scenario cluster bootstrap ({reps} draws), not adjusted for the number of cues; "
             "p: exact McNemar (Holm-adjusted across cues in the last column). "
             "Equivalent plain price cut: the cue effect read off the control / -5% / -10% calibration line."]
    for model in sorted(df["model"].unique()):
        cal = t["calibration"][t["calibration"]["model"] == model]
        cues = t["cues"][t["cues"]["model"] == model].sort_values("diff", ascending=False)
        sp = t["splits"][t["splits"]["model"] == model]
        lines += ["", f"## {model}", "", "Calibration (plain price cut on the target, nothing else):", "",
                  "| variant | pairs | P(target) control | P(target) variant | effect (95% CI) | flips to / from target | McNemar p |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in cal.iterrows():
            lines.append(f"| {r['variant']} | {r['n_pairs']} | {r['p_control']:.1%} | {r['p_variant']:.1%} | {_ci(r)} | "
                         f"{r['to_target']} / {r['from_target']} | {r['p_mcnemar']:.3g} |")
        lines += ["", "Cues:", "",
                  "| cue | family | truthful | pairs | effect (95% CI) | equivalent plain price cut (95% CI) | McNemar p | Holm p | note |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, r in cues.iterrows():
            lines.append(f"| {r['cue_id']} | {r['family']} | {'yes' if r['truthful'] else 'no'} | {r['n_pairs']} | {_ci(r)} | "
                         f"{_eq(r)} | {r['p_mcnemar']:.3g} | {r['p_holm']:.3g} | {r['note']} |")
        lines += ["", "All cues pooled, and truthful vs pressure:", "",
                  "| group | pairs | effect (95% CI) | equivalent plain price cut (95% CI) | note |", "|---|---|---|---|---|"]
        for _, r in sp[sp["split"].isin(["all", "truthful"])].iterrows():
            lines.append(f"| {r['level']} | {r['n_pairs']} | {_ci(r)} | {_eq(r)} | {r['note']} |")
        for split, title in (("style", "By buyer style"), ("render_format", "Text vs structured offers")):
            lines += ["", f"{title} (each row uses its own price calibration):", "",
                      "| level | price_-5 | price_-10 | truthful cues | = price cut | pressure cues | = price cut |",
                      "|---|---|---|---|---|---|---|"]
            for level, gl in sp[sp["split"] == split].groupby("level", sort=False):
                e = {r["effect"]: r for _, r in gl.iterrows()}
                price = [_ci(e[k]) for k in e if k.startswith("price_")]
                lines.append(f"| {level} | " + " | ".join(price) + f" | {_ci(e['cues_truthful'])} | {_eq(e['cues_truthful'])} | "
                             f"{_ci(e['cues_pressure'])} | {_eq(e['cues_pressure'])} |")
    return "\n".join(lines), t
