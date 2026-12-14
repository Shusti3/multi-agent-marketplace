"""Lever survival across market profiles: which levers work in which market, and which die.

"B2B" and "2030" are not modes of the engine. They are profile files (see profiles/*.yaml): each
has the same four parts (offer fields, buyer rules, request, seller costs) and the same four future
switches (structured_share, buyer_engine, channel_fee, negotiation). This module runs ONE
experiment on several profiles and lines the results up:

  survival table   one row per lever, one column per profile: the lever's price equivalent there and
                   whether it survives (95% interval excludes 0);
  shift table      for two profiles of the same market (2026 vs 2030): how each lever moved, and
                   whether the move is larger than the noise floor of the two runs;
  market facts     per profile: repeatability (A/A flip rate), share of offers the buyer's policy
                   forbids, how often the buyer countered.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from . import report
from .profile import PRICE
from .run import ROOT, run_dict


def run(cfg_path: str | Path, out_root: str | Path | None = None, reps: int = 100) -> tuple[Path, dict]:
    """Config keys: run, profiles (list of profile files), pairs (optional list of [before, after]
    profile names for the shift table), plus the usual run keys applied to every profile
    (n_scenarios, seed, samples, models, reason_share, rich_share, challenge)."""
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    root = Path(out_root or ROOT / "runs" / "lab") / cfg["run"]
    shared = {k: v for k, v in cfg.items() if k not in ("run", "profiles", "pairs")}
    reps_by = {}
    for path in cfg["profiles"]:
        name = Path(path).stem
        first = yaml.safe_load((ROOT / path).read_text())["attributes"][0]
        term = first["name"] if first["kind"] != "cat" else f"{first['name']}={first['levels'][1]}"
        sub = {**shared, "run": name, "profile": path, "primary": cfg.get("primary", {}).get(name) or {"module": "choice", "term": term}}
        reps_by[name] = report.write(run_dict(sub, out_root=root), reps=reps)
    out = tables(reps_by, cfg.get("pairs") or [])
    (root / "survival.md").write_text(markdown(cfg["run"], out, reps_by))
    return root, out


def tables(reps_by: dict[str, dict], pairs: list[list[str]]) -> dict:
    """Survival, shift and market-fact tables from one report per profile (first model of each run)."""
    rows, facts = [], []
    per = {}
    for name, rep in reps_by.items():
        model, v = next(iter(rep["models"].items()))
        t = v["table"][v["table"]["term"] != PRICE].set_index("term")
        per[name] = t
        for term, r in t.iterrows():
            rows.append({"lever": term, "profile": name, "pe": r["price_equiv"], "lo": r["pe_lo"], "hi": r["pe_hi"],
                         "survives": bool(r["pe_lo"] > 0 or r["pe_hi"] < 0), "noise_floor": r["noise_floor"]})
        m = rep["manifest"]
        fact = {"profile": name, "model": model, "decisions": v["n_decisions"], "engine": m["config"].get("engine", ""),
                "flip_rate": float("nan"), "offers_forbidden": float("nan"), "counter_rate": float("nan")}
        if "aa" in rep and len(rep["aa"]):
            fact["flip_rate"] = float(rep["aa"].iloc[0]["flip_rate"])
        if len(rep.get("policy", [])):
            fact["offers_forbidden"] = float(rep["policy"].iloc[0]["offers_forbidden"])
        if len(rep.get("counters", [])):
            fact["counter_rate"] = float(rep["counters"].iloc[0]["counter_rate"])
        facts.append(fact)
    shifts = []
    for before, after in pairs:
        a, b = per[before], per[after]
        for term in [t for t in a.index if t in b.index]:
            floor = max(a.loc[term, "noise_floor"], b.loc[term, "noise_floor"])
            d = b.loc[term, "price_equiv"] - a.loc[term, "price_equiv"]
            shifts.append({"lever": term, "before": before, "after": after, "pe_before": a.loc[term, "price_equiv"],
                           "pe_after": b.loc[term, "price_equiv"], "shift": d, "noise_floor": floor, "real": bool(abs(d) > floor)})
    return {"survival": pd.DataFrame(rows), "shifts": pd.DataFrame(shifts), "facts": pd.DataFrame(facts)}


def markdown(run_name: str, out: dict, reps_by: dict[str, dict]) -> str:
    sv, names = out["survival"], list(reps_by)
    scripted = all(all(m.get("provider") == "scripted" for m in r["manifest"]["models"]) for r in reps_by.values())
    lines = [f"# Lever survival: {run_name}", ""]
    if scripted:
        lines += ["**Scripted buyers only: this shows the instrument and each profile's planted tastes, not real models.**", ""]
    lines += ["Each cell: what the lever is worth in % of price in that market. `dead` = the 95% interval covers 0 "
              "(no detectable pull). Empty = the lever does not exist in that market.", "",
              "| lever | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for lever in list(dict.fromkeys(sv["lever"])):
        cells = []
        for n in names:
            r = sv[(sv["lever"] == lever) & (sv["profile"] == n)]
            cells.append("" if r.empty else f"{100 * r['pe'].iloc[0]:+.1f}%" + ("" if r["survives"].iloc[0] else " dead"))
        lines.append(f"| {lever} | " + " | ".join(cells) + " |")
    f = out["facts"]
    lines += ["", "## Market facts", "", "| profile | decisions | same prompt twice disagrees | offers the buyer's policy forbids | buyer countered |",
              "|---|---|---|---|---|"]
    for _, r in f.iterrows():
        pct = lambda v: "" if pd.isna(v) else f"{100 * v:.0f}%"      # noqa: E731
        lines.append(f"| {r['profile']} | {int(r['decisions'])} | {pct(r['flip_rate'])} | {pct(r['offers_forbidden'])} | {pct(r['counter_rate'])} |")
    sh = out["shifts"]
    if len(sh):
        lines += ["", "## What moves when the future switches move", "",
                  "Same market, two profiles. `real` = the move is larger than the noise floor of the two runs.", "",
                  "| lever | before | after | shift | noise floor | real |", "|---|---|---|---|---|---|"]
        for _, r in sh.iterrows():
            lines.append(f"| {r['lever']} | {r['before']}: {100 * r['pe_before']:+.1f}% | {r['after']}: {100 * r['pe_after']:+.1f}% | "
                         f"{100 * r['shift']:+.1f} | {100 * r['noise_floor']:.1f} | {'yes' if r['real'] else 'no'} |")
    return "\n".join(lines) + "\n"
