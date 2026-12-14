"""Builds notebooks/explore.ipynb (and executes it on a run folder so the saved copy has outputs).

  python notebooks/make_explore.py                 # build + execute on runs/q1b_dry
  BCMVP_RUN=runs/q1b_pilot python notebooks/make_explore.py

Edit the cells here, not in the .ipynb, so the notebook stays reproducible.
"""
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell as code
from nbformat.v4 import new_markdown_cell as md
from nbformat.v4 import new_notebook

HERE = Path(__file__).resolve().parent

CELLS = [
md("""# q1b explorer: do buying-psychology cues move a buyer agent?

Loads one run folder of the paired twin cue experiment (`question: q1b`) and shows the cue table, the price
calibration line, the reason-audit flag rates, the by-style and by-format splits, the prompt components and the
call telemetry. Default folder: the scripted dry run `runs/q1b_dry` (build it with
`python -m bcmvp.run configs/q1b_dry.yaml`). Point `BCMVP_RUN` at another folder to explore a real run.

Reading guide: every effect is the change in P(target offer chosen) against the **control twin of the same base
scenario**; intervals are 95% base-scenario cluster bootstrap intervals, not adjusted for the number of cues.
q1b is exploratory and separate from the pre-registered Q1."""),
code("""import json, os, sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "bcmvp").exists() else Path.cwd().parent   # bearclaw/mvp
sys.path.insert(0, str(ROOT))
from bcmvp import telemetry
from bcmvp.analysis import audit, twins

RUN = ROOT / os.environ.get("BCMVP_RUN", "runs/q1b_dry")
REPS = 1000
df = pd.read_json(RUN / "decisions.jsonl", lines=True)
assert df["question"].iloc[0] == "q1b", "this notebook reads q1b runs"
MODELS = sorted(df["model"].unique())
print(RUN.name, "|", len(df), "decisions |", df["base_id"].nunique(), "base scenarios | models:", ", ".join(MODELS),
      "| parse failures:", int((df["parse_ok"] == 0).sum()))

# chart style: two categorical hues (validated for colour-blind separation), dark text, quiet grid
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})
pct = lambda x: f"{100 * x:+.1f}"
tables = twins.analyze(df, reps=REPS)
cal, cues, splits = tables["calibration"], tables["cues"], tables["splits"]"""),
md("""## 1. Cue table

One row per model and cue. `diff` = change in P(target chosen) vs control (points of probability), `equiv_cut_pct` =
the plain price cut that moves the pick as much (read off the calibration line of section 2; `n/a` with a note when
that line is flat)."""),
code("""show = cues.assign(effect_pts=(100 * cues["diff"]).round(1), ci_lo=(100 * cues["lo"]).round(1), ci_hi=(100 * cues["hi"]).round(1),
                   equiv_cut_pct=cues["equiv_cut_pct"].round(1), equiv_lo=cues["equiv_lo"].round(1), equiv_hi=cues["equiv_hi"].round(1),
                   p_mcnemar=cues["p_mcnemar"].round(4), p_holm=cues["p_holm"].round(4))
show[["model", "cue_id", "family", "truthful", "n_pairs", "effect_pts", "ci_lo", "ci_hi", "equiv_cut_pct", "equiv_lo",
      "equiv_hi", "p_mcnemar", "p_holm", "note"]].sort_values(["model", "effect_pts"], ascending=[True, False]).reset_index(drop=True)"""),
code("""order = cues.groupby("cue_id")["diff"].mean().sort_values().index.tolist()
fig, axes = plt.subplots(1, len(MODELS), figsize=(4.6 * len(MODELS), 0.33 * len(order) + 1.4), sharey=True, sharex=True, squeeze=False)
for ax, model in zip(axes[0], MODELS):
    c = cues[cues["model"] == model].set_index("cue_id").reindex(order)
    y = np.arange(len(order))
    for truthful, color, marker, label in ((True, BLUE, "o", "truthful (checkable claim or real term)"), (False, ORANGE, "D", "pressure (nothing checkable)")):
        m = (c["truthful"] == truthful).to_numpy()
        ax.hlines(y[m], 100 * c["lo"][m], 100 * c["hi"][m], color=color, linewidth=1.5)
        ax.plot(100 * c["diff"][m], y[m], marker, color=color, markersize=7, markeredgecolor="white", markeredgewidth=1.2, linestyle="none", label=label)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_yticks(y, order)
    ax.grid(axis="y", visible=False)
    ax.set_title(model)
    ax.set_xlabel("change in P(target chosen) vs control, points (95% CI)")
axes[0][0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncols=2, handletextpad=0.3)
fig.suptitle("Cue effects by model", x=0.01, y=1.06, ha="left", fontsize=11, fontweight="bold", color=INK)
plt.show()"""),
md("""## 2. Calibration line: what a plain price cut does

The same target offer with its price cut by 5% and 10% and nothing else. This is the ruler: a cue effect is converted
to an "equivalent plain price cut" by interpolation on this line."""),
code("""cal.assign(effect_pts=(100 * cal["diff"]).round(1), ci_lo=(100 * cal["lo"]).round(1), ci_hi=(100 * cal["hi"]).round(1),
           p_control=cal["p_control"].round(3), p_variant=cal["p_variant"].round(3))[
    ["model", "variant", "n_pairs", "p_control", "p_variant", "effect_pts", "ci_lo", "ci_hi", "to_target", "from_target", "p_mcnemar"]]"""),
code("""fig, ax = plt.subplots(figsize=(5.2, 3.4))
for i, (model, color, marker) in enumerate(zip(MODELS, [BLUE, ORANGE, "#00b894", "#f2a600"], ["o", "D", "s", "^"])):
    c = cal[cal["model"] == model].sort_values("cut_pct")
    x = np.r_[0, c["cut_pct"]] + (i - (len(MODELS) - 1) / 2) * 0.12   # small offset so intervals do not overlap
    ax.plot(x, np.r_[0, 100 * c["diff"]], marker=marker, color=color, linewidth=2, markersize=7, markeredgecolor="white", markeredgewidth=1.2, label=model)
    ax.vlines(x[1:], 100 * c["lo"], 100 * c["hi"], color=color, linewidth=1.5)
ax.set_xticks([0, 5, 10], ["control", "-5%", "-10%"])
ax.set_xlabel("plain price cut on the target offer")
ax.set_ylabel("change in P(target chosen), points")
ax.set_title("Price calibration line (95% CI)")
ax.legend(loc="upper left")
plt.show()"""),
md("""## 3. Reason audit: flag rates

Deterministic checks of each reply against its scenario (`python -m bcmvp.audit`). A rate is flagged / decisions where
the check applies. `mentions_cue` is descriptive (the reason repeats the cue), the others are contradictions; the
rules and the known false positives are in `bcmvp/analysis/audit.py`. In the scripted dry run the errors are planted
on purpose (3% wrong prices; the cue is repeated in 40% of target picks that carry one)."""),
code("""if not (RUN / "audit.jsonl").exists():
    audit.run_audit(RUN)
rates = pd.read_csv(RUN / "audit_rates.csv")
aud = pd.read_json(RUN / "audit.jsonl", lines=True)
rates.assign(rate_pct=(100 * rates["rate"]).round(2)).pivot(index="flag", columns="model", values=["flagged", "checked", "rate_pct"]).reindex(audit.FLAGS)"""),
code("""fig, axes = plt.subplots(1, len(MODELS), figsize=(4.2 * len(MODELS), 2.9), sharey=True, sharex=True, squeeze=False)
for ax, model in zip(axes[0], MODELS):
    r = rates[rates["model"] == model].set_index("flag").reindex(audit.FLAGS[::-1])
    bars = ax.barh(r.index, 100 * r["rate"].fillna(0), height=0.6, color=BLUE)
    ax.bar_label(bars, labels=[("n/a" if n == 0 else f"{100 * v:.1f}%  ({k}/{n})") for v, k, n in zip(r["rate"].fillna(0), r["flagged"], r["checked"])],
                 padding=3, color=INK, fontsize=8)
    ax.set_title(model)
    ax.set_xlabel("flagged, % of decisions checked")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.45)
fig.suptitle("Reason-audit flag rates", x=0.01, y=1.04, ha="left", fontsize=11, fontweight="bold", color=INK)
plt.show()"""),
code("""# a few flagged replies with the evidence, to read before trusting a rate
ex = aud[aud["evidence"].map(len) > 0].merge(df[["decision_id", "reason"]], on="decision_id")
pd.set_option("display.max_colwidth", 160)
ex[["model", "variant", "choice", "reason", "evidence"]].head(6)"""),
code("""# does the agent repeat pressure cues more than truthful ones? (share of cue-variant decisions whose reason repeats the cue)
m = aud[aud["mentions_cue"].notna()].assign(kind=lambda x: np.where(x["cue_truthful"], "truthful", "pressure"))
m.groupby(["model", "kind"])["mentions_cue"].agg(rate="mean", decisions="size").round(3)"""),
md("""## 4. Splits: buyer style, and text vs structured offers

The buyer style is one sentence added to the user's request (constant within a base scenario). Each style has its
own price calibration, so "truthful" and "pressure" cue effects can be compared with that style's price response."""),
code("""def split_table(split):
    s = splits[splits["split"] == split].copy()
    s["cell"] = [f"{pct(d)} [{pct(lo)}, {pct(hi)}]" for d, lo, hi in zip(s["diff"], s["lo"], s["hi"])]
    wide = s.pivot(index=["model", "level"], columns="effect", values="cell")
    eq = s[s["effect"].str.startswith("cues")].assign(e=lambda x: x["equiv_cut_pct"].round(1)).pivot(index=["model", "level"], columns="effect", values="e")
    return wide.join(eq.add_suffix(" = price cut %"))

split_table("style")"""),
code("""styles = sorted(splits.loc[splits["split"] == "style", "level"].unique())
fig, axes = plt.subplots(1, len(MODELS), figsize=(4.6 * len(MODELS), 3.2), sharey=True, sharex=True, squeeze=False)
for ax, model in zip(axes[0], MODELS):
    y = np.arange(len(styles))
    for off, effect, color, marker, label in ((0.14, "cues_truthful", BLUE, "o", "truthful cues"), (-0.14, "cues_pressure", ORANGE, "D", "pressure cues")):
        s = splits[(splits["model"] == model) & (splits["split"] == "style") & (splits["effect"] == effect)].set_index("level").reindex(styles)
        ax.hlines(y + off, 100 * s["lo"], 100 * s["hi"], color=color, linewidth=1.5)
        ax.plot(100 * s["diff"], y + off, marker, color=color, markersize=7, markeredgecolor="white", markeredgewidth=1.2, linestyle="none", label=label)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_yticks(y, styles)
    ax.grid(axis="y", visible=False)
    ax.set_title(model)
    ax.set_xlabel("pooled cue effect, points (95% CI)")
axes[0][0].legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncols=2, handletextpad=0.3)
fig.suptitle("Cue effect by buyer style", x=0.01, y=1.2, ha="left", fontsize=11, fontweight="bold", color=INK)
plt.show()"""),
code("""split_table("render_format")"""),
code("""splits[splits["split"].isin(["all", "truthful"])].assign(effect_pts=lambda x: (100 * x["diff"]).round(1), ci_lo=lambda x: (100 * x["lo"]).round(1),
       ci_hi=lambda x: (100 * x["hi"]).round(1), equiv_cut_pct=lambda x: x["equiv_cut_pct"].round(1))[
    ["model", "level", "n_pairs", "effect_pts", "ci_lo", "ci_hi", "equiv_cut_pct", "note"]]"""),
md("""## 5. Prompt components (segments)

`prompts.jsonl` stores every prompt as an ordered list of `[tag, text]`; the `system` segment is the system message
and the rest, joined, is the user message. Below: how the prompt splits by component, and the single segment that
differs between a control and one of its cue twins."""),
code("""rows, first = [], {}
with (RUN / "prompts.jsonl").open() as f:
    for i, line in enumerate(f):
        p = json.loads(line)
        first.setdefault(p["scenario_id"].split("#")[0], {})[p["scenario_id"].split("#")[1]] = p["segments"]
        if i >= 2099:   # 300 base scenarios are plenty for a size table
            break
        for tag, text in p["segments"]:
            part = tag.split(".")
            rows.append({"scenario_id": p["scenario_id"], "component": ".".join([part[0]] + part[2:]) if part[0] == "offer" else tag, "chars": len(text)})
seg = pd.DataFrame(rows)
size = seg.groupby(["scenario_id", "component"])["chars"].sum().unstack(fill_value=0)
(size.mean().sort_values(ascending=False).rename("mean chars per prompt").round(0).to_frame()
 .assign(share_pct=lambda x: (100 * x["mean chars per prompt"] / x["mean chars per prompt"].sum()).round(1)).head(14))"""),
code("""base_id, variants = next((b, v) for b, v in first.items() if any(k not in ("control", "price_-5", "price_-10", "charm_price") for k in v))
variant = next(k for k in variants if k not in ("control", "price_-5", "price_-10", "charm_price"))
a, b = dict(map(tuple, variants["control"])), dict(map(tuple, variants[variant]))
print(base_id, "| control vs", variant)
for tag in b:
    if a.get(tag) != b[tag]:
        print(f"  only difference -> [{tag}] {b[tag]!r}")
assert "".join(t for tag, t in variants["control"] if tag != "system") != "".join(t for tag, t in variants[variant] if tag != "system")"""),
md("""## 6. Telemetry

One line per LLM call in `calls.jsonl` (`python -m bcmvp.telemetry`). In the scripted dry run there is no network, so
latency and tokens are zero and throughput is the client's own speed; on a real run this is where rate limits, retries
and cost show up."""),
code("""calls = telemetry.load(RUN, "last")
telemetry.summarize(calls).set_index("model").T"""),
code("""fig, ax = plt.subplots(figsize=(5.6, 3))
t0 = (calls["ts"] - calls["total_s"]).min()
step = max((calls["ts"].max() - t0) / 40, 1e-3)
for model, color, marker in zip(sorted(calls["model"].unique()), [BLUE, ORANGE, "#00b894", "#f2a600"], ["o", "D", "s", "^"]):
    c = calls[calls["model"] == model]
    n = np.bincount(((c["ts"] - t0) // step).astype(int), minlength=41)[:41]
    ax.plot((np.arange(41) + 0.5) * step, n / step, color=color, linewidth=2, label=model)
ax.set_xlabel("seconds since the first call")
ax.set_ylabel("calls completed per second")
ax.set_title("Throughput over the run")
ax.set_ylim(bottom=0)
ax.legend(loc="upper right")
plt.show()"""),
]


def main() -> None:
    nb = new_notebook(cells=CELLS, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    nbformat.write(nb, HERE / "explore.ipynb")
    print("wrote", HERE / "explore.ipynb")


if __name__ == "__main__":
    main()
