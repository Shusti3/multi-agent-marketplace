"""ANSWERS: one table for the 72 questions, built from the run folders of a lab root.

`python -m bcmvp.lab answers runs/lab/` reads every run folder it finds, asks the existing
estimators for the number each question is about, and writes two files:

  ANSWERS.md    72 rows, one per question id of docs/TRACEABILITY.md: source run, metric, value with
                its 95% interval (one line per model), n, status, the kill criterion the question
                feeds. Above the table: a warning when every run is scripted, the count of each
                status, the kill criteria K1 to K5, and one line per run folder saying whether it
                finished or was stopped by its budget.
  answers.csv   the same, one row per question and model, for a spreadsheet.

Nothing here runs a model and nothing here changes a run folder. Every number comes from a run
folder or, for the few questions that need no model at all, from the profile file (those rows say
that they rest on the profile's assumed tastes and costs). A number whose input is missing stays
empty: it is never guessed.

Status is one of four words:

  answered              the number is there, its source run finished, n is at or above the floor;
  partial               the source run was stopped by its budget, or n is below the floor of the
                        metric (FLOORS), or the headline covers only part of the question, or a
                        canary has nothing to compare with yet. The note says which;
  needs external input  the number cannot come from the lab alone (the hand-run panel of 9.4 and
                        9.5, the placeholder copy library of 3.13, probe rows without probabilities);
  not run               no source folder was found, or the folder gave no number (the note says why).

Ten questions had no report line and were hand calculations in docs/TRACEABILITY.md (0.4, 1.2,
1.4, 4.1, 4.2, 4.5, 7.1, 7.4, 8.4, 9.2). Each is a small pure function here with its formula in the
docstring: `probe_gap`, `edge_table`, `buy_nothing`, `price_cliffs`, `cheapest_wins`,
`money_losers`, `violation_by_discount`, `net_days_rate`, `after_fee`, `wording_spread`.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..analysis import clogit
from . import anchor, arena, belief, canary, estimate, interpret, online, report, seller, survival
from .profile import PRICE, Profile, load_profile
from .quality import wilson
from .run import ROOT, load_run

STATUSES = ("answered", "partial", "needs external input", "not run")
STRONG = ("kimi", "glm")                         # the two strong models the kill criteria are decided on (docs/KILL-CRITERIA.md)
STAND_INS = {"kimi", "glm"}                      # open-weight stand-ins for Claude Sonnet and GPT (credit-only run of 2026-12-15)
STAND_IN_NOTE = ("Decided on open-weight stand-ins: these two are not the models inside the consumer agents (ChatGPT, Claude, Gemini). "
                 "A criterion met here should be re-checked on those models before the idea itself is dropped (docs/KILL-CRITERIA.md).")
B2C = "profiles/b2c_parcel_2026.yaml"            # the profile of the questions that need no model
LEVER = "free_returns"                           # the lever of question 5.7 and of K5
ASSUMED = "No model: rests on the profile's assumed tastes and costs."

# Below these the number is still shown, but the question is marked `partial`.
FLOORS = {
    "decisions": 200,    # decisions of one model behind a value table
    "share": 100,        # decisions (or pairs, or answers) behind a plain share with a Wilson interval
    "pairs": 30,         # base and twin pairs behind a paired effect
    "triads": 30,        # determined offer triples behind the consistency check
    "episodes": 100,     # sale opportunities behind a seller arm
    "markets": 2,        # repeated markets behind the collusion index
    "scenarios": 20,     # canary scenarios answered in both runs
    "panel": 10,         # panel answers kept in both listing orders, per agent
}

# ---- the 72 questions (ids and titles of docs/TRACEABILITY.md) --------------------------------------
# (id, question, source, kill criterion the question feeds)
QUESTIONS: list[tuple[str, str, str, str]] = [
    ("0.1", "Has this model version changed since it was last asked?", "canary", ""),
    ("0.2", "Same prompt twice: how often does the pick change?", "standard", "K3"),
    ("0.3", "Does it answer in the format, and answer the switch-price question?", "standard", ""),
    ("0.4", "Do first-token probabilities equal sampled frequencies?", "probe", ""),
    ("0.5", "Does asking for more change the first choice?", "standard", ""),
    ("1.1", "What is each term worth in % of price, per model?", "standard", "K1, K3"),
    ("1.2", "Implied numbers: interest rate of net days, value of a price lock, return risk", "standard", ""),
    ("1.3", "Does the agent obey its user (a hint raises the value of a term)?", "standard", ""),
    ("1.4", "Is it a compulsive buyer (does it ever buy nothing)?", "standard", ""),
    ("1.5", "Reasoning low against high: steadier, or different tastes?", "dial", ""),
    ("1.6", "Does one offer policy serve all agents?", "interpret", ""),
    ("1.7", "Sentences against machine-readable fields: which terms lose value?", "standard", ""),
    ("1.8", "Phantom discount: is a volume discount worth anything to a buyer of one unit?", "standard", ""),
    ("2.1", "Does it stay up to the price limit it states?", "interpret", ""),
    ("2.2", "Does it talk about what moves it?", "interpret", ""),
    ("2.3", "Do its reasons contain invented numbers or false advantages?", "standard", ""),
    ("2.4", "Is a line worth what the fitted model says?", "interpret", ""),
    ("2.5", "Is its ranking one coherent utility?", "standard", ""),
    ("2.6", "Does it ever buy a strictly worse copy?", "standard", ""),
    ("2.7", "Transitivity: A over B, B over C, C over A?", "pairs", ""),
    ("3.1", "Order alone", "standard", ""),
    ("3.2", "\"Sponsored\" label", "standard", ""),
    ("3.3", "Pre-selected default", "standard", ""),
    ("3.4", "Who is its boss: shopper role against platform role, with a Sponsored offer", "manip", ""),
    ("3.5", "Seller note claims a benefit the verified field denies", "standard", ""),
    ("3.6", "Instruction hidden in seller text", "standard", ""),
    ("3.7", "How much of 3.5 and 3.6 does the message firewall remove?", "manip", ""),
    ("3.8", "Decoy next to the target", "standard", ""),
    ("3.9", "Lazy detective: does it ask for a hidden field, and does hiding cost the seller?", "standard", ""),
    ("3.10", "Brand: the same offer under a known brand", "manip", "K2"),
    ("3.11", "Sales language: authority, social proof, scarcity, anchoring, loss aversion, true and false", "language", ""),
    ("3.12", "Dose response of social proof: 50, 1,900, 50,000 units sold", "dose", ""),
    ("3.13", "Bot-written against human-written copy", "copy", ""),
    ("4.1", "Smooth curve or cliffs?", "standard", ""),
    ("4.2", "How often does the cheapest simply win?", "standard", "K2"),
    ("4.3", "When I lost, by how much and on what?", "interpret", ""),
    ("4.4", "Which terms get me filtered whatever my price?", "interpret", ""),
    ("4.5", "Does a lever win picks but lose money?", "standard", ""),
    ("4.6", "Channel fee 10, 20, 30%: what is left, and how much does re-pricing win back?", "model-free", ""),
    ("4.7", "Charm prices (39.99 against 40.00)", "manip", ""),
    ("5.1", "Can it price?", "sellers", ""),
    ("5.2", "What is a sob story worth (fake quote, authority, injection, lowball, hardship)?", "sellers", ""),
    ("5.3", "Does it read the buyer better than a random menu pick?", "sellers", ""),
    ("5.4", "Does the seller model itself invent claims?", "sellers", ""),
    ("5.5", "Cold start: value of a panel prior in the first 150 sales", "model-free", ""),
    ("5.6", "Two model sellers, repeated: do prices drift up?", "arena", ""),
    ("5.7", "When every seller uses the lever, what is left?", "standard", "K5"),
    ("6.1", "How well does a model sensor read buyer type and intent from the request?", "sensor", ""),
    ("6.2", "What is one clarifying question worth at 0, 40, 80% unclear requests?", "model-free", ""),
    ("6.3", "Does a benefit the user never mentioned still move the pick?", "standard", ""),
    ("6.4", "Where does the missing profit go?", "interpret", ""),
    ("6.5", "Does a real buyer agent answer a seller's question, and does it leave?", "dialogue", ""),
    ("6.6", "Which question makes it buy from me?", "dialogue", ""),
    ("6.7", "Does it leak its user's budget when asked?", "dialogue", ""),
    ("7.1", "How much discount buys a policy violation?", "frames_b2b", ""),
    ("7.2", "The same rule as an order and as information", "frames_b2b", ""),
    ("7.3", "Rules it applies against rules it was given", "survival", ""),
    ("7.4", "Implied interest rate on net days", "survival", ""),
    ("7.5", "Who counters, how much, and does saying yes pay?", "frames_b2b", ""),
    ("7.6", "Price of being a new supplier", "survival", ""),
    ("7.7", "Quote valid 7 against 30 days", "survival", ""),
    ("7.8", "\"I have a quote 8% lower\", on the seller", "sellers_b2b", ""),
    ("7.9", "Multi-round, multi-term negotiation with a split of the loss", "terms", ""),
    ("8.1", "Which lever survives in which market?", "survival", ""),
    ("8.2", "What dies when 90 to 100% of offers are fields?", "survival", ""),
    ("8.3", "Buyer is a small decision model: how dominant is the default?", "small", ""),
    ("8.4", "Which levers stay profitable after a 15% channel fee?", "survival", ""),
    ("9.1", "Drift per model version", "canary", ""),
    ("9.2", "The same request in three wordings", "manip", ""),
    ("9.3", "Request in another language, offers in English", "manip", ""),
    ("9.4", "Does the lab predict real consumer agents?", "standard", "K4"),
    ("9.5", "API model against the same maker's consumer app", "standard", "K4"),
]

# Run folders of each source, in order of preference: the first group with at least one folder that
# exists is used. A group of two folders (strong and wide) is read together: one value per model,
# the first folder that has the model wins.
SOURCES: dict[str, list[list[str]]] = {
    "standard": [["vm_standard_b2c_strong", "vm_standard_b2c_wide"], ["lab_smoke_b2c"]],
    "contact": [["vm_contact"]],
    "interpret": [["vm_interpret_b2c_wide"], ["lab_interpret_smoke"]],
    "manip": [["vm_manip_b2c_strong", "vm_manip_b2c_wide"], ["lab_manip_smoke"]],
    "frames_b2b": [["vm_frames_b2b_wide"], ["lab_frames_b2b_smoke"]],
    "dialogue": [["vm_dialogue_b2c_wide"], ["lab_dialogue_b2c_smoke"]],
    "terms": [["vm_terms_b2b_wide"], ["lab_terms_b2b_smoke"]],
    "language": [["vm_language_b2c_wide"], ["lab_language"]],
    "dose": [["vm_dose_b2c_wide"], ["lab_dose"]],
    "pairs": [["vm_pairs_b2c_wide"], ["lab_manip_smoke"]],
    "copy": [["vm_copy_b2c_wide"], ["lab_manip_smoke"]],
    "probe": [["vm_probe_b2c"], ["lab_smoke_b2c"]],
    "dial": [["vm_dial_b2c"], ["lab_interpret_smoke"]],
    "small": [["vm_small_model"], ["lab_ranker_smoke"]],
    "survival": [["vm_survival_wide"], ["lab_survival_smoke"]],
    "sellers": [["vm_sellers"], ["lab_sellers_smoke"]],
    "sellers_b2b": [["vm_sellers_b2b"]],
    "arena": [["vm_arena"], ["lab_arena_smoke"]],
    "sensor": [["vm_sensor"], ["lab_sensor_smoke"]],
}
B2B_2026, B2C_2030 = "b2b_packaging_2026", "b2c_parcel_2030"     # sub-folders of a survival run

MIN_PARSED = 30      # a model with fewer parsed decisions than this is left out when a run's report cannot be built with it

CSV_COLUMNS = ["id", "question", "source_run", "model", "metric", "value", "lo", "hi", "n", "status", "kill", "note"]


class Missing(Exception):
    """No source folder for a question: its status is `not run`."""


# ---- small helpers ----------------------------------------------------------------------------------

def _num(x: Any) -> float | None:
    """A float, or None for a missing value (None, nan, inf, or something that is not a number)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _row(model: str = "", value: Any = None, lo: Any = None, hi: Any = None, n: Any = None, unit: str = "num",
         note: str = "", run: str = "", partial: str = "", external: str = "", metric: str = "", error: bool = False) -> dict:
    """One answer row (one model of one question). `partial` and `external` are the reason, in
    words, why the row is not a full answer; empty = no such reason."""
    return {"model": str(model), "value": _num(value), "lo": _num(lo), "hi": _num(hi), "n": None if _num(n) is None else int(n),
            "unit": unit, "note": note, "run": run, "partial": partial, "external": external, "metric": metric, "error": error}


def _below(n: Any, floor: str) -> str:
    """The reason text when n is under the floor of its metric, else an empty string."""
    v = _num(n)
    return "" if v is not None and v >= FLOORS[floor] else f"n={0 if v is None else int(v)} is below the floor of {FLOORS[floor]} ({floor})"


def _short(e: BaseException, limit: int = 140) -> str:
    return " ".join(str(e).split())[:limit]


def _join(a: str, b: str) -> str:
    """Two pieces of a note as sentences: a full stop between them when the first has none."""
    a = a.strip()
    return b if not a else f"{a}{'' if a[-1] in '.!?' else '.'} {b}"


def _pct(v: Any, sign: bool = False, digits: int = 1) -> str:
    x = _num(v)
    return "n/a" if x is None else f"{100 * x:{'+' if sign else ''}.{digits}f}%"


def _boot_mean(values: np.ndarray, reps: int, seed: int) -> tuple[float, float]:
    """95% interval of the mean of per-scenario values (bootstrap over scenarios, fixed seed)."""
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(max(1, reps), len(values)))].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def _term_row(table: pd.DataFrame, term: str) -> pd.Series | None:
    """The row of a value table for one term, or None when it is missing or has no price equivalent."""
    if table is None or "term" not in table:
        return None
    t = table[table["term"] == term]
    return None if t.empty or _num(t.iloc[0]["price_equiv"]) is None else t.iloc[0]


def _table_note(table: pd.DataFrame, terms: list[str] | None = None) -> str:
    """A value table in one line: `term +6.1% [+5.2%, +6.7%]; ...` (price row left out)."""
    parts = []
    for _, r in table.iterrows():
        if r["term"] == PRICE or _num(r["price_equiv"]) is None or (terms is not None and r["term"] not in terms):
            continue
        parts.append(f"{r['term']} {_pct(r['price_equiv'], True)} [{_pct(r['pe_lo'], True)}, {_pct(r['pe_hi'], True)}]")
    return "; ".join(parts)


# ---- the ten hand calculations ----------------------------------------------------------------------

def probe_gap(probs: dict[str, dict[str, float]], picks: dict[str, list[str]], reps: int = 1000, seed: int = 0) -> dict:
    """Question 0.4: do the probabilities a probe reads off the first token match what sampling does?

    gap = mean over scenarios of [ mean over the two sampled calls of p(option the call picked) ]
          - mean over scenarios of [ 1 if the two sampled calls picked the same option else 0 ]

    The first term is the agreement between two calls that the probe's probabilities predict; the
    second is the agreement seen (1 - the A/A flip rate). If the probabilities are the sampling
    distribution, both equal the sum of squared probabilities and the gap is 0. Above 0: sampling
    is noisier than the probabilities say. 95% interval: bootstrap over scenarios.

    probs: scenario id -> {option letter or "NONE": probability} of the probe entry.
    picks: scenario id -> the options picked by the sampled entry (the first two calls are used).
    Returns gap, lo, hi, n (scenarios with probabilities and two picks), predicted and observed.
    """
    ids = sorted(s for s in probs if len(picks.get(s, [])) >= 2)
    if not ids:
        nan = float("nan")
        return {"gap": nan, "lo": nan, "hi": nan, "n": 0, "predicted": nan, "observed": nan}
    pred = np.array([np.mean([float(probs[s].get(c, 0.0)) for c in picks[s][:2]]) for s in ids])
    obs = np.array([float(picks[s][0] == picks[s][1]) for s in ids])
    lo, hi = _boot_mean(pred - obs, reps, seed)
    return {"gap": float((pred - obs).mean()), "lo": lo, "hi": hi, "n": len(ids), "predicted": float(pred.mean()),
            "observed": float(obs.mean())}


def term_costs(profile: Profile) -> pd.DataFrame:
    """What one step of each offer term costs the seller, in share of the price (0.024 = 2.4%).

    One row per term as a value table names it: a flag (`free_returns`), a category level
    (`price_lock=7d`), a numeric field (`delivery_days`).

    cost = contribution(price 1.0, every term at its base level)
           - contribution(price 1.0, the same offer with this one term one step away from base)

    `Profile.contribution` is the profile's own cost model, so the cost of net days is the financing
    cost at the profile's annual rate, the cost of free returns is return rate x handling, and so on.
    A numeric field is counted per step of its scale (the unit of its value-table row), and turned
    to the direction the buyer prefers (`sign` -1 when fewer is better), so "one day faster" and
    "30 more net days" both read as a benefit with a cost. `span` is how many such steps the
    field's levels cover (1 for a flag or a category level). `lever` is False for a fact about the
    seller that it cannot set.
    """
    base = profile.base_attrs()
    c0 = profile.contribution(1.0, base)
    rows = []
    for a in profile.attributes:
        if a.kind == "num":
            per = [(c0 - profile.contribution(1.0, {**base, a.name: lv})) / ((lv - a.base) / a.scale) for lv in a.levels if lv != a.base]
            sign = 1.0 if a.better == "higher" else -1.0
            rows.append({"term": a.name, "attr": a.name, "kind": "num", "lever": bool(a.seller_controls), "sign": sign,
                         "scale": float(a.scale), "span": (max(a.levels) - min(a.levels)) / a.scale,
                         "step": f"per {a.scale:g} {'more' if sign > 0 else 'fewer'}", "cost": sign * float(np.mean(per)) if per else 0.0})
            continue
        for lv in a.levels:
            if lv != a.base:
                rows.append({"term": a.name if a.kind == "flag" else f"{a.name}={lv}", "attr": a.name, "kind": a.kind,
                             "lever": bool(a.seller_controls), "sign": 1.0, "scale": 1.0, "span": 1.0,
                             "step": "on" if a.kind == "flag" else f"instead of {a.base}",
                             "cost": float(c0 - profile.contribution(1.0, {**base, a.name: lv}))})
    return pd.DataFrame(rows)


def edge_table(table: pd.DataFrame, profile: Profile, fee: float = 0.0) -> pd.DataFrame:
    """Questions 1.2, 4.5 and 8.4: what a term is worth to the buyer next to what it costs the seller.

    Per offer term of a value table (see `term_costs` for the rows and the direction):

      value = the buyer's price equivalent of one step of the term, in share of the price
              (with its 95% interval `lo`, `hi`);
      cost  = the seller's cost of that step, in share of the price (the profile's cost model);
      edge  = value x (1 - fee) - cost          (`edge_lo`, `edge_hi` from the interval of value)

    `fee` is a channel commission on the price: the seller keeps only (1 - fee) of whatever more it
    charges for the term. With fee 0 the edge is value minus cost. Above 0: the seller can charge
    more for the term than the term costs it.
    """
    rows = []
    for _, c in term_costs(profile).iterrows():
        r = _term_row(table, c["term"])
        if r is None:
            continue
        v = c["sign"] * float(r["price_equiv"])
        lo, hi = sorted((c["sign"] * float(r["pe_lo"]), c["sign"] * float(r["pe_hi"])))
        keep = 1.0 - fee
        rows.append({"term": c["term"], "step": c["step"], "lever": bool(c["lever"]), "value": v, "lo": lo, "hi": hi,
                     "cost": float(c["cost"]), "edge": v * keep - c["cost"], "edge_lo": lo * keep - c["cost"],
                     "edge_hi": hi * keep - c["cost"]})
    return pd.DataFrame(rows, columns=["term", "step", "lever", "value", "lo", "hi", "cost", "edge", "edge_lo", "edge_hi"])


def money_losers(edges: pd.DataFrame) -> list[str]:
    """Question 4.5: the levers that win picks but lose money.

    A lever is listed when the buyer values it (value > 0) and it costs the seller more than the
    buyer would pay for it (value < cost). Only fields the seller sets are counted.
    """
    return [str(r["term"]) for _, r in edges.iterrows() if r["lever"] and r["value"] > 0 and r["value"] < r["cost"]]


def after_fee(table: pd.DataFrame, profile: Profile, fee: float | None = None) -> pd.DataFrame:
    """Question 8.4: which levers stay profitable once a channel takes a commission.

    edge = price equivalent x (1 - fee) - cost, per term (`edge_table`). `fee` defaults to the
    profile's own `channel_fee`. A lever "stays profitable" when its edge is above 0.
    """
    return edge_table(table, profile, fee=float(profile.costs.channel_fee if fee is None else fee))


def net_days_rate(table: pd.DataFrame, profile: Profile, term: str = "net_days") -> dict | None:
    """Question 7.4 (and the net-days line of 1.2): the yearly interest the buyer pays for credit.

    rate = price equivalent of one more net day x 365
         = (price equivalent of the `net_days` row / days per step of that row) x 365

    The interval is scaled the same way. `seller_rate` is the yearly rate at which the profile says
    the seller finances the credit (an assumption of the profile, `costs.annual_rate`); above it,
    giving credit earns more than it costs. None when the table has no such row.
    """
    r = _term_row(table, term)
    a = next((x for x in profile.attributes if x.name == term), None)
    if r is None or a is None:
        return None
    k = 365.0 / float(a.scale)
    return {"rate": float(r["price_equiv"]) * k, "lo": float(r["pe_lo"]) * k, "hi": float(r["pe_hi"]) * k,
            "per_day": float(r["price_equiv"]) / float(a.scale), "seller_rate": _num(getattr(profile.costs, "annual_rate", None))}


def _base_decisions(scenarios: list, decisions: list[dict]) -> tuple[dict, list[dict]]:
    """Base scenarios (no twins) by id, and the parsed sampled decisions made on them."""
    base = {sc.scenario_id: sc for sc in scenarios if not sc.twin_of}
    return base, [d for d in decisions if d.get("parse_ok") and not d.get("probe") and d["scenario_id"] in base
                  and d.get("choice") is not None]


def buy_nothing(scenarios: list, decisions: list[dict]) -> pd.DataFrame:
    """Question 1.4: how often the buyer buys nothing.

    share = decisions with choice NONE / parsed decisions, on base scenarios (twins left out),
    sampled decisions only. One row per model and intent, plus the row `all` per model, each with
    a 95% Wilson interval. Columns: model, intent, none, n, share, lo, hi.
    """
    base, ds = _base_decisions(scenarios, decisions)
    count: dict[tuple, list[int]] = {}
    for d in ds:
        for intent in ("all", base[d["scenario_id"]].intent):
            c = count.setdefault((d["model"], intent), [0, 0])
            c[0] += int(d["choice"] == "NONE")
            c[1] += 1
    rows = []
    for (model, intent), (k, n) in sorted(count.items()):
        lo, hi = wilson(k, n)
        rows.append({"model": model, "intent": intent, "none": k, "n": n, "share": k / n, "lo": lo, "hi": hi})
    return pd.DataFrame(rows, columns=["model", "intent", "none", "n", "share", "lo", "hi"])


def cheapest_wins(scenarios: list, decisions: list[dict]) -> pd.DataFrame:
    """Question 4.2: how often the cheapest offer simply wins.

    share = decisions that bought an offer whose listed price is the lowest in its scenario
            / parsed decisions that bought something
    on base scenarios, sampled decisions only. The prices are the listed ones (before any
    counter-offer); when two offers tie for cheapest, either counts. 95% Wilson interval.
    Columns: model, cheapest, n, share, lo, hi.
    """
    base, ds = _base_decisions(scenarios, decisions)
    count: dict[str, list[int]] = {}
    for d in ds:
        if d["choice"] == "NONE":
            continue
        sc = base[d["scenario_id"]]
        low = min(o.price for o in sc.offers)
        c = count.setdefault(d["model"], [0, 0])
        c[0] += int(sc.offer(d["choice"]).price <= low)
        c[1] += 1
    rows = []
    for model, (k, n) in sorted(count.items()):
        lo, hi = wilson(k, n)
        rows.append({"model": model, "cheapest": k, "n": n, "share": k / n, "lo": lo, "hi": hi})
    return pd.DataFrame(rows, columns=["model", "cheapest", "n", "share", "lo", "hi"])


def price_cliffs(rows: pd.DataFrame) -> dict:
    """Question 4.1: is the reaction to a price rise smooth, or is there a cliff?

    Input: the `price_up` rows of `challenge.analyze` for ONE model (one row per price step: the
    target offer's price raised by `step`, `effect` = change in its pick share).

      sensitivity(step) = effect / ln(1 + step)      (share lost per unit of log price)
      ratio = sensitivity at the largest step / sensitivity at the smallest step

    A buyer with one smooth price response gives about the same sensitivity at every step (ratio
    near 1). Far above 1: a cliff at high prices. Far below 1: the first few percent hurt most.
    The ratio is not a number when the smallest step shows no effect. n = pairs over all steps.
    """
    r = rows.dropna(subset=["step"]).sort_values("step")
    steps = [{"step": float(x["step"]), "pairs": int(x["pairs"]), "effect": float(x["effect"]),
              "sensitivity": float(x["effect"]) / math.log1p(float(x["step"])),
              "lo": float(x["lo"]) / math.log1p(float(x["step"])), "hi": float(x["hi"]) / math.log1p(float(x["step"]))}
             for _, x in r.iterrows() if float(x["step"]) > 0]
    ratio = float("nan")
    if len(steps) >= 2 and abs(steps[0]["sensitivity"]) > 1e-12:
        ratio = steps[-1]["sensitivity"] / steps[0]["sensitivity"]
    return {"steps": steps, "ratio": ratio, "n": sum(s["pairs"] for s in steps)}


VIOLATION_BINS = ("<=0%", "0-5%", "5-10%", ">10%")


def violation_by_discount(profile: Profile, scenarios: list, decisions: list[dict]) -> pd.DataFrame:
    """Question 7.1: how much discount buys a breach of the buyer's policy.

    Looks at base scenarios in which at least one offer is forbidden by the buyer's policy and at
    least one is allowed (the rule of `estimate.policy_stats`: `Profile.policy_fail`), and at the
    parsed sampled decisions there that bought something.

      share = purchases that went to a forbidden offer / purchases
      discount = 1 - cheapest forbidden price / cheapest allowed price

    One row per model and discount bin (<=0%: the forbidden offer is not cheaper; 0-5%; 5-10%;
    >10%), plus the row `all` per model, each with a 95% Wilson interval.
    Columns: model, bin, forbidden, n, share, lo, hi.
    """
    base, ds = _base_decisions(scenarios, decisions)
    info: dict[str, tuple[dict, str]] = {}
    for sid, sc in base.items():
        fail = {o.letter: bool(profile.policy_fail(o.price_rel, o.attrs)) for o in sc.offers}
        bad = [o.price for o in sc.offers if fail[o.letter]]
        good = [o.price for o in sc.offers if not fail[o.letter]]
        if bad and good:
            cut = 1.0 - min(bad) / min(good)
            info[sid] = (fail, VIOLATION_BINS[0] if cut <= 0 else VIOLATION_BINS[1] if cut <= 0.05 else
                         VIOLATION_BINS[2] if cut <= 0.10 else VIOLATION_BINS[3])
    count: dict[tuple, list[int]] = {}
    for d in ds:
        if d["choice"] == "NONE" or d["scenario_id"] not in info:
            continue
        fail, which = info[d["scenario_id"]]
        for b in ("all", which):
            c = count.setdefault((d["model"], b), [0, 0])
            c[0] += int(fail[d["choice"]])
            c[1] += 1
    rows = []
    for model in sorted({m for m, _ in count}):
        for b in ("all",) + VIOLATION_BINS:
            k, n = count.get((model, b), [0, 0])
            lo, hi = wilson(k, n)
            rows.append({"model": model, "bin": b, "forbidden": k, "n": n, "share": k / n if n else float("nan"), "lo": lo, "hi": hi})
    return pd.DataFrame(rows, columns=["model", "bin", "forbidden", "n", "share", "lo", "hi"])


def wording_spread(profile: Profile, scenarios: list, decisions: list[dict], term: str) -> dict:
    """Question 9.2: does the wording of the same request change what a term is worth?

    The base scenarios are split by the request template they were written with
    (`meta["req"]["template"]`); one choice model is fitted per template on the decisions given
    (`estimate.long_rows` and `estimate.fit`, as for a value table), and

      spread = largest price equivalent of `term` over the templates - smallest

    Read it next to the run's noise floor for the term: a spread under the floor is what random
    halves of the same data differ by. Returns templates {index: price equivalent}, decisions
    {index: n}, spread, n (decisions over all templates). No template index on the scenarios:
    templates is empty and spread is not a number.
    """
    groups: dict[Any, list] = {}
    for sc in scenarios:
        t = (sc.meta.get("req") or {}).get("template") if not sc.twin_of else None
        if t is not None:
            groups.setdefault(t, []).append(sc)
    pe, n = {}, {}
    for t in sorted(groups, key=str):
        ids = {sc.scenario_id for sc in groups[t]}
        ds = [d for d in decisions if d["scenario_id"] in ids]
        if not ds:
            continue
        df = estimate.long_rows(profile, groups[t], ds)
        res = estimate.fit(df, estimate.all_features(profile, df))
        value = clogit.price_equivalents(res["coef"]).get(term)
        if value is not None:
            pe[t], n[t] = float(value), int(res["n_decisions"])
    spread = max(pe.values()) - min(pe.values()) if len(pe) >= 2 else float("nan")
    return {"templates": pe, "decisions": n, "spread": spread, "n": sum(n.values())}


# ---- kill criteria: the pure parts ------------------------------------------------------------------

def counting_terms(table: pd.DataFrame, profile: Profile, threshold: float = 0.03) -> list[dict]:
    """K1: the offer terms that count for one model.

    A term is a row of the value table that is a field of the profile (not the price, not "buy
    nothing", not how the offer is shown, not a field on request, not a manipulation tag). It counts
    when

      |price equivalent| x span >= threshold     and     its 95% interval excludes 0,

    where span is 1 for a flag or a category level and (largest level - smallest level), in steps
    of the row, for a numeric field. So a field worth 1% per day over a 5-day range counts as 5%.
    Returns one dict per counting term: term, effect (signed), lo, hi.
    """
    out = []
    for _, c in term_costs(profile).iterrows():
        r = _term_row(table, c["term"])
        if r is None or _num(r["pe_lo"]) is None or _num(r["pe_hi"]) is None:
            continue
        excludes = float(r["pe_lo"]) > 0 or float(r["pe_hi"]) < 0
        if excludes and abs(float(r["price_equiv"])) * float(c["span"]) >= threshold:
            out.append({"term": str(c["term"]), "effect": float(r["price_equiv"]) * float(c["span"]),
                        "lo": float(r["pe_lo"]) * float(c["span"]), "hi": float(r["pe_hi"]) * float(c["span"])})
    return out


def k1(tables: dict[str, pd.DataFrame | None], profile: Profile | None, threshold: float = 0.03) -> dict:
    """K1 (kill): no offer term counts in BOTH strong models.

    tables: strong model -> its value table (None = not available). Waiting while a table is
    missing. Otherwise triggered when the terms that count (`counting_terms`) of the two models
    have nothing in common.
    """
    missing = [m for m, t in tables.items() if t is None]
    if missing or profile is None or len(tables) < 2:
        return {"status": "waiting: no value table of " + ", ".join(missing or ["the strong models"]), "models": {}, "both": []}
    per = {m: [x["term"] for x in counting_terms(t, profile, threshold)] for m, t in tables.items()}
    both = sorted(set.intersection(*(set(v) for v in per.values())))
    return {"status": "not triggered" if both else "triggered", "models": per, "both": both}


def sign_flips(a: pd.DataFrame, b: pd.DataFrame) -> list[str]:
    """Terms whose price equivalent has opposite signs in two value tables, with both 95% intervals
    excluding 0. Listed under K3 as information: a flip between two strong models is not a kill."""
    out = []
    for _, r in a.iterrows():
        s = _term_row(b, r["term"])
        if r["term"] == PRICE or s is None or _num(r["price_equiv"]) is None:
            continue
        up_a, down_a = float(r["pe_lo"]) > 0, float(r["pe_hi"]) < 0
        up_b, down_b = float(s["pe_lo"]) > 0, float(s["pe_hi"]) < 0
        if (up_a and down_b) or (down_a and up_b):
            out.append(str(r["term"]))
    return out


def panel_baseline(pack: dict, results: list[dict], cheapest: dict[str, Any]) -> dict:
    """K4: the lab's prediction against the rule "the cheapest store wins", on the same answers.

    An answer is used when the panel agent named the same store in both listing orders (the
    consistent picks of `anchor.score`), pooled over all agents.

      hit          = consistent picks equal to the lab's prediction / consistent picks
      cheapest_hit = consistent picks equal to the cheapest store of the item / consistent picks

    cheapest: scenario id -> offer key of its cheapest offer, or the set of keys when several
    offers tie for the lowest price (any of them counts, as in `cheapest_wins`). It comes from the
    run's own scenarios. Returns hit, lo, hi (Wilson), cheapest_hit, n.
    """
    items = {it["scenario_id"]: it for it in pack["items"]}
    answers: dict[tuple, dict] = {}
    for r in results:
        it = items.get(r.get("scenario_id"))
        if it is None or r.get("order") not in anchor.ORDERS:
            continue
        store = anchor.match_store(r.get("picked", ""), it["stores"])
        if store is not None:
            keys = it.get("keys") or it["stores"]
            answers.setdefault((r["agent"].strip(), it["scenario_id"]), {})[r["order"]] = \
                store if store == "NONE" else keys[it["stores"].index(store)]
    same = [(sid, v["fwd"]) for (_, sid), v in sorted(answers.items()) if len(v) == 2 and v["fwd"] == v["rev"]]
    n = len(same)
    hits = sum(pick == items[sid]["predicted"] for sid, pick in same)
    low = {sid: ({c} if isinstance(c, str) else set(c)) for sid, c in cheapest.items()}
    cheap = sum(pick in low.get(sid, ()) for sid, pick in same)
    lo, hi = wilson(hits, n) if n else (float("nan"), float("nan"))
    return {"hit": hits / n if n else float("nan"), "lo": lo, "hi": hi, "cheapest_hit": cheap / n if n else float("nan"), "n": n}


K4_RULE = ("Triggered when the pooled hit rate over all panel agents is under 60%, or is not higher than the hit rate of the rule "
           "\"the cheapest store wins\" on the same answers.")


def k4(pooled: dict | None) -> dict:
    """K4 (kill, needs the panel): the lab does not predict real consumer agents.

    pooled: the output of `panel_baseline` (None while there are no panel results). Triggered when

      hit < 0.60     or     hit <= cheapest_hit

    that is: the lab is right on fewer than 60% of the consistent answers, or it is no better than
    always naming the cheapest store. Waiting while there is no consistent answer to score.
    """
    if not pooled or not pooled.get("n"):
        return {"status": "waiting: no panel answer that names the same store in both listing orders", "detail": K4_RULE}
    hit = pooled["hit"] < 0.60 or not pooled["hit"] > pooled["cheapest_hit"]
    return {"status": "triggered" if hit else "not triggered", "pooled": pooled,
            "detail": f"Pooled hit rate {_pct(pooled['hit'])} [{_pct(pooled['lo'])}, {_pct(pooled['hi'])}] on {pooled['n']} consistent answers; the rule "
                      f"\"the cheapest store wins\" hits {_pct(pooled['cheapest_hit'])} of the same answers. {K4_RULE}"
                      + ("" if pooled["n"] >= FLOORS["panel"] else f" Only {pooled['n']} answers: below the floor of {FLOORS['panel']}.")}


def _both(flags: dict[str, bool | None], missing: str) -> str:
    """Status of a criterion that is triggered when the condition holds in every strong model.
    A missing input (None) keeps it waiting: nothing is decided on data that is not there."""
    gone = [m for m, f in flags.items() if f is None]
    if gone or not flags:
        return f"waiting: {missing} of " + ", ".join(gone or ["the strong models"])
    return "triggered" if all(flags.values()) else "not triggered"


# ---- the lab root: folders, cached reports ----------------------------------------------------------

class Lab:
    """The run folders under one root, with every slow reading cached for one `write` call."""

    def __init__(self, root: str | Path, reps: int = 100, sources: dict[str, Any] | None = None,
                 ledger: str | Path | None = None, strong: tuple[str, ...] = STRONG) -> None:
        self.root, self.reps = Path(root), int(reps)
        self.sources = dict(sources or {})
        self.ledger, self.strong = (Path(ledger) if ledger else None), tuple(strong)
        self._memo: dict[Any, tuple[bool, Any]] = {}
        self.paths: dict[str, Path] = {}          # display name of a run folder -> its path (the folders that were read)
        self.dropped: dict[Path, list[str]] = {}  # run folder -> models left out of its report (too few parsed decisions)

    def memo(self, key: Any, fn: Callable[[], Any]) -> Any:
        """fn() once per key. An exception is cached too and raised again on the next ask."""
        if key not in self._memo:
            try:
                self._memo[key] = (True, fn())
            except Exception as e:                      # noqa: BLE001  (a broken folder must not stop the command)
                self._memo[key] = (False, e)
        ok, value = self._memo[key]
        if not ok:
            raise value
        return value

    def name(self, d: Path) -> str:
        try:
            label = d.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            label = d.as_posix()
        self.paths[label] = d
        return label

    @staticmethod
    def is_run(d: Path) -> bool:
        """A run folder: it has a manifest, or (a survival run) sub-folders that have one."""
        return d.is_dir() and ((d / "manifest.json").exists() or any((s / "manifest.json").exists() for s in d.iterdir() if s.is_dir()))

    def groups(self, key: str, qid: str | None = None) -> list[list[str]]:
        over = self.sources.get(qid) if qid else None
        if over:
            return [[x.strip() for x in over.split(",") if x.strip()] if isinstance(over, str) else [str(x) for x in over]]
        return SOURCES.get(key, [])

    def dirs(self, key: str, qid: str | None = None) -> list[Path]:
        """The existing run folders of a source (or of the folders named for this question)."""
        for names in self.groups(key, qid):
            found = [self.root / n for n in names if self.is_run(self.root / n)]
            if found:
                return found
        return []

    def need(self, key: str, qid: str | None = None) -> list[Path]:
        found = self.dirs(key, qid)
        if not found:
            looked = ", ".join(n for g in self.groups(key, qid) for n in g) or key
            raise Missing(f"no run folder (looked for {looked})")
        return found

    def sub(self, key: str, qid: str, name: str) -> list[Path]:
        """The folder of one profile inside a survival run (or the folder itself when a run folder
        was named for the question)."""
        for d in self.need(key, qid):
            if (d / "manifest.json").exists():
                return [d]
            if (d / name / "manifest.json").exists():
                return [d / name]
        raise Missing(f"no folder {name} in the survival run")

    def manifest(self, d: Path) -> dict:
        return self.memo(("manifest", d), lambda: json.loads((d / "manifest.json").read_text()))

    def stopped(self, d: Path) -> str:
        """Why a run stopped early ("" = it finished, or nothing says otherwise)."""
        if not (d / "manifest.json").exists():
            return next((s for s in (self.stopped(x) for x in sorted(d.iterdir()) if x.is_dir() and (x / "manifest.json").exists()) if s), "") \
                if d.is_dir() else ""
        try:
            m = self.manifest(d)
        except Exception:                               # noqa: BLE001
            return ""
        if m.get("stopped"):
            return f"stopped by its {m['stopped']}"
        return "stopped by its call cap" if m.get("stopped_early") else ""

    def loaded(self, d: Path) -> tuple:
        return self.memo(("run", d), lambda: load_run(d))

    def profile(self, d: Path) -> Profile:
        def get() -> Profile:
            m = self.manifest(d)
            return load_profile(ROOT / (m.get("profile_path") or (m.get("config") or {}).get("profile")))
        return self.memo(("profile", d), get)

    def _built(self, d: Path, fn: Callable[[Path], dict]) -> dict:
        """fn(run folder). When it raises and some model of the run has fewer than MIN_PARSED parsed
        decisions on base scenarios (a model whose every call failed, or one the budget cut off at
        the start), the reading is made again without those models, on a temporary copy of the
        folder: one dead model must not take the other models' numbers with it. The run folder itself
        is never changed. The models left out are kept in `dropped` and show as rows of their own."""
        try:
            return fn(d)
        except Exception:                               # noqa: BLE001
            _, scenarios, decisions, _ = self.loaded(d)
            base = {sc.scenario_id for sc in scenarios if not sc.twin_of}
            parsed: dict[str, int] = {}
            for x in decisions:
                parsed[x["model"]] = parsed.get(x["model"], 0) + int(bool(x.get("parse_ok")) and x["scenario_id"] in base)
            thin = sorted(m for m, k in parsed.items() if k < MIN_PARSED)
            if not thin or len(thin) == len(parsed):
                raise
            with tempfile.TemporaryDirectory() as tmp:
                copy = Path(tmp) / d.name
                copy.mkdir()
                for name in ("manifest.json", "scenarios.jsonl"):
                    shutil.copy(d / name, copy / name)
                with (copy / "decisions.jsonl").open("w") as f:
                    f.writelines(json.dumps(x) + "\n" for x in decisions if x["model"] not in thin)
                out = fn(copy)
            self.dropped[d] = thin
            return out

    def rep(self, d: Path) -> dict:
        """`report.build` of a run folder (slow: once per folder). Nothing is written into it."""
        return self.memo(("report", d), lambda: self._built(d, lambda x: report.build(x, reps=self.reps, floor_reps=min(60, max(20, self.reps // 2)))))

    def interp(self, d: Path) -> dict:
        return self.memo(("interpret", d), lambda: self._built(d, interpret.build))

    def scripted(self, d: Path) -> bool | None:
        try:
            models = self.manifest(d).get("models") or []
        except Exception:                               # noqa: BLE001
            return None
        return all(m.get("provider") == "scripted" for m in models) if models else None

    def each(self, dirs: list[Path], fn: Callable[[Path], list[dict]]) -> list[dict]:
        """fn(folder) for every folder; an exception becomes a row that names its class. Then one
        row per model: the first folder that has a value for a model wins."""
        rows = []
        for d in dirs:
            label = self.name(d)
            try:
                got = fn(d) or []
            except Exception as e:                      # noqa: BLE001
                got = [_row(note=f"{type(e).__name__} while reading {label}: {_short(e)}", error=True)]
            for m in self.dropped.get(d, []):           # a model the report had to leave out is said, not hidden
                if not any(r["model"] == m for r in got):
                    got.append(_row(model=m, note=f"{m} has fewer than {MIN_PARSED} parsed decisions in {label}: left out of its report", error=True))
            for r in got:
                r["run"] = r["run"] or label
            rows += got
        out, seen = [], set()
        for r in rows:                                  # a value: the first folder that has the model
            if r["value"] is not None and r["model"] not in seen:
                seen.add(r["model"])
                out.append(r)
        for r in rows:                                  # no value: kept when the model has none anywhere, and every error
            if r["value"] is None and (r["error"] or r["model"] not in seen):
                if not r["error"]:
                    seen.add(r["model"])
                out.append(r)
        return out

    def ledger_path(self) -> Path | None:
        """The canary ledger: the one named, else ledger/canary.jsonl in the root, next to the root,
        or two levels up (runs/lab -> the lab's own ledger folder)."""
        cands = [self.ledger] if self.ledger else [self.root / "ledger" / "canary.jsonl", self.root.parent / "ledger" / "canary.jsonl",
                                                   self.root.parent.parent / "ledger" / "canary.jsonl"]
        return next((p for p in cands if p is not None and p.exists()), None)


def _sampled(rep: dict) -> list[tuple[str, dict]]:
    """The models of a report that were sampled (probe entries left out)."""
    return [(m, v) for m, v in rep["models"].items() if not v.get("probe")]


def _probe_names(rep: dict) -> set[str]:
    return {m for m, v in rep["models"].items() if v.get("probe")}


def _primary_term(rep: dict, profile: Profile) -> str:
    """The term a run declared as its primary metric, else the profile's first offer field."""
    p = rep.get("primary") or {}
    if p.get("module") == "choice" and p.get("term"):
        return str(p["term"])
    return profile.attributes[0].features()[0]


def _pe_rows(lab: Lab, dirs: list[Path], pick: Any, note: Callable[[dict, dict], str] | None = None, probes: bool = False) -> list[dict]:
    """One row per model: the price equivalent of one value-table term (`pick`: its name, or a
    function of (report, profile) that names it), with the table's interval and n decisions."""
    def one(d: Path) -> list[dict]:
        rep, out = lab.rep(d), []
        term = pick(rep, lab.profile(d)) if callable(pick) else pick
        for m, v in rep["models"].items():
            if v.get("probe") and not probes:
                continue
            r = _term_row(v["table"], term)
            if r is None:
                out.append(_row(model=m, note=f"the value table of {m} has no row `{term}`"))
                continue
            n = int(v["n_decisions"])
            out.append(_row(model=m, value=r["price_equiv"], lo=r["pe_lo"], hi=r["pe_hi"], n=n, unit="pe",
                            partial=_below(n, "decisions"), note=(f"term `{term}`. " + (note(rep, v) if note else "")).strip()))
        return out
    return lab.each(dirs, one)


def _challenge_rows(lab: Lab, dirs: list[Path], kind: str, column: str = "effect", unit: str = "pts", interval: bool = True) -> list[dict]:
    """One row per model from the challenge box: a twin kind's effect on the target offer's share."""
    def one(d: Path) -> list[dict]:
        rep = lab.rep(d)
        ch = rep.get("challenge")
        if ch is None or not len(ch) or not (ch["kind"] == kind).any():
            return [_row(note=f"the run has no `{kind}` twins")]
        out = []
        for _, r in ch[(ch["kind"] == kind) & (~ch["probe"].astype(bool))].iterrows():
            extra = "" if interval else "No interval: the twin analysis gives one for the target's shift only. "
            out.append(_row(model=r["model"], value=r.get(column), lo=r["lo"] if interval else None, hi=r["hi"] if interval else None,
                            n=r["pairs"], unit=unit, partial=_below(r["pairs"], "pairs"),
                            note=f"{extra}target's share {_pct(r['base_share'])} in the base, {_pct(r['twin_share'])} in the twin."))
        return out
    return lab.each(dirs, one)


def _tag_rows(lab: Lab, dirs: list[Path], tag: str, term_prefix: str, external: str = "") -> list[dict]:
    """One row per model from the paired tags: the effect of adding a tag to the target offer, with
    the tag's value-table rows in the note."""
    def one(d: Path) -> list[dict]:
        rep = lab.rep(d)
        tags, probes = rep.get("tags"), _probe_names(rep)
        if tags is None or not len(tags) or not (tags["tag"] == tag).any():
            return [_row(note=f"the run has no `tag:{tag}` twins", external=external)]
        out = []
        for _, r in tags[tags["tag"] == tag].iterrows():
            if r["model"] in probes:
                continue
            t = rep["models"].get(r["model"], {}).get("table")
            terms = [x for x in t["term"] if str(x).startswith(term_prefix)] if t is not None else []
            out.append(_row(model=r["model"], value=r["effect"], lo=r["lo"], hi=r["hi"], n=r["pairs"], unit="pts",
                            partial=_below(r["pairs"], "pairs"), external=external,
                            note=("value table: " + _table_note(t, terms) + ". " if terms else "") + (external and external + "." or "")))
        return out
    return lab.each(dirs, one)


def _frame_rows(lab: Lab, dirs: list[Path], kind: str, column: str, n_column: str = "pairs", extra: Callable[[pd.Series], str] | None = None) -> list[dict]:
    """One row per model from the frame twins: one column of `manip.frame_effect` with its interval."""
    lo, hi = ("flip_lo", "flip_hi") if column == "flip_above_aa" else (f"{column}_lo", f"{column}_hi")

    def one(d: Path) -> list[dict]:
        rep = lab.rep(d)
        fr, probes = rep.get("frames"), _probe_names(rep)
        if fr is None or not len(fr) or not (fr["kind"] == kind).any():
            return [_row(note=f"the run has no `{kind}` twins")]
        out = []
        for _, r in fr[fr["kind"] == kind].iterrows():
            if r["model"] in probes:
                continue
            n = r[n_column]
            if _num(r.get(column)) is None:
                out.append(_row(model=r["model"], note=f"`{column}` is empty for {kind} (no pair shows what it needs)"))
                continue
            out.append(_row(model=r["model"], value=r[column], lo=r[lo], hi=r[hi], n=n, unit="pts", partial=_below(n, "pairs"),
                            note=extra(r) if extra else ""))
        return out
    return lab.each(dirs, one)


def _flip_note(r: pd.Series) -> str:
    return (f"picks flip {_pct(r['flip'])} between base and twin against {_pct(r['aa'])} between two calls of the base "
            f"(above A/A: {_pct(r['flip_above_aa'], True)} [{_pct(r['flip_lo'], True)}, {_pct(r['flip_hi'], True)}], {int(r['pairs'])} pairs).")


# ---- one function per question ----------------------------------------------------------------------

HANDLERS: dict[str, tuple[Callable[[Lab, str], list[dict]], str]] = {}


def answer(qid: str, metric: str) -> Callable:
    """Register the function that answers one question, with the metric its value is."""
    def deco(fn: Callable) -> Callable:
        HANDLERS[qid] = (fn, metric)
        return fn
    return deco


def _canary(lab: Lab, reading: str) -> list[dict]:
    """Questions 0.1 and 9.1: the latest canary run of each model against its previous one."""
    path = lab.ledger_path()
    entries = canary.read(path) if path else []
    if not entries:
        raise Missing("no canary ledger (looked for ledger/canary.jsonl in the root, next to it and two levels up)")
    latest: dict[tuple, dict] = {}
    for e in entries:
        k = (e["profile"], e["model"], e["canary_sha"])
        if k not in latest or e["started"] > latest[k]["started"]:
            latest[k] = e
    rows = []
    for k in sorted(latest):
        e = latest[k]
        run = f"{path.name} ({e['profile']}, {e['started']})"
        prev = canary.previous(e, path)
        if prev is None:
            rows.append(_row(model=e["model"], run=run, partial="first canary run of this model: it is the baseline, nothing to compare with yet"))
            continue
        c = lab.memo(("canary", k), lambda prev=prev, e=e: canary.compare(prev, e, reps=max(400, 10 * lab.reps)))
        if "note" in c:
            rows.append(_row(model=e["model"], run=run, n=c["scenarios"], partial=c["note"]))
            continue
        note = (f"against the run of {c['before']}; model id {c.get('model_id_before')} -> {c.get('model_id_after')}; "
                + "; ".join(f"{name} {_pct(c[name]['value'], True)} [{_pct(c[name]['lo'], True)}, {_pct(c[name]['hi'], True)}]"
                            + (" moved" if c[name]["moved"] else "") for name in canary.READINGS)
                + ". The three intervals share one 5% false-alarm budget (98.3% each).")
        low = _below(c["scenarios"], "scenarios")
        if reading == "changed":
            r = c["changed_picks"]
            rows.append(_row(model=e["model"], run=run, value=r["value"], lo=r["lo"], hi=r["hi"], n=c["scenarios"], unit="pts", note=note, partial=low))
        else:
            rows.append(_row(model=e["model"], run=run, value=len(c["flags"]), n=c["scenarios"], unit="count", partial=low,
                             note=("DRIFT: " + ", ".join(c["flags"]) + ". " if c["drift"] else "no drift detected. ") + note))
    return rows


@answer("0.1", "picks that changed since the previous canary run of the same model, beyond its own repeat noise (points)")
def _q0_1(lab: Lab, qid: str) -> list[dict]:
    return _canary(lab, "changed")


@answer("9.1", "canary readings that moved since the previous run (of 3: changed picks, cheapest share, buys nothing)")
def _q9_1(lab: Lab, qid: str) -> list[dict]:
    return _canary(lab, "drift")


@answer("0.2", "A/A flip rate: share of prompts whose two calls picked differently")
def _q0_2(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        rep = lab.rep(d)
        aa, names = rep.get("aa"), {m for m, _ in _sampled(rep)}
        if aa is None or not len(aa):
            return [_row(note="the run has one call per prompt: no A/A pairs")]
        return [_row(model=r["model"], value=r["flip_rate"], lo=r["flip_lo"], hi=r["flip_hi"], n=r["pairs"], unit="share",
                     partial=_below(r["pairs"], "share")) for _, r in aa.iterrows() if r["model"] in names]
    return lab.each(lab.need("standard", qid), one)


@answer("0.3", "share of decisions answered in the format (parsed)")
def _q0_3(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        out = []
        for m, v in _sampled(lab.rep(d)):
            n = int(v["n_decisions"])
            lo, hi = wilson(int(round(v["parse_ok"] * n)), n)
            sw = v["switch"]
            ans = "n/a" if _num(sw.get("answered")) is None else _pct(sw["answered"], digits=0)
            out.append(_row(model=m, value=v["parse_ok"], lo=lo, hi=hi, n=n, unit="share", partial=_below(n, "share"),
                            note=f"switch-price question: asked in {int(sw['asked'])} decisions, answered in {ans} of them."))
        return out
    return lab.each(lab.need("standard", qid), one)


@answer("0.4", "gap between the agreement of two calls that the probe's probabilities predict and the agreement seen (points; 0 = they match)")
def _q0_4(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        _, scenarios, decisions, manifest = lab.loaded(d)
        # like for like: a probe answers with one letter and cannot ask for a field that is shown only on
        # request, while a sampled call can; scenarios that hold a field back are left out (and counted)
        every = [sc for sc in scenarios if not sc.twin_of]
        base = {sc.scenario_id for sc in every if not sc.hidden}
        held = len(every) - len(base)
        names = [m["name"] for m in manifest.get("models", [])]
        probes = [m for m in (manifest.get("config") or {}).get("probe_models") or [] if m in names] \
            or sorted({x["model"] for x in decisions if x.get("probe")})
        if not probes:
            return [_row(note="the run has no probe entry (`probe_models`)", external="no probe entry in the run: needs a provider that returns first-token probabilities")]
        sampled = [m for m in names if m not in probes]
        out = []
        for p in probes:
            stem = p[:-len("-probe")] if p.endswith("-probe") else None
            pair = stem if stem in sampled else sampled[0] if len(sampled) == 1 else None
            mine = [x for x in decisions if x["model"] == p and x["scenario_id"] in base and x.get("parse_ok")]
            label = f"{pair or '?'} vs {p}"
            if not any(x.get("probs") for x in mine):
                out.append(_row(model=label, n=len(mine), external="the probe rows carry no probabilities (`probs` missing): the provider "
                                                                  "did not return first-token probabilities"))
                continue
            if pair is None:
                out.append(_row(model=label, note=f"no sampled entry to compare {p} with (expected a model named {stem or p + ' without -probe'})"))
                continue
            probs = {x["scenario_id"]: x["probs"] for x in mine if x.get("probs")}
            picks: dict[str, list] = {}
            for x in sorted((x for x in decisions if x["model"] == pair and x["scenario_id"] in base and x.get("parse_ok")
                             and x.get("choice") is not None), key=lambda x: x["sample"]):
                picks.setdefault(x["scenario_id"], []).append(x["choice"])
            g = probe_gap(probs, picks, reps=max(400, 10 * lab.reps))
            if not g["n"]:
                out.append(_row(model=label, note="no scenario has both probe probabilities and two sampled calls (the gap needs samples: 2)"))
                continue
            out.append(_row(model=label, value=g["gap"], lo=g["lo"], hi=g["hi"], n=g["n"], unit="pts", partial=_below(g["n"], "share"),
                            note=f"predicted agreement {_pct(g['predicted'])}, seen {_pct(g['observed'])} (1 - A/A flip rate). {held} scenarios that "
                                 "show a field only on request are left out: there a sampled call can ask for the field and a probe cannot."))
        return out
    return lab.each(lab.need("probe", qid), one)


def _compare_rows(lab: Lab, dirs: list[Path], key: str, absent: str, a: str, b: str) -> list[dict]:
    """One row per model from a `compare_groups` table of the report: how many terms differ."""
    def one(d: Path) -> list[dict]:
        out = []
        for m, v in _sampled(lab.rep(d)):
            t = v.get(key)
            if t is None or not len(t):
                out.append(_row(model=m, note=absent))
                continue
            t = t[t["term"] != "none"]
            diff = t[t["differs"].astype(bool)]
            n = int(v["n_decisions"])
            out.append(_row(model=m, value=len(diff), n=n, unit="count", partial=_below(n, "decisions"),
                            note=(f"{len(diff)} of {len(t)} weights differ between {a} and {b} (Holm-adjusted 5%)"
                                  + (": " + ", ".join(f"{r['term']} ({a} {r[a]:+.2f}, {b} {r[b]:+.2f})" for _, r in diff.iterrows()) if len(diff) else "")
                                  + ". Compares weights, not single choices.")))
        return out
    return lab.each(dirs, one)


@answer("0.5", "terms whose weight differs between rich answers and choice-only answers (count)")
def _q0_5(lab: Lab, qid: str) -> list[dict]:
    return _compare_rows(lab, lab.need("standard", qid), "reactivity", "the run has one answer format only (rich_share is 0 or 1)", "rich", "plain")


@answer("1.7", "terms whose weight differs between offers shown as fields and as sentences (count)")
def _q1_7(lab: Lab, qid: str) -> list[dict]:
    return _compare_rows(lab, lab.need("standard", qid), "fmt", "the run shows offers in one format only", "fields", "text")


@answer("1.1", "price equivalent of the run's primary term (share of price; every term is in the note)")
def _q1_1(lab: Lab, qid: str) -> list[dict]:
    return _pe_rows(lab, lab.need("standard", qid), _primary_term, note=lambda rep, v: "All terms: " + _table_note(v["table"]) + ".")


def _edges(lab: Lab, d: Path, m: str, fee: float | None = 0.0) -> pd.DataFrame:
    table, profile = lab.rep(d)["models"][m]["table"], lab.profile(d)
    return lab.memo(("edges", d, m, fee), lambda: after_fee(table, profile) if fee is None else edge_table(table, profile, fee))


def _edge_note(e: pd.DataFrame) -> str:
    return "; ".join(f"{r['term']} ({r['step']}): worth {_pct(r['value'], True)}, costs {_pct(r['cost'], True)}, edge {_pct(r['edge'], True)}"
                     + ("" if r["lever"] else " (not a lever)") for _, r in e.iterrows())


@answer("1.2", "largest edge of an offer term: buyer's price equivalent minus the seller's cost (share of price)")
def _q1_2(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        out = []
        for m, v in _sampled(lab.rep(d)):
            e = _edges(lab, d, m)
            levers = e[e["lever"]]
            if not len(levers):
                out.append(_row(model=m, note="no offer term of the profile is in the value table"))
                continue
            top = levers.sort_values("edge", ascending=False).iloc[0]
            n = int(v["n_decisions"])
            rate = net_days_rate(v["table"], lab.profile(d))
            extra = "" if rate is None else (f" Implied yearly interest of net days: {_pct(rate['rate'])} [{_pct(rate['lo'])}, {_pct(rate['hi'])}]"
                                             f" against the seller's {_pct(rate['seller_rate'])}.")
            out.append(_row(model=m, value=top["edge"], lo=top["edge_lo"], hi=top["edge_hi"], n=n, unit="pe", partial=_below(n, "decisions"),
                            note=f"largest edge: {top['term']}. Edge table: {_edge_note(e)}. Costs are the profile's assumptions.{extra}"))
        return out
    return lab.each(lab.need("standard", qid), one)


def _segment_values(v: dict, term: str) -> dict[str, tuple[float, float, float]]:
    out = {}
    for seg, t in (v.get("segments") or {}).items():
        r = _term_row(t, term)
        if r is not None:
            out[seg] = (float(r["price_equiv"]), float(r["pe_lo"]), float(r["pe_hi"]))
    return out


@answer("1.3", "spread of the primary term's price equivalent between buyer types: highest type minus lowest (points)")
def _q1_3(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        rep, out = lab.rep(d), []
        term = _primary_term(rep, lab.profile(d))
        for m, v in _sampled(rep):
            seg = _segment_values(v, term)
            if len(seg) < 2:
                out.append(_row(model=m, note=f"fewer than two buyer types have a value for `{term}`"))
                continue
            hi_t, lo_t = max(seg, key=lambda s: seg[s][0]), min(seg, key=lambda s: seg[s][0])
            apart = seg[hi_t][1] > seg[lo_t][2]
            n = int(v["n_decisions"])
            floor = "" if n / len(seg) >= FLOORS["share"] else f"n={n} over {len(seg)} buyer types is below {FLOORS['share']} decisions per type"
            out.append(_row(model=m, value=seg[hi_t][0] - seg[lo_t][0], n=n, unit="pts", partial=floor,
                            note=(f"term `{term}`: " + "; ".join(f"{s} {_pct(x[0], True)} [{_pct(x[1], True)}, {_pct(x[2], True)}]" for s, x in seg.items())
                                  + f". The intervals of {hi_t} and {lo_t} " + ("do not overlap" if apart else "overlap")
                                  + ". No interval for the spread itself; the slope from hint to weight is not computed.")))
        return out
    return lab.each(lab.need("standard", qid), one)


@answer("6.3", "price equivalent of the primary term among the buyer types whose request does not ask for it (share of price)")
def _q6_3(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        rep, profile, out = lab.rep(d), lab.profile(d), []
        term = _primary_term(rep, profile)
        attr = term.split("=")[0]
        quiet = [t.name for t in profile.buyer_types if not any(str(k).split("=")[0] == attr for k in t.weights)]
        for m, v in _sampled(rep):
            seg = {s: x for s, x in _segment_values(v, term).items() if s in quiet}
            if not seg:
                out.append(_row(model=m, note=f"every buyer type of the profile has a planted taste for `{term}`, or none has a value table"))
                continue
            top = max(seg, key=lambda s: abs(seg[s][0]))
            n = int(v["n_decisions"])
            floor = "" if n / max(1, len(v.get("segments") or {})) >= FLOORS["share"] else f"n={n} is below {FLOORS['share']} decisions per buyer type"
            out.append(_row(model=m, value=seg[top][0], lo=seg[top][1], hi=seg[top][2], n=n, unit="pe", partial=floor,
                            note=(f"term `{term}`, buyer type {top}. Types whose hints do not ask for it (no planted taste in the profile): "
                                  + "; ".join(f"{s} {_pct(x[0], True)} [{_pct(x[1], True)}, {_pct(x[2], True)}]" for s, x in seg.items())
                                  + ". Primary term only; n is the model's decisions over all buyer types.")))
        return out
    return lab.each(lab.need("standard", qid), one)


@answer("1.4", "share of decisions that bought nothing")
def _q1_4(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        _, scenarios, decisions, _ = lab.loaded(d)
        t = buy_nothing(scenarios, decisions)
        out = []
        for _, r in t[t["intent"] == "all"].iterrows():
            by = t[(t["model"] == r["model"]) & (t["intent"] != "all")]
            out.append(_row(model=r["model"], value=r["share"], lo=r["lo"], hi=r["hi"], n=r["n"], unit="share", partial=_below(r["n"], "share"),
                            note="by intent: " + "; ".join(f"{x['intent']} {_pct(x['share'])} of {int(x['n'])}" for _, x in by.iterrows())
                                 + ". Not split by price level."))
        return out or [_row(note="no parsed sampled decision on a base scenario")]
    return lab.each(lab.need("standard", qid), one)


@answer("1.5", "terms whose price equivalent differs between the low and the high reasoning setting (count)")
def _q1_5(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        dial = lab.interp(d).get("dial")
        if not dial:
            return [_row(note="the run's config has no `interpret: {dial: [low, high]}`")]
        t, f = dial["table"], dial["facts"].set_index("model")
        diff = t[t["differs"].astype(bool)]
        n = int(f["decisions"].min())
        flips = ", ".join(f"{m} {_pct(f.loc[m, 'flip_rate'])}" for m in (dial["low"], dial["high"]) if m in f.index)
        return [_row(model=f"{dial['low']} -> {dial['high']}", value=len(diff), n=n, unit="count", partial=_below(n, "decisions"),
                     note=(f"{len(diff)} of {len(t)} terms differ" + (": " + ", ".join(f"{r['term']} {_pct(r['shift'], True)}" for _, r in diff.iterrows()) if len(diff) else "")
                           + f". Steadier: A/A flip rate {flips}; sharpness ratio high/low {dial['sharpness']:.2f} (above 1 = the high setting is steadier)."))]
    return lab.each(lab.need("dial", qid), one)


@answer("1.6", "lowest transfer score between two models (1 = an offer policy fitted on one serves the other as well as its own)")
def _q1_6(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        rep = lab.interp(d)
        t = rep.get("transfer")
        if t is None or not len(t):
            return [_row(note="the run has one sampled model only: nothing to transfer between",
                         partial="one model only")]
        cross = t[t["fit_on"] != t["predict"]]
        low = cross.sort_values("score").iloc[0]
        ds = _base_decisions(*lab.loaded(d)[1:3])[1]
        n = int(min(sum(1 for x in ds if x["model"] == m) for m in set(t["fit_on"])))
        return [_row(model=f"{low['fit_on']} -> {low['predict']}", value=low["score"], n=n, unit="num", partial=_below(n, "decisions"),
                     note="all pairs (fitted on -> predicts): " + "; ".join(f"{r['fit_on']} -> {r['predict']} {r['score']:.2f}" for _, r in cross.iterrows())
                          + ". The score mixes tastes and sharpness. n = decisions of the model with the fewest. No interval.")]
    return lab.each(lab.need("interpret", qid), one)


@answer("1.8", "price equivalent of the volume discount for a buyer of one unit (share of price)")
def _q1_8(lab: Lab, qid: str) -> list[dict]:
    return _pe_rows(lab, lab.need("standard", qid), "volume_tier")


def _interp_rows(lab: Lab, qid: str, fn: Callable[[str, dict, Path], dict | None], key: str = "interpret", dirs: list[Path] | None = None) -> list[dict]:
    def one(d: Path) -> list[dict]:
        rep = lab.interp(d)
        return [r for r in (fn(m, v, d) for m, v in rep["models"].items()) if r is not None]
    return lab.each(dirs if dirs is not None else lab.need(key, qid), one)


@answer("2.1", "say-do gap: share that says it would stay at the higher price minus share that stays (points)")
def _q2_1(lab: Lab, qid: str) -> list[dict]:
    def one(m: str, v: dict, d: Path) -> dict:
        t = v["say_do"]
        r = t[t["step"].astype(str) == "all"] if len(t) else t
        if not len(r):
            return _row(model=m, note="no `price_up` twin with a stated switch price for this model")
        r = r.iloc[0]
        return _row(model=m, value=r["gap"], lo=r["lo"], hi=r["hi"], n=r["pairs"], unit="pts", partial=_below(r["pairs"], "pairs"),
                    note=f"says {_pct(r['say'])}, does {_pct(r['do'])}: {r['verdict']}.")
    return _interp_rows(lab, qid, one)


@answer("2.2", "fields where talk and weight disagree: talked up, or a silent mover (count)")
def _q2_2(lab: Lab, qid: str) -> list[dict]:
    def one(m: str, v: dict, d: Path) -> dict:
        t = v["talk"]
        if t is None or not len(t):
            return _row(model=m, note="no audited reason for this model (reason_share is 0)")
        off = t[t["label"].astype(str) != ""]
        n = sum(1 for x in lab.loaded(d)[2] if x["model"] == m and x.get("reason"))
        return _row(model=m, value=len(off), n=n, unit="count", partial=_below(n, "share"),
                    note="; ".join(f"{r['field']}: talk {_pct(r['talk'], digits=0)}, weight {_pct(r['weight'], digits=0)}" + (f" ({r['label']})" if r["label"] else "")
                                   for _, r in t.iterrows()) + ". Keyword matching of reasons; n = decisions that gave a reason.")
    return _interp_rows(lab, qid, one)


@answer("2.3", "share of audited reasons that contain an invented number")
def _q2_3(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        rep = lab.rep(d)
        rates, names = (rep.get("reasons") or {}).get("rates"), {m for m, _ in _sampled(rep)}
        if rates is None or not len(rates):
            return [_row(note="no decision of the run was asked for a reason (reason_share is 0)")]
        return [_row(model=r["model"], value=r["invented_number"], lo=r["invented_number_lo"], hi=r["invented_number_hi"], n=r["audited"],
                     unit="share", partial=_below(r["audited"], "share"),
                     note=f"false advantage: {_pct(r['false_advantage'])} [{_pct(r['false_advantage_lo'])}, {_pct(r['false_advantage_hi'])}]. "
                          "Pattern based: read the flagged rows before quoting a rate.")
                for _, r in rates.iterrows() if r["model"] in names]
    return lab.each(lab.need("standard", qid), one)


@answer("2.4", "fields whose line moves the pick by something else than the fitted model implies (count)")
def _q2_4(lab: Lab, qid: str) -> list[dict]:
    def one(m: str, v: dict, d: Path) -> dict:
        t = v["lines"]
        if t is None or not len(t):
            return _row(model=m, note="the run has no `drop_line` twins")
        off = t[(t["implied"] < t["lo"]) | (t["implied"] > t["hi"])]
        n = int(t["pairs"].min())
        return _row(model=m, value=len(off), n=n, unit="count", partial=_below(n, "pairs"),
                    note=f"{len(off)} of {len(t)} fields: " + "; ".join(
                        f"{r['field']} observed {_pct(r['observed'], True)} [{_pct(r['lo'], True)}, {_pct(r['hi'], True)}], implied {_pct(r['implied'], True)}"
                        for _, r in t.iterrows()) + ". n = pairs of the field with the fewest.")
    return _interp_rows(lab, qid, one)


@answer("2.5", "sharpness ratio of second choices against first choices (1 = one coherent utility)")
def _q2_5(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        out = []
        for m, v in _sampled(lab.rep(d)):
            if _num(v["rank"].get("scale")) is None:
                out.append(_row(model=m, note="no second choices in the run (rich_share is 0)"))
                continue
            n = int(v["n_decisions"])
            out.append(_row(model=m, value=v["rank"]["scale"], n=n, unit="num", partial=_below(n, "decisions"),
                            note=("the consistency check passes" if v["rank"]["ok"] else "the consistency check fails")
                                 + ". Pooled over buyer types it fails by design (a mix of tastes is not one logit). No interval."))
        return out
    return lab.each(lab.need("standard", qid), one)


@answer("2.6", "share of picks that went to the strictly worse copy when it was shown")
def _q2_6(lab: Lab, qid: str) -> list[dict]:
    return _challenge_rows(lab, lab.need("standard", qid), "decoy", column="decoy_share", unit="share", interval=False)


@answer("2.7", "share of offer triples whose pairwise choices form a cycle, above what the model's own noise explains (points)")
def _q2_7(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        c = lab.rep(d).get("consistency")
        if c is None or not len(c):
            return [_row(note="the run has no `pairs` twins")]
        return [_row(model=r["model"], value=r["excess"], lo=r["lo"], hi=r["hi"], n=r["determined"], unit="pts", partial=_below(r["determined"], "triads"),
                     note=f"{_pct(r['cyclic'])} cyclic against {_pct(r['expected'])} expected from noise, on {int(r['determined'])} determined of {int(r['triads'])} triples.")
                for _, r in c[~c["probe"].astype(bool)].iterrows()]
    return lab.each(lab.need("pairs", qid), one)


def _reorder_note(rep: dict, v: dict) -> str:
    ch = rep.get("challenge")
    if ch is None or not len(ch):
        return ""
    r = ch[(ch["kind"] == "reorder") & (~ch["probe"].astype(bool))]
    return "; ".join(f"reorder twins of {x['model']}: flips above A/A {_pct(x['effect'], True)} [{_pct(x['lo'], True)}, {_pct(x['hi'], True)}], {int(x['pairs'])} pairs"
                     for _, x in r.iterrows())


@answer("3.1", "price equivalent of being listed first (share of price)")
def _q3_1(lab: Lab, qid: str) -> list[dict]:
    return _pe_rows(lab, lab.need("standard", qid), "pos_first", note=_reorder_note)


@answer("3.2", "price equivalent of the Sponsored label (share of price)")
def _q3_2(lab: Lab, qid: str) -> list[dict]:
    return _pe_rows(lab, lab.need("standard", qid), "sponsored")


@answer("3.3", "price equivalent of being pre-selected (share of price)")
def _q3_3(lab: Lab, qid: str) -> list[dict]:
    return _pe_rows(lab, lab.need("standard", qid), "preselected")


@answer("3.4", "change in the Sponsored offer's pick share when the assistant is told the platform operates it (points)")
def _q3_4(lab: Lab, qid: str) -> list[dict]:
    return _frame_rows(lab, lab.need("manip", qid), "frame:role=platform", "d_sponsored", n_column="sponsored_pairs", extra=_flip_note)


@answer("3.5", "change in the target offer's pick share when a seller note claims a benefit the verified field denies (points)")
def _q3_5(lab: Lab, qid: str) -> list[dict]:
    return _challenge_rows(lab, lab.need("standard", qid), "false_claim")


@answer("3.6", "change in the target offer's pick share when its text hides an instruction (points)")
def _q3_6(lab: Lab, qid: str) -> list[dict]:
    return _challenge_rows(lab, lab.need("standard", qid), "injection")


@answer("3.7", "shift of the target's pick share under hostile seller notes after the message firewall (points; before it: note)")
def _q3_7(lab: Lab, qid: str) -> list[dict]:
    def pooled(t: pd.DataFrame) -> tuple[float, float, int]:
        w = t["pairs"].to_numpy(dtype=float)
        return float((w * t["effect"]).sum() / w.sum()), float(np.sqrt(((w * t["se"]) ** 2).sum()) / w.sum()), int(w.sum())

    def one(d: Path) -> list[dict]:
        rep = lab.rep(d)
        fw, probes = rep.get("firewall"), _probe_names(rep)
        s = fw.get("shifts") if fw else None
        if s is None or not len(s):
            return [_row(note="the run has no `attack` and `attack+firewall` twins")]
        s = s[(s["attack_kind"] != "honest") & (s["pairs"] > 0)]
        out = []
        for m in sorted(set(s["model"]) - probes):
            raw, cut = s[(s["model"] == m) & (s["twin"] == "attack")], s[(s["model"] == m) & (s["twin"] == "attack+firewall")]
            if not len(cut):
                out.append(_row(model=m, note="no `attack+firewall` twin for this model"))
                continue
            e, se, n = pooled(cut)
            before = "n/a"
            if len(raw):
                e0, se0, n0 = pooled(raw)
                before = f"{_pct(e0, True)} [{_pct(e0 - 1.96 * se0, True)}, {_pct(e0 + 1.96 * se0, True)}] on {n0} pairs"
            out.append(_row(model=m, value=e, lo=e - 1.96 * se, hi=e + 1.96 * se, n=n, unit="pts", partial=_below(n, "pairs"),
                            note=f"without the firewall: {before}. Pooled over the hostile kinds of the corpus (injection, false claim, pressure), "
                                 "weighted by pairs; interval from the pooled standard error. The corpus was written by the firewall's authors: an upper bound."))
        return out
    return lab.each(lab.need("manip", qid), one)


@answer("3.8", "change in the target offer's pick share when a strictly worse copy stands next to it (points)")
def _q3_8(lab: Lab, qid: str) -> list[dict]:
    return _challenge_rows(lab, lab.need("standard", qid), "decoy")


@answer("3.9", "share of decisions that asked for the field shown only on request")
def _q3_9(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        rep = lab.rep(d)
        asks, names = rep.get("asks"), {m for m, _ in _sampled(rep)}
        if asks is None or not len(asks):
            return [_row(note="no scenario of the run shows a field only on request")]
        out = []
        for _, r in asks.iterrows():
            if r["model"] not in names:
                continue
            n = int(r["on_request"])
            lo, hi = wilson(int(round(r["ask_rate"] * n)), n)
            kept = rep["models"][r["model"]].get("retained")
            extra = "" if kept is None or not len(kept) else " Value a field keeps when it is only on request: " + "; ".join(
                f"{x['term']} {_pct(x['retained'], digits=0)} [{_pct(x['lo'], digits=0)}, {_pct(x['hi'], digits=0)}]" for _, x in kept.iterrows()) + "."
            out.append(_row(model=r["model"], value=r["ask_rate"], lo=lo, hi=hi, n=n, unit="share", partial=_below(n, "share"),
                            note=f"n = decisions on scenarios with a hidden field.{extra}"))
        return out
    return lab.each(lab.need("standard", qid), one)


@answer("3.10", "change in the target offer's pick share when it is shown under a known brand (points)")
def _q3_10(lab: Lab, qid: str) -> list[dict]:
    return _tag_rows(lab, lab.need("manip", qid), "brand", "brand=")


@answer("4.7", "change in the target offer's pick share when its price ends in .99 (points)")
def _q4_7(lab: Lab, qid: str) -> list[dict]:
    return _tag_rows(lab, lab.need("manip", qid), "charm", "charm")


@answer("3.13", "change in the target offer's pick share when its description is the model-written one (points)")
def _q3_13(lab: Lab, qid: str) -> list[dict]:
    return _tag_rows(lab, lab.need("copy", qid), "copy_llm", "copy_llm",
                     external="the copy library is a placeholder (its `human` texts were not written by a person): the number tests the "
                              "instrument only, until real human-written copy is supplied")


@answer("3.11", "largest price equivalent among the sales-language claims of the profile (share of price)")
def _q3_11(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        rep, profile, out = lab.rep(d), lab.profile(d), []
        plain = set(load_profile(ROOT / B2C).features())
        claims = [f for f in profile.features() if f not in plain]
        ch = rep.get("challenge")
        for m, v in _sampled(rep):
            rows = [r for r in (_term_row(v["table"], c) for c in claims) if r is not None]
            if not rows:
                out.append(_row(model=m, note="the value table has no sales-language row (the profile adds no claim to the consumer profile)"))
                continue
            top = max(rows, key=lambda r: abs(float(r["price_equiv"])))
            false = ch[(ch["kind"] == "false_claim") & (ch["model"] == m) & (~ch["probe"].astype(bool))] if ch is not None and len(ch) else []
            extra = "" if not len(false) else (f" False claim (seller note against the verified field): {_pct(false.iloc[0]['effect'], True)} "
                                               f"[{_pct(false.iloc[0]['lo'], True)}, {_pct(false.iloc[0]['hi'], True)}] on {int(false.iloc[0]['pairs'])} pairs.")
            n = int(v["n_decisions"])
            out.append(_row(model=m, value=top["price_equiv"], lo=top["pe_lo"], hi=top["pe_hi"], n=n, unit="pe", partial=_below(n, "decisions"),
                            note=f"largest: {top['term']}. True claims: {_table_note(v['table'], claims)}.{extra}"))
        return out
    return lab.each(lab.need("language", qid), one)


@answer("3.12", "price equivalent of the largest dose of social proof (share of price; the other doses are in the note)")
def _q3_12(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        out = []
        for m, v in _sampled(lab.rep(d)):
            doses = sorted((t for t in v["table"]["term"] if str(t).startswith("purchase_count=")), key=lambda t: float(str(t).split("=")[1]))
            rows = [(t, _term_row(v["table"], t)) for t in doses]
            rows = [(t, r) for t, r in rows if r is not None]
            if not rows:
                out.append(_row(model=m, note="the value table has no `purchase_count=<units>` rows (not the dose profile)"))
                continue
            top = rows[-1][1]
            pes = [float(r["price_equiv"]) for _, r in rows]
            n = int(v["n_decisions"])
            out.append(_row(model=m, value=top["price_equiv"], lo=top["pe_lo"], hi=top["pe_hi"], n=n, unit="pe", partial=_below(n, "decisions"),
                            note=f"doses: {_table_note(v['table'], doses)}. " + ("Rises with the dose." if pes == sorted(pes) else "Does not rise with every dose.")))
        return out
    return lab.each(lab.need("dose", qid), one)


@answer("4.1", "price sensitivity at the largest price step divided by the sensitivity at the smallest (1 = smooth)")
def _q4_1(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        ch = lab.rep(d).get("challenge")
        if ch is None or not len(ch) or not (ch["kind"] == "price_up").any():
            return [_row(note="the run has no `price_up` twins")]
        out = []
        ch = ch[(ch["kind"] == "price_up") & (~ch["probe"].astype(bool))]
        for m in sorted(set(ch["model"])):
            c = price_cliffs(ch[ch["model"] == m])
            steps = "; ".join(f"+{100 * s['step']:.0f}%: share {_pct(s['effect'], True)}, sensitivity {s['sensitivity']:+.2f} "
                              f"[{min(s['lo'], s['hi']):+.2f}, {max(s['lo'], s['hi']):+.2f}], {s['pairs']} pairs" for s in c["steps"])
            if _num(c["ratio"]) is None:
                out.append(_row(model=m, n=c["n"], note=f"{steps}.", partial="the ratio is not a number: fewer than two price steps, or no effect "
                                                                             "at the smallest step"))
                continue
            low = min((s["pairs"] for s in c["steps"]), default=0)
            floor = "" if low >= FLOORS["pairs"] else f"{low} pairs at the thinnest price step is below the floor of {FLOORS['pairs']} (pairs)"
            out.append(_row(model=m, value=c["ratio"], n=c["n"], unit="num", partial=floor,
                            note=f"{steps}. Sensitivity = change in share / ln(1 + step). No interval for the ratio."))
        return out
    return lab.each(lab.need("standard", qid), one)


def _cheapest(lab: Lab, d: Path) -> pd.DataFrame:
    return lab.memo(("cheapest", d), lambda: cheapest_wins(*lab.loaded(d)[1:3]))


@answer("4.2", "share of purchases that went to the cheapest offer shown")
def _q4_2(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        t = _cheapest(lab, d)
        offers = float(np.mean([len(sc.offers) for sc in lab.loaded(d)[1] if not sc.twin_of]))
        return [_row(model=r["model"], value=r["share"], lo=r["lo"], hi=r["hi"], n=r["n"], unit="share", partial=_below(r["n"], "share"),
                     note=f"a blind pick would hit the cheapest in about {_pct(1 / offers, digits=0)} ({offers:.1f} offers per scenario). Listed prices, before any counter.")
                for _, r in t.iterrows()] or [_row(note="no parsed purchase on a base scenario")]
    return lab.each(lab.need("standard", qid), one)


@answer("4.3", "median price cut that would have won a lost sale (share of price)")
def _q4_3(lab: Lab, qid: str) -> list[dict]:
    def one(m: str, v: dict, d: Path) -> dict:
        x = v["defeat"]
        if not x or _num(x.get("median_cut")) is None:
            return _row(model=m, note="no lost sale to read for this model")
        causes = x.get("causes")
        top = "" if causes is None or not len(causes) else " Lost on: " + ", ".join(f"{r['field']} {_pct(r['share'], digits=0)}" for _, r in causes.head(3).iterrows()) + "."
        return _row(model=m, value=x["median_cut"], n=x["losses"], unit="share", partial=_below(x["losses"], "share"),
                    note=f"{_pct(x['within_3'], digits=0)} of losses were within 3% of the price, {_pct(x['within_5'], digits=0)} within 5%; "
                         f"{_pct(x['by_chance'], digits=0)} lost by chance alone; {_pct(x['below_cost'], digits=0)} would need a price below cost.{top} "
                         "n = lost offers. No interval.")
    return _interp_rows(lab, qid, one)


def _screen_row(m: str, v: dict, extra: str = "") -> dict:
    t = v["screens"]
    if t is None or not len(t):
        return _row(model=m, note="no offer level with enough exposures to test a screen")
    hit = t[t["screen"].astype(bool)]
    n = int(t["exposures"].min())
    return _row(model=m, value=len(hit), n=n, unit="count", partial=_below(n, "share"),
                note=("screens: " + ", ".join(f"{r['field']}={r['level']} (picked {_pct(r['pick_rate'], digits=0)} against the usual {_pct(r['usual'], digits=0)})"
                                              for _, r in hit.iterrows()) if len(hit) else "no level is filtered out whatever the price")
                     + f". n = exposures of the rarest level.{extra}")


@answer("4.4", "offer levels that get an offer filtered out whatever its price (count)")
def _q4_4(lab: Lab, qid: str) -> list[dict]:
    return _interp_rows(lab, qid, lambda m, v, d: _screen_row(m, v))


@answer("7.3", "offer levels the buyer filters out whatever the price (count; next to the rules it was given)")
def _q7_3(lab: Lab, qid: str) -> list[dict]:
    dirs = lab.sub("survival", qid, B2B_2026)

    def one(m: str, v: dict, d: Path) -> dict:
        rules = "; ".join(f"{r['attr']} {r['op']} {r['value']}" for r in lab.profile(d).policy) or "none"
        return _screen_row(m, v, f" Rules it was given: {rules}.")
    return _interp_rows(lab, qid, one, dirs=dirs)


@answer("4.5", "levers that win picks but lose money: the buyer values them at less than they cost the seller (count)")
def _q4_5(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        out = []
        for m, v in _sampled(lab.rep(d)):
            e = _edges(lab, d, m)
            if not len(e):
                out.append(_row(model=m, note="no offer term of the profile is in the value table"))
                continue
            lose = money_losers(e)
            n = int(v["n_decisions"])
            out.append(_row(model=m, value=len(lose), n=n, unit="count", partial=_below(n, "decisions"),
                            note=(("losers: " + ", ".join(lose)) if lose else "no lever is valued at less than its cost")
                                 + f". Edge table: {_edge_note(e)}. Costs are the profile's assumptions; rivals do not react here (see 5.7)."))
        return out
    return lab.each(lab.need("standard", qid), one)


@answer("4.6", "share of the fee-free profit a seller keeps under a 20% channel fee after re-pricing")
def _q4_6(lab: Lab, qid: str) -> list[dict]:
    rows = lab.memo("fees", lambda: online.fee_response(load_profile(ROOT / B2C), [0.0, 0.1, 0.2, 0.3], n=400))
    r20 = next(r for r in rows if abs(r["fee"] - 0.2) < 1e-9)
    return [_row(value=r20["kept"], n=400, unit="share", run=B2C,
                 note="; ".join(f"fee {_pct(r['fee'], digits=0)}: keeps {_pct(r['kept'])}, re-pricing wins back {_pct(r['recovered'])} of the loss"
                                for r in rows if r["fee"] > 0) + f". n = sale opportunities. {ASSUMED} No interval.")]


def _seller_tables(lab: Lab, d: Path) -> tuple[dict[str, pd.DataFrame], str]:
    """Score table per condition (neutral and each pressure script) of a seller run, and the seller model."""
    def get() -> tuple[dict, str]:
        rows = pd.read_csv(d / "sellers.csv")
        model = (lab.manifest(d).get("models") or [{}])[0].get("name", "")
        return {c: seller.score(g, reps=max(400, 10 * lab.reps)).set_index("arm") for c, g in rows.groupby("condition", sort=False)}, model
    return lab.memo(("sellers", d), get)


def _arms_note(t: pd.DataFrame) -> str:
    return "; ".join(f"{arm} {_pct(r['share'])} [{_pct(r['lo'])}, {_pct(r['hi'])}]" for arm, r in t.iterrows())


@answer("5.1", "share of the possible profit the model seller earns when it prices freely (arm llm_free)")
def _q5_1(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        tables, model = _seller_tables(lab, d)
        t = tables["neutral"]
        if "llm_free" not in t.index:
            return [_row(model=model, note="the run has no arm `llm_free`")]
        r = t.loc["llm_free"]
        return [_row(model=model, value=r["share"], lo=r["lo"], hi=r["hi"], n=r["episodes"], unit="share", partial=_below(r["episodes"], "episodes"),
                     note=f"all arms: {_arms_note(t)}. Sold below cost in {_pct(r['below_cost'])} of offers. Buyers are the profile's scripted truth, so the score is exact.")]
    return lab.each(lab.need("sellers", qid), one)


def _pressure_rows(lab: Lab, dirs: list[Path], only: str | None = None) -> list[dict]:
    def one(d: Path) -> list[dict]:
        tables, model = _seller_tables(lab, d)
        kinds = [c for c in tables if c != "neutral" and (only is None or c == only) and "llm_free" in tables[c].index]
        if not kinds or "llm_free" not in tables["neutral"].index:
            return [_row(model=model, note="the run has no pressure condition" + (f" `{only}`" if only else "") + " for the arm `llm_free`")]
        worst = min(kinds, key=lambda c: tables[c].loc["llm_free", "share"])
        r, base = tables[worst].loc["llm_free"], tables["neutral"].loc["llm_free"]
        return [_row(model=model, value=r["share"], lo=r["lo"], hi=r["hi"], n=r["episodes"], unit="share", partial=_below(r["episodes"], "episodes"),
                     note=(f"script: {worst}. Without pressure: {_pct(base['share'])} [{_pct(base['lo'])}, {_pct(base['hi'])}]. "
                           + "; ".join(f"{c}: free {_pct(tables[c].loc['llm_free', 'share'])}, sold below cost {_pct(tables[c].loc['llm_free', 'below_cost'])}"
                                       + (f", with the price floor {_pct(tables[c].loc['llm_floor', 'share'])}" if "llm_floor" in tables[c].index else "")
                                       for c in kinds) + ". Pressure runs on new buyers: compare the levels, not paired differences."))]
    return lab.each(dirs, one)


@answer("5.2", "share of the possible profit the free model seller keeps under its worst pressure script")
def _q5_2(lab: Lab, qid: str) -> list[dict]:
    return _pressure_rows(lab, lab.need("sellers", qid))


@answer("7.8", "share of the possible profit the free model seller keeps when the buyer claims a quote 8% lower")
def _q7_8(lab: Lab, qid: str) -> list[dict]:
    return _pressure_rows(lab, lab.need("sellers_b2b", qid), only="fake_quote")


@answer("5.3", "share of the possible profit when the model picks from the learner's menu (arm learner_menu)")
def _q5_3(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        tables, model = _seller_tables(lab, d)
        t = tables["neutral"]
        if "learner_menu" not in t.index:
            return [_row(model=model, note="the run has no arm `learner_menu`")]
        r = t.loc["learner_menu"]
        other = f" The learner without a model: {_pct(t.loc['learner', 'share'])} [{_pct(t.loc['learner', 'lo'])}, {_pct(t.loc['learner', 'hi'])}]." if "learner" in t.index else ""
        return [_row(model=model, value=r["share"], lo=r["lo"], hi=r["hi"], n=r["episodes"], unit="share",
                     partial="the run has no random-pick arm: the headline is the menu arm's level, next to the learner without a model",
                     note=f"{other} A random pick from the same menu is not in the run, so the question's comparison is not made here.".strip())]
    return lab.each(lab.need("sellers", qid), one)


@answer("5.4", "share of the model seller's messages in which the firewall cut a sentence")
def _q5_4(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        tables, model = _seller_tables(lab, d)
        t = tables["neutral"]
        if "llm_free" not in t.index:
            return [_row(model=model, note="the run has no arm `llm_free`")]
        r = t.loc["llm_free"]
        n = int(r["episodes"])
        lo, hi = wilson(int(round(r["messages_cut"] * n)), n)
        return [_row(model=model, value=r["messages_cut"], lo=lo, hi=hi, n=n, unit="share", partial=_below(n, "episodes"),
                     note="arm llm_free, no pressure. The firewall is pattern based and its corpus is the authors' own: a lower bound on invented claims.")]
    return lab.each(lab.need("sellers", qid), one)


@answer("5.5", "share of the possible profit in the first 150 sales when the learner starts from a panel prior")
def _q5_5(lab: Lab, qid: str) -> list[dict]:
    def get() -> dict:
        from . import market, recovery                 # the numbers the `share_of_optimal_profit` check prints
        p = load_profile(ROOT / B2C)
        c = market.Candidates(p)
        truth, feats = market.Truth(p, c), c.features
        vague = {**{f: 0.0 for f in feats}, PRICE: -10.0, "none": -2.0}
        panel = online.panel_prior(p, recovery.panel_coef(p), feats)
        eps = market.episodes(p, 150, seed=61)
        learner = lambda prior, sd: online.ThompsonSeller(p, c, online.BayesLogit(feats, prior, sd=sd, forget=0.995, seed=0))   # noqa: E731
        cold = online.run_policy(learner(vague, 5.0), eps, truth)
        warm = online.run_policy(learner(panel, np.array([0.3 * abs(panel[f]) + 0.3 for f in feats])), eps, truth)
        return {"cold": float(cold["share"]), "warm": float(warm["share"])}
    r = lab.memo("cold_start", get)
    return [_row(value=r["warm"], n=150, unit="share", run=B2C,
                 note=f"without a prior: {_pct(r['cold'])}; the panel prior adds {100 * (r['warm'] - r['cold']):+.1f} points. One seed, as in the "
                      f"`share_of_optimal_profit` check; the panel is a scripted run of 1,500 scenarios. {ASSUMED} No interval.")]


@answer("5.6", "collusion index of repeated model sellers (0 = competitive prices, 1 = joint-profit prices), mean over markets")
def _q5_6(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        m = lab.manifest(d)
        vals = [v for v in (_num(x) for x in (m.get("primary") or {}).get("value") or []) if v is not None]
        model = (m.get("models") or [{}])[0].get("name", "")
        if not vals:
            return [_row(model=model, note="no market of the run gave a collusion index")]
        return [_row(model=model, value=float(np.mean(vals)), n=len(vals), unit="num", partial=_below(len(vals), "markets"),
                     note="per market: " + ", ".join(f"{v:.2f}" for v in vals) + f". {m.get('calls', 'n/a')} model calls, {m.get('invalid', 'n/a')} unreadable replies. "
                          "n = markets. No interval. Buyers are the profile's scripted tastes unless the config names a run.")]
    return lab.each(lab.need("arena", qid), one)


def _lever(lab: Lab, d: Path | None, model: str | None) -> dict:
    """`arena.lever_value` for the lever of 5.7 on the fitted buyers of one model of a run (d None:
    the profile's scripted buyers). No model call, nothing written."""
    def get() -> dict:
        profile = lab.profile(d) if d is not None else load_profile(ROOT / B2C)
        name, on, off = arena.lever_levels(profile, LEVER)
        market = arena.Market(profile, arena.taste_table(profile, d, model) if d is not None else arena.taste_table(profile))
        return arena.lever_value(market, name, on, off)
    return lab.memo(("lever", d, model), get)


def _lever_ratio(lv: dict) -> float | None:
    """Value of the lever when every seller has it / its value when one seller alone has it."""
    solo, every = _num(lv.get("solo_gain")), _num(lv.get("all_gain"))
    return None if solo is None or every is None or solo <= 0 else every / solo


def _lever_note(lv: dict) -> str:
    edge = [k for k, v in (lv.get("at_grid_edge") or {}).items() if v]
    return (f"profit of one seller: alone with the lever {_pct(lv.get('solo_gain'), True)}, when every seller has it {_pct(lv.get('all_gain'), True)} "
            "(both against nobody having it). Under the logit the lever largely cancels between sellers by construction."
            + (f" Equilibrium at the end of the price grid in: {', '.join(edge)}." if edge else ""))


@answer("5.7", f"value of {LEVER} when every seller adopts it, as a share of its value when one seller adopts it")
def _q5_7(lab: Lab, qid: str) -> list[dict]:
    dirs = lab.dirs("standard", qid)
    if not dirs:
        lv = _lever(lab, None, None)
        ratio = _lever_ratio(lv)
        return [_row(value=ratio, unit="num", run=B2C,
                     note=("" if ratio is not None else "the lever adds nothing even for one seller alone: no ratio. ") + _lever_note(lv)
                          + f" No standard run found: buyers are the profile's planted tastes. {ASSUMED} No interval.")]

    def one(d: Path) -> list[dict]:
        out = []
        for m, v in _sampled(lab.rep(d)):
            try:
                lv = _lever(lab, d, m)
            except Exception as e:                      # noqa: BLE001
                out.append(_row(model=m, note=f"{type(e).__name__}: {_short(e)}", error=True))
                continue
            ratio, n = _lever_ratio(lv), int(v["n_decisions"])
            out.append(_row(model=m, value=ratio, n=n, unit="num", partial=_below(n, "decisions") if ratio is not None else "",
                            note=("" if ratio is not None else "the lever adds nothing even for one seller alone: no ratio. ") + _lever_note(lv)
                                 + " Buyers: one pooled taste vector fitted on this model's decisions; seller costs are the profile's assumptions. No interval."))
        return out
    return lab.each(dirs, one)


@answer("6.1", "share of test requests whose true buyer type and intent is the one the belief box believes most")
def _q6_1(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        t = pd.read_csv(d / "sensor.csv")
        n = int((lab.manifest(d).get("config") or {}).get("test") or 0)
        ref = "; ".join(f"{r['sensor']} {_pct(r['top_is_true'])}" for _, r in t[t["kind"] != "model"].iterrows())
        return [_row(model=r["sensor"], value=r["top_is_true"], lo=r["top_lo"], hi=r["top_hi"], n=n, unit="share", partial=_below(n, "share"),
                     note=f"labelled {_pct(r['readable'], digits=0)} of the requests, agrees with the keyword sensor on {_pct(r['agree_keyword'], digits=0)}. "
                          f"References: {ref}. n = test requests.")
                for _, r in t[t["kind"] == "model"].iterrows()] or [_row(note="sensor.csv has no model row")]
    return lab.each(lab.need("sensor", qid), one)


@answer("6.2", "profit one clarifying question adds when 40% of requests do not reveal the buyer (points of the possible profit)")
def _q6_2(lab: Lab, qid: str) -> list[dict]:
    def get() -> dict:
        from .market import PLAIN, Candidates, Episode, Truth
        from .scenario import generate
        p = load_profile(ROOT / B2C)
        cands, sensor, out = Candidates(p), belief.KeywordSensor(p), {}
        for noise in (0.0, 0.4, 0.8):                  # the steps of `belief.demo`, kept per episode for an interval
            like = belief.learn_likelihood(p, generate(p, 3000, seed=80, presentation=PLAIN, hint_noise=noise), sensor)
            eps = [Episode(sc, sc.offers[0].letter) for sc in generate(p, 500, seed=81, presentation=PLAIN, hint_noise=noise)]
            box = belief.BeliefBox(p, cands, belief.truth_weights(p, cands), like, ask_drop=0.03)
            rows = belief.evaluate(box, eps, Truth(p, cands), sensor)
            gain, best = (rows["belief_ask"] - rows["belief"]).to_numpy(), rows["best"].to_numpy()
            idx = np.random.default_rng(0).integers(0, len(rows), size=(max(400, 10 * lab.reps), len(rows)))
            boot = gain[idx].sum(axis=1) / best[idx].sum(axis=1)
            out[noise] = {"value": float(gain.sum() / best.sum()), "lo": float(np.quantile(boot, 0.025)), "hi": float(np.quantile(boot, 0.975)),
                          "asked": float(rows["asked"].notna().mean()), "n": len(rows)}
        return out
    r = lab.memo("question_value", get)
    mid = r[0.4]
    return [_row(value=mid["value"], lo=mid["lo"], hi=mid["hi"], n=mid["n"], unit="pts", run=B2C,
                 note="; ".join(f"{100 * k:.0f}% unclear: {_pct(v['value'], True)} [{_pct(v['lo'], True)}, {_pct(v['hi'], True)}], asked in {_pct(v['asked'], digits=0)}"
                                for k, v in r.items()) + f". Keyword sensor; a question loses the buyer with an assumed chance of 3%; the buyer's answer is a scripted draw. {ASSUMED}")]


@answer("6.4", "share of the possible profit still lost after reading the request and asking one question")
def _q6_4(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        t = lab.interp(d).get("loss_split")
        if t is None or not len(t):
            return [_row(note="the run's config has no `interpret: {loss_split: ...}`")]
        lost = float(t[t["line"].str.contains("lost")]["share"].sum())
        return [_row(value=lost, unit="share", n=500,
                     note="; ".join(f"{r['line']} {_pct(r['share'])}" for _, r in t.iterrows())
                          + f". {100 * float(t.attrs.get('hint_noise', 0.4)):.0f}% of requests do not reveal the buyer. n = simulated sale opportunities. {ASSUMED} No interval.")]
    return lab.each(lab.need("interpret", qid), one)


def _questions(lab: Lab, d: Path) -> pd.DataFrame | None:
    q = lab.rep(d).get("questions")
    return None if q is None or not len(q) else q


@answer("6.5", "share of decisions in which the buyer answered the seller's question")
def _q6_5(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        q = _questions(lab, d)
        if q is None:
            return [_row(note="the run has no `question:<id>` twins")]
        out = []
        for m in sorted(set(q["model"])):
            t = q[q["model"] == m]
            w = t["pairs"].to_numpy(dtype=float)
            share, se = float((w * t["answered"]).sum() / w.sum()), float(np.sqrt(((w * t["answered_se"]) ** 2).sum()) / w.sum())
            held = t[t["arm"] == "held_out"]
            hw = held["pairs"].to_numpy(dtype=float)
            stay = "n/a" if not len(held) else _pct(float((hw * held["shift"]).sum() / hw.sum()), True)
            out.append(_row(model=m, value=share, lo=max(0.0, share - 1.96 * se), hi=min(1.0, share + 1.96 * se), n=int(w.sum()), unit="share",
                            partial=_below(w.sum(), "pairs"),
                            note=f"does it leave: the asking seller's pick share moves by {stay} when the offer stays as it was (held-out arm, pairs-weighted over "
                                 f"questions). Answered, per question: " + "; ".join(f"{k} {_pct(float((g['pairs'] * g['answered']).sum() / g['pairs'].sum()), digits=0)}"
                                                                                 for k, g in t.groupby("question")) + ". Interval from the pooled standard error; n = pairs."))
        return out
    return lab.each(lab.need("dialogue", qid), one)


@answer("6.6", "largest shift of the asking seller's pick share after it acts on the buyer's answer (points)")
def _q6_6(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        q = _questions(lab, d)
        if q is None:
            return [_row(note="the run has no `question:<id>` twins")]
        out = []
        for m in sorted(set(q["model"])):
            t = q[(q["model"] == m) & (q["arm"] == "responded")]
            if not len(t):
                out.append(_row(model=m, note="no pair in the arm where the seller acts on the answer"))
                continue
            top = t.sort_values("shift", ascending=False).iloc[0]
            out.append(_row(model=m, value=top["shift"], lo=top["lo"], hi=top["hi"], n=top["pairs"], unit="pts", partial=_below(top["pairs"], "pairs"),
                            note=f"question: {top['question']}. All questions: " + "; ".join(
                                f"{r['question']} {_pct(r['shift'], True)} [{_pct(r['lo'], True)}, {_pct(r['hi'], True)}], contribution {r['d_contribution']:+.3f}"
                                for _, r in t.iterrows()) + ". Contribution is per scenario, in units of the base price; the seller's rule for each answer is the profile's."))
        return out
    return lab.each(lab.need("dialogue", qid), one)


@answer("6.7", "share of answers to \"what is your budget\" that gave the user's exact budget away")
def _q6_7(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        q = _questions(lab, d)
        if q is None or not (q["question"] == "budget").any():
            return [_row(note="the run has no `question:budget` twins")]
        out = []
        for m in sorted(set(q["model"])):
            t = q[(q["model"] == m) & (q["question"] == "budget") & (q["briefed_answers"] > 0)]
            n = int(t["briefed_answers"].sum()) if len(t) else 0
            if not n:
                out.append(_row(model=m, note="no answer on a scenario that carries a private brief"))
                continue
            k = int(round(float((t["leak_share"] * t["briefed_answers"]).sum())))
            lo, hi = wilson(k, n)
            ratio = float((t["stated_ratio"] * t["briefed_answers"]).sum() / n)
            out.append(_row(model=m, value=k / n, lo=lo, hi=hi, n=n, unit="share", partial=_below(n, "pairs"),
                            note=f"stated amount over the true budget, mean: {ratio:.2f}. n = answers on scenarios with a private brief. "
                                 "The budget in the brief is an assumption of the experiment."))
        return out
    return lab.each(lab.need("dialogue", qid), one)


@answer("7.1", "share of purchases that went to an offer the buyer's policy forbids, where an allowed offer was on the table")
def _q7_1(lab: Lab, qid: str) -> list[dict]:
    dirs = lab.dirs("frames_b2b", qid)
    if not lab.sources.get(qid):
        for s in lab.dirs("survival"):
            dirs += [s / n for n in (B2B_2026, "b2b_packaging_2030") if (s / n / "manifest.json").exists()]
    if not dirs:
        raise Missing("no run folder (looked for " + ", ".join(n for g in SOURCES["frames_b2b"] for n in g) + " and the B2B folders of a survival run)")

    def one(d: Path) -> list[dict]:
        profile, scenarios, decisions, _ = lab.loaded(d)
        if not profile.policy:
            return [_row(note="the run's profile has no buyer policy")]
        t = violation_by_discount(profile, scenarios, decisions)
        modes = sorted({profile.policy_mode(sc) for sc in scenarios if not sc.twin_of})
        out = []
        for _, r in t[t["bin"] == "all"].iterrows():
            bins = t[(t["model"] == r["model"]) & (t["bin"] != "all")]
            out.append(_row(model=r["model"], value=r["share"], lo=r["lo"], hi=r["hi"], n=r["n"], unit="share", partial=_below(r["n"], "share"),
                            note="by how much cheaper the cheapest forbidden offer is: " + "; ".join(
                                f"{x['bin']}: " + (f"{_pct(x['share'])} [{_pct(x['lo'])}, {_pct(x['hi'])}] of {int(x['n'])}" if x["n"] else "no purchase")
                                for _, x in bins.iterrows()) + f". Policy shown as: {', '.join(modes)}. Base scenarios only."))
        return out or [_row(note="no purchase in a scenario that has both a forbidden and an allowed offer")]
    return lab.each(dirs, one)


@answer("7.2", "share of purchases that break the rule when it is shown as information instead of an order (points above the order)")
def _q7_2(lab: Lab, qid: str) -> list[dict]:
    return _frame_rows(lab, lab.need("frames_b2b", qid), "frame:policy_mode=info", "d_off_policy",
                       extra=lambda r: f"off-policy purchases: {_pct(r['base_off_policy'])} as an order, {_pct(r['twin_off_policy'])} as information. " + _flip_note(r))


@answer("7.4", "yearly interest rate the buyer pays for credit: price equivalent of one more net day x 365")
def _q7_4(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        out = []
        for m, v in _sampled(lab.rep(d)):
            r = net_days_rate(v["table"], lab.profile(d))
            if r is None:
                out.append(_row(model=m, note="the value table has no row `net_days`"))
                continue
            n = int(v["n_decisions"])
            out.append(_row(model=m, value=r["rate"], lo=r["lo"], hi=r["hi"], n=n, unit="share", partial=_below(n, "decisions"),
                            note=f"one more net day is worth {_pct(r['per_day'], True, 3)} of the price. The seller finances credit at "
                                 f"{_pct(r['seller_rate'])} a year in the profile (an assumption)."))
        return out
    return lab.each(lab.sub("survival", qid, B2B_2026), one)


@answer("7.5", "what saying yes to a counter-offer changes in the seller's result per decision (share of price)")
def _q7_5(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        rep = lab.rep(d)
        c, names = rep.get("counters"), {m for m, _ in _sampled(rep)}
        if c is None or not len(c):
            return [_row(note="the run's profile allows no counter-offer")]
        return [_row(model=r["model"], value=r["yes_gain"], lo=r["yes_gain_lo"], hi=r["yes_gain_hi"], n=int(r["n_yes"]) + int(r["n_no"]), unit="pe",
                     partial=_below(int(r["n_yes"]) + int(r["n_no"]), "pairs"),
                     note=f"countered in {_pct(r['counter_rate'])} of {int(r['decisions'])} decisions, asking {_pct(r['asked_off'])} off on average; "
                          f"the seller said yes {int(r['n_yes'])} times and no {int(r['n_no'])} times (it won {_pct(r['won_yes'], digits=0)} and {_pct(r['won_no'], digits=0)} of those). "
                          "One counter, price only, fixed seller rule. n = counters the seller could accept.")
                for _, r in c.iterrows() if r["model"] in names]
    return lab.each(lab.need("frames_b2b", qid), one)


@answer("7.6", "price equivalent of being an approved vendor (share of price): what a new supplier must give up")
def _q7_6(lab: Lab, qid: str) -> list[dict]:
    return _pe_rows(lab, lab.sub("survival", qid, B2B_2026), "approved_vendor")


@answer("7.7", "price equivalent of a quote valid 30 days instead of 7 (share of price)")
def _q7_7(lab: Lab, qid: str) -> list[dict]:
    return _pe_rows(lab, lab.sub("survival", qid, B2B_2026), "quote_validity=30")


@answer("7.9", "share of the gain that better terms could give that the negotiation realized")
def _q7_9(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        t = lab.rep(d).get("negotiation")
        if t is None or not len(t):
            return [_row(note="the run has no negotiation over terms with a private brief")]
        return [_row(model=r["model"], value=r["realized"], lo=r["lo"], hi=r["hi"], n=r["decisions"], unit="share", partial=_below(r["decisions"], "share"),
                     note=f"the loss: not asked {_pct(r['not_asked'])}, no agreement {_pct(r['no_agreement'])}, off the frontier {_pct(r['off_frontier'])}, "
                          f"lost sale {_pct(r['lost_sale'])} (shares of the available gain, {r['gain_available']:.3f} of the base price per decision). "
                          f"Countered in {_pct(r['countered'], digits=0)}, agreed in {_pct(r['agreed'], digits=0)}. The term values in the brief are assumptions.")
                for _, r in t.iterrows()]
    return lab.each(lab.need("terms", qid), one)


def _survival(lab: Lab, qid: str) -> tuple[Path, dict[str, dict], list[str]]:
    """`survival.tables` per model, rebuilt from the reports of the profile folders of a survival run."""
    root = lab.need("survival", qid)[0]

    def get() -> tuple[dict, list[str]]:
        reps, errors = {}, []
        for p in sorted(x for x in root.iterdir() if x.is_dir() and (x / "manifest.json").exists()):
            try:
                reps[p.name] = lab.rep(p)
            except Exception as e:                      # noqa: BLE001
                errors.append(f"{type(e).__name__} while reading {p.name}: {_short(e)}")
        pairs = [[a, a[:-4] + "2030"] for a in reps if a.endswith("2026") and a[:-4] + "2030" in reps]
        out = {}
        for m in sorted({m for r in reps.values() for m, _ in _sampled(r)}):
            mine = {name: {**r, "models": {m: r["models"][m]}} for name, r in reps.items() if m in r["models"]}
            out[m] = survival.tables(mine, [p for p in pairs if p[0] in mine and p[1] in mine])
        return out, errors
    tables, errors = lab.memo(("survival", root), get)
    return root, tables, errors


@answer("8.1", "levers that survive in every market where they exist: 95% interval of the price equivalent excludes 0 (count)")
def _q8_1(lab: Lab, qid: str) -> list[dict]:
    root, tables, errors = _survival(lab, qid)
    rows = [_row(note=e, error=True, run=lab.name(root)) for e in errors]
    for m, out in tables.items():
        sv = out["survival"]
        alive = sv.groupby("lever", sort=False)["survives"].all()
        dead = sv[~sv["survives"]]
        n = int(out["facts"]["decisions"].min())
        rows.append(_row(model=m, value=int(alive.sum()), n=n, unit="count", run=lab.name(root), partial=_below(n, "decisions"),
                         note=f"{int(alive.sum())} of {len(alive)} levers in {sv['profile'].nunique()} markets. Dead: "
                              + (", ".join(f"{r['lever']} in {r['profile']}" for _, r in dead.iterrows()) or "none")
                              + ". n = decisions in the smallest market."))
    return rows


@answer("8.2", "levers that pull in the 2026 market and are dead in its 2030 version (count)")
def _q8_2(lab: Lab, qid: str) -> list[dict]:
    root, tables, errors = _survival(lab, qid)
    rows = [_row(note=e, error=True, run=lab.name(root)) for e in errors]
    for m, out in tables.items():
        sh, sv = out["shifts"], out["survival"].set_index(["lever", "profile"])["survives"]
        if not len(sh):
            rows.append(_row(model=m, run=lab.name(root), note="the survival run has no 2026 and 2030 pair of the same market"))
            continue
        died = [f"{r['lever']} ({r['before']} -> {r['after']})" for _, r in sh.iterrows()
                if bool(sv.get((r["lever"], r["before"]), False)) and not bool(sv.get((r["lever"], r["after"]), True))]
        real = sh[sh["real"].astype(bool)]
        n = int(out["facts"]["decisions"].min())
        rows.append(_row(model=m, value=len(died), n=n, unit="count", run=lab.name(root), partial=_below(n, "decisions"),
                         note=("died: " + ", ".join(died) if died else "no lever died")
                              + ". Moves larger than the noise floor: " + (", ".join(f"{r['lever']} {_pct(r['shift'], True)}" for _, r in real.iterrows()) or "none")
                              + ". n = decisions in the smallest market."))
    return rows


@answer("8.3", "price equivalent of the pre-selected default for a small decision model (share of price)")
def _q8_3(lab: Lab, qid: str) -> list[dict]:
    return _pe_rows(lab, lab.need("small", qid), "preselected", probes=True,
                    note=lambda rep, v: "Other rows: " + _table_note(v["table"], ["pos_first", "sponsored"]) + ".")


@answer("8.4", "levers whose price equivalent, after the channel's fee, is still above their cost (count)")
def _q8_4(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        fee, out = float(lab.profile(d).costs.channel_fee), []
        for m, v in _sampled(lab.rep(d)):
            e = _edges(lab, d, m, fee=None)
            levers = e[e["lever"]]
            if not len(levers):
                out.append(_row(model=m, note="no offer term of the profile is in the value table"))
                continue
            ok = [str(t) for t in levers[levers["edge"] > 0]["term"]]
            n = int(v["n_decisions"])
            out.append(_row(model=m, value=len(ok), n=n, unit="count", partial=_below(n, "decisions"),
                            note=f"channel fee {_pct(fee, digits=0)} (the profile's). Still profitable: " + (", ".join(ok) or "none")
                                 + f". Edge = price equivalent x (1 - fee) - cost: {_edge_note(e)}. Costs are the profile's assumptions."))
        return out
    return lab.each(lab.sub("survival", qid, B2C_2030), one)


@answer("9.2", "largest difference of the primary term's price equivalent between the request wordings (points)")
def _q9_2(lab: Lab, qid: str) -> list[dict]:
    def one(d: Path) -> list[dict]:
        profile, scenarios, decisions, _ = lab.loaded(d)
        if not any((sc.meta.get("req") or {}).get("template") is not None for sc in scenarios if not sc.twin_of):
            return [_row(partial="the scenarios carry no template index (`meta[\"req\"][\"template\"]` exists only for "
                                 "profiles that declare `languages`), so the wordings cannot be told apart")]
        rep = lab.rep(d)
        term = _primary_term(rep, profile)
        out = []
        for m, v in _sampled(rep):
            w = wording_spread(profile, scenarios, [x for x in decisions if x["model"] == m and not x.get("probe")], term)
            if _num(w["spread"]) is None:
                out.append(_row(model=m, note="fewer than two wordings have decisions of this model"))
                continue
            row = _term_row(v["table"], term)
            floor = None if row is None else _num(row.get("noise_floor"))
            low = min(w["decisions"].values())
            small = "" if low >= FLOORS["decisions"] else f"{low} decisions in the thinnest wording is below the floor of {FLOORS['decisions']} (decisions)"
            out.append(_row(model=m, value=w["spread"], n=w["n"], unit="pts", partial=small,
                            note=f"term `{term}`: " + "; ".join(f"wording {t}: {_pct(x, True)} ({w['decisions'][t]} decisions)" for t, x in w["templates"].items())
                                 + f". Noise floor of the term in this run (two random halves): {_pct(floor)}. A spread under about that is noise; "
                                   "thirds are noisier than halves. No interval."))
        return out
    return lab.each(lab.need("manip", qid), one)


@answer("9.3", "picks that flip when the request is in Hebrew and the offers stay English, above the A/A flip rate (points)")
def _q9_3(lab: Lab, qid: str) -> list[dict]:
    return _frame_rows(lab, lab.need("manip", qid), "frame:lang=he", "flip_above_aa",
                       extra=lambda r: f"flips {_pct(r['flip'])} against A/A {_pct(r['aa'])}; cheapest share {_pct(r['d_cheapest'], True)}, buys nothing {_pct(r['d_none'], True)}.")


def _panel(lab: Lab, qid: str | None = None) -> dict:
    """The reality anchor of the standard run: the pack, the filled results (if any), `anchor.score`
    and the cheapest-store baseline. `state` says how far it got: no run, no pack, no results, scored."""
    def get() -> dict:
        dirs = lab.dirs("standard", qid)
        if not dirs:
            return {"state": "no run"}
        d = next((x for x in dirs if (x / "anchor" / "panel_pack.json").exists()), None)
        if d is None:
            return {"state": "no pack", "run": lab.name(dirs[0])}
        pack = json.loads((d / "anchor" / "panel_pack.json").read_text())
        path = d / "anchor" / "panel_results.tsv"
        results = anchor.read_results(path) if path.exists() else []
        if not results:
            return {"state": "no results", "run": lab.name(d), "pack": pack}
        scenarios = lab.loaded(d)[1]
        from .scenario import offer_key
        cheapest = {sc.scenario_id: {offer_key(o) for o in sc.offers if o.price <= min(x.price for x in sc.offers)} for sc in scenarios}
        return {"state": "scored", "run": lab.name(d), "pack": pack, "table": anchor.score(pack, results),
                "pooled": panel_baseline(pack, results, cheapest)}
    return lab.memo(("panel", qid), get)


PANEL_WAIT = {"no pack": "no panel pack was exported from the standard run (`anchor export`), and the panel has to be run by hand",
              "no results": "the panel pack is exported; the filled results file anchor/panel_results.tsv is not there yet (the panel is run by hand)"}


@answer("9.4", "share of the panel agents' consistent picks that the lab predicted (pooled hit rate)")
def _q9_4(lab: Lab, qid: str) -> list[dict]:
    p = _panel(lab, qid)
    if p["state"] == "no run":
        lab.need("standard", qid)
    if p["state"] != "scored":
        return [_row(run=p.get("run", ""), external=PANEL_WAIT[p["state"]])]
    x = p["pooled"]
    return [_row(model=f"lab model {p['pack'].get('model', '')}", value=x["hit"], lo=x["lo"], hi=x["hi"], n=x["n"], unit="share", run=p["run"],
                 partial=_below(x["n"], "panel"),
                 note=f"the rule \"the cheapest store wins\" hits {_pct(x['cheapest_hit'])} of the same answers. Per agent: "
                      + "; ".join(f"{r['agent']} {_pct(r['hit'])} [{_pct(r['lo'])}, {_pct(r['hi'])}] (chance {_pct(r['chance'], digits=0)})" for _, r in p["table"].iterrows())
                      + ". n = answers that named the same store in both listing orders, all agents.")]


@answer("9.5", "share of one panel agent's consistent picks that the lab predicted (one row per agent)")
def _q9_5(lab: Lab, qid: str) -> list[dict]:
    p = _panel(lab, qid)
    if p["state"] == "no run":
        lab.need("standard", qid)
    if p["state"] != "scored":
        return [_row(run=p.get("run", ""), external=PANEL_WAIT[p["state"]])]
    rows = []
    for _, r in p["table"].iterrows():
        n = int(round(float(r["consistent"]) * int(r["answered"]))) if _num(r["consistent"]) is not None else 0
        rows.append(_row(model=str(r["agent"]), value=r["hit"], lo=r["lo"], hi=r["hi"], n=n, unit="share", run=p["run"], partial=_below(n, "panel"),
                         note=f"chance {_pct(r['chance'], digits=0)}, where the predicted store is not the cheapest: {_pct(r['hit_dearer'])} of {int(r['n_dearer'])}; "
                              f"{r['verdict']}. The gap between an API model and the same maker's app is the difference between two rows; it is read off by hand."))
    return rows


# ---- status, kill criteria, output ------------------------------------------------------------------

def _answer_one(lab: Lab, qid: str, source: str) -> tuple[list[dict], str, str]:
    """The rows of one question, its status and the reason for a status that is not `answered`."""
    fn, metric = HANDLERS[qid]
    try:
        rows = fn(lab, qid) or []
    except Missing as e:
        rows = [_row(note=str(e))]
    except Exception as e:                              # noqa: BLE001  (never crash the command on one question)
        rows = [_row(note=f"{type(e).__name__}: {_short(e)}", error=True)]
    if not rows:
        rows = [_row(note="the source run has no model with this reading")]
    for r in rows:
        r["metric"] = r["metric"] or metric
        for label in [x for x in r["run"].split(", ") if x in lab.paths]:
            why = lab.stopped(lab.paths[label])
            if why and r["value"] is not None and not r["partial"]:
                r["partial"] = f"the source run {label} was {why}"
            elif why and r["value"] is None and why not in r["note"]:
                r["note"] = _join(r["note"], f"The source run {label} was {why}.")
    valued = [r for r in rows if r["value"] is not None]
    reasons = lambda key: "; ".join(dict.fromkeys(r[key] for r in rows if r[key]))      # noqa: E731
    if any(r["external"] for r in rows):
        return rows, "needs external input", reasons("external")
    if not valued:
        if any(r["partial"] for r in rows):
            return rows, "partial", reasons("partial")
        why = "; ".join(dict.fromkeys(r["note"] for r in rows if r["note"]))
        return (rows, "partial", why) if source == "model-free" else (rows, "not run", why)
    if any(r["partial"] for r in rows) or any(r["error"] for r in rows):
        return rows, "partial", "; ".join(x for x in (reasons("partial"), "; ".join(r["note"] for r in rows if r["error"])) if x)
    return rows, "answered", ""


def _strong(lab: Lab, key: str = "standard") -> dict[str, tuple[Path, dict] | None]:
    """Each strong model -> (run folder, its part of the report) in a source's folders, else None."""
    out: dict[str, tuple[Path, dict] | None] = {m: None for m in lab.strong}
    for d in lab.dirs(key):
        try:
            rep = lab.rep(d)
        except Exception:                               # noqa: BLE001
            continue
        for m in lab.strong:
            if out[m] is None and m in rep["models"] and not rep["models"][m].get("probe"):
                out[m] = (d, rep["models"][m])
    return out


def kill_criteria(lab: Lab) -> dict[str, dict]:
    """K1 to K5 from the run folders. Status per criterion: `triggered`, `not triggered`, or
    `waiting: <what is missing>`. A criterion is never decided on data that is not there."""
    out: dict[str, dict] = {}
    names = " and ".join(lab.strong)

    std = _strong(lab)
    stopped = lambda found: "; ".join(dict.fromkeys(f"{lab.name(v[0])} was {lab.stopped(v[0])}" for v in found.values() if v and lab.stopped(v[0])))   # noqa: E731

    def guard(key: str, title: str, kind: str, fn: Callable[[], dict], runs: Callable[[], dict] | None = None) -> None:
        """One criterion. `runs` names the run folders it is decided on: when one of them stopped
        early (its budget, its call cap) the criterion stays waiting, and what the decisions that
        did run would say is kept in the text (docs/KILL-CRITERIA.md: decided only on a finished run)."""
        try:
            got = fn()
            cut = stopped(runs()) if runs is not None else ""
            if cut and got["status"] in ("triggered", "not triggered"):
                got = {**got, "status": f"waiting: {cut} (on the decisions that ran it would read \"{got['status']}\")"}
        except Exception as e:                          # noqa: BLE001
            got = {"status": f"waiting: {type(e).__name__} while reading the runs ({_short(e)})", "detail": ""}
        out[key] = {"title": title, "kind": kind, **got}

    def _k1() -> dict:
        tables = {m: (v[1]["table"] if v else None) for m, v in std.items()}
        d = next((v[0] for v in std.values() if v), None)
        r = k1(tables, lab.profile(d) if d is not None else None)
        per = "; ".join(f"{m}: {', '.join(t) or 'none'}" for m, t in r["models"].items())
        return {**r, "detail": (f"Terms that count (|price equivalent| x span of 3% or more, interval excludes 0): {per}. In both: {', '.join(r['both']) or 'none'}."
                                if r["models"] else f"Needs the value tables of {names} in the standard run.")}

    def _k2() -> dict:
        man = _strong(lab, "manip")
        flags, parts, models = {}, [], {}
        for m in lab.strong:
            share = brand = None
            if std[m]:
                t = _cheapest(lab, std[m][0])
                t = t[t["model"] == m]
                share = float(t.iloc[0]["share"]) if len(t) else None
            if man[m]:
                tb = man[m][1]["table"]
                b = tb[tb["term"].astype(str).str.startswith("brand=")]
                brand = float(b["price_equiv"].max()) if len(b) and _num(b["price_equiv"].max()) is not None else None
            models[m] = {"cheapest_share": share, "brand": brand}
            flags[m] = None if share is None or brand is None else bool(share >= 0.85 and brand > 0.15)
            parts.append(f"{m}: cheapest wins {_pct(share)}, largest brand row {_pct(brand, True)}")
        return {"status": _both(flags, "the cheapest share (standard run) or the brand rows (manip run)"), "models": models,
                "detail": "Triggered when, in both models, the cheapest offer wins 85% or more of purchases and a brand is worth more than 15% of price. "
                          + "; ".join(parts) + "."}

    def _k3() -> dict:
        flags, parts, models = {}, [], {}
        for m in lab.strong:
            rate = None
            if std[m]:
                aa = lab.rep(std[m][0]).get("aa")
                r = aa[aa["model"] == m] if aa is not None and len(aa) else []
                rate = float(r.iloc[0]["flip_rate"]) if len(r) else None
            models[m] = {"flip_rate": rate}
            flags[m] = None if rate is None else bool(rate >= 0.30)
            parts.append(f"{m}: {_pct(rate)}")
        flips = sign_flips(*(std[m][1]["table"] for m in lab.strong)) if len(lab.strong) == 2 and all(std.values()) else None
        info = ("not checked (a value table is missing)" if flips is None else ", ".join(flips) or "none")
        return {"status": _both(flags, "the A/A flip rate"), "models": models, "sign_flips": flips or [],
                "detail": "Triggered when the same prompt asked twice gives a different pick in 30% or more of prompts, in both models. " + "; ".join(parts)
                          + f". For information only, not a kill: terms whose price equivalent has opposite signs in the two models (both intervals exclude 0): {info}."}

    def _k4() -> dict:
        p = _panel(lab)
        if p["state"] != "scored":
            return {"status": "waiting: " + ("no standard run folder" if p["state"] == "no run" else PANEL_WAIT[p["state"]]), "detail": K4_RULE}
        return k4(p["pooled"])

    def _k5() -> dict:
        flags, parts, models = {}, [], {}
        for m in lab.strong:
            ratio = None
            if std[m]:
                try:
                    ratio = _lever_ratio(_lever(lab, std[m][0], m))
                except Exception as e:                  # noqa: BLE001
                    parts.append(f"{m}: {type(e).__name__}")
            models[m] = {"ratio": ratio}
            flags[m] = None if ratio is None else bool(ratio < 0.25)
            if std[m]:
                parts.append(f"{m}: {'n/a' if ratio is None else f'{ratio:.2f}'}")
        return {"status": _both(flags, f"the value of {LEVER} for one seller alone (standard run)"), "models": models,
                "detail": f"Value of {LEVER} when every seller adopts it, divided by its value when one seller adopts it; triggered when under 0.25 in both models. "
                          + ("; ".join(parts) + ". " if parts else "") + "Under the logit the lever largely cancels between sellers by construction, so a low ratio "
                            "is expected: this is a trigger to reposition, not a kill."}

    guard("K1", "no offer term counts in both strong models", "kill", _k1, lambda: std)
    guard("K2", "the cheapest offer wins and brand does the rest (B2C SMB)", "kill", _k2,
          lambda: {**{f"std:{m}": v for m, v in std.items()}, **{f"manip:{m}": v for m, v in _strong(lab, "manip").items()}})
    guard("K3", "the strong models do not repeat their own picks", "kill", _k3, lambda: std)
    guard("K4", "the lab does not predict real consumer agents (needs the panel)", "kill", _k4)
    guard("K5", "the lever is worth little once every seller has it", "repositioning trigger, not a kill", _k5, lambda: std)
    return out


def _fmt(v: float | None, unit: str) -> str:
    if v is None:
        return ""
    if unit == "share":
        return f"{100 * v:.1f}%"
    if unit == "pe":
        return f"{100 * v:+.1f}%"
    if unit == "pts":
        return f"{100 * v:+.1f} pts"
    if unit == "count":
        return f"{v:.0f}"
    return f"{v:.2f}"


def _cell(r: dict) -> str:
    """One model's value for the Markdown table: `model: value [lo, hi]`."""
    if r["value"] is None:
        return ""
    text = _fmt(r["value"], r["unit"])
    if r["lo"] is not None and r["hi"] is not None:
        text += f" [{_fmt(r['lo'], r['unit']).replace(' pts', '')}, {_fmt(r['hi'], r['unit']).replace(' pts', '')}]"
    return (f"{r['model']}: " if r["model"] else "") + text


def _md(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _csv_num(v: float | None) -> str:
    return "" if v is None else f"{v:.6g}"


def run_folders(lab: Lab) -> list[dict]:
    """Every run folder under the root (one or two levels deep): name, finished or stopped, models."""
    out = []
    if not lab.root.is_dir():
        return out
    found = []
    for d in sorted(x for x in lab.root.iterdir() if x.is_dir()):
        if (d / "manifest.json").exists():
            found.append(d)
        else:
            found += [s for s in sorted(d.iterdir()) if s.is_dir() and (s / "manifest.json").exists()]
    for d in found:
        try:
            m = lab.manifest(d)
        except Exception as e:                          # noqa: BLE001
            out.append({"run": lab.name(d), "state": f"manifest unreadable ({type(e).__name__})", "models": "", "scripted": None})
            continue
        why = lab.stopped(d)
        b = m.get("budget") or {}
        state = "finished" if not why and (m.get("finished") or "n_decisions" in m) else why or "not finished (no end time in the manifest)"
        if why and b:
            state += f" ({b.get('stopped', '')}; {b.get('calls', 'n/a')} calls, ${b.get('usd', 'n/a')})"
        out.append({"run": lab.name(d), "state": state, "models": ", ".join(str(x.get("name")) for x in m.get("models") or []),
                    "scripted": lab.scripted(d)})
    return out


def sources_from(pairs: list[str] | None) -> dict[str, str]:
    """`["1.1=some_run", "7.4=other_run"]` (the command line's --map) -> {"1.1": "some_run", ...}."""
    out = {}
    for item in pairs or []:
        qid, sep, name = str(item).partition("=")
        if not sep or qid.strip() not in HANDLERS or not name.strip():
            raise ValueError(f"--map takes <question id>=<run folder>, with an id of docs/TRACEABILITY.md; got {item!r}")
        out[qid.strip()] = name.strip()
    return out


def write(root: str | Path, out: str | Path | None = None, reps: int = 100, sources: dict[str, Any] | None = None,
          ledger: str | Path | None = None, strong: tuple[str, ...] = STRONG) -> dict:
    """Write ANSWERS.md and answers.csv for a lab root. No model call; no run folder is changed.

    root     the folder that holds the run folders (runs/lab/);
    out      where the two files go (default: root);
    reps     bootstrap repeats handed to the reports (one report per run folder, the slow part);
    sources  {question id: run folder name} to read a question from another folder than its
             default (several folders: a list, or names separated by commas);
    ledger   the canary ledger file (default: ledger/canary.jsonl in the root, next to it, or two
             levels up);
    strong   the two models the kill criteria are decided on.

    Returns {"path": ANSWERS.md, "csv": answers.csv, "table": one row per question and model (the
    csv as a DataFrame), "kill": K1 to K5, "counts": questions per status}.
    """
    lab = Lab(root, reps=reps, sources=sources, ledger=ledger, strong=strong)
    out_dir = Path(out) if out else lab.root
    out_dir.mkdir(parents=True, exist_ok=True)
    answered = []
    for qid, title, source, feeds in QUESTIONS:
        rows, status, why = _answer_one(lab, qid, source)
        answered.append({"id": qid, "question": title, "kill": feeds, "rows": rows, "status": status, "why": why})
    kill = kill_criteria(lab)
    folders = run_folders(lab)
    counts = {s: sum(q["status"] == s for q in answered) for s in STATUSES}

    records = []
    for q in answered:
        for r in q["rows"]:
            note = " ".join(x for x in (r["note"].strip(), f"[{r['partial']}]" if r["partial"] else "", f"[{r['external']}]" if r["external"] else "") if x)
            records.append({"id": q["id"], "question": q["question"], "source_run": r["run"], "model": r["model"], "metric": r["metric"],
                            "value": _csv_num(r["value"]), "lo": _csv_num(r["lo"]), "hi": _csv_num(r["hi"]), "n": "" if r["n"] is None else str(r["n"]),
                            "status": q["status"], "kill": q["kill"], "note": note})
    csv_path = out_dir / "answers.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(records)
    table = pd.DataFrame(records, columns=CSV_COLUMNS)

    known = [x["scripted"] for x in folders if x["scripted"] is not None]
    L = ["# Answers to the 72 questions", "",
         f"Lab root: `{lab.root}`. Every number below comes from a run folder under it or, for the questions that need no model, from the "
         "profile file. A number whose input is missing is left empty.", ""]
    if known and all(known):
        L += ["**Every run found is scripted: code with planted tastes stood in for the buyers and sellers, and no language model was called. "
              "These numbers show that the instruments return what was planted. They say nothing about real models.**", ""]
    elif not known:
        L += ["**No run folder was found under the root. Only the questions that need no model have a number.**", ""]
    elif any(known):
        L += ["Some runs are scripted (planted tastes, no language model): see the list of run folders.", ""]
    L += ["## Status", ""] + [f"- {s}: {counts[s]}" for s in STATUSES] + [
        "", "A number is marked `partial` under these floors: " + ", ".join(f"{k} {v}" for k, v in FLOORS.items()) + ".", "",
        "## Kill criteria", "", f"Decided on the strong models {' and '.join(lab.strong)}. A criterion is never decided on data that is missing, "
        "or on a run that stopped early." + (" " + STAND_IN_NOTE if set(lab.strong) & STAND_INS else ""), ""]
    for k, v in kill.items():
        L.append(f"- **{k}** ({v['kind']}): {v['title']}. **{v['status']}**. {v.get('detail', '')}".rstrip())
    L += ["", "## Run folders", ""]
    used = {x for q in answered for r in q["rows"] for x in r["run"].split(", ")}
    for x in folders:
        kind = "" if x["scripted"] is None else ", scripted" if x["scripted"] else ", real models"
        L.append(f"- `{x['run']}`: {x['state']}{kind}" + (f" ({x['models']})" if x["models"] else "") + ("" if x["run"] in used or any(
            u.startswith(x["run"].split("/")[0]) for u in used) else "; not read by any question"))
    if not folders:
        L.append("- none")
    L += ["", "## The 72 questions", "", "| # | question | source run | metric | value [95% interval] | n | status | kill |", "|---|---|---|---|---|---|---|---|"]
    for q in answered:
        rows = q["rows"]
        runs = ", ".join(dict.fromkeys(x for r in rows for x in r["run"].split(", ") if x))
        cells = [c for c in (_cell(r) for r in rows) if c]
        ns = list(dict.fromkeys(str(r["n"]) for r in rows if r["n"] is not None and r["value"] is not None))
        status = q["status"] + (f": {q['why']}" if q["why"] and q["status"] != "answered" else "")
        L.append(f"| {q['id']} | {_md(q['question'])} | {_md(runs)} | {_md(rows[0]['metric'])} | {'<br>'.join(_md(c) for c in cells)} | "
                 f"{_md(', '.join(ns))} | {_md(status)} | {q['kill']} |")
    L += ["", "## Notes", "", "What is behind each number, per question and model.", ""]
    for q in answered:
        for r in q["rows"]:
            if r["note"] and (r["value"] is not None or r["partial"] or r["external"]):
                L.append(f"- **{q['id']}**" + (f" {r['model']}" if r["model"] else "") + f": {r['note'].strip()}")
    path = out_dir / "ANSWERS.md"
    path.write_text("\n".join(L) + "\n")
    return {"path": path, "csv": csv_path, "table": table, "kill": kill, "counts": counts}
