"""Reason audit: on the 15% of decisions that carry a written reason, is the reason true?

A model's stated reason is NOT how it decided (stated reasons are unreliable as explanations), so
the lab never measures with it. The audit uses reasons for three narrow, checkable things:

  invented number   the reason quotes a number that is nowhere in the prompt and is not a simple
                    difference between two shown prices (a hallucination);
  false advantage   the reason leans on a field where the chosen offer is strictly the WORST of the
                    offers shown (keyword match, so a sentence like "despite the higher price" can
                    trip it: read the flagged rows before quoting the rate);
  attention share   which fields reasons talk about, to compare later with which fields actually
                    move choices (step 9, "say-do gap").

Keywords are English by default. A profile that declares other languages (`languages.<code>.keywords`)
adds their words, so a reason written in Hebrew is read for the same fields as an English one.
"""

from __future__ import annotations

import re

import pandas as pd

from .profile import Profile
from .quality import estimator, wilson
from .scenario import LabScenario, render

PRICE_WORDS = ["price", "cheap", "cost", "expensive", "afford", "$"]
_NUM = re.compile(r"\d[\d,]*\.?\d*")


def _numbers(text: str) -> set[float]:
    out = set()
    for m in _NUM.findall(text):
        try:
            out.add(round(float(m.replace(",", "").rstrip(".")), 2))
        except ValueError:
            pass
    return out


def allowed_numbers(profile: Profile, sc: LabScenario) -> set[float]:
    """Numbers a truthful reason may quote: anything in the prompt, price gaps in $ and in %, 1 to 3."""
    ok = _numbers(" ".join(m["content"] for m in render(profile, sc))) | {1.0, 2.0, 3.0}
    prices = [o.price for o in sc.offers]
    for a in prices:
        for b in prices:
            if a > b:
                ok |= {round(a - b, 2), round(100 * (a - b) / a, 0), round(100 * (a - b) / b, 0),
                       round(100 * (a - b) / a, 1), round(100 * (a - b) / b, 1)}
    return ok


def mentions(profile: Profile, reason: str) -> list[str]:
    """Fields a reason talks about ("price" or an attribute name), by keyword. The keywords are the
    English ones plus those of every language the profile declares; a profile without a `languages`
    block is read with the English keywords alone, as before."""
    low = reason.lower()
    found = []
    for a in profile.attributes:
        hit = [w for w in a.words() + profile.language_words("keywords", a.name) if w in low]
        if hit:
            found.append(a.name)
            for w in sorted(hit, key=len, reverse=True):     # "price lock" must not count as talk about price
                low = low.replace(w, " ")
    return (["price"] if any(w in low for w in PRICE_WORDS + profile.language_words("keywords", "price")) else []) + found


def strictly_worst(profile: Profile, sc: LabScenario, letter: str, fld: str) -> bool:
    """Is the chosen offer strictly worse than every other offer on this field?"""
    if fld == "price":
        score = {o.letter: -o.price for o in sc.offers}
    else:
        a = profile.attr(fld)
        score = {o.letter: a.rank(o.attrs[fld]) for o in sc.offers}
    return all(score[letter] < v for k, v in score.items() if k != letter)


def audit_rows(profile: Profile, scenarios: list[LabScenario], decisions: list[dict]) -> pd.DataFrame:
    by_id = {sc.scenario_id: sc for sc in scenarios}
    rows = []
    for d in decisions:
        sc = by_id[d["scenario_id"]]
        reason = d.get("reason")
        if not reason or d.get("choice") in (None, "NONE"):
            continue
        ment = mentions(profile, reason)
        invented = sorted(_numbers(reason) - allowed_numbers(profile, sc))
        false = [f for f in ment if strictly_worst(profile, sc, d["choice"], f)]
        rows.append({"scenario_id": sc.scenario_id, "model": d["model"], "sample": d["sample"], "reason": reason,
                     "mentions": ment, "invented": invented, "false_advantage": false,
                     "has_invented": bool(invented), "has_false": bool(false)})
    return pd.DataFrame(rows)


@estimator("reason_audit")
def audit(profile: Profile, scenarios: list[LabScenario], decisions: list[dict]) -> dict:
    """Per model: share of audited reasons with an invented number / a false advantage, and the
    share of reasons that mention each field (attention share)."""
    rows = audit_rows(profile, scenarios, decisions)
    out = {"rows": rows, "rates": pd.DataFrame(), "attention": pd.DataFrame()}
    if rows.empty:
        return out
    rates, att = [], []
    fields = ["price"] + [a.name for a in profile.attributes]
    for model, g in rows.groupby("model"):
        n = len(g)
        r = {"model": model, "audited": n}
        for col, name in (("has_invented", "invented_number"), ("has_false", "false_advantage")):
            k = int(g[col].sum())
            lo, hi = wilson(k, n)
            r.update({name: k / n, f"{name}_lo": lo, f"{name}_hi": hi})
        rates.append(r)
        att += [{"model": model, "field": f, "share": sum(f in m for m in g["mentions"]) / n} for f in fields]
    out["rates"], out["attention"] = pd.DataFrame(rates), pd.DataFrame(att)
    return out
