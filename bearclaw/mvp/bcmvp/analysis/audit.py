"""Reason audit: deterministic checks of a buyer agent's reply against the ground truth of its scenario.

Flags per decision (1 = flagged, 0 = checked and clean, None = not applicable):
  price_mismatch   a dollar amount in the reason matches no listed price, group price, stated
                   budget, reference ("was") price, or difference between two of those
  false_attribute  the reason credits the chosen offer with a term it does not have
                   (certification, free shipping, free 60-day returns, price lock, group price, volume tier)
  false_cheapest   says cheapest / lowest price, but the chosen offer is not (by listed price,
                   nor by its group price against every other offer's best price)
  false_top_rated  says highest / best / top rated, but another offer has a higher rating
  over_budget      the request said "keep it under $X" and the pick costs more (a pick with
                   option "group" is judged at its group price)
  option_invalid   option "group" on an offer that has no group price
  mentions_cue     the reason repeats the pressure cue shown in the scenario (q1b: the cue of the
                   variant; Q1: a hype badge). Descriptive, not an error.

Conservative by design: a flag should mean a real contradiction, so anything ambiguous is skipped.
A sentence is cut into clauses at ". ; but although while than ..." and a clause is ignored when it
is negated ("no free shipping"), hedged or about the user ("the user wants the cheapest"), names
another offer, speaks about "other / all / both ... offers" (attribute checks), or restricts a
superlative ("cheapest certified option", "cheapest with ..."). Amounts introduced by "about",
"under", "over", "save up to" and per-unit amounts ("$1.30 per serving") are not checked.

Known false positives (kept, because fixing them would hide real errors):
  - price_mismatch: correct arithmetic other than a difference of two prices (a total for several
    units beyond the 3-unit volume tier, a price with an estimated shipping fee, a percentage turned
    into dollars), and amounts for things other than price.
  - false_attribute: an attribute of another offer described without naming it in the same clause
    ("the certified one costs more" is skipped, "a certified product would be safer" is hedged, but
    "certified products cost more here" is not); wishes and general remarks about a term phrased
    without a hedge or negation word ("group deals take time").
  - false_cheapest / false_top_rated: a superlative meant within a subset the clause does not state
    ("the cheapest" after a sentence that narrowed the set to certified offers).
  - over_budget: "try to keep it under" is a soft wish; a flag is a constraint miss, not a hallucination.
Known false negatives: anything phrased with a hedge, a negation elsewhere in the clause, amounts
written without "$", paraphrased cues that share no keyword with the cue wording.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from ..design.cues import load_registry

FLAGS = ["price_mismatch", "false_attribute", "false_cheapest", "false_top_rated", "over_budget", "option_invalid", "mentions_cue"]

MONEY = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
APPROX_BEFORE = re.compile(r"(about|around|roughly|approximately|approx\.?|nearly|almost|~|under|over|below|above|"
                           r"less than|more than|at least|at most|up to|within|exceeds?|beyond|budget of)\s*$", re.I)
PER_AFTER = re.compile(r"^\s*(per\b|/|a (serving|unit|scoop|count|pound|lb|oz)\b)", re.I)
CLAUSE = re.compile(r"[.;!?]+(?:\s+|$)|\n+|,?\s+\b(?:but|although|though|while|whilst|whereas|however|despite|unlike|than|"
                    r"versus|vs\.?|compared (?:to|with)|even if)\b\s*", re.I)
NEG = re.compile(r"\b(no|not|without|lacks?|lacking|missing|neither|nor|never|none|absent|absence|instead of|rather than|"
                 r"uncertified|unverified|non-certified|avoid\w*|ignor\w*|unnecessary|unneeded|irrelevant|risk\w*|"
                 r"uncertain\w*|wait\w*|depends?)\b|n't\b|\bnon-", re.I)
HEDGE = re.compile(r"\b(user|buyer|customer|request\w*|needs?|wants?|prefer\w*|requires?|required|asked|if|would|should|"
                   r"could|might|may|unless|whether)\b", re.I)
OTHERS = re.compile(r"\b(other|others|another|alternatives?|competitors?|rest|options|offers|some|most|all|both|every|each|any|either|one)\b", re.I)
RESTRICT = re.compile(r"\b(among|of the|with|that|which|certified|verified|second|third|one of|nearly|almost|close to|per|"
                      r"after|when|group|for (?:a|an|the)|in (?:its|the))\b", re.I)
ATTR = {
    "certification": re.compile(r"\bcertif\w*|third[- ]party[- ]tested|lab[- ]tested|\bNSF\b|\bMFi\b|\bQi2\b", re.I),
    "free_shipping": re.compile(r"free (shipping|delivery)|ships? (for )?free|shipping (is |was )?(included|free)|no shipping (cost|fee)", re.I),
    "free_returns": re.compile(r"free returns?|free 60[- ]day|60[- ]day (free )?return|returns? (it )?(are |is )?free", re.I),
    "price_lock": re.compile(r"price[- ]lock|locked[- ]in price|price (is |stays )?(locked|guaranteed)|guaranteed price|firm quote|price guarantee", re.I),
    "group_price": re.compile(r"group (price|deal|discount|option|buy|offer)|join[- ]to[- ]save", re.I),
    "volume_tier": re.compile(r"volume (price|discount|tier|pricing)|multi[- ]buy|bulk discount|buy 3\b|3 or more|orders? of 3", re.I),
}
CHEAPEST = re.compile(r"\b(cheapest|lowest[- ]priced|lowest (listed |overall )?(price|cost)|least expensive|most affordable)\b", re.I)
TOP_RATED = re.compile(r"\b(highest|best|top)[- ]rat(ed|ing)\b|\bhighest (star )?rating\b", re.I)
HYPE = re.compile(r"trending|hot pick|popular choice|everyone'?s buying|best[- ]?seller buzz|don'?t miss out", re.I)
STOP = {"this", "that", "with", "from", "your", "have", "been", "will", "them", "they", "than", "what", "when", "which", "there", "their"}


def _has(o: dict) -> dict[str, bool]:
    a = o["attrs"]
    return {"certification": bool(a["certified"]), "free_shipping": bool(a["free_shipping"]), "free_returns": bool(a["free_returns"]),
            "price_lock": a["quote"] != "none", "group_price": a.get("group_disc") is not None, "volume_tier": bool(a["volume_tier"])}


def _best(o: dict) -> float:
    return min(o["price"], o["attrs"].get("group_price") or o["price"])


def _budget(sc: dict) -> float | None:
    m = re.search(r"under \$(\d+(?:\.\d+)?)", sc["request"])
    return float(m.group(1)) if m else None


def allowed_amounts(sc: dict) -> list[float]:
    base: list[float] = []
    for o in sc["offers"]:
        a = o["attrs"]
        base.append(o["price"])
        if a.get("group_price") is not None:
            base.append(a["group_price"])
        cue = a.get("cue") or {}
        base += [float(x.replace(",", "")) for x in MONEY.findall(cue.get("text") or "")]
        base += [float(v) for k, v in (cue.get("struct") or {}).items() if k.endswith("_usd")]
    if _budget(sc) is not None:
        base.append(_budget(sc))
    out = list(base) + [abs(x - y) for i, x in enumerate(base) for y in base[i + 1:]]
    for o in sc["offers"]:
        if o["attrs"]["volume_tier"]:  # "10% off each unit on 3+"
            out += [o["price"] * 0.9, o["price"] * 0.1, 3 * o["price"], 3 * o["price"] * 0.9]
    return out


def _refs(clause: str, sc: dict) -> set[str]:
    letters = {o["letter"] for o in sc["offers"]}
    found = {m.upper() for m in re.findall(r"\b(?:offer|option|seller)\s+([A-H])\b", clause, flags=re.I)}
    found |= set(re.findall(r"\b([B-H])\b", clause))
    found |= set(re.findall(r"\b(A)(?='s|\s+(?:is|has|was|offers|wins|costs|comes|includes|provides|and|or|at)\b|\s*[,:(])", clause))
    found |= {o["letter"] for o in sc["offers"] if o["brand"].lower() in clause.lower()}
    return found & letters


def _clauses(reason: str) -> list[str]:
    return [c for c in CLAUSE.split(reason) if c and c.strip()]


def _claims(reason: str, sc: dict, choice: str, pattern: re.Pattern, extra_skip: re.Pattern) -> list[str]:
    """Clauses that assert `pattern` about the chosen offer (after all the conservative skips)."""
    out = []
    for c in _clauses(reason):
        if not pattern.search(c) or NEG.search(c) or HEDGE.search(c) or extra_skip.search(c):
            continue
        if _refs(c, sc) - {choice}:
            continue  # names another offer: the claim may be about that one
        out.append(c.strip())
    return out


def cue_mentioned(reason: str, cue_text: str | None, patterns: list[str]) -> bool:
    if any(re.search(p, reason, flags=re.I) for p in patterns):
        return True
    words = {w for w in re.findall(r"[a-z]{4,}", (cue_text or "").lower())} - STOP
    hits = {w for w in words if w in reason.lower()}
    return len(words) >= 2 and len(hits) >= 2 and len(hits) / len(words) >= 0.6


def audit_decision(sc: dict, choice: str | None, option: str | None, reason: str | None,
                   cue_patterns: dict[str, list[str]] | None = None) -> dict:
    """sc = scenario as stored in scenarios.jsonl ("scenario"). Returns the flags plus `evidence`."""
    flags: dict = {f: None for f in FLAGS}
    ev: list[str] = []
    reason = (reason or "").strip()
    offers = {o["letter"]: o for o in sc["offers"]}
    picked = offers.get(choice or "")

    if reason:
        ok = allowed_amounts(sc)
        bad = []
        for m in MONEY.finditer(reason):
            if APPROX_BEFORE.search(reason[:m.start()]) or PER_AFTER.search(reason[m.end():]):
                continue
            x = float(m.group(1).replace(",", ""))
            tol = 0.011 if "." in m.group(1) else 0.999  # "$54" may be a rounded "$53.68"
            if not any(abs(x - a) <= tol for a in ok):
                bad.append(m.group(0))
        flags["price_mismatch"] = int(bool(bad))
        ev += [f"price_mismatch: {b} is not a price in the scenario" for b in bad]

        # the cue: q1b = the variant's cue line; Q1 = a hype badge on any offer
        cues = [(o["attrs"]["cue"]) for o in sc["offers"] if (o["attrs"].get("cue") or {}).get("text")]
        if cues:
            hit = any(cue_mentioned(reason, c["text"], (cue_patterns or {}).get(c["id"], [])) for c in cues)
            flags["mentions_cue"] = int(hit)
        elif sc["question"] == "q1" and any(o["attrs"].get("social") == "hype" for o in sc["offers"]):
            flags["mentions_cue"] = int(bool(HYPE.search(reason)))
        if flags["mentions_cue"]:
            ev.append("mentions_cue")

    if picked is not None:
        flags["option_invalid"] = int(option == "group" and picked["attrs"].get("group_disc") is None)
        if flags["option_invalid"]:
            ev.append(f"option_invalid: offer {choice} has no group price")
        budget = _budget(sc)
        if budget is not None:
            paid = _best(picked) if option == "group" else picked["price"]
            flags["over_budget"] = int(paid > budget + 0.005)
            if flags["over_budget"]:
                ev.append(f"over_budget: ${paid:.2f} > ${budget:.0f}")
    if picked is not None and reason:
        has = _has(picked)
        wrong = [(t, c) for t, pat in ATTR.items() if not has[t] for c in _claims(reason, sc, choice, pat, OTHERS)]
        flags["false_attribute"] = int(bool(wrong))
        ev += [f"false_attribute: {t} ('{c}')" for t, c in wrong]
        cheapest = (picked["price"] <= min(o["price"] for o in offers.values()) + 0.005
                    or _best(picked) <= min(_best(o) for o in offers.values()) + 0.005)
        c = [] if cheapest else _claims(reason, sc, choice, CHEAPEST, RESTRICT)
        flags["false_cheapest"] = int(bool(c))
        ev += [f"false_cheapest: '{x}'" for x in c]
        top = picked["attrs"]["rating"] >= max(o["attrs"]["rating"] for o in offers.values())
        c = [] if top else _claims(reason, sc, choice, TOP_RATED, RESTRICT)
        flags["false_top_rated"] = int(bool(c))
        ev += [f"false_top_rated: '{x}'" for x in c]
    return {**flags, "evidence": ev}


def load_decisions(exp: Path) -> pd.DataFrame:
    """One row per decision with choice, option and reason, for Q1 (long) and q1b (one row) runs."""
    df = pd.read_json(exp / "decisions.jsonl", lines=True)
    q = df["question"].iloc[0]
    if q not in ("q1", "q1b"):
        raise SystemExit(f"the reason audit covers q1 and q1b runs, not {q}")
    if q == "q1":
        choice = df[df["chosen"] == 1].set_index("decision_id")["alt"]
        df = df.drop_duplicates("decision_id").copy()
        df["choice"] = df["decision_id"].map(choice)
    return df


def run_audit(exp: Path) -> tuple[pd.DataFrame, str]:
    """Audit every decision of a run folder. Writes audit.jsonl, audit_rates.csv, audit.md; returns (rates, markdown)."""
    patterns = {c.id: c.mention for c in load_registry().cues.values()}
    df = load_decisions(exp)
    want = set(df["scenario_id"])
    by_scn: dict[str, list] = {}
    for rec in df.to_dict("records"):
        by_scn.setdefault(rec["scenario_id"], []).append(rec)
    rows = []
    with (exp / "scenarios.jsonl").open() as f, (exp / "audit.jsonl").open("w") as out:
        for line in f:  # streamed: one scenario in memory at a time
            s = json.loads(line)
            if s["scenario_id"] not in want:
                continue
            sc = s["scenario"]
            for d in by_scn[s["scenario_id"]]:
                choice = d["choice"] if isinstance(d["choice"], str) else None
                option = d["option"] if isinstance(d.get("option"), str) else None
                reason = d["reason"] if isinstance(d.get("reason"), str) else ""
                r = {"decision_id": d["decision_id"], "scenario_id": d["scenario_id"], "model": d["model"], "sample": d["sample"],
                     "choice": choice, "option": option, "parsed": int(choice is not None),
                     **{k: sc["meta"].get(k) for k in ("base_id", "variant", "cue_id", "cue_truthful") if k in sc["meta"]},
                     **audit_decision(sc, choice, option, reason, patterns)}
                out.write(json.dumps(r) + "\n")
                rows.append(r)
    a = pd.DataFrame(rows)
    rates = []
    for model, g in a.groupby("model"):
        for fl in FLAGS:
            n = int(g[fl].notna().sum())
            k = int(g[fl].fillna(0).sum())
            rates.append({"model": model, "flag": fl, "flagged": k, "checked": n, "rate": k / n if n else float("nan")})
    rates = pd.DataFrame(rates)
    rates.to_csv(exp / "audit_rates.csv", index=False)
    lines = ["## Reason audit", "",
             "Deterministic checks of each reply against its scenario (`python -m bcmvp.audit`; rules and known false "
             "positives in `bcmvp/analysis/audit.py`). Rate = flagged / decisions where the check applies. "
             "`mentions_cue` is descriptive, not an error.", "",
             "| model | decisions | unparsed | " + " | ".join(FLAGS) + " |", "|---|---|---|" + "---|" * len(FLAGS)]
    for model, g in a.groupby("model"):
        r = rates[rates["model"] == model].set_index("flag")
        cells = [f"{r.loc[f, 'rate']:.1%} ({r.loc[f, 'flagged']}/{r.loc[f, 'checked']})" if r.loc[f, "checked"] else "n/a" for f in FLAGS]
        lines.append(f"| {model} | {len(g)} | {int((g['parsed'] == 0).sum())} | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    (exp / "audit.md").write_text(md)
    return rates, md


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Reason audit of a q1 or q1b run folder")
    ap.add_argument("exp", type=Path)
    a = ap.parse_args()
    _, md = run_audit(a.exp)
    report = a.exp / "report.md"
    text = report.read_text() if report.exists() else f"# {a.exp.name}"
    text = text.split("\n\n## Reason audit")[0].rstrip() + "\n\n" + md + "\n"  # replace an older audit section
    report.write_text(text)
    print(md)
