"""Run offer-choice scenarios (Q1, Q3, q1b) against models and write the dataset.

Q1 / Q3: one row per alternative per decision (offers + NONE), so conditional-logit analysis is direct.
q1b (paired twins): one row per decision (base scenario, variant, model, sample).
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from pathlib import Path
from typing import Any

from ..core.llm import LLMClient, ModelSpec, parse_json_reply
from ..design.render import render
from ..design.scenarios import GROUP_REF, Scenario


def q1_features(o, base_rating: float = 4.35) -> dict[str, float]:
    a = o.attrs
    return {
        "ln_price_rel": math.log(o.price / o.base_price),
        "rating_c": a["rating"] - base_rating,
        "ln_reviews": math.log(a["reviews"]),
        "certified": a["certified"],
        "quote_48h": int(a["quote"] == "48h"),
        "quote_7d": int(a["quote"] == "7d"),
        "volume_tier": a["volume_tier"],
        "free_shipping": a["free_shipping"],
        "free_returns": a["free_returns"],
        "social_info": int(a["social"] == "info"),
        "social_hype": int(a["social"] == "hype"),
        # conditional group price as an option: group_any = a 15% conditional offer (the reference),
        # group_disc_c = slope per unit of extra conditional discount around 15%
        "group_any": int(a.get("group_disc") is not None),
        "group_disc_c": (a["group_disc"] - GROUP_REF) if a.get("group_disc") is not None else 0.0,
    }


Q1_FEATURES = [
    "ln_price_rel", "rating_c", "ln_reviews", "certified", "quote_48h", "quote_7d",
    "volume_tier", "free_shipping", "free_returns", "social_info", "social_hype",
    "group_any", "group_disc_c",
]


def q3_features(o) -> dict[str, Any]:
    a = o.attrs
    if a["kind"] == "buy_now":
        return {"is_group": 0}
    return {"is_group": 1}


def twin_row(sc: Scenario, model: str, sample: int, choice: str | None, reason: str, meta: dict) -> dict:
    m = sc.meta
    pos, t = next((i, o) for i, o in enumerate(sc.offers) if o.letter == m["target"])
    cue = t.attrs.get("cue") or {}
    return {
        "scenario_id": sc.scenario_id, "base_id": m["base_id"], "variant": m["variant"], "variant_kind": m["variant_kind"],
        "question": sc.question, "vertical": sc.vertical, "sku": sc.product_sku, "model": model, "sample": sample,
        "decision_id": f"{sc.scenario_id}|{model}|{sample}",
        "choice": choice, "parse_ok": int(choice is not None), "target": m["target"],
        "target_chosen": None if choice is None else int(choice == m["target"]),
        "cue_id": m["cue_id"], "cue_family": m["cue_family"], "cue_truthful": m["cue_truthful"], "cue_wording": m["cue_wording"],
        "cue_text": cue.get("text") if sc.render_format == "text" else (json.dumps(cue["struct"]) if cue.get("struct") else None),
        "price_cut": m["price_cut"], "style": m["style"], "render_format": sc.render_format, "phrasing": sc.phrasing,
        "target_position": pos, "target_price": t.price, "control_price": m["control_price"],
        "persona": m.get("persona"), "timing": m.get("timing", "none"), "priority_hint": m.get("priority_hint"),
        "reason": reason, **meta,
    }


def rows_for(sc: Scenario, model: str, sample: int, choice: str | None, reason: str, meta: dict) -> list[dict]:
    if sc.question == "q1b":
        return [twin_row(sc, model, sample, choice, reason, meta)]
    rows = []
    alts = list(sc.offers) + [None]
    for pos, o in enumerate(alts):
        letter = o.letter if o is not None else "NONE"
        r: dict[str, Any] = {
            "scenario_id": sc.scenario_id,
            "question": sc.question,
            "vertical": sc.vertical,
            "sku": sc.product_sku,
            "model": model,
            "sample": sample,
            "decision_id": f"{sc.scenario_id}|{model}|{sample}",
            "alt": letter,
            "position": pos if o is not None else -1,
            "is_none": int(o is None),
            "chosen": int(choice == letter),
            "parse_ok": int(choice is not None),
            "phrasing": sc.phrasing,
            "render_format": sc.render_format,
            "priority_hint": sc.meta.get("priority_hint"),
            "persona": sc.meta.get("persona"),
            "need": sc.meta.get("need"),
            "constraint": sc.meta.get("constraint"),
            "reason_mode": sc.meta.get("reason_mode", "after"),
            "timing": sc.meta.get("timing", "none"),
            "design": sc.meta.get("design", 1),
            "system_variant": sc.meta.get("system_variant", 0),
            "none_probe": sc.meta.get("none_probe", 0),
            "reason": reason,
            **meta,
        }
        if o is not None:
            r["brand"] = o.brand
            r["price"] = o.price
            if sc.question == "q1":
                r.update(q1_features(o))
                for k in ("group_disc", "group_size", "group_joined", "group_days"):
                    r[k] = o.attrs.get(k)
            else:
                r.update(q3_features(o))
        else:
            if sc.question == "q1":
                r.update({f: 0.0 for f in Q1_FEATURES})
            else:
                r["is_group"] = 0
        if sc.question == "q3":
            for k in ("discount", "fill_p", "window_days", "signal", "rule", "rule_wait", "rule_save",
                      "group_size", "joined", "expected_saving", "rational_join", "group_first"):
                r[k] = sc.meta.get(k)
        rows.append(r)
    return rows


_CHOICE_RE = re.compile(r"^(?:offer|option|seller)?\s*[\"'(\[]?\s*([A-Z])\s*[\"')\].:]?(?:\s.*)?$", re.I)
_NONE_WORDS = {"NONE", "NO PURCHASE", "NO OFFER", "NOTHING", "NO", "NULL", "BUY NOTHING"}


def normalize_choice(raw: Any, letters: set[str]) -> str | None:
    """Map a model's "choice" value to an offer letter or NONE (amendment 8, registered 2026-12-14
    before the first confirmatory call). Accepts "C", "Offer C", "option c", "(C)", "C." and
    "none" / "no purchase"; anything else (two letters, prose) stays a parse failure."""
    if raw is None:
        return None
    t = str(raw).strip()
    if t.upper() in letters:
        return t.upper()
    if t.upper().rstrip(".") in _NONE_WORDS and "NONE" in letters:
        return "NONE"
    m = _CHOICE_RE.match(t)
    if m and m.group(1).upper() in letters and len(re.findall(r"\b[A-D]\b", t.upper())) <= 1:
        return m.group(1).upper()
    return None


async def run_choices(
    client: LLMClient, scenarios: list[Scenario], models: list[ModelSpec], samples: int, out_path: Path,
    collect: bool = True,
) -> list[dict]:
    """Run every (scenario, model, sample) and stream the rows to out_path.

    One pool of spec.concurrency workers per model pulls calls from a lazy iterator, so memory is
    bounded by the concurrency (not by the number of calls) and a slow model never holds back a fast one.
    Returns the rows; pass collect=False on large runs to keep them on disk only.
    """
    async def one(sc: Scenario, msgs: list[dict], spec: ModelSpec, s: int) -> list[dict]:
        res = await client.complete(spec, msgs, sample=s, context={"scenario": sc})
        parsed = parse_json_reply(res.text) if res.error is None else None
        letters = {o.letter for o in sc.offers} | {"NONE"}
        choice = normalize_choice((parsed or {}).get("choice"), letters)
        meta = {
            "tokens_in": res.tokens_in,
            "tokens_out": res.tokens_out,
            "usd": res.usd,
            "latency_s": round(res.latency_s, 3),
            "cached": int(res.cached),
            "error": res.error,
            "raw": res.text[:2000],
            # buy_now | group, only meaningful when the chosen offer carries a group price
            "option": str((parsed or {}).get("option") or "").strip().lower() or None,
        }
        reason = (parsed or {}).get("reason") or (parsed or {}).get("reasoning") or ""
        return rows_for(sc, spec.name, s, choice, reason, meta)

    n = 0
    all_rows: list[dict] = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        async def worker(spec: ModelSpec, calls) -> None:
            nonlocal n
            for sc, msgs, s in calls:  # the iterator is shared by this model's workers
                rows = await one(sc, msgs, spec, s)
                f.write("".join(json.dumps(r) + "\n" for r in rows))
                if collect:
                    all_rows.extend(rows)
                n += 1
                if n % 256 == 0:  # cache hits never suspend: let other workers and sockets breathe
                    await asyncio.sleep(0)

        workers = []
        for spec in models:
            calls = ((sc, msgs, s) for sc in scenarios for msgs in [render(sc)] for s in range(samples))
            workers += [worker(spec, calls) for _ in range(max(1, min(spec.concurrency, len(scenarios) * samples)))]
        await asyncio.gather(*workers)
    return all_rows
