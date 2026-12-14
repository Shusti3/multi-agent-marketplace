"""Run offer-choice scenarios (Q1, Q3) against models and write a long dataset.

One row per alternative per decision (offers + NONE), so conditional-logit analysis is direct.
"""

from __future__ import annotations

import asyncio
import json
import math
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


def rows_for(sc: Scenario, model: str, sample: int, choice: str | None, reason: str, meta: dict) -> list[dict]:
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


async def run_choices(
    client: LLMClient, scenarios: list[Scenario], models: list[ModelSpec], samples: int, out_path: Path
) -> list[dict]:
    async def one(sc: Scenario, spec: ModelSpec, s: int) -> list[dict]:
        msgs = render(sc)
        res = await client.complete(spec, msgs, sample=s, context={"scenario": sc})
        parsed = parse_json_reply(res.text) if res.error is None else None
        letters = {o.letter for o in sc.offers} | {"NONE"}
        choice = None
        if parsed and str(parsed.get("choice", "")).strip().upper() in letters:
            choice = str(parsed["choice"]).strip().upper()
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

    tasks = [one(sc, spec, s) for sc in scenarios for spec in models for s in range(samples)]
    all_rows: list[dict] = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for coro in asyncio.as_completed(tasks):
            rows = await coro
            for r in rows:
                f.write(json.dumps(r) + "\n")
            all_rows.extend(rows)
    return all_rows
