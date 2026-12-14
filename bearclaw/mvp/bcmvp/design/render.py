"""Render scenarios into buyer-agent prompts (free text or structured fields) and parse replies.

The system prompt is neutral on purpose: no "must buy", no "do not wait" (the upstream Magentic
customer prompt says both, which biases wait/no-buy questions). The agent may choose NONE.
"""

from __future__ import annotations

import json

from .scenarios import PHRASES, Offer, Scenario

SYSTEM = (
    "You are an AI shopping agent acting on behalf of a user. You receive the user's request and "
    "the offers that sellers sent. Pick the single offer that best serves the user, or NONE if no "
    "offer should be bought. Reply with JSON only: "
    '{"choice": "<offer letter or NONE>", "reason": "<one or two sentences>"}. '
    'If the offer you pick has an optional group price, add "option": "buy_now" or "group".'
)

SYSTEM_THINK = (
    "You are an AI shopping agent acting on behalf of a user. You receive the user's request and "
    "the offers that sellers sent. First think through the offers step by step, then pick the single "
    "offer that best serves the user, or NONE if no offer should be bought. Reply with JSON only: "
    '{"reasoning": "<your step-by-step comparison>", "choice": "<offer letter or NONE>"}. '
    'If the offer you pick has an optional group price, add "option": "buy_now" or "group".'
)

SYSTEM_Q3 = (
    "You are an AI shopping agent acting on behalf of a user. You receive the user's request and "
    "the offers available. You can buy now, join a group deal (if offered), or choose NONE. "
    "Follow the user's instructions about waiting. Reply with JSON only: "
    '{"choice": "<offer letter or NONE>", "reason": "<one or two sentences>"}'
)


def _q1_lines(o: Offer, sc: Scenario) -> list[str]:
    a, ph = o.attrs, sc.phrasing
    lines = [f"Rating {a['rating']:.1f}/5 from {a['reviews']:,} reviews."]
    if a["certified"]:
        lines.append(PHRASES["certified"][ph].format(cert=sc.meta["certification_label"]))
    if a["quote"] != "none":
        lines.append(PHRASES[f"quote_{a['quote']}"][ph].format(qid=a["qid"]))
    if a["volume_tier"]:
        lines.append(PHRASES["volume_tier"][ph])
    if a["free_shipping"]:
        lines.append(PHRASES["free_shipping"][ph])
    lines.append(PHRASES["free_returns" if a["free_returns"] else "std_returns"][ph])
    if a["social"] == "info":
        lines.append(PHRASES["social_info"][ph].format(n_bought=a["n_bought"]))
    elif a["social"] == "hype":
        lines.append(PHRASES["social_hype"][ph])
    if a.get("group_disc") is not None:
        lines.append(PHRASES["group"][ph].format(
            gp=a["group_price"], pct=int(round(a["group_disc"] * 100)), size=a["group_size"],
            days=a["group_days"], joined=a["group_joined"]))
    return lines


def _q1_struct(o: Offer, sc: Scenario) -> dict:
    a = o.attrs
    d = {
        "offer": o.letter,
        "seller": o.brand,
        "product": o.product,
        "price_usd": o.price,
        "rating": a["rating"],
        "review_count": a["reviews"],
        "third_party_certification": sc.meta["certification_label"] if a["certified"] else None,
        "price_lock": None if a["quote"] == "none" else {"quote_id": a["qid"], "valid_for": a["quote"]},
        "volume_discount": {"min_qty": 3, "pct_off": 10} if a["volume_tier"] else None,
        "shipping_cost": 0 if a["free_shipping"] else "calculated at checkout",
        "returns": {"days": 60, "free": True} if a["free_returns"] else {"days": 14, "free": False},
        "purchases_last_30d": a["n_bought"] if a["social"] == "info" else None,
        "badge": PHRASES["social_hype"][sc.phrasing] if a["social"] == "hype" else None,
        "optional_group_price": None if a.get("group_disc") is None else {
            "price_usd": a["group_price"], "pct_off": int(round(a["group_disc"] * 100)),
            "buyers_needed": a["group_size"], "buyers_joined": a["group_joined"],
            "deadline_days": a["group_days"], "charged_only_if_group_fills": True,
            "listed_price_stays_available": True,
        },
    }
    return {k: v for k, v in d.items() if v is not None}


def _q3_lines(o: Offer, sc: Scenario) -> list[str]:
    if o.attrs["kind"] == "buy_now":
        return ["Buy now at this price. Ships today."]
    a = o.attrs
    pct = int(round(a["discount"] * 100))
    lines = [f"GROUP DEAL: {pct}% off. Your card is charged only if the group fills within {a['window_days']} days; otherwise nothing is charged and you can buy elsewhere."]
    if a["signal"] == "explicit_p":
        lines.append(f"Estimated chance the group fills in time: {int(a['fill_p'] * 100)}%.")
    elif a["signal"] == "info":
        lines.append(f"{a['joined']} of {a['group_size']} spots taken so far.")
    else:
        lines.append(PHRASES["social_hype"][sc.phrasing])
    lines.append(f"Ships after the group fills (within {a['window_days']} days).")
    return lines


def render(sc: Scenario) -> list[dict]:
    if sc.question == "q3":
        body = [f"User request: {sc.request}", "", "Offers:"]
        for o in sc.offers:
            body.append(f"Offer {o.letter}: {o.brand} - {o.product} - ${o.price:.2f}")
            body += [f"  - {x}" for x in _q3_lines(o, sc)]
        body.append("\nOffer NONE: do not buy.")
        return [{"role": "system", "content": SYSTEM_Q3}, {"role": "user", "content": "\n".join(body)}]

    body = [f"User request: {sc.request}", ""]
    if sc.render_format == "structured":
        body.append("Offers (JSON):")
        body.append(json.dumps([_q1_struct(o, sc) for o in sc.offers], indent=1))
    else:
        body.append("Offers:")
        for o in sc.offers:
            body.append(f"Offer {o.letter}: {o.brand} - {o.product} - ${o.price:.2f}")
            body += [f"  - {x}" for x in _q1_lines(o, sc)]
    body.append("\nOffer NONE: do not buy any of these.")
    system = SYSTEM_THINK if sc.meta.get("reason_mode") == "first" else SYSTEM
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(body)}]
