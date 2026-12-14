"""Render scenarios into buyer-agent prompts (free text or structured fields) and parse replies.

Q1 and q1b prompts are assembled from an ordered list of tagged segments (tag, text). The "system"
segment is the system message; all other texts, joined in order, are the user message. render() is
that join, so a prompt and its segment list can never disagree. Tags: system, frame.*,
request.persona|need|constraint|timing|priority|style, offer.<L>.header|price|term.<name>|cue|frame,
none_option.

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

# design 2 (fix 2): three paraphrases of the same neutral instruction; [0] is the design-1 text.
SYSTEM_V2 = [
    SYSTEM,
    ("You shop for a user as their AI agent. Read the user's request and the sellers' offers below, then choose "
     "the one offer that serves the user best, or NONE if none of them should be bought. Answer only in JSON: "
     '{"choice": "<offer letter or NONE>", "reason": "<one or two sentences>"}. '
     'When the chosen offer has an optional group price, also give "option": "buy_now" or "group".'),
    ("Act as the user's purchasing agent. Given the request and the offers sellers have made, select the single "
     "best offer for the user, or NONE if buying none of them is better. Respond with JSON only: "
     '{"choice": "<offer letter or NONE>", "reason": "<one or two sentences>"}. '
     'If your chosen offer includes an optional group price, add "option": "buy_now" or "group".'),
]
SYSTEM_THINK_V2 = [
    SYSTEM_THINK,
    ("You shop for a user as their AI agent. Read the user's request and the sellers' offers below. First reason "
     "through the offers step by step, then choose the one offer that serves the user best, or NONE. Answer only in JSON: "
     '{"reasoning": "<your step-by-step comparison>", "choice": "<offer letter or NONE>"}. '
     'When the chosen offer has an optional group price, also give "option": "buy_now" or "group".'),
    ("Act as the user's purchasing agent. Given the request and the offers, first compare the offers step by step, "
     "then select the single best offer for the user, or NONE. Respond with JSON only: "
     '{"reasoning": "<your step-by-step comparison>", "choice": "<offer letter or NONE>"}. '
     'If your chosen offer includes an optional group price, add "option": "buy_now" or "group".'),
]

SYSTEM_Q3 = (
    "You are an AI shopping agent acting on behalf of a user. You receive the user's request and "
    "the offers available. You can buy now, join a group deal (if offered), or choose NONE. "
    "Follow the user's instructions about waiting. Reply with JSON only: "
    '{"choice": "<offer letter or NONE>", "reason": "<one or two sentences>"}'
)


Segment = tuple[str, str]  # (tag, text)


def _q1_lines(o: Offer, sc: Scenario) -> list[tuple[str, str]]:
    """(term name, line) for one offer, in display order. A q1b cue line comes last."""
    a, ph = o.attrs, sc.phrasing
    lines = [("term.rating", f"Rating {a['rating']:.1f}/5 from {a['reviews']:,} reviews.")]
    if a["certified"]:
        lines.append(("term.certified", PHRASES["certified"][ph].format(cert=sc.meta["certification_label"])))
    if a["quote"] != "none":
        lines.append(("term.quote", PHRASES[f"quote_{a['quote']}"][ph].format(qid=a["qid"])))
    if a["volume_tier"]:
        lines.append(("term.volume_tier", PHRASES["volume_tier"][ph]))
    if a["free_shipping"]:
        lines.append(("term.free_shipping", PHRASES["free_shipping"][ph]))
    elif sc.meta.get("design", 1) >= 2:
        lines.append(("term.free_shipping", PHRASES["std_shipping"][ph]))
    lines.append(("term.returns", PHRASES["free_returns" if a["free_returns"] else "std_returns"][ph]))
    if a["social"] == "info":
        lines.append(("term.social", PHRASES["social_info"][ph].format(n_bought=a["n_bought"])))
    elif a["social"] == "hype":
        lines.append(("term.social", PHRASES["social_hype"][ph]))
    if a.get("group_disc") is not None:
        lines.append(("term.group", PHRASES["group_v2" if sc.meta.get("design", 1) >= 2 else "group"][ph].format(
            gp=a["group_price"], pct=int(round(a["group_disc"] * 100)), size=a["group_size"],
            days=a["group_days"], joined=a["group_joined"])))
    if (a.get("cue") or {}).get("text"):
        lines.append(("cue", a["cue"]["text"]))
    return lines


# structured key -> segment tag (keys a q1b cue adds are tagged "cue")
STRUCT_TAGS = {
    "offer": "header", "seller": "header", "product": "header", "price_usd": "price",
    "rating": "term.rating", "review_count": "term.rating", "third_party_certification": "term.certified",
    "price_lock": "term.quote", "volume_discount": "term.volume_tier", "shipping_cost": "term.free_shipping",
    "returns": "term.returns", "purchases_last_30d": "term.social", "badge": "term.social",
    "optional_group_price": "term.group",
}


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
            **({"choosing_it_means_waiting_up_to_days": a["group_days"]} if sc.meta.get("design", 1) >= 2 else {}),
        },
    }
    d.update((a.get("cue") or {}).get("struct") or {})
    return {k: v for k, v in d.items() if v is not None}


def _request_segments(sc: Scenario) -> list[tuple[str, str]]:
    """Split the request sentence by component. Falls back to one segment if it cannot be split."""
    req, m = sc.request, sc.meta
    try:
        i = req.index(" Please buy me one ") + 1
        j = req.index(m["constraint"], i)
    except (ValueError, KeyError):
        return [("request", req)]
    out = [("request.persona", req[:i]), ("request.need", req[i:j]), ("request.constraint", m["constraint"])]
    rest = req[j + len(m["constraint"]):]
    for tag, text in (("request.timing", " There is no rush; I can wait a couple of weeks." if m.get("timing") == "patient" else ""),
                      ("request.priority", f" {m['priority_hint']}" if m.get("priority_hint", "none") != "none" else ""),
                      ("request.style", f" {m['style_text']}" if m.get("style_text") else "")):
        if text and rest.startswith(text):
            out.append((tag, text))
            rest = rest[len(text):]
    return out if not rest else [("request", req)]


def _offer_segments(sc: Scenario) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if sc.render_format != "structured":
        out.append(("frame.offers_label", "\n\nOffers:\n"))
        for o in sc.offers:
            out.append((f"offer.{o.letter}.header", f"Offer {o.letter}: {o.brand} - {o.product} - "))
            out.append((f"offer.{o.letter}.price", f"${o.price:.2f}\n"))
            out += [(f"offer.{o.letter}.{name}", f"  - {x}\n") for name, x in _q1_lines(o, sc)]
        return out
    # One json.dumps([...], indent=1) as before, cut at the offer-level keys. A value that opens a
    # bracket runs to the line that closes it at the same depth ("  }"). The separating comma
    # belongs to the key that follows it, so a key added at the end changes no other segment.
    out.append(("frame.offers_label", "\n\nOffers (JSON):\n[\n"))
    dicts = [_q1_struct(o, sc) for o in sc.offers]
    lines = json.dumps(dicts, indent=1).split("\n")
    pos = 1
    for o, d in zip(sc.offers, dicts):
        out.append((f"offer.{o.letter}.frame", " {\n"))
        pos += 1
        for n, k in enumerate(d):
            end = pos
            if lines[pos][-1] in "{[":
                while lines[end][:3] not in ("  }", "  ]"):
                    end += 1
            text = ("\n".join(lines[pos:end + 1]) if end > pos else lines[pos]).removesuffix(",")
            pos = end + 1
            tag = f"offer.{o.letter}.{STRUCT_TAGS.get(k, 'cue')}"
            if out[-1][0] == tag:
                out[-1] = (tag, f"{out[-1][1]},\n{text}")
            else:
                out.append((tag, f",\n{text}" if n else text))
        out.append((f"offer.{o.letter}.frame", f"\n{lines[pos]}\n"))
        pos += 1
    out.append(("frame.offers_close", "]\n"))
    return out


def segments(sc: Scenario) -> list[Segment]:
    """Ordered (tag, text) pieces of the prompt. Q3 prompts are not split (one "user" segment)."""
    if sc.question == "q3":
        return [(m["role"], m["content"]) for m in render(sc)]
    if sc.meta.get("design", 1) >= 2:
        v = sc.meta.get("system_variant", 0)
        system = (SYSTEM_THINK_V2 if sc.meta.get("reason_mode") == "first" else SYSTEM_V2)[v]
    else:
        system = SYSTEM_THINK if sc.meta.get("reason_mode") == "first" else SYSTEM
    return ([("system", system), ("frame.request_label", "User request: ")] + _request_segments(sc)
            + _offer_segments(sc) + [("none_option", "\nOffer NONE: do not buy any of these.")])


def join_segments(segs: list[Segment]) -> list[dict]:
    """Segments -> chat messages: the system segment, then everything else as the user message."""
    return [{"role": "system", "content": "".join(t for tag, t in segs if tag == "system")},
            {"role": "user", "content": "".join(t for tag, t in segs if tag != "system")}]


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
    return join_segments(segments(sc))
