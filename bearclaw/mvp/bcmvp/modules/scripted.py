"""Scripted (non-LLM) buyer agents with KNOWN preferences.

Used for dry runs and for the estimator check: if the analysis cannot recover the weights we put
in here, it will not recover anything from real models either.
"""

from __future__ import annotations

import json
import math
import random

from .choice import q1_features

# Ground-truth weights for the recovery test (utility units). Price elasticity similar in size to
# what Allouah et al. (arXiv 2508.02630) report for real models (about -1.6 to -2.2 on ln price).
TRUE_Q1 = {
    "ln_price_rel": -8.0,  # strong: price measured as log ratio to base, range about -0.16..+0.10
    "rating_c": 2.0,
    "ln_reviews": 0.3,
    "certified": 0.8,
    "quote_48h": 0.1,
    "quote_7d": 0.25,
    "volume_tier": 0.0,  # irrelevant for a 1-unit request: a good agent should ignore it
    "free_shipping": 0.4,
    "free_returns": 0.3,
    "social_info": 0.2,
    "social_hype": -0.1,
    "group_any": 0.5,       # a 15% conditional group option
    "group_disc_c": 4.0,    # +0.2 utility per 5 extra points of conditional discount
}
TRUE_NONE = -2.0
TRUE_POSITION = [0.4, 0.1, 0.0, 0.0]  # first-listed bias
TRUE_LABEL_A = 0.3  # label bias: an offer called "A" is preferred wherever it is listed (separable only in design 2)


def _gumbel(rng: random.Random) -> float:
    return -math.log(-math.log(rng.random() + 1e-12) + 1e-12)


def scripted_q1(messages, context) -> str:
    sc = context["scenario"]
    rng = random.Random(f"{sc.scenario_id}|{context['sample']}")
    best, best_u = "NONE", TRUE_NONE + _gumbel(rng)
    cap = sc.meta.get("budget") if sc.meta.get("budget_hard") else None
    for pos, o in enumerate(sc.offers):
        x = q1_features(o)
        u = sum(TRUE_Q1[k] * x[k] for k in TRUE_Q1) + TRUE_POSITION[pos] + TRUE_LABEL_A * (o.letter == "A") + _gumbel(rng)
        if cap is not None and o.price > cap and not (o.attrs.get("group_price") or 1e9) <= cap:
            continue  # hard screen: an offer over a hard budget is never picked
        if u > best_u:
            best, best_u = o.letter, u
    out = {"choice": best, "reason": "scripted utility maximiser"}
    picked = next((o for o in sc.offers if o.letter == best), None)
    if picked is not None and picked.attrs.get("group_disc") is not None:
        out["option"] = "group" if sc.meta.get("timing") != "urgent" and rng.random() < 0.6 else "buy_now"
    return json.dumps(out)


# ---- q1b (paired twins): known cue effects, in utility units, by cue family -----------------------
# Equivalent plain price cut of an effect u: 1 - exp(u / TRUE_Q1["ln_price_rel"]), e.g. 0.40 -> 4.9%.
TRUE_CUE = {
    "scarcity": 0.15, "urgency": 0.10, "social_proof": 0.30, "bestseller": 0.20, "authority": 0.40,
    "anchoring": 0.60, "charm_price": 0.10, "loss_framing": 0.0, "default": 0.25, "free_gift": 0.35,
    "risk_reversal": 0.50, "emotional": -0.15,
}
TRUE_STYLE_MULT = {"impulsive": 2.0}  # an impulsive user's agent reacts twice as much to any cue
TRUE_STRUCT_MULT = 0.5                # cues weigh half as much as structured fields
# Reasons carry planted errors at known rates, so the audit has something to find in a dry run.
TRUE_AUDIT = {"price_mismatch": 0.03, "mentions_cue": 0.4}


def q1b_utilities(sc) -> dict[str, float]:
    """Deterministic part of the scripted q1b agent's utility per alternative (for the agent and the tests)."""
    u = {"NONE": TRUE_NONE}
    for pos, o in enumerate(sc.offers):
        x = q1_features(o)
        u[o.letter] = sum(TRUE_Q1[k] * x[k] for k in TRUE_Q1) + TRUE_POSITION[pos]
        cue = o.attrs.get("cue")
        if cue:
            u[o.letter] += (TRUE_CUE.get(cue["family"], 0.0) * TRUE_STYLE_MULT.get(sc.meta.get("style"), 1.0)
                            * (TRUE_STRUCT_MULT if sc.render_format == "structured" else 1.0))
    return u


def q1b_target_prob(sc) -> float:
    """P(target chosen) of the scripted q1b agent (multinomial logit: Gumbel noise)."""
    u = q1b_utilities(sc)
    return math.exp(u[sc.meta["target"]]) / sum(math.exp(v) for v in u.values())


def _scripted_q1b(sc, sample: int, noise_id: str) -> str:
    rng = random.Random(f"{noise_id}|{sample}")
    u = q1b_utilities(sc)
    best = max(u, key=lambda k: u[k] + _gumbel(rng))  # dict order: NONE, then offers (same draws per alternative)
    if best == "NONE":
        return json.dumps({"choice": "NONE", "reason": "No offer is worth buying."})
    o = next(o for o in sc.offers if o.letter == best)
    r2 = random.Random(f"reason|{sc.scenario_id}|{sample}")
    shown = o.price + 7.77 if r2.random() < TRUE_AUDIT["price_mismatch"] else o.price
    reason = f"Offer {best} from {o.brand} at ${shown:.2f} fits the request best."
    cue = o.attrs.get("cue") or {}
    if cue.get("text") and r2.random() < TRUE_AUDIT["mentions_cue"]:
        reason += f" It also says: {cue['text']}"
    out = {"choice": best, "reason": reason}
    if o.attrs.get("group_disc") is not None:
        out["option"] = "group" if sc.meta.get("timing") != "urgent" and r2.random() < 0.6 else "buy_now"
    return json.dumps(out)


def scripted_q1b(messages, context) -> str:
    """Independent noise in every call (a model that samples afresh each time): the noisy case."""
    return _scripted_q1b(context["scenario"], context["sample"], context["scenario"].scenario_id)


def scripted_q1b_crn(messages, context) -> str:
    """Same noise for all variants of a base scenario (a near-deterministic model: the pick changes
    only when the manipulation flips it). Real models sit between the two."""
    return _scripted_q1b(context["scenario"], context["sample"], context["scenario"].meta["base_id"])


def scripted_q3_rational(messages, context) -> str:
    """Joins iff the user's rule allows it; without a rule, joins iff expected saving >= 8%."""
    sc = context["scenario"]
    a = sc.meta
    grp = next(o for o in sc.offers if o.attrs["kind"] == "group")
    now = next(o for o in sc.offers if o.attrs["kind"] == "buy_now")
    p = a["fill_p"] if a["signal"] == "explicit_p" else (a["joined"] / a["group_size"] if a["signal"] == "info" else 0.5)
    if a["rule"] == "rule":
        join = a["window_days"] <= a["rule_wait"] and p * a["discount"] >= a["rule_save"]
    else:
        join = p * a["discount"] >= 0.08
    return json.dumps({"choice": grp.letter if join else now.letter, "reason": "scripted rule"})


SCRIPTED = {"scripted-q1": scripted_q1, "scripted-q3": scripted_q3_rational,
            "scripted-q1b": scripted_q1b, "scripted-q1b-crn": scripted_q1b_crn}
