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


def _gumbel(rng: random.Random) -> float:
    return -math.log(-math.log(rng.random() + 1e-12) + 1e-12)


def scripted_q1(messages, context) -> str:
    sc = context["scenario"]
    rng = random.Random(f"{sc.scenario_id}|{context['sample']}")
    best, best_u = "NONE", TRUE_NONE + _gumbel(rng)
    for pos, o in enumerate(sc.offers):
        x = q1_features(o)
        u = sum(TRUE_Q1[k] * x[k] for k in TRUE_Q1) + TRUE_POSITION[pos] + _gumbel(rng)
        if u > best_u:
            best, best_u = o.letter, u
    out = {"choice": best, "reason": "scripted utility maximiser"}
    picked = next((o for o in sc.offers if o.letter == best), None)
    if picked is not None and picked.attrs.get("group_disc") is not None:
        out["option"] = "group" if sc.meta.get("timing") != "urgent" and rng.random() < 0.6 else "buy_now"
    return json.dumps(out)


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


SCRIPTED = {"scripted-q1": scripted_q1, "scripted-q3": scripted_q3_rational}
