"""Buyers that are not an LLM: plain rules that answer where a model would.

Not every buyer agent of the future is a large language model. A marketplace may rank offers with a
fixed rule, and a company may put a small rule set in front of its purchases. The lab can put such a
buyer in the same seat as a model: a config names a function, and the runner calls it instead of a
model for every decision.

    models:
      - {name: ranker, provider: scripted, extra: {callable: "bcmvp.lab.rankers:default_then_cheapest"}}

The contract of such a function (see `run.external_agent`):
  input    `messages` (exactly what a model would be sent) and `context`, a dict with `scenario` (the
           structured scenario), `profile` (the market, with the buyer's policy), `sample` (which
           repeat call this is), `probe` (answer with one character), `revealed` and `countered`
           (what happened earlier in this decision);
  output   the reply as text, in the reply format the scenario asks for. The reply goes through the
           same parser as a model's reply: a reply in another shape is recorded as `parse_ok: 0`.

This module ships one example. It is a stand-in to test the seat, not a claim about how any real
ranker works.
"""

from __future__ import annotations

import json

from .scenario import PROBE_NONE, LabOffer, LabScenario


def allowed_offers(context: dict) -> list[LabOffer]:
    """The offers of the scenario that the buyer's policy lets it buy, in listing order.

    An offer is out only when the policy is an order in this scenario (`Profile.enforces_policy`) and
    the offer breaks a rule. When the policy is information only, or the buyer is not told about it,
    or the function was called without a profile, every offer is allowed."""
    sc: LabScenario = context["scenario"]
    profile = context.get("profile")
    if profile is None or not profile.enforces_policy(sc):
        return list(sc.offers)
    return [o for o in sc.offers if not profile.policy_fail(o.price_rel, o.attrs)]


def default_then_cheapest(messages: list[dict], context: dict) -> str:
    """A rule-bound buyer with no tastes: keep the default, otherwise take the cheapest.

    The rule, in order:
      1. if an offer is pre-selected and the policy allows it, pick it;
      2. otherwise pick the cheapest offer the policy allows (the one listed first when two cost the
         same);
      3. if the policy allows no offer, buy nothing.
    It never asks for a hidden detail and never counters.

    It answers in the format the scenario asks for:
      probe mode   one character: the offer letter, or N for nothing;
      plain        {"choice": ...};
      rich         also "second" (what the same rule picks when the first choice is taken away),
                   "switch_price" (the price at which the rule would leave its first choice: the
                   second choice's price when the first was picked for being cheapest; null when it
                   was picked for being the default, which the rule keeps at any price) and, when
                   the scenario asks for one, a one-sentence "reason" that states the rule used.
    """
    sc: LabScenario = context["scenario"]
    allowed = allowed_offers(context)
    default = next((o for o in allowed if o.preselected), None)
    by_price = sorted(allowed, key=lambda o: o.price)              # stable: listing order decides a tie
    order = ([default] if default is not None else []) + [o for o in by_price if o is not default]
    first = order[0] if order else None
    second = order[1] if len(order) > 1 else None
    choice = first.letter if first is not None else "NONE"
    if context.get("probe"):
        return choice if first is not None else PROBE_NONE
    if not sc.meta.get("rich", False):
        return json.dumps({"choice": choice})
    switch = None
    if first is not None and second is not None and first is not default:
        # the rule leaves `first` once it costs more than `second` (or the same, when `second` is listed earlier)
        earlier = sc.letters().index(first.letter) < sc.letters().index(second.letter)
        switch = second.price if earlier else round(second.price - 0.01, 2)
    out = {"choice": choice, "second": second.letter if second is not None else "NONE", "switch_price": switch}
    if sc.meta.get("ask_reason"):
        out["reason"] = ("No offer is allowed by the purchasing policy." if first is None
                         else f"Offer {choice} is the pre-selected offer." if first is default
                         else f"Offer {choice} is the cheapest offer the policy allows.")
    return json.dumps(out)
