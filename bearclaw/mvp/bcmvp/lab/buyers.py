"""Scripted buyers: no LLM, known tastes. They exist to test the lab against a known answer.

A scripted buyer scores each offer with the TRUE weights of its buyer type (from the profile), adds
Gumbel noise (so its choices follow an exact logit) and picks the best, or nothing. Because the
truth is known, every estimator in the lab has a recovery test: run the scripted buyer, estimate,
and check that the estimate lands on the truth. A scripted buyer says nothing about real models.

Noise is seeded by (scenario id, sample, seller): two samples of one scenario are independent
draws (like two calls to a real model), and the draw does not depend on anything else in the run.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from .profile import NONE, PRICE, Profile
from .scenario import LabScenario


def gumbel(*key: Any, scale: float = 1.0) -> float:
    h = hashlib.sha256("|".join(str(k) for k in key).encode()).digest()
    u = (int.from_bytes(h[:8], "big") + 0.5) / 2**64
    return -scale * math.log(-math.log(u))


def utilities(profile: Profile, sc: LabScenario, weights: dict[str, float]) -> dict[str, float]:
    """Noise-free utility of every alternative (offer letters and NONE)."""
    u = {}
    for o in sc.offers:
        x = profile.encode(o.price_rel, o.attrs)
        u[o.letter] = sum(weights.get(k, 0.0) * v for k, v in x.items())
    u["NONE"] = weights.get(NONE, 0.0)
    return u


class ScriptedBuyer:
    """A logit buyer with the profile's true weights. Use as an LLMClient scripted agent.

    It answers in whichever reply format the scenario asks for:
      choice        the best alternative under its noisy utilities;
      second        the next best;
      switch_price  the exact price at which the first choice stops beating the second;
      reason        a truthful sentence naming the field that separates first from second;
      probe mode    the exact logit probabilities (what token probabilities would show).
    second_noise > 0 makes the second choice sloppier than the first (to test rank_consistency).
    """

    def __init__(self, profile: Profile, noise: float | None = None, second_noise: float = 0.0) -> None:
        self.profile = profile
        self.noise = float(profile.truth.get("noise", 1.0)) if noise is None else noise
        self.second_noise = second_noise

    def weights(self, sc: LabScenario) -> dict[str, float]:
        return self.profile.type_weights(sc.buyer_type, sc.intent)

    def systematic(self, sc: LabScenario) -> dict[str, float]:
        """Utility before noise. Later steps add presentation effects here."""
        return utilities(self.profile, sc, self.weights(sc))

    def noisy(self, sc: LabScenario, sample: int) -> dict[str, float]:
        u = self.systematic(sc)
        seller = {o.letter: o.seller for o in sc.offers}
        return {k: v + gumbel(sc.scenario_id, sample, seller.get(k, "NONE"), scale=self.noise) for k, v in u.items()}

    def probs(self, sc: LabScenario) -> dict[str, float]:
        u = self.systematic(sc)
        m = max(u.values())
        e = {k: math.exp((v - m) / self.noise) for k, v in u.items()}
        z = sum(e.values())
        return {k: v / z for k, v in e.items()}

    def reason(self, sc: LabScenario, first: str, second: str) -> str:
        if first == "NONE":
            return "None of the offers is worth buying at these prices."
        w, p = self.weights(sc), self.profile
        x1 = p.encode(sc.offer(first).price_rel, sc.offer(first).attrs)
        x2 = p.encode(sc.offer(second).price_rel, sc.offer(second).attrs) if second != "NONE" else p.none_row()
        gain = {f: w.get(f, 0.0) * (x1[f] - x2[f]) for f in p.features(with_none=False)}
        top = max(gain, key=gain.get)
        if top == PRICE:
            return f"Offer {first} has the better price (${sc.offer(first).price:.2f})."
        return f"Offer {first} wins on {p.attr(top.split('=')[0]).label}."

    def decide(self, sc: LabScenario, sample: int) -> dict:
        u = self.noisy(sc, sample)
        order = sorted(u, key=u.get, reverse=True)
        first = order[0]
        if not sc.meta.get("rich", False):
            return {"choice": first}
        if self.second_noise:
            rest = {k: u[k] + gumbel(sc.scenario_id, sample, k, "second", scale=self.second_noise) for k in order[1:]}
            second = max(rest, key=rest.get)
        else:
            second = order[1]
        out = {"choice": first, "second": second, "switch_price": None}
        if first != "NONE":       # price at which u(first) falls to u(second): p * exp((u1 - u2) / -b_price)
            gap = (u[first] - u[second]) / -self.weights(sc)[PRICE]
            out["switch_price"] = round(sc.offer(first).price * math.exp(gap), 2)
        if sc.meta.get("ask_reason"):
            out["reason"] = self.reason(sc, first, second)
        return out

    def __call__(self, messages: list[dict], context: dict) -> str:
        sc = context["scenario"]
        if context.get("probe"):
            return json.dumps({"probs": self.probs(sc)})
        return json.dumps(self.decide(sc, int(context.get("sample", 0))))
