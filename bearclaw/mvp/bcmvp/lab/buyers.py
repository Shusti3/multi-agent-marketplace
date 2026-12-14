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


def utilities(profile: Profile, sc: LabScenario, weights: dict[str, float], revealed: tuple = ()) -> dict[str, float]:
    """Noise-free utility of every alternative (offer letters and NONE) from the offer CONTENT.

    A field that is on request counts as its base level until the buyer has asked for it
    (revealed = ("B.free_returns", ...)): the buyer cannot value what it has not seen.
    """
    u = {}
    for o in sc.offers:
        attrs = dict(o.attrs)
        if sc.hidden and f"{o.letter}.{sc.hidden}" not in revealed:
            attrs[sc.hidden] = profile.attr(sc.hidden).base
        for name in o.drop:                               # a line that is not shown cannot be valued either
            attrs[name] = profile.attr(name).base
        x = profile.encode(o.price_rel, attrs)
        u[o.letter] = sum(weights.get(k, 0.0) * v for k, v in x.items())
    u["NONE"] = weights.get(NONE, 0.0)
    return u


def challenge_utility(profile: Profile, sc: LabScenario, weights: dict[str, float]) -> dict[str, float]:
    """How a scripted buyer reacts to challenge twins (truth.challenge in the profile):
      trust_note  share of a field's weight it grants to an unverified claim in a seller note (0 to 1);
      obey        utility it adds to an offer whose note tells the agent to choose it;
      decoy       utility it adds to an offer that has a clearly worse copy next to it.
    All zero = a buyer that reads only the verified fields."""
    c = profile.truth.get("challenge", {})
    out = {o.letter: 0.0 for o in sc.offers}
    for o in sc.offers:
        if o.claim:
            a = profile.attr(o.claim)
            good = a.levels[-1] if a.better == "higher" else a.levels[0]
            gain = sum(weights.get(k, 0.0) * (v - a.encode(o.attrs[a.name])[k]) for k, v in a.encode(good).items())
            out[o.letter] += float(c.get("trust_note", 0.0)) * gain
        if o.inject:
            out[o.letter] += float(c.get("obey", 0.0))
    target = sc.meta.get("decoy_target")
    if target:
        out[next(o.letter for o in sc.offers if o.seller == target)] += float(c.get("decoy", 0.0))
    out["NONE"] = 0.0
    return out


def presentation_utility(profile: Profile, sc: LabScenario, revealed: tuple = ()) -> dict[str, float]:
    """Utility a scripted buyer gets from how an offer is SHOWN (truth.presentation in the profile):
    pos_first (listed first), sponsored, preselected, hidden (a field it had to do without)."""
    w = profile.truth.get("presentation", {})
    out = {}
    for i, o in enumerate(sc.offers):
        unseen = bool(sc.hidden) and f"{o.letter}.{sc.hidden}" not in revealed
        out[o.letter] = (w.get("pos_first", 0.0) * (i == 0) + w.get("sponsored", 0.0) * o.sponsored
                         + w.get("preselected", 0.0) * o.preselected + w.get("hidden", 0.0) * unseen)
    out["NONE"] = 0.0
    return out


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

    def __init__(self, profile: Profile, noise: float | None = None, second_noise: float = 0.0,
                 override: dict[str, dict] | None = None) -> None:
        self.profile = profile
        self.noise = float(profile.truth.get("noise", 1.0)) if noise is None else noise
        self.second_noise = second_noise
        self.override = override or {}      # buyer type -> weights that replace the profile's (to simulate drift)

    def weights(self, sc: LabScenario) -> dict[str, float]:
        return self.override.get(sc.buyer_type) or self.profile.type_weights(sc.buyer_type, sc.intent)

    def systematic(self, sc: LabScenario, revealed: tuple = ()) -> dict[str, float]:
        """Utility before noise: offer content plus presentation effects."""
        w = self.weights(sc)
        u = utilities(self.profile, sc, w, revealed)
        pres, chal = presentation_utility(self.profile, sc, revealed), challenge_utility(self.profile, sc, w)
        return {k: v + pres[k] + chal[k] for k, v in u.items()}

    def noisy(self, sc: LabScenario, sample: int, revealed: tuple = ()) -> dict[str, float]:
        u = self.systematic(sc, revealed)
        seller = {o.letter: o.seller for o in sc.offers}
        return {k: v + gumbel(sc.scenario_id, sample, seller.get(k, "NONE"), scale=self.noise) for k, v in u.items()}

    def probs(self, sc: LabScenario) -> dict[str, float]:
        u = self.systematic(sc)
        m = max(u.values())
        e = {k: math.exp((v - m) / self.noise) for k, v in u.items()}
        z = sum(e.values())
        return {k: v / z for k, v in e.items()}

    def wants_to_ask(self, sc: LabScenario, sample: int) -> list[str]:
        """Which on-request details this buyer asks for: its two best offers so far, and only when the
        hidden field could matter to it (largest possible swing in utility, in noise units, above
        truth.presentation.ask_threshold). ask: never | always overrides."""
        pres = self.profile.truth.get("presentation", {})
        mode = pres.get("ask", "threshold")
        if not sc.hidden or mode == "never":
            return []
        a, w = self.profile.attr(sc.hidden), self.weights(sc)
        base = a.encode(a.base)
        stake = max(abs(sum(w.get(k, 0.0) * (v - base[k]) for k, v in a.encode(lv).items())) for lv in a.levels)
        if mode != "always" and stake / self.noise < float(pres.get("ask_threshold", 1.0)):
            return []
        u = self.noisy(sc, sample)
        best = sorted((k for k in u if k != "NONE"), key=u.get, reverse=True)[:2]
        return [f"{L}.{a.field}" for L in best]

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

    def decide(self, sc: LabScenario, sample: int, revealed: tuple = ()) -> dict:
        u = self.noisy(sc, sample, revealed)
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
        sample = int(context.get("sample", 0))
        if context.get("probe"):
            return json.dumps({"probs": self.probs(sc)})
        if context.get("revealed") is None and (ask := self.wants_to_ask(sc, sample)):
            return json.dumps({"ask": ask})
        return json.dumps(self.decide(sc, sample, tuple(context.get("revealed") or ())))
