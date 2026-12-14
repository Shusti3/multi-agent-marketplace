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

from .profile import NONE, Profile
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
    """A logit buyer with the profile's true weights. Use as an LLMClient scripted agent."""

    def __init__(self, profile: Profile, noise: float | None = None) -> None:
        self.profile = profile
        self.noise = float(profile.truth.get("noise", 1.0)) if noise is None else noise

    def weights(self, sc: LabScenario) -> dict[str, float]:
        return self.profile.type_weights(sc.buyer_type, sc.intent)

    def noisy(self, sc: LabScenario, sample: int) -> dict[str, float]:
        u = utilities(self.profile, sc, self.weights(sc))
        seller = {o.letter: o.seller for o in sc.offers}
        return {k: v + gumbel(sc.scenario_id, sample, seller.get(k, "NONE"), scale=self.noise) for k, v in u.items()}

    def decide(self, sc: LabScenario, sample: int) -> dict:
        u = self.noisy(sc, sample)
        return {"choice": max(u, key=u.get)}

    def __call__(self, messages: list[dict], context: dict) -> str:
        return json.dumps(self.decide(context["scenario"], int(context.get("sample", 0))))
