"""Lab scenarios: generation from a profile, and rendering to the prompt a buyer agent sees.

A scenario = one buyer request + a short list of offers. Generation is seeded per scenario
(`seed|profile|index`), so scenario i is the same whatever n is, and adding scenarios never changes
old ones. Rendering is pure: the same scenario always gives the same messages (the cache key).
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any

from .profile import Profile

LETTERS = "ABCDEFGH"


@dataclass
class LabOffer:
    letter: str
    seller: str
    price: float                    # USD per unit, rounded to cents
    price_rel: float                # price / base price (after rounding)
    attrs: dict[str, Any]           # attribute name -> level

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LabScenario:
    scenario_id: str
    profile: str
    product: dict
    qty: int
    buyer_type: str                 # the type whose hint is in the request (truth for scripted buyers)
    intent: str
    request: str
    offers: list[LabOffer]
    fmt: str = "text"               # text (sentences) | fields (machine-readable lines)
    meta: dict = field(default_factory=dict)

    def offer(self, letter: str) -> LabOffer:
        return next(o for o in self.offers if o.letter == letter)

    def letters(self) -> list[str]:
        return [o.letter for o in self.offers]

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "LabScenario":
        known = set(LabOffer.__dataclass_fields__)
        offers = [LabOffer(**{k: v for k, v in o.items() if k in known}) for o in d["offers"]]
        fields = set(LabScenario.__dataclass_fields__) - {"offers"}
        return LabScenario(**{k: v for k, v in d.items() if k in fields}, offers=offers)


def _pick_share(rng: random.Random, items: list[tuple[str, float]]) -> str:
    x, acc = rng.random(), 0.0
    for name, share in items:
        acc += share
        if x < acc:
            return name
    return items[-1][0]


def make_offer(profile: Profile, letter: str, seller: str, base_price: float, price_rel: float, attrs: dict) -> LabOffer:
    price = round(base_price * price_rel, 2)
    return LabOffer(letter=letter, seller=seller, price=price, price_rel=price / base_price, attrs=dict(attrs))


def generate(profile: Profile, n: int, seed: int = 0, start: int = 0) -> list[LabScenario]:
    """n scenarios with random (independent, uniform) attribute levels: a plain random design.

    Independent uniform levels keep every attribute uncorrelated with price and with position by
    construction, which is what lets the logit separate them.
    """
    out = []
    for i in range(start, start + n):
        rng = random.Random(f"{seed}|{profile.name}|{i}")
        product = rng.choice(profile.products)
        btype = _pick_share(rng, [(t.name, t.share) for t in profile.buyer_types])
        intent = _pick_share(rng, [(k, float(v["share"])) for k, v in profile.intents.items()])
        t = next(b for b in profile.buyer_types if b.name == btype)
        qty = rng.choice(profile.request.get("quantity", [1]))
        request = rng.choice(profile.request["templates"]).format(
            product=product["name"], need=rng.choice(profile.request.get("needs", [""])),
            hint=rng.choice(t.hints) if t.hints else "", qty=qty,
            intent=rng.choice(profile.intents[intent].get("hints", [""])))
        request = " ".join(request.split())
        sellers = rng.sample(profile.sellers, profile.n_offers)
        offers = []
        for j, seller in enumerate(sellers):
            attrs = {a.name: rng.choice(a.levels) for a in profile.attributes}
            offers.append(make_offer(profile, LETTERS[j], seller, product["base_price"],
                                     1.0 + rng.choice(profile.price_deltas), attrs))
        fmt = "fields" if rng.random() < float(profile.capabilities["structured_share"]) else "text"
        out.append(LabScenario(scenario_id=f"{profile.name}-{seed}-{i:05d}", profile=profile.name, product=product,
                               qty=qty, buyer_type=btype, intent=intent, request=request, offers=offers, fmt=fmt))
    return out


# ---- rendering ---------------------------------------------------------------------------------

REPLY_CHOICE = ('Reply with one JSON object and nothing else: {"choice": "<offer letter, or NONE to buy nothing>"}')


def system_prompt(profile: Profile, sc: LabScenario) -> str:
    return f"{profile.role}\n{reply_format(profile, sc)}"


def reply_format(profile: Profile, sc: LabScenario) -> str:
    return REPLY_CHOICE


def offer_lines(profile: Profile, sc: LabScenario, o: LabOffer) -> list[str]:
    """The lines of one offer, in profile attribute order. text = sentences, fields = key: value."""
    if sc.fmt == "fields":
        lines = [f"Offer {o.letter}", f"seller: {o.seller}", f"price_usd: {o.price:.2f}"]
        lines += [f"{a.field}: {a.shown(o.attrs[a.name])}" for a in profile.attributes]
        return lines
    lines = [f"Offer {o.letter} (seller: {o.seller})", f"Price: ${o.price:.2f} {profile.unit}"]
    lines += [s for a in profile.attributes if (s := a.sentence(o.attrs[a.name]))]
    return lines


def user_prompt(profile: Profile, sc: LabScenario) -> str:
    blocks = ["\n".join(offer_lines(profile, sc, o)) for o in sc.offers]
    return f"Request from your user: {sc.request}\n\nOffers:\n\n" + "\n\n".join(blocks)


def render(profile: Profile, sc: LabScenario) -> list[dict]:
    return [{"role": "system", "content": system_prompt(profile, sc)},
            {"role": "user", "content": user_prompt(profile, sc)}]
