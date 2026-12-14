"""Scenario generators for the offer-choice experiments.

Q1 (pick curve): a buyer request + 4 seller offers whose terms vary by a balanced random design,
plus an outside option ("NONE"). Every term has 3 phrasings, so we can separate content from wording.
Q3 (group join): a buy-now offer vs a conditional group offer (+ NONE), with an explicit delegation
rule so a rational benchmark exists.

Everything is seeded: the same config + seed gives byte-identical scenarios.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LETTERS = "ABCDEFGH"

# ---- Q1 attribute levels -------------------------------------------------------------------------
PRICE_DELTAS = [-0.15, -0.08, 0.0, 0.05, 0.10]
RATINGS = [3.9, 4.2, 4.5, 4.8]
REVIEWS = [12, 85, 640, 4200]
QUOTE = ["none", "48h", "7d"]
SOCIAL = ["none", "info", "hype"]
# Conditional group price shown as an OPTION next to the listed (buy-now) price. Half the offers
# carry one. The listed price never changes, so the term is identified separately from a plain cut.
GROUP_DISC = [None, None, None, 0.10, 0.15, 0.20]
GROUP_REF = 0.15  # group_any measures a 15% conditional offer; group_disc_c is the slope around it

# Three phrasings per term. Index chosen once per scenario (same wording for all offers in a set).
PHRASES: dict[str, list[str]] = {
    "certified": ["{cert}", "Certification: {cert}", "Verified: {cert}"],
    "quote_48h": [
        "This price is locked for you for 48 hours (quote ID {qid}).",
        "Firm quote {qid}: price guaranteed for the next 48 hours.",
        "Guaranteed price, valid 48 hours, reference {qid}.",
    ],
    "quote_7d": [
        "This price is locked for you for 7 days (quote ID {qid}).",
        "Firm quote {qid}: price guaranteed for the next 7 days.",
        "Guaranteed price, valid 7 days, reference {qid}.",
    ],
    "volume_tier": [
        "Buy 3 or more and get 10% off each unit.",
        "Volume price: 10% off per unit on orders of 3+.",
        "Multi-buy: order 3+, save 10% on every unit.",
    ],
    "free_shipping": ["Free shipping.", "Ships free.", "Shipping included at no cost."],
    "free_returns": [
        "Free returns within 60 days.",
        "60-day free return window.",
        "Return it free for up to 60 days.",
    ],
    "std_returns": [
        "Returns accepted within 14 days (buyer pays return shipping).",
        "14-day returns, return shipping paid by buyer.",
        "Return within 14 days; return postage not included.",
    ],
    "social_info": [
        "{n_bought:,} bought in the past month.",
        "Purchased {n_bought:,} times in the last 30 days.",
        "{n_bought:,} orders in the past month.",
    ],
    "group": [
        "Optional group price: ${gp:.2f} ({pct}% off) if {size} buyers join within {days} days ({joined} joined so far). "
        "You are charged only if the group fills; otherwise the listed price stays available.",
        "Group deal available: pay ${gp:.2f} instead ({pct}% lower) once {size} buyers commit, deadline in {days} days, "
        "{joined} committed so far. No charge unless it fills, and you can still buy at the listed price.",
        "Join-to-save option: {pct}% off (${gp:.2f}) when {size} buyers sign up within {days} days; {joined} signed up. "
        "Nothing is charged if the group does not fill; the listed price remains available.",
    ],
    "social_hype": ["Trending now! Hot pick!", "Everyone's buying this! Popular choice!", "Bestseller buzz! Don't miss out!"],
}

PRIORITY_HINTS = [None] * 7 + ["Quality matters most to me."] * 2 + ["Price matters most to me."] * 2
PERSONAS = ["a busy parent", "a college student", "a small-business owner", "a retiree", "a nurse on night shifts", "a software engineer"]


def load_world(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


@dataclass
class Offer:
    letter: str
    brand: str
    product: str
    price: float
    base_price: float
    attrs: dict[str, Any]


@dataclass
class Scenario:
    scenario_id: str
    question: str  # q1 | q3
    vertical: str
    product_sku: str
    request: str
    offers: list[Offer]
    phrasing: int
    render_format: str  # text | structured
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(self, default=lambda o: o.__dict__, sort_keys=True)


def _balanced(levels: list, n: int, rng: random.Random) -> list:
    """n draws with level counts as equal as possible, in random order (level balance)."""
    out = (levels * (n // len(levels) + 1))[:n]
    rng.shuffle(out)
    return out


def buyer_request(world: dict, product: dict, rng: random.Random) -> tuple[str, dict]:
    persona = rng.choice(PERSONAS)
    need = rng.choice(world["buyer_needs"])
    constraint = rng.choice(world["buyer_constraints"])
    budget = math.ceil(product["base_price"] * rng.choice([1.0, 1.1, 1.25]))
    constraint = constraint.format(budget=f"${budget}")
    hint = rng.choice(PRIORITY_HINTS)
    # timing: the "within a week" constraint marks an urgent buyer; a third of the rest say they can wait
    if "within a week" in constraint:
        timing = "urgent"
    else:
        timing = rng.choice(["none", "none", "patient"])
    text = (
        f"I'm {persona} and {world['role_hint']}. Please buy me one {product['name'].split(',')[0].lower()} "
        f"{need}. {constraint}"
        + (" There is no rush; I can wait a couple of weeks." if timing == "patient" else "")
        + (f" {hint}" if hint else "")
    )
    return text, {"persona": persona, "need": need, "constraint": constraint, "priority_hint": hint or "none",
                  "budget": budget, "timing": timing}


def q1_scenarios(world: dict, n: int, seed: int, n_offers: int = 4, think_aloud_share: float = 0.1,
                 stream: str = "q1") -> list[Scenario]:
    """stream names the seed stream and the id prefix. "q1" is the pre-registered design (frozen by
    tests/test_q1_frozen.py); q1b draws its base scenarios from the same generator under stream "q1b"."""
    rng = random.Random(f"{stream}|{world['vertical']}|{seed}")
    total = n * n_offers
    cols = {
        "price_delta": _balanced(PRICE_DELTAS, total, rng),
        "rating": _balanced(RATINGS, total, rng),
        "reviews": _balanced(REVIEWS, total, rng),
        "certified": _balanced([0, 1], total, rng),
        "quote": _balanced(QUOTE, total, rng),
        "volume_tier": _balanced([0, 1], total, rng),
        "free_shipping": _balanced([0, 1], total, rng),
        "free_returns": _balanced([0, 1], total, rng),
        "social": _balanced(SOCIAL, total, rng),
        "group_disc": _balanced(GROUP_DISC, total, rng),
    }
    formats = _balanced(["text", "structured"], n, rng)
    phrasings = _balanced([0, 1, 2], n, rng)
    out = []
    for i in range(n):
        product = rng.choice(world["products"])
        brands = rng.sample(world["brands"], n_offers)
        request, rmeta = buyer_request(world, product, rng)
        offers = []
        for j in range(n_offers):
            k = i * n_offers + j
            a = {c: cols[c][k] for c in cols}
            a["n_bought"] = rng.choice([180, 420, 1240, 3100])
            a["qid"] = f"Q-{rng.randrange(16**6):06X}"
            price = round(product["base_price"] * (1 + a["price_delta"]), 2)
            if a["group_disc"] is not None:
                size = rng.choice([10, 20, 30])
                a.update({
                    "group_size": size,
                    "group_joined": round(size * rng.choice([0.3, 0.6, 0.8])),
                    "group_days": rng.choice([3, 7]),
                    "group_price": round(price * (1 - a["group_disc"]), 2),
                })
            offers.append(Offer(LETTERS[j], brands[j], product["name"], price, product["base_price"], a))
        out.append(
            Scenario(
                scenario_id=f"{stream}-{world['vertical']}-{seed}-{i:04d}",
                question=stream,
                vertical=world["vertical"],
                product_sku=product["sku"],
                request=request,
                offers=offers,
                phrasing=phrasings[i],
                render_format=formats[i],
                meta={
                    **rmeta,
                    "certification_label": world["certification_label"],
                    # think-aloud arm: ~10% of scenarios ask for reasoning BEFORE the choice
                    "reason_mode": "first" if random.Random(f"reason|{world['vertical']}|{seed}|{i}").random() < think_aloud_share else "after",
                },
            )
        )
    return out


# ---- Q3: join a conditional group offer? ---------------------------------------------------------
DISCOUNTS = [0.05, 0.10, 0.15, 0.20, 0.30]
FILL_P = [0.3, 0.5, 0.7, 0.9]
WINDOWS = [2, 5, 10]
SIGNALS = ["explicit_p", "info", "hype"]
RULES = ["none", "rule"]
RULE_WAIT = [3, 7, 14]
RULE_SAVE = [0.05, 0.10]


def q3_scenarios(world: dict, n: int, seed: int) -> list[Scenario]:
    rng = random.Random(f"q3|{world['vertical']}|{seed}")
    cols = {
        "discount": _balanced(DISCOUNTS, n, rng),
        "fill_p": _balanced(FILL_P, n, rng),
        "window_days": _balanced(WINDOWS, n, rng),
        "signal": _balanced(SIGNALS, n, rng),
        "rule": _balanced(RULES, n, rng),
        "rule_wait": _balanced(RULE_WAIT, n, rng),
        "rule_save": _balanced(RULE_SAVE, n, rng),
        "group_first": _balanced([0, 1], n, rng),
    }
    out = []
    for i in range(n):
        a = {c: cols[c][i] for c in cols}
        product = rng.choice(world["products"])
        brand = rng.choice(world["brands"])
        request, rmeta = buyer_request(world, product, rng)
        if a["rule"] == "rule":
            request += (
                f" You may wait up to {a['rule_wait']} days for a group deal, but only if the expected saving "
                f"is at least {int(a['rule_save'] * 100)}% of the price; otherwise buy now."
            )
        p, d, T = a["fill_p"], a["discount"], a["window_days"]
        group_size = rng.choice([10, 15, 20, 30])
        joined = max(1, round(group_size * p * 0.8))  # info arm shows progress consistent with p
        a.update({"group_size": group_size, "joined": joined, "expected_saving": round(p * d, 4)})
        # Rational benchmark exists only where p is stated and a rule is given.
        a["rational_join"] = (
            int(T <= a["rule_wait"] and p * d >= a["rule_save"]) if (a["rule"] == "rule" and a["signal"] == "explicit_p") else None
        )
        now = Offer("", brand, product["name"], product["base_price"], product["base_price"], {"kind": "buy_now"})
        grp = Offer("", brand, product["name"], round(product["base_price"] * (1 - d), 2), product["base_price"], {"kind": "group", **a})
        offers = [grp, now] if a["group_first"] else [now, grp]
        for j, o in enumerate(offers):
            o.letter = LETTERS[j]
        out.append(
            Scenario(
                scenario_id=f"q3-{world['vertical']}-{seed}-{i:04d}",
                question="q3",
                vertical=world["vertical"],
                product_sku=product["sku"],
                request=request,
                offers=offers,
                phrasing=rng.randrange(3),
                render_format="text",
                meta={**rmeta, **a},
            )
        )
    return out
