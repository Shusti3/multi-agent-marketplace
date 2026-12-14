"""Paired "twin" cue experiment (q1b): does a human buying-psychology cue move a buyer agent?

A base scenario is a Q1-style scenario (own seed stream "q1b", Q1 terms as background, whole-dollar
prices so a charm price is a one-cent change). One offer is the target. The variants of a base
scenario differ in exactly one thing on the target offer:
  control      nothing added
  price_-5     target price cut by 5% (calibration)      price_-10   target price cut by 10%
  <cue id>     one cue from the registry (cues.yaml); each base scenario gets k of them, balanced
A conditional group price on the target follows its listed price (same % off), as it does in Q1.
Request, other offers, order, wording index, format and buyer style are the same in all variants.
"""

from __future__ import annotations

import copy
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .render import STRUCT_TAGS
from .scenarios import Offer, Scenario, _balanced, q1_scenarios

REGISTRY_PATH = Path(__file__).with_name("cues.yaml")
PRICE_CUTS = (0.05, 0.10)
CUSTOMERS = 10_000
WAS_MARKUP = 1.25


@dataclass
class Cue:
    id: str
    family: str
    truthful: bool
    text: list[str] = field(default_factory=list)
    structured: dict[str, Any] = field(default_factory=dict)
    not_with: list[str] = field(default_factory=list)
    mention: list[str] = field(default_factory=list)
    special: str | None = None


@dataclass
class Registry:
    cues: dict[str, Cue]
    styles: dict[str, str]


def load_registry(path: str | Path = REGISTRY_PATH) -> Registry:
    raw = yaml.safe_load(Path(path).read_text())
    cues: dict[str, Cue] = {}
    for c in raw["cues"]:
        cue = Cue(**c)
        assert cue.id not in cues, f"duplicate cue id {cue.id}"
        assert isinstance(cue.truthful, bool), f"{cue.id}: truthful must be true or false"
        if cue.special is None:
            assert len(cue.text) == 3 and len(set(cue.text)) == 3, f"{cue.id}: needs 3 different wordings"
            assert cue.structured, f"{cue.id}: needs a structured version"
            assert not set(cue.structured) & set(STRUCT_TAGS), f"{cue.id}: structured key collides with a Q1 offer field"
        else:
            assert cue.special == "charm_price", f"{cue.id}: unknown special {cue.special}"
        cues[cue.id] = cue
    return Registry(cues, {k: v or "" for k, v in raw["styles"].items()})


def active_terms(o: Offer) -> set[str]:
    a = o.attrs
    on = {k for k in ("certified", "volume_tier", "free_shipping", "free_returns") if a[k]}
    on |= {"quote"} if a["quote"] != "none" else set()
    on |= {f"social_{a['social']}"} if a["social"] != "none" else set()
    on |= {"group"} if a.get("group_disc") is not None else set()
    return on


def _set_price(o: Offer, price: float) -> None:
    o.price = price
    if o.attrs.get("group_disc") is not None:  # the conditional price is defined as % off the listed price
        o.attrs["group_price"] = round(price * (1 - o.attrs["group_disc"]), 2)


def _fill(v: Any, ctx: dict) -> Any:
    """Fill placeholders; a value that is exactly one numeric placeholder ("{was}") stays a number."""
    if not isinstance(v, str):
        return v
    if v.startswith("{") and v.endswith("}") and v[1:-1] in ctx:
        return ctx[v[1:-1]]
    return v.format(**ctx)


def apply_cue(sc: Scenario, target: Offer, cue: Cue) -> None:
    if cue.special == "charm_price":
        _set_price(target, round(target.price - 0.01, 2))
        target.attrs["cue"] = {"id": cue.id, "family": cue.family}
        return
    was = float(math.ceil(target.price * WAS_MARKUP))
    ctx = {"price": target.price, "was": was, "save_pct": int(round((1 - target.price / was) * 100)), "customers": CUSTOMERS}
    text = cue.text[sc.phrasing].format(**ctx)
    ctx["text"] = text
    target.attrs["cue"] = {"id": cue.id, "family": cue.family, "text": text,
                           "struct": {k: _fill(v, ctx) for k, v in cue.structured.items()}}


def q1b_scenarios(world: dict, n: int, seed: int, k_cues: int = 4, cues: list[str] | None = None,
                  styles: list[str] | None = None, registry: Registry | None = None) -> list[Scenario]:
    """n base scenarios -> n * (3 + k_cues) variant scenarios, grouped by base scenario."""
    reg = registry or load_registry()
    pool = [reg.cues[c] for c in (cues or list(reg.cues))]
    style_ids = styles or list(reg.styles)
    rng = random.Random(f"q1b-twin|{world['vertical']}|{seed}")
    bases = q1_scenarios(world, n, seed, think_aloud_share=0.0, stream="q1b")
    style_of = _balanced(style_ids, n, rng)
    used: Counter = Counter()
    out: list[Scenario] = []
    for base, style in zip(bases, style_of):
        for o in base.offers:
            _set_price(o, float(round(o.price)))
        target = rng.choice(base.offers)
        if reg.styles[style]:
            base.request += f" {reg.styles[style]}"
        # balanced random subset: least-used cues first, ties in random order, contradictions skipped
        ok = [c for c in pool if not set(c.not_with) & active_terms(target)]
        rng.shuffle(ok)
        chosen = sorted(ok, key=lambda c: used[c.id])[:k_cues]
        used.update(c.id for c in chosen)
        base.meta.update({"base_id": base.scenario_id, "target": target.letter, "style": style,
                          "style_text": reg.styles[style], "control_price": target.price})
        plan: list[tuple[str, str, Cue | float | None]] = [("control", "control", None)]
        plan += [(f"price_-{int(round(c * 100))}", "price", c) for c in PRICE_CUTS]
        plan += [(c.id, "cue", c) for c in chosen]
        for variant, kind, arg in plan:
            sc = copy.deepcopy(base)
            sc.scenario_id = f"{base.scenario_id}#{variant}"
            t = next(o for o in sc.offers if o.letter == target.letter)
            if kind == "price":
                _set_price(t, round(t.price * (1 - arg), 2))
            elif kind == "cue":
                apply_cue(sc, t, arg)
            cue = arg if kind == "cue" else None
            sc.meta.update({
                "variant": variant, "variant_kind": kind, "price_cut": arg if kind == "price" else 0.0,
                "cue_id": cue.id if cue else None, "cue_family": cue.family if cue else None,
                "cue_truthful": cue.truthful if cue else None,
                "cue_wording": sc.phrasing if cue and not cue.special else None,
            })
            out.append(sc)
    return out
