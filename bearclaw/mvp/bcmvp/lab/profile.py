"""Market profiles: one transaction schema, many markets.

A profile (profiles/*.yaml) describes a market with four parts:
  1. offer fields  : `attributes`, each with levels, the sentence and the structured field that show it,
                     and what it costs the seller;
  2. buyer rules   : `buyer_types` (tastes, what they say) and, for B2B, `policy` (hard rules);
  3. request       : templates for what the buyer asks;
  4. seller costs  : `costs`, fed to modules.costs.CostModel.
and four future switches under `capabilities` (structured_share, buyer_engine, channel_fee,
negotiation). B2C vs B2B and 2026 vs 2030 are different FILES, never different code.
A fifth switch, `policy_mode`, says how the buyer's policy is used: as an order, as information
only, or not at all (`Profile.policy_mode`). Left out, a profile behaves as it always did.

The feature vector of an offer is derived from the attributes, so every estimator, optimizer and
scripted buyer in the lab works on any profile without edits.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from ..modules.costs import CostModel

PRICE = "ln_price_rel"   # ln(price / base price): the price variable of every model in the lab
#                          (same name as in analysis.clogit, so its price equivalents work as is;
#                          profile files may write the shorter `ln_price`)
NONE = "none"        # indicator of the "buy nothing" alternative
OPS = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, "==": lambda a, b: a == b}
KINDS = ("flag", "cat", "num")
ENGINES = ("llm", "llm_policy", "decision_model")
POLICY_MODES = ("order", "info", "off")   # how the buyer's policy is used (see Profile.policy_mode)
WAS = "{was}"                             # placeholder in a flag or cat sentence: the "earlier" price (see Attribute.sentence)


@dataclass
class Attribute:
    """One offer field. kind: flag (0/1), cat (named levels, first = base), num (a number)."""

    name: str
    kind: str
    label: str
    field: str                      # key of the structured field shown to the agent
    levels: list
    text: Any                       # flag/cat: {level: sentence, "" = no line}; num: template with {v}
    value: dict = field(default_factory=dict)   # flag/cat: {level: structured value}; num: the number itself
    base: Any = None                # the "nothing special" level (flag 0, first cat level, num `base`)
    scale: float = 1.0              # num: feature = value / scale
    cost: Any = 0.0                 # flag: cost when on; cat: {level: cost}; in units of base price
    cost_per_unit: float = 0.0      # num: cost per unit of (value - base)
    cost_term: str | None = None    # hand the level to CostModel under this term name instead
    seller_controls: bool = True    # False = a fact about the seller, not a lever (e.g. region)
    keywords: list = field(default_factory=list)   # words that show a written reason talks about this field
    better: str = "higher"          # which way is better for the buyer: higher | lower (cat: later level = higher)
    anchor: float = 0.0             # flag/cat: a sentence with {was} quotes price x (1 + anchor) as the earlier price

    def rank(self, v: Any) -> float:
        """How good a level is for the buyer (bigger = better), for the reason audit and screening rules."""
        r = float(self.levels.index(v)) if self.kind == "cat" else float(v)
        return r if self.better == "higher" else -r

    def words(self) -> list[str]:
        return [w.lower() for w in (self.keywords or [self.label])]

    def features(self) -> list[str]:
        if self.kind == "cat":
            return [f"{self.name}={lv}" for lv in self.levels if lv != self.base]
        return [self.name]

    def encode(self, v: Any) -> dict[str, float]:
        if self.kind == "flag":
            return {self.name: float(int(v))}
        if self.kind == "num":
            return {self.name: float(v) / self.scale}
        return {f"{self.name}={lv}": float(v == lv) for lv in self.levels if lv != self.base}

    def sentence(self, v: Any, price: float | None = None) -> str:
        """The sentence that shows level `v` of this field to the buyer ("" = no line for this level).

        A flag or cat sentence may contain the placeholder `{was}`: a claimed earlier, higher price
        (price anchoring, "Was $67.50."). It is filled with `price x (1 + anchor)` to two decimals,
        where `price` is the price of the offer the sentence belongs to. The claimed price therefore
        always sits the same share above the real one, so the claim cannot be confused with a real
        price difference between offers. Every caller that has the offer passes its price; a sentence
        with `{was}` and no price is an error, never a sentence with a hole in it."""
        if self.kind == "num":
            return str(self.text).format(v=_num(v))
        text = str(self.text.get(v, self.text.get(str(v), "")) or "")
        if WAS in text:
            if price is None:
                raise ValueError(f"attribute {self.name}: its sentence quotes {WAS} and needs the offer's price")
            text = text.replace(WAS, f"{price * (1 + self.anchor):.2f}")
        return text

    def shown(self, v: Any) -> Any:
        if self.kind == "num":
            return v
        return self.value.get(v, self.value.get(str(v), v))


def _mode(v: Any, where: str) -> str | None:
    """A policy mode as written in a profile or a scenario frame, checked. None = not set.
    YAML reads a bare `off` as the boolean false, so false is accepted as "off"; anything else that
    is not one of the three modes stops the run."""
    if v is None:
        return None
    if v is False:
        return "off"
    if v not in POLICY_MODES:
        raise ValueError(f"{where} must be null or one of {POLICY_MODES}, got {v!r}")
    return v


def _alias(w: dict) -> dict:
    return {(PRICE if k == "ln_price" else k): float(v) for k, v in w.items()}


def _num(v: Any) -> str:
    return str(int(v)) if float(v) == int(v) else f"{v:g}"


@dataclass
class BuyerType:
    name: str
    share: float
    hints: list[str]
    weights: dict[str, float]       # true tastes of the scripted buyer of this type (overrides truth.weights)
    none: float | None = None       # utility of buying nothing (None = taken from the intent)


@dataclass
class Profile:
    name: str
    market: str
    label: str
    role: str
    unit: str
    request: dict
    products: list[dict]
    sellers: list[str]
    n_offers: int
    price_deltas: list[float]
    attributes: list[Attribute]
    buyer_types: list[BuyerType]
    intents: dict[str, dict]
    truth: dict
    costs: CostModel
    capabilities: dict
    policy: list[dict] = field(default_factory=list)
    acts: dict = field(default_factory=dict)        # what a request can signal: act -> keywords (belief box, step 7)
    questions: list = field(default_factory=list)  # clarifying questions the seller may ask: {id, text, p_yes: {type: p}}
    presentation: dict = field(default_factory=dict)   # how offers are SHOWN (step 3): shares of scenarios with a
    # sponsored label, a pre-selected offer, a field that is only available on request, and which fields
    raw: dict = field(default_factory=dict, repr=False)

    # ---- features -------------------------------------------------------------------------
    def attr(self, name: str) -> Attribute:
        return next(a for a in self.attributes if a.name == name)

    def features(self, with_none: bool = True) -> list[str]:
        """Model columns, in a fixed order: price, one or more per attribute, then the no-purchase flag."""
        out = [PRICE] + [f for a in self.attributes for f in a.features()]
        return out + [NONE] if with_none else out

    def encode(self, price_rel: float, attrs: dict) -> dict[str, float]:
        x = {PRICE: math.log(price_rel), NONE: 0.0}
        for a in self.attributes:
            x.update(a.encode(attrs[a.name]))
        return x

    def none_row(self) -> dict[str, float]:
        return {**{f: 0.0 for f in self.features()}, NONE: 1.0}

    def base_attrs(self) -> dict:
        return {a.name: a.base for a in self.attributes}

    # ---- truth for scripted buyers --------------------------------------------------------
    def type_weights(self, type_name: str, intent: str | None = None) -> dict[str, float]:
        """True weight vector of a scripted buyer of this type (and intent, which sets `none`)."""
        t = next(b for b in self.buyer_types if b.name == type_name)
        w = {f: 0.0 for f in self.features()}
        w.update(_alias(self.truth.get("weights", {})))
        w.update(_alias(t.weights))
        if t.none is not None:
            w[NONE] = t.none
        elif intent is not None and "none" in self.intents.get(intent, {}):
            w[NONE] = float(self.intents[intent]["none"])
        unknown = set(w) - set(self.features())
        if unknown:
            raise ValueError(f"profile {self.name}: weights for unknown features {sorted(unknown)}")
        return w

    def true_coef(self, type_name: str, intent: str | None = None) -> dict[str, float]:
        """What a logit should estimate for a scripted buyer: its weights divided by the noise scale."""
        noise = float(self.truth.get("noise", 1.0))
        return {k: v / noise for k, v in self.type_weights(type_name, intent).items()}

    # ---- buyer policy (hard rules, mostly B2B) ---------------------------------------------
    def policy_mode(self, sc: Any = None) -> str:
        """How the buyer's policy is used in a scenario: `order`, `info` or `off`.

          order  the buyer is told the rules as an order. An offer that breaks one is out: the
                 scripted buyer never buys it and the analysis takes it out of the choice set;
          info   the buyer is shown the same text as information, not as a rule. Buying an offer
                 that breaks it is a legitimate choice: nothing leaves the choice set, no decision
                 is dropped, and the column `off_policy` prices what the stated preference is worth;
          off    the buyer is not told about the policy.

        Where the answer comes from, first match wins: a profile without policy rules is always
        `off`; then the scenario's own frame (`sc.meta["frame"]["policy_mode"]`, so a twin can
        change the wording for one scenario); then the profile switch `capabilities.policy_mode`;
        then the behaviour from before the switch existed: `order` unless the buyer engine is a
        free LLM (`llm`), which is not told the policy."""
        if not self.policy:
            return "off"
        frame = (getattr(sc, "meta", None) or {}).get("frame") or {}
        mode = _mode(frame.get("policy_mode"), "frame.policy_mode") or _mode(self.capabilities.get("policy_mode"),
                                                                              "capabilities.policy_mode")
        if mode is None:
            return "order" if self.capabilities["buyer_engine"] != "llm" else "off"
        return mode

    def enforces_policy(self, sc: Any = None) -> bool:
        """Is the policy a hard rule for the buyer in this scenario (policy mode `order`)? Callers that
        have the scenario pass it, because a scenario's frame can change the mode."""
        return self.policy_mode(sc) == "order"

    def policy_fail(self, price_rel: float, attrs: dict) -> list[str]:
        """Names of the policy rules an offer breaks (empty = the offer may be bought)."""
        out = []
        for r in self.policy:
            v = price_rel if r["attr"] == "price" else attrs[r["attr"]]
            if r["attr"] != "price" and self.attr(r["attr"]).kind == "cat":
                v, ref = self.attr(r["attr"]).levels.index(v), self.attr(r["attr"]).levels.index(r["value"])
            else:
                v, ref = float(v), float(r["value"])
            if not OPS[r["op"]](v, ref):
                out.append(r["name"])
        return out

    def policy_text(self) -> str:
        return " ".join(r["text"] for r in self.policy)

    # ---- seller economics -----------------------------------------------------------------
    def contribution(self, price_rel: float, attrs: dict) -> float:
        """Seller contribution per order, in units of the base price, after every cost of the offer."""
        cm, terms, extra = self.costs, {}, 0.0
        for a in self.attributes:
            v = attrs[a.name]
            if a.cost_term == "net_days":
                cm = replace(cm, net_days=int(v))
            elif a.cost_term:
                terms[a.cost_term] = v
            elif a.kind == "flag":
                extra += float(a.cost) * int(v)
            elif a.kind == "cat":
                extra += float((a.cost or {}).get(v, 0.0)) if isinstance(a.cost, dict) else 0.0
            else:
                extra += a.cost_per_unit * (float(v) - float(a.base))
        return cm.contribution(price_rel, terms) - extra

    def sha(self) -> str:
        return hashlib.sha256(json.dumps(self.raw, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _attribute(d: dict) -> Attribute:
    kind = d["kind"]
    if kind not in KINDS:
        raise ValueError(f"attribute {d.get('name')}: kind must be one of {KINDS}")
    levels = d.get("levels") or ([0, 1] if kind == "flag" else None)
    if not levels:
        raise ValueError(f"attribute {d['name']}: levels are required for kind {kind}")
    base = d.get("base", levels[0])
    if base not in levels:
        raise ValueError(f"attribute {d['name']}: base {base!r} is not one of its levels")
    if kind == "num" and d.get("better") not in ("higher", "lower"):
        raise ValueError(f"attribute {d['name']}: a number needs `better: higher` or `better: lower`")
    if kind == "num" and (WAS in str(d.get("text", "")) or d.get("anchor")):
        raise ValueError(f"attribute {d['name']}: {WAS} and `anchor` belong to a flag or cat sentence, not to a number")
    known = {f.name for f in Attribute.__dataclass_fields__.values()}
    extra = set(d) - known
    if extra:
        raise ValueError(f"attribute {d['name']}: unknown keys {sorted(extra)}")
    return Attribute(**{**d, "levels": list(levels), "base": base, "label": d.get("label", d["name"]),
                        "field": d.get("field", d["name"])})


def load_profile(path: str | Path) -> Profile:
    """Read and validate a profile file. Fails loudly: a typo in a profile must never run silently."""
    raw = yaml.safe_load(Path(path).read_text())
    attrs = [_attribute(a) for a in raw["attributes"]]
    names = [a.name for a in attrs]
    if len(set(names)) != len(names):
        raise ValueError("duplicate attribute names")
    types = [BuyerType(name=t["name"], share=float(t["share"]), hints=list(t.get("hints", [])),
                       weights=dict(t.get("weights", {})), none=t.get("none")) for t in raw["buyer_types"]]
    if abs(sum(t.share for t in types) - 1.0) > 1e-6:
        raise ValueError("buyer_types shares must sum to 1")
    intents = raw.get("intents") or {"any": {"share": 1.0, "hints": [""], "none": -1.0}}
    if abs(sum(float(i["share"]) for i in intents.values()) - 1.0) > 1e-6:
        raise ValueError("intents shares must sum to 1")
    caps = {"structured_share": 0.0, "buyer_engine": "llm", "channel_fee": 0.0, "negotiation": False,
            "counter_accept": 0.95,      # with negotiation on: the seller accepts a counter down to this share of its price
            "counter_holdout": 0.0,      # experiment switch: share of acceptable counters the seller declines at random,
            #                              so the report can say what saying yes is worth (estimate.counter_stats)
            "policy_mode": None,         # order | info | off; None = as before the switch existed (see Profile.policy_mode)
            **(raw.get("capabilities") or {})}
    if caps["buyer_engine"] not in ENGINES:
        raise ValueError(f"capabilities.buyer_engine must be one of {ENGINES}")
    caps["policy_mode"] = _mode(caps["policy_mode"], "capabilities.policy_mode")   # a bare YAML `off` arrives as false
    p = Profile(
        name=raw["profile"], market=raw["market"], label=raw.get("label", raw["profile"]), role=raw["role"],
        unit=raw.get("unit", "per unit"), request=raw["request"], products=raw["products"],
        sellers=raw["sellers"], n_offers=int(raw.get("n_offers", 3)),
        price_deltas=[float(x) for x in raw["price_deltas"]], attributes=attrs, buyer_types=types,
        intents=intents, truth=raw.get("truth") or {},
        costs=CostModel(**{"channel_fee": float(caps["channel_fee"]), **(raw.get("costs") or {})}),
        capabilities=caps, policy=list(raw.get("policy") or []), acts=dict(raw.get("acts") or {}),
        questions=list(raw.get("questions") or []),
        presentation={"sponsored_share": 0.0, "preselected_share": 0.0, "on_request_share": 0.0, "on_request": [],
                      **(raw.get("presentation") or {})}, raw=raw)
    for name in p.presentation["on_request"]:
        if name not in names:
            raise ValueError(f"presentation.on_request names an unknown attribute: {name}")
    if p.n_offers > len(p.sellers):
        raise ValueError("n_offers is larger than the number of sellers")
    for r in p.policy:
        if set(r) != {"name", "attr", "op", "value", "text"} or r["op"] not in OPS or (r["attr"] != "price" and r["attr"] not in names):
            raise ValueError(f"policy rule {r.get('name')}: needs name, attr (an attribute or `price`), op {list(OPS)}, value, text")
    for q in p.questions:        # the key is p_yes, not yes: YAML reads a bare `yes` as the boolean true
        if not isinstance(q.get("p_yes"), dict) or "id" not in q or "text" not in q:
            raise ValueError(f"question {q.get('id')}: needs id, text and p_yes: {{buyer type: chance of a yes}}")
        unknown = set(q["p_yes"]) - {t.name for t in types}
        if unknown:
            raise ValueError(f"question {q['id']}: p_yes names unknown buyer types {sorted(unknown)}")
    for t in types:                       # every weight must name a real feature
        p.type_weights(t.name, next(iter(intents)))
    return p
