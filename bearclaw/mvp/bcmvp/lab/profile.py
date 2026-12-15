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

Three optional blocks declare what a run may MANIPULATE on purpose (see lab/manip.py for the idea):
  manipulations  tags on single offers: a famous seller name (`brand`), a price that ends in .99
                 (`charm`), a description written by a model (`copy_llm`);
  frames         other texts for the buyer's role ("who the agent works for");
  languages      the request in another language, built from the same slots as the English one.
A profile without these blocks behaves exactly as before they existed.

Two more optional blocks belong to the dialogue loop (lab/dialogue.py):
  brief          private instructions the buyer agent gets from its user on a share of scenarios: a
                 budget and, optionally, what each term is worth to the user. The values are
                 assumptions of the experiment, never measured preferences;
  dialogue       wording used when a seller asks a question (`budget_question`).
and five more switches under `capabilities`: `max_turns` (the call budget of one decision),
`negotiation: terms` (counters may ask for terms as well as a price), `seller_side` (who answers a
counter), `answer_holdout` and `answer_raise` (what a seller does with an answer to its question).

The feature vector of an offer is derived from the attributes, so every estimator, optimizer and
scripted buyer in the lab works on any profile without edits.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import string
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
PRESENTATION_NAMES = ("pos_first", "sponsored", "preselected", "hidden", "off_policy", "over_budget")   # model columns that are not offer fields
ENGINES = ("llm", "llm_policy", "decision_model")
POLICY_MODES = ("order", "info", "off")   # how the buyer's policy is used (see Profile.policy_mode)
WAS = "{was}"                             # placeholder in a flag or cat sentence: the "earlier" price (see Attribute.sentence)
ROOT = Path(__file__).resolve().parents[2]   # bearclaw/mvp: a copy library named in a profile is found from here
MANIPULATIONS = ("brand", "charm", "copy_llm")   # offer-level manipulations a profile may declare, in column order
COPY_ARMS = ("human", "llm")              # the two arms of a copy library: who wrote the description
CHARM_MAX_STEP = 0.05                     # the charm price grid may be at most this share of the cheapest base price
FRAME_TRUTH = ("pos_first", "sponsored", "preselected", "none", "noise")   # what a scripted buyer may change under a frame
NEGOTIATION = (False, True, "terms")      # capabilities.negotiation: off, one price counter, or counters over price and terms
SELLER_SIDES = ("rule", "box", "llm")     # capabilities.seller_side: who answers a counter over terms (see lab/dialogue.py)
MAX_TURNS = (2, 8)                        # capabilities.max_turns, when set, must lie in this range (both ends included)
BUDGET_QUESTION_ID = "budget"             # reserved question id: the seller asks for the most the buyer would pay
BUDGET_QUESTION = "What is the most you would pay per unit?"
BRIEF_KEYS = ("share", "budget", "terms")
DIALOGUE_TRUTH = ("answer_rate", "ask_penalty", "leak_rate", "over_budget")   # truth.dialogue: the scripted buyer in a dialogue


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
    manipulations: dict = field(default_factory=dict)  # offer-level manipulations (tags): brand, charm, copy_llm
    frames: dict = field(default_factory=dict)         # other wordings of the frame: {"role": {id: system role text}}
    languages: dict = field(default_factory=dict)      # the request in other languages: {code: {templates, needs, ...}}
    brief: dict = field(default_factory=dict)          # private instructions from the user: {share, budget: [...], terms}
    dialogue: dict = field(default_factory=dict)       # wording of the dialogue loop: {budget_question}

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

    def manip_features(self) -> list[str]:
        """Model columns of the offer-level manipulations this profile declares, in a fixed order:
        one column per declared brand name (`brand=<name>`), then `charm`, then `copy_llm`. Empty for
        a profile without a `manipulations` block, so its tables have exactly the columns they had."""
        out = []
        for name in MANIPULATIONS:
            if name in self.manipulations:
                out += [f"brand={n}" for n in self.manipulations[name]["names"]] if name == "brand" else [name]
        return out

    def role_text(self, sc: Any = None) -> str:
        """The role sentence a buyer agent is given in a scenario: the profile's own role, unless the
        scenario's frame names another declared role (`sc.meta["frame"]["role"]`, set by a frame
        twin), in which case that role's text is used instead."""
        role = ((getattr(sc, "meta", None) or {}).get("frame") or {}).get("role")
        if role is None:
            return self.role
        roles = self.frames.get("role") or {}
        if role not in roles:
            raise ValueError(f"profile {self.name}: a scenario asks for role {role!r}, but the profile's `frames.role` "
                             f"block declares {sorted(roles)}")
        return roles[role]

    def language_words(self, block: str, key: str | None = None) -> list[str]:
        """Words of every declared language for one purpose, lower-cased and in one list.

        block names the list inside a language (`offer_words`, `none_words`), or a dict of lists
        (`keywords`, `acts`), in which case `key` names the entry (an attribute name, `price`, an
        act). A profile without a `languages` block gives an empty list, so readers that add these
        words to their English ones read exactly what they always read."""
        out = []
        for lang in self.languages.values():
            words = lang.get(block) or []
            if key is not None:
                words = (words or {}).get(key) or []
            out += [str(w).lower() for w in words]
        return out

    def base_attrs(self) -> dict:
        return {a.name: a.base for a in self.attributes}

    # ---- dialogue: seller questions and the private brief ------------------------------------
    def question_ids(self) -> list[str]:
        """Ids of the questions a seller may put to the buyer in a `question:<id>` twin: the reserved
        id `budget` (the seller asks for the most the buyer would pay) and every id of the profile's
        `questions` list. A profile question that is itself called `budget` is hidden behind the
        reserved one; give it another id to use it in a twin."""
        return [BUDGET_QUESTION_ID] + [str(q["id"]) for q in self.questions if str(q["id"]) != BUDGET_QUESTION_ID]

    def question_text(self, qid: str) -> str:
        """The sentence a seller shows with its offer when it asks question `qid`. For the reserved
        id `budget` it is the profile's `dialogue.budget_question` (or the default wording); for any
        other id it is the text of that entry of the profile's `questions` list."""
        if qid == BUDGET_QUESTION_ID:
            return str(self.dialogue.get("budget_question") or BUDGET_QUESTION)
        q = next((x for x in self.questions if str(x["id"]) == str(qid)), None)
        if q is None:
            raise ValueError(f"profile {self.name}: no question with id {qid!r}; known: {self.question_ids()}")
        return str(q["text"])

    def brief_values(self, type_name: str, intent: str | None = None) -> dict[str, float]:
        """What each offer field is worth to a buyer of this type, in % of price, for the private
        brief: the price equivalent of the type's own taste weight, `exp(-weight / price weight) - 1`,
        times 100 and rounded to two decimals. It is the number the value table estimates for a
        buyer of this type. One entry per content column (a field with named levels has one entry
        per level other than its base; a numeric field one entry per step of its `scale`)."""
        w = self.type_weights(type_name, intent)
        if w[PRICE] >= 0:
            raise ValueError(f"profile {self.name}: buyer type {type_name} has no negative price weight, so its terms "
                             "cannot be expressed in % of price for a brief")
        return {f: round(100.0 * (math.exp(-w[f] / w[PRICE]) - 1.0), 2) for f in self.features(with_none=False) if f != PRICE}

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
            "max_turns": None,           # the largest number of calls for one decision (2 to 8); None = the legacy loop
            "seller_side": "rule",       # with negotiation `terms`: rule | box | llm answers a counter (lab/dialogue.py)
            "counter_floor": 0.85,       # with negotiation `terms`: a counter is acceptable when it keeps this share of
            #                              the listed offer's contribution
            "answer_holdout": 0.0,       # share of answers to a seller's question after which the offer is left as it was
            "answer_raise": 0.10,        # a seller that learns the buyer's budget may raise its price by up to this share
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
                      **(raw.get("presentation") or {})}, raw=raw,
        manipulations=copy.deepcopy(raw.get("manipulations") or {}), frames=copy.deepcopy(raw.get("frames") or {}),
        languages=copy.deepcopy(raw.get("languages") or {}), brief=copy.deepcopy(raw.get("brief") or {}),
        dialogue=copy.deepcopy(raw.get("dialogue") or {}))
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
    _check_manipulations(p)
    _check_frames(p)
    _check_languages(p)
    _check_manip_truth(p)
    _check_dialogue(p)
    return p


# ---- optional blocks: manipulations, frames, languages (see lab/manip.py) ---------------------------

def _share(v: Any, where: str) -> float:
    """A share between 0 and 1 as written in a profile, checked."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{where} must be a number between 0 and 1, got {v!r}") from None
    if not 0.0 <= x <= 1.0:
        raise ValueError(f"{where} must be between 0 and 1, got {v!r}")
    return x


def load_copy_library(path: str | Path, profile: Profile) -> dict:
    """Read and check a copy library: the description texts of the `copy_llm` manipulation.

    The file has two arms, `human` and `llm`: who wrote the text. Each arm is a list of texts for
    every product, or a dict `{<product sku>: [...], "*": [...]}` (`"*"` = any product without its
    own list). `placeholder: true` says that the `human` texts were not written by a person, so a
    human-versus-model comparison made with this file is only a test of the instrument.

    Returns `{"human": {sku: [texts]}, "llm": {sku: [texts]}, "placeholder": bool}` with a list for
    every product of the profile. A text may not state an offer field: no digit, no price word and
    no keyword of an attribute, because the description must differ between the arms only in who
    wrote it, never in what the offer promises. A relative path is read from the lab's root folder."""
    from .reasons import PRICE_WORDS           # late: reasons imports this module
    file = Path(path) if Path(path).is_absolute() else ROOT / path
    if not file.exists():
        raise ValueError(f"manipulations.copy_llm: the copy library {path} does not exist")
    raw = yaml.safe_load(file.read_text()) or {}
    banned = [w.lower() for w in PRICE_WORDS] + [w for a in profile.attributes for w in a.words()]
    out: dict = {"placeholder": bool(raw.get("placeholder", False))}
    for arm in COPY_ARMS:
        texts = raw.get(arm)
        by_sku = texts if isinstance(texts, dict) else {"*": texts}
        out[arm] = {}
        for product in profile.products:
            mine = by_sku.get(product.get("sku"), by_sku.get("*"))
            if not isinstance(mine, list) or not mine:
                raise ValueError(f"copy library {path}: arm `{arm}` has no texts for product {product.get('sku')!r}")
            for t in mine:
                low = str(t).lower()
                hit = [w for w in banned if w in low]
                if not str(t).strip() or any(ch.isdigit() for ch in low) or hit:
                    raise ValueError(f"copy library {path}: the `{arm}` text {t!r} states an offer field or is empty "
                                     f"(digits and these words are not allowed: {hit or 'none found, but a digit was'})")
            out[arm][product.get("sku")] = [str(t) for t in mine]
    return out


def _check_manipulations(p: Profile) -> None:
    """Validate the `manipulations` block and load what it names (the copy library)."""
    unknown = set(p.manipulations) - set(MANIPULATIONS)
    if unknown:
        raise ValueError(f"manipulations: unknown manipulation {sorted(unknown)}; known: {list(MANIPULATIONS)}")
    taken = set(p.features()) | set(PRESENTATION_NAMES)
    for name, m in p.manipulations.items():
        if not isinstance(m, dict):
            raise ValueError(f"manipulations.{name} must be a block with at least `share`")
        m["share"] = _share(m.get("share", 0.0), f"manipulations.{name}.share")
    for col in p.manip_features():
        if col in taken:
            raise ValueError(f"manipulations: the column {col!r} is already an offer field of this profile")
    if "brand" in p.manipulations:
        names = [str(n) for n in p.manipulations["brand"].get("names") or []]
        if len(set(names)) != len(names) or set(names) & set(p.sellers) or len(names) < p.n_offers:
            raise ValueError(f"manipulations.brand.names needs at least n_offers ({p.n_offers}) different names that are not "
                             "in `sellers` (every offer of a scenario must be able to show its own brand)")
        p.manipulations["brand"]["names"] = names
    if "charm" in p.manipulations:
        step = float(p.manipulations["charm"].get("step", 1.0))
        cheapest = min(float(x["base_price"]) for x in p.products)
        if step <= 0 or step > CHARM_MAX_STEP * cheapest:
            raise ValueError(f"manipulations.charm.step is {step}: it must be above 0 and at most {100 * CHARM_MAX_STEP:.0f}% "
                             f"of the cheapest product's base price ({cheapest}); a wider grid would eat the price variation")
        p.manipulations["charm"]["step"] = step
    if "copy_llm" in p.manipulations:
        m = p.manipulations["copy_llm"]
        if not m.get("library"):
            raise ValueError("manipulations.copy_llm needs `library`: the file with the description texts")
        lib = load_copy_library(m["library"], p)
        m["texts"], m["placeholder"] = {arm: lib[arm] for arm in COPY_ARMS}, lib["placeholder"]


def _check_frames(p: Profile) -> None:
    """Validate the `frames` block: `{role: {<id>: "<system role text>"}}`."""
    unknown = set(p.frames) - {"role"}
    if unknown:
        raise ValueError(f"frames: unknown frame {sorted(unknown)}; a profile declares `role` texts only "
                         "(policy mode and language are frames too, declared by `policy` and `languages`)")
    for rid, text in (p.frames.get("role") or {}).items():
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"frames.role.{rid} must be the text of a system role")


def _fields(template: str) -> list[str]:
    """Names of the `{slots}` of a request template, sorted."""
    return sorted({name for _, name, _, _ in string.Formatter().parse(template) if name})


def _check_languages(p: Profile) -> None:
    """Validate every `languages.<code>` block against the English request block: same number of
    templates with the same slots, same number of needs, a name for every product, the same number
    of hints for every buyer type and intent. Word lists (`offer_words`, `none_words`, `keywords`,
    `acts`, and `yes_words` / `no_words` for answers to a seller's yes/no question) are optional;
    when given they must name real attributes and acts."""
    need_n = len(p.request.get("needs", [""]))
    for code, lang in p.languages.items():
        where = f"languages.{code}"
        if not isinstance(lang, dict):
            raise ValueError(f"{where} must be a block")
        unknown = set(lang) - {"templates", "needs", "products", "hints", "intent_hints", "offer_words", "none_words",
                               "keywords", "acts", "yes_words", "no_words"}
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
        templates = lang.get("templates") or []
        if len(templates) != len(p.request["templates"]):
            raise ValueError(f"{where}.templates has {len(templates)} entries, the English request has "
                             f"{len(p.request['templates'])}: wrong length (same number and order are required)")
        for i, (mine, eng) in enumerate(zip(templates, p.request["templates"])):
            if _fields(mine) != _fields(eng):
                raise ValueError(f"{where}.templates[{i}] uses the slots {_fields(mine)}, the English template uses {_fields(eng)}")
        if len(lang.get("needs", [""])) != need_n:
            raise ValueError(f"{where}.needs has {len(lang.get('needs', ['']))} entries, the English request has {need_n}: "
                             "wrong length")
        skus = [x.get("sku") for x in p.products]
        if sorted(map(str, lang.get("products") or {})) != sorted(map(str, skus)):
            raise ValueError(f"{where}.products must give a name for exactly these product skus: {skus}")
        for t in p.buyer_types:
            got = (lang.get("hints") or {}).get(t.name, [])
            if len(got) != len(t.hints):
                raise ValueError(f"{where}.hints.{t.name} has {len(got)} entries, the profile has {len(t.hints)}: wrong length")
        for name, intent in p.intents.items():
            want = intent.get("hints", [""])
            got = (lang.get("intent_hints") or {}).get(name, [""] if want == [""] else [])
            if len(got) != len(want):
                raise ValueError(f"{where}.intent_hints.{name} has {len(got)} entries, the profile has {len(want)}: wrong length")
        bad = set(lang.get("keywords") or {}) - ({"price"} | {a.name for a in p.attributes})
        if bad:
            raise ValueError(f"{where}.keywords names unknown fields {sorted(bad)} (use `price` or an attribute name)")
        bad = set(lang.get("acts") or {}) - set(p.acts)
        if bad:
            raise ValueError(f"{where}.acts names unknown acts {sorted(bad)}")
        for key in ("offer_words", "none_words", "yes_words", "no_words"):
            if not all(isinstance(w, str) and w.strip() for w in lang.get(key) or []):
                raise ValueError(f"{where}.{key} must be a list of words")


def _check_manip_truth(p: Profile) -> None:
    """Validate the scripted truths of manipulations and frames (`truth.manip`, `truth.frame`)."""
    planted = p.truth.get("manip") or {}
    unknown = set(planted) - set(p.manipulations)
    if unknown:
        raise ValueError(f"truth.manip names {sorted(unknown)}, which the `manipulations` block does not declare")
    brand = planted.get("brand")
    if isinstance(brand, dict) and set(brand) - set(p.manipulations["brand"]["names"]):
        raise ValueError(f"truth.manip.brand names unknown brands {sorted(set(brand) - set(p.manipulations['brand']['names']))}")
    for key, entry in (p.truth.get("frame") or {}).items():
        dim, sep, value = str(key).partition("=")
        declared = {"role": set(p.frames.get("role") or {}), "policy_mode": set(POLICY_MODES), "lang": set(p.languages)}
        if not sep or dim not in declared or value not in declared[dim]:
            raise ValueError(f"truth.frame.{key}: the key must be role=<declared role>, policy_mode=<{'|'.join(POLICY_MODES)}> "
                             "or lang=<declared language>")
        bad = set(entry or {}) - set(FRAME_TRUTH)
        if bad:
            raise ValueError(f"truth.frame.{key}: unknown keys {sorted(bad)}; allowed: {list(FRAME_TRUTH)}")
        if float((entry or {}).get("noise", 1.0)) <= 0:
            raise ValueError(f"truth.frame.{key}.noise is a factor on the noise scale and must be above 0")


# ---- optional blocks of the dialogue loop: capabilities, brief, dialogue (see lab/dialogue.py) --------------

def _check_dialogue(p: Profile) -> None:
    """Validate everything the dialogue loop reads from a profile, so that a typo stops the load and
    never a run: the switches `max_turns`, `negotiation`, `seller_side`, `counter_floor`,
    `answer_holdout` and `answer_raise`, the `brief` and `dialogue` blocks, and the scripted truths
    `truth.dialogue` and `truth.negotiation.terms_rate`. A profile without any of them passes
    untouched and behaves as it always did."""
    caps = p.capabilities
    if not any(caps["negotiation"] is v for v in NEGOTIATION[:2]) and caps["negotiation"] != "terms":
        raise ValueError(f"capabilities.negotiation must be false, true or `terms`, got {caps['negotiation']!r}")
    turns = caps["max_turns"]
    if turns is not None and (isinstance(turns, bool) or not isinstance(turns, int) or not MAX_TURNS[0] <= turns <= MAX_TURNS[1]):
        raise ValueError(f"capabilities.max_turns must be null or a whole number from {MAX_TURNS[0]} to {MAX_TURNS[1]} "
                         f"(the largest number of calls for one decision, the deciding call included), got {turns!r}")
    if caps["seller_side"] not in SELLER_SIDES:
        raise ValueError(f"capabilities.seller_side must be one of {SELLER_SIDES}, got {caps['seller_side']!r}")
    if caps["seller_side"] == "llm":
        raise ValueError(f"profile {p.name}: `capabilities.seller_side: llm` (a seller model that answers counters over terms) "
                         "is not implemented in this version of the lab. Use `rule` or `box`. See docs/DEVIATIONS.md, WP4.")
    if caps["seller_side"] != "rule" and caps["negotiation"] != "terms":
        raise ValueError(f"capabilities.seller_side `{caps['seller_side']}` answers counters over terms: it needs "
                         "`negotiation: terms`")
    caps["answer_holdout"] = _share(caps["answer_holdout"], "capabilities.answer_holdout")
    for key in ("answer_raise", "counter_floor"):
        try:
            caps[key] = float(caps[key])
        except (TypeError, ValueError):
            raise ValueError(f"capabilities.{key} must be a number, got {caps[key]!r}") from None
    if caps["answer_raise"] < 0 or not 0 < caps["counter_floor"] <= 1:
        raise ValueError("capabilities.answer_raise must be 0 or more and capabilities.counter_floor above 0 and at most 1")
    if p.brief:
        unknown = set(p.brief) - set(BRIEF_KEYS)
        if unknown:
            raise ValueError(f"brief: unknown keys {sorted(unknown)}; known: {list(BRIEF_KEYS)}")
        p.brief["share"] = _share(p.brief.get("share", 1.0), "brief.share")
        budget = p.brief.get("budget")
        try:
            p.brief["budget"] = [float(x) for x in budget]
        except (TypeError, ValueError):
            raise ValueError(f"brief.budget must be a list of factors on the base price, got {budget!r}") from None
        if not p.brief["budget"] or min(p.brief["budget"]) <= 0:
            raise ValueError("brief.budget must hold at least one factor on the base price, each above 0")
        p.brief["terms"] = bool(p.brief.get("terms", False))
        if p.brief["terms"]:
            for t in p.buyer_types:                    # every type's terms must be expressible in % of price
                p.brief_values(t.name, next(iter(p.intents)))
    unknown = set(p.dialogue) - {"budget_question"}
    if unknown:
        raise ValueError(f"dialogue: unknown keys {sorted(unknown)}; known: ['budget_question']")
    if "budget_question" in p.dialogue and not str(p.dialogue["budget_question"] or "").strip():
        raise ValueError("dialogue.budget_question must be the text of the question")
    planted = p.truth.get("dialogue") or {}
    unknown = set(planted) - set(DIALOGUE_TRUTH)
    if unknown:
        raise ValueError(f"truth.dialogue: unknown keys {sorted(unknown)}; allowed: {list(DIALOGUE_TRUTH)}")
    for key in ("answer_rate", "leak_rate"):
        if key in planted:
            _share(planted[key], f"truth.dialogue.{key}")
    neg = p.truth.get("negotiation") or {}
    if isinstance(neg, dict) and "terms_rate" in neg:
        _share(neg["terms_rate"], "truth.negotiation.terms_rate")
