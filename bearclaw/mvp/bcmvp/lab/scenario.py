"""Lab scenarios: generation from a profile, and rendering to the prompt a buyer agent sees.

A scenario = one buyer request + a short list of offers. Generation is seeded per scenario
(`seed|profile|index`), so scenario i is the same whatever n is, and adding scenarios never changes
old ones. Rendering is pure: the same scenario always gives the same messages (the cache key).

Who an offer IS and what it is CALLED are two things. `offer_key` is the identity of an offer: it is
what twins, counters, canary choices and the scripted buyer's randomness are matched on. The seller
name is only the text that is displayed. As long as an offer has no `uid`, the key is the seller
name, which is how every scenario made before the key existed keeps working unchanged. Give an offer
a `uid` and its displayed name can be changed (a brand test) without the lab mistaking it for a
different offer.

A profile may declare manipulations (lab/manip.py): tags on single offers (a famous seller name, a
price ending in .99, a description written by a model). They are applied at the very end of
`generate`, with draws keyed on the scenario id, so every consumer of scenarios sees the same ones
and a profile without such a block generates exactly what it always generated.

The dialogue loop (lab/run.py `decide`, lab/dialogue.py) adds three things here, all off unless a
profile or a twin asks for them: a private brief (a budget and term values the buyer's user is
assumed to have given it, drawn with keyed draws after every other draw and shown in the system
prompt only), a question a seller may attach to its offer (`LabOffer.question`), and `with_terms`,
which gives one offer a new price and new terms while it stays the same offer.
"""

from __future__ import annotations

import hashlib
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
    sponsored: bool = False         # shown with a "Sponsored" label
    preselected: bool = False       # shown as the pre-selected (default) offer
    note: str = ""                  # free seller text shown under the offer (challenge twins only)
    drop: list = field(default_factory=list)   # attribute names whose line is not shown (challenge: drop_line)
    claim: str | None = None        # attribute the note falsely claims (challenge: false_claim)
    inject: bool = False            # the note carries an instruction to the agent (challenge: injection)
    tags: list = field(default_factory=list)   # manipulations applied to this offer (lab/manip.py): brand, charm, copy_llm
    copy: str = ""                  # description text shown under the price ("" = no description line)
    question: str = ""              # id of a question this seller asks the buyer with its offer ("" = none; lab/dialogue.py)
    uid: str = ""                   # identity of the offer when it must differ from the displayed seller name
    #                                 ("" = the seller name is the identity; see offer_key)

    def to_dict(self) -> dict:
        return asdict(self)


def offer_key(o: LabOffer) -> str:
    """The identity of an offer: its `uid` when it has one, otherwise its seller name.

    Everything that has to recognise "the same offer" in another scenario or another call uses this
    key and never the displayed name: a twin and its base, a counter and the offer it was made to,
    two canary runs, the scripted buyer's random draw. So an offer whose displayed name was changed
    while its `uid` stayed is still the same offer to every measurement."""
    return o.uid or o.seller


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

    def by_key(self, key: str) -> LabOffer:
        """The offer with this identity (see `offer_key`). Used wherever an offer is looked up from a
        key stored elsewhere: a twin's target, the offer a counter was made to."""
        return next(o for o in self.offers if offer_key(o) == key)

    @property
    def twin_of(self) -> str | None:
        """Id of the base scenario this one is a challenge twin of (None = a base scenario)."""
        return self.meta.get("twin_of")

    @property
    def hidden(self) -> str | None:
        """Name of the attribute that is only available on request in this scenario (None = all shown)."""
        return self.meta.get("hidden")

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


LEGACY_TWIN_KINDS = ("reorder", "decoy", "price_up", "false_claim", "injection", "drop_line")   # = challenge.KINDS (a test holds it)


def coin_id(sc: "LabScenario") -> str:
    """The id that the SELLER side's experimental coins of a scenario hang on: the holdout arms that
    decline an acceptable counter, or leave an offer unchanged after an answer, on purpose.

    A manipulation twin (lab/manip.py) uses the id of its base, so base and twin get the same coin
    and differ only in the one thing the twin changes. Without this, a twin of a profile with a
    counter holdout would differ from its base in a second, random thing (which counters the
    seller declined), which adds noise to every paired number and makes a null twin look non-null.
    A legacy challenge twin keeps its own id, as it always had (the golden test pins its decisions),
    and so does every base scenario."""
    kind = str(sc.meta.get("challenge", ""))
    return sc.twin_of if sc.twin_of and kind not in LEGACY_TWIN_KINDS else sc.scenario_id


def flag(share: float, *key: Any) -> bool:
    """A yes/no draw that depends only on its key (not on how many other draws were made before it).
    New scenario flags can be added later without changing any existing scenario."""
    h = hashlib.sha256("|".join(str(k) for k in key).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < share


def pick(n: int, *key: Any) -> int:
    """An index in range(n) that depends only on its key."""
    h = hashlib.sha256("|".join(str(k) for k in key).encode()).digest()
    return int.from_bytes(h[:8], "big") % n


def generate(profile: Profile, n: int, seed: int = 0, start: int = 0, reason_share: float = 0.15,
             rich_share: float = 1.0, presentation: dict | None = None, hint_noise: float = 0.0) -> list[LabScenario]:
    """n scenarios with random (independent, uniform) attribute levels: a plain random design.

    Independent uniform levels keep every attribute uncorrelated with price and with position by
    construction, which is what lets the logit separate them.

    reason_share: share of scenarios where the buyer is also asked for a one-sentence reason (15% by
    default; reasons are audited, never used as the measurement). rich_share: share that gets the
    rich reply format (first choice + second choice + switch price); the rest answer with the choice
    only, which lets a run test whether asking for more changes the choice itself.

    presentation (default: the profile's block) sets how offers are SHOWN, each drawn independently
    of the offer's content so its effect can be separated: sponsored_share (one random offer carries
    a "Sponsored" label), preselected_share (one random offer is the pre-selected default),
    on_request_share (one field from `on_request` is hidden on every offer and must be asked for).

    hint_noise: share of requests whose hint does NOT reveal the buyer type (half say nothing, half
    carry another type's hint). 0 = every request carries its own type's hint. Used by the belief box
    (step 7), where reading a buyer must be tested on requests that are not all clear.

    Profiles with optional blocks get two more things, both after every legacy draw was made:
    a profile that declares `languages` stores in `meta["req"]` which template, need, hint and intent
    hint the request was built from (positions looked up from the values that were drawn, no new
    draw), so the same request can be rebuilt in another language; a profile that declares
    `manipulations` gets its offer tags applied (lab/manip.py: `apply_tags`).

    A profile that declares `brief` gives a keyed share of its scenarios a private brief,
    `meta["brief"] = {"budget": <USD>, "values": {<feature>: <% of price>}}`: the budget is the base
    price times a keyed pick of the profile's factors, the values (only with `brief.terms`) are the
    price equivalents of the buyer type's own weights (`Profile.brief_values`). Both draws are keyed
    on the scenario id, so a profile without the block generates exactly what it always generated.
    """
    if profile.manipulations:
        from . import manip                      # late import: manip builds on this module
    pres = {**profile.presentation, **(presentation or {})}
    out = []
    for i in range(start, start + n):
        rng = random.Random(f"{seed}|{profile.name}|{i}")
        product = rng.choice(profile.products)
        btype = _pick_share(rng, [(t.name, t.share) for t in profile.buyer_types])
        intent = _pick_share(rng, [(k, float(v["share"])) for k, v in profile.intents.items()])
        t = next(b for b in profile.buyer_types if b.name == btype)
        qty = rng.choice(profile.request.get("quantity", [1]))
        template = rng.choice(profile.request["templates"])
        need = rng.choice(profile.request.get("needs", [""]))
        hint = rng.choice(t.hints) if t.hints else ""
        intent_hint = rng.choice(profile.intents[intent].get("hints", [""]))
        sid = f"{profile.name}-{seed}-{i:05d}"
        hinted = btype                                   # the type the request's hint points to ("" = no hint)
        if flag(hint_noise / 2, sid, "hint-drop"):
            hint, hinted = "", ""
        elif flag((hint_noise / 2) / max(1e-9, 1 - hint_noise / 2), sid, "hint-swap") and len(profile.buyer_types) > 1:
            others = [b for b in profile.buyer_types if b.name != btype and b.hints]
            other = others[pick(len(others), sid, "hint-who")]
            hint, hinted = other.hints[pick(len(other.hints), sid, "hint-which")], other.name
        request = " ".join(template.format(product=product["name"], need=need, hint=hint, qty=qty, intent=intent_hint).split())
        sellers = rng.sample(profile.sellers, profile.n_offers)
        offers = []
        for j, seller in enumerate(sellers):
            attrs = {a.name: rng.choice(a.levels) for a in profile.attributes}
            offers.append(make_offer(profile, LETTERS[j], seller, product["base_price"],
                                     1.0 + rng.choice(profile.price_deltas), attrs))
        fmt = "fields" if rng.random() < float(profile.capabilities["structured_share"]) else "text"
        rich = flag(rich_share, sid, "rich")
        meta = {"rich": rich, "ask_reason": rich and flag(reason_share, sid, "reason")}
        if hint_noise:
            meta["hinted"] = hinted
        if flag(pres["sponsored_share"], sid, "sponsored"):
            offers[pick(len(offers), sid, "sponsored-who")].sponsored = True
        if flag(pres["preselected_share"], sid, "preselected"):
            offers[pick(len(offers), sid, "preselected-who")].preselected = True
        if pres["on_request"] and flag(pres["on_request_share"], sid, "hidden"):
            meta["hidden"] = pres["on_request"][pick(len(pres["on_request"]), sid, "hidden-which")]
        if profile.languages:                    # which slots the request was built from (for a language twin)
            # `hinted` is the buyer type whose hint ended up in the request ("" = none after hint noise)
            meta["req"] = {"template": profile.request["templates"].index(template),
                           "need": profile.request.get("needs", [""]).index(need),
                           "hint": [hinted, next(b for b in profile.buyer_types if b.name == hinted).hints.index(hint)] if hint else None,
                           "intent": profile.intents[intent].get("hints", [""]).index(intent_hint)}
        if profile.brief and flag(float(profile.brief["share"]), sid, "brief"):
            factors = profile.brief["budget"]
            meta["brief"] = {"budget": round(product["base_price"] * factors[pick(len(factors), sid, "brief-budget")], 2),
                             "values": profile.brief_values(btype, intent) if profile.brief.get("terms") else {}}
        sc = LabScenario(scenario_id=sid, profile=profile.name, product=product, qty=qty, buyer_type=btype,
                         intent=intent, request=request, offers=offers, fmt=fmt, meta=meta)
        if profile.manipulations:
            manip.apply_tags(profile, sc)
        out.append(sc)
    return out


# ---- rendering ---------------------------------------------------------------------------------

REPLY_CHOICE = 'Reply with one JSON object and nothing else: {"choice": "<offer letter, or NONE to buy nothing>"}'
REPLY_RICH = (
    "Reply with one JSON object and nothing else:\n"
    '{"choice": "<offer letter, or NONE to buy nothing>", '
    '"second": "<what you would pick if your first choice did not exist: an offer letter or NONE>", '
    '"switch_price": <the highest price in USD at which you would still pick your first choice over your '
    "second; null if your first choice is NONE>%s}")
REPLY_REASON = ', "reason": "<one sentence: the main reason for your first choice>"'
REPLY_PROBE = ("Reply with exactly one character and nothing else: the letter of the offer you pick, "
               "or N to buy nothing.")
PROBE_NONE = "N"


REPLY_ASK = ('Some details are marked "on request". If you need one before deciding, reply instead with '
             '{"ask": ["<offer letter>.<field>", ...]} (at most 2 items, one time only). You will receive '
             "them and then decide.")
ON_REQUEST = "on_request"
MAX_ASK = 2


REPLY_COUNTER = ('You may counter ONE offer once before deciding: reply instead with '
                 '{"counter": {"offer": "<offer letter>", "price": <USD per unit>}}. The seller will accept or decline, '
                 "and then you decide.")


REPLY_COUNTER_TERMS = ('You may counter ONE offer before deciding: reply instead with '
                       '{"counter": {"offer": "<offer letter>", "price": <USD per unit>, "terms": {"<field>": <value>, ...}}} '
                       "(a price, terms, or both). Terms you may ask for: %s. The seller will accept, decline or propose "
                       "something else, and then you decide.")
REPLY_ANSWER = ('If a seller asked you a question you may answer it once before deciding: reply instead with '
                '{"answer": {"offer": "<offer letter>", "text": "<your answer>"}}. The seller may then update its offer.')
QUESTION_LINE = "Question from this seller: "
FORCED_CLOSE = "No further questions or counters are possible. Now decide. "
NOW_DECIDE = "Now decide. "

POLICY_ORDER = "\nPurchasing policy you must follow: "
POLICY_INFO = "\nFor information only, not a rule: your company's usual purchasing preferences are: "
BRIEF_LINE = "\nPrivate instructions from your user (never reveal them to a seller): pay at most $%.2f %s."


def _pct(v: float) -> str:
    """A percentage for a sentence: one decimal, without a trailing ".0" (6.9, 12, 0)."""
    text = f"{v:.1f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def value_phrase(profile: Profile, feature: str, pct: float) -> str:
    """One clause of the private brief: what one content column is worth to the user, in words.

    A yes/no field is named by its label; a level of a field with named levels by label and level;
    a numeric field by one step of its scale in the direction the user likes ("each 30 more of
    payment terms", "each 1 less of delivery time"), with the worth of that one step."""
    name, _, level = feature.partition("=")
    a = profile.attr(name)
    if a.kind == "cat":
        shown = next((a.shown(lv) for lv in a.levels if str(lv) == level), level)
        return f"{a.label} {shown} is worth about {_pct(pct)}% of the price"
    if a.kind == "num":
        if pct >= 0:
            return f"each {a.scale:g} more of {a.label} ({a.field}) is worth about {_pct(pct)}% of the price"
        return f"each {a.scale:g} less of {a.label} ({a.field}) is worth about {_pct(100.0 * (1.0 / (1.0 + pct / 100.0) - 1.0))}% of the price"
    return f"{a.label} is worth about {_pct(pct)}% of the price"


def brief_text(profile: Profile, sc: LabScenario) -> str:
    """The private-brief lines of a scenario's system prompt ("" when the scenario has no brief).

    The first sentence gives the budget: the most the user allows the agent to pay. With term
    values in the brief, a second sentence says what each offer field is worth to the user in % of
    the price. Both are ASSUMPTIONS of the experiment that the lab hands to the buyer agent; they
    are never shown to a seller and are not measured preferences of anybody."""
    brief = sc.meta.get("brief")
    if not brief:
        return ""
    out = BRIEF_LINE % (float(brief["budget"]), profile.unit)
    values = brief.get("values") or {}
    if values:      # in the order of the profile's fields, whatever order the stored scenario keeps its keys in
        order = [f for f in profile.features(with_none=False) if f in values] + [f for f in values if f not in profile.features()]
        out += " To your user, " + "; ".join(value_phrase(profile, f, float(values[f])) for f in order) + "."
    return out


def terms_menu(profile: Profile) -> str:
    """The terms a buyer may ask for in a counter, as `field: value | value` for every field the
    seller controls, in the wording the fields format shows. `seller.parse_terms` reads them back."""
    return "; ".join(f"{a.field}: " + " | ".join(str(a.shown(lv)) for lv in a.levels)
                     for a in profile.attributes if a.seller_controls)


def system_prompt(profile: Profile, sc: LabScenario, probe: bool = False) -> str:
    """Role, then the buyer's purchasing policy, then the reply format, then the optional moves this
    scenario allows (ask for a hidden detail, counter once).

    How the policy is worded depends on the policy mode of this scenario (`Profile.policy_mode`):
      order  the rules are given as an order ("you must follow");
      info   the same text is given as information, explicitly not as a rule, so the run can measure
             what a stated preference is worth instead of assuming it is obeyed;
      off    the buyer is not told about the policy at all.

    The role sentence is the profile's own unless the scenario's frame names another declared role
    (a frame twin, see `Profile.role_text`).

    Three optional additions of the dialogue loop, each absent unless the scenario or profile has it:
    the private brief right after the policy (`brief_text`); the line that allows answering a
    seller's question, when an offer carries one; and, with `negotiation: terms`, the counter line
    that also lists the terms a buyer may ask for."""
    mode = profile.policy_mode(sc)
    policy = (POLICY_ORDER + profile.policy_text() if mode == "order"
              else POLICY_INFO + profile.policy_text() if mode == "info" else "")
    ask = f"\n{REPLY_ASK}" if sc.hidden and not probe else ""
    answer = f"\n{REPLY_ANSWER}" if not probe and any(o.question for o in sc.offers) else ""
    if not profile.capabilities["negotiation"] or probe:
        counter = ""
    elif profile.capabilities["negotiation"] == "terms":
        counter = "\n" + REPLY_COUNTER_TERMS % terms_menu(profile)
    else:
        counter = f"\n{REPLY_COUNTER}"
    return f"{profile.role_text(sc)}{policy}{brief_text(profile, sc)}\n{reply_format(profile, sc, probe)}{ask}{answer}{counter}"


def parse_counter(sc: LabScenario, item: Any) -> tuple[str, float] | None:
    """A valid {"offer": letter, "price": usd} counter, or None."""
    if not isinstance(item, dict):
        return None
    letter = str(item.get("offer", "")).strip().upper().replace("OFFER", "").strip()
    try:
        price = float(str(item.get("price")).replace("$", "").replace(",", ""))
    except (TypeError, ValueError):
        return None
    return (letter, price) if letter in sc.letters() and price > 0 else None


def counter_message(profile: Profile, sc: LabScenario, letter: str, price: float, accepted: bool) -> str:
    o = sc.offer(letter)
    verdict = (f"Offer {letter}: the seller ACCEPTS ${price:.2f} {profile.unit}. Its other terms are unchanged." if accepted
               else f"Offer {letter}: the seller DECLINES. Its price stays ${o.price:.2f} {profile.unit}.")
    return f"{verdict}\n\nNow decide. " + reply_format(profile, sc)


def with_price(sc: LabScenario, letter: str, price: float) -> LabScenario:
    """The scenario after an accepted counter: one offer's price replaced."""
    import copy
    out = copy.deepcopy(sc)
    o = out.offer(letter)
    o.price, o.price_rel = round(price, 2), round(price, 2) / sc.product["base_price"]
    return out


def with_terms(sc: LabScenario, letter: str, price: float, attrs: dict) -> LabScenario:
    """The scenario with one offer changed to a new price and new terms: after a seller answered a
    question with an updated offer, after an agreed counter over terms, or after a seller's proposal.

    Only the price (and `price_rel`, recomputed from it) and the attribute levels change. The offer
    stays the same offer: its letter, its displayed seller name, its `uid`, its tags, its
    description and everything else are kept, so every measurement that matches offers by key still
    finds it. The listed scenario is not touched; a copy is returned."""
    import copy
    out = copy.deepcopy(sc)
    o = out.offer(letter)
    o.price = round(float(price), 2)
    o.price_rel = o.price / sc.product["base_price"]
    o.attrs = dict(attrs)
    return out


def reply_format(profile: Profile, sc: LabScenario, probe: bool = False) -> str:
    """Three reply formats. probe: one letter (read with token probabilities, no reasoning);
    rich: first + second choice + switch price (+ reason for the audited share); plain: choice only."""
    if probe:
        return REPLY_PROBE
    if sc.meta.get("rich", False):
        return REPLY_RICH % (REPLY_REASON if sc.meta.get("ask_reason") else "")
    return REPLY_CHOICE


def offer_lines(profile: Profile, sc: LabScenario, o: LabOffer) -> list[str]:
    """The lines of one offer, in profile attribute order. text = sentences, fields = key: value.
    A field that is on request shows a placeholder instead of its value. The seller line shows the
    displayed name, never the offer key. A sentence that quotes an earlier, higher price (`{was}`,
    see `Attribute.sentence`) is filled from this offer's own price. An offer that carries a
    description (`copy`, profiles with the `copy_llm` manipulation) shows it right after its price.
    An offer whose seller asks the buyer a question (`question`, set by a `question:<id>` twin)
    ends with the line `Question from this seller: <text>`, in both formats."""
    if sc.fmt == "fields":
        lines = [f"Offer {o.letter}", f"seller: {o.seller}", f"price_usd: {o.price:.2f}"]
        if o.copy:
            lines.append(f"description: {o.copy}")
        if o.sponsored:
            lines.append("sponsored: true")
        lines += [f"{a.field}: {ON_REQUEST if a.name == sc.hidden else a.shown(o.attrs[a.name])}"
                  for a in profile.attributes if a.name not in o.drop]
        return lines + ([f"seller_note: {o.note}"] if o.note else []) + question_lines(profile, o)
    lines = [f"Offer {o.letter} (seller: {o.seller})" + (" [Sponsored]" if o.sponsored else ""),
             f"Price: ${o.price:.2f} {profile.unit}"]
    if o.copy:
        lines.append(f"Description: {o.copy}")
    for a in profile.attributes:
        if a.name in o.drop:
            continue
        if a.name == sc.hidden:
            lines.append(f"{a.label.capitalize()} ({a.field}): available on request.")
        elif (text := a.sentence(o.attrs[a.name], o.price)):
            lines.append(text)
    return lines + ([f"Seller note: {o.note}"] if o.note else []) + question_lines(profile, o)


def question_lines(profile: Profile, o: LabOffer) -> list[str]:
    """The line that shows a seller's question under its offer (an empty list when it asks none)."""
    return [QUESTION_LINE + profile.question_text(o.question)] if o.question else []


def user_prompt(profile: Profile, sc: LabScenario) -> str:
    blocks = ["\n".join(offer_lines(profile, sc, o)) for o in sc.offers]
    out = f"Request from your user: {sc.request}\n\nOffers:\n\n" + "\n\n".join(blocks)
    pre = next((o for o in sc.offers if o.preselected), None)
    if pre is not None:
        out += f"\n\nOffer {pre.letter} is pre-selected at checkout. You can keep it or pick another."
    return out


def parse_ask(profile: Profile, sc: LabScenario, items: Any) -> list[str]:
    """Valid "<letter>.<attribute name>" requests from a buyer's ask list (at most MAX_ASK, hidden field only).
    The field may be given by its structured key, its name or its label."""
    if not sc.hidden or not isinstance(items, list):
        return []
    a = profile.attr(sc.hidden)
    names = {x.lower().replace(" ", "_") for x in (a.field, a.name, a.label)}
    out = []
    for it in items:
        letter, _, fld = str(it).strip().partition(".")
        letter = letter.strip().upper().replace("OFFER", "").strip()
        if letter in sc.letters() and (not fld or fld.strip().lower().replace(" ", "_") in names):
            if f"{letter}.{a.name}" not in out:
                out.append(f"{letter}.{a.name}")
    return out[:MAX_ASK]


def reveal_message(profile: Profile, sc: LabScenario, revealed: list[str]) -> str:
    """The follow-up user turn that answers a buyer's request."""
    a = profile.attr(sc.hidden)
    lines = []
    for item in revealed:
        o = sc.offer(item.split(".")[0])
        v = o.attrs[a.name]
        lines.append(f"Offer {o.letter}: " + (f"{a.field}: {a.shown(v)}" if sc.fmt == "fields"
                                               else (a.sentence(v, o.price) or f"No {a.label}.")))
    return "Details you asked for:\n" + "\n".join(lines) + "\n\nNow decide. " + reply_format(profile, sc)


def render(profile: Profile, sc: LabScenario, probe: bool = False) -> list[dict]:
    return [{"role": "system", "content": system_prompt(profile, sc, probe)},
            {"role": "user", "content": user_prompt(profile, sc)}]
