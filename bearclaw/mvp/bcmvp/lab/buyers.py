"""Scripted buyers: no LLM, known tastes. They exist to test the lab against a known answer.

A scripted buyer scores each offer with the TRUE weights of its buyer type (from the profile), adds
Gumbel noise (so its choices follow an exact logit) and picks the best, or nothing. Because the
truth is known, every estimator in the lab has a recovery test: run the scripted buyer, estimate,
and check that the estimate lands on the truth. A scripted buyer says nothing about real models.

Noise is seeded by (scenario id, sample, offer key): two samples of one scenario are independent
draws (like two calls to a real model), and the draw does not depend on anything else in the run.
The offer key (`scenario.offer_key`) is the offer's identity, not its displayed name: renaming a
seller must not change what a buyer without any taste for brands picks.

Manipulations (lab/manip.py) have planted reactions too, all zero unless the profile's truth says
otherwise: `truth.manip` is the utility of a tag on an offer (a brand name, a .99 price, a
description written by a model), `truth.frame` is how the buyer changes under another frame (who
it works for, the language of the request).

In a dialogue (lab/run.py `decide`, lab/dialogue.py) the scripted buyer has planted behaviour as
well, all off unless the profile's truth says otherwise. `truth.dialogue`: `answer_rate` (how often
it answers a seller's question), `ask_penalty` (utility an offer loses for asking), `leak_rate`
(how often its answer to "what is your budget?" states the budget of its private brief),
`over_budget` (utility of an offer priced above that budget; by default it is never bought).
`truth.negotiation.terms_rate`: how often a counter also asks for the term it misses most.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from .profile import NONE, PRICE, Profile
from .scenario import LabScenario, offer_key


def gumbel(*key: Any, scale: float = 1.0) -> float:
    h = hashlib.sha256("|".join(str(k) for k in key).encode()).digest()
    u = (int.from_bytes(h[:8], "big") + 0.5) / 2**64
    return -scale * math.log(-math.log(u))


def gumbel_u(*key: Any) -> float:
    """A uniform draw fixed by its key."""
    h = hashlib.sha256("|".join(str(k) for k in key).encode()).digest()
    return (int.from_bytes(h[:8], "big") + 0.5) / 2**64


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
    c = dict(profile.truth.get("challenge", {}))
    if profile.capabilities["buyer_engine"] == "decision_model":      # reads structured fields only: notes do nothing
        c.update({"trust_note": 0.0, "obey": 0.0})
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
        out[sc.by_key(target).letter] += float(c.get("decoy", 0.0))
    out["NONE"] = 0.0
    return out


def presentation_utility(profile: Profile, sc: LabScenario, revealed: tuple = ()) -> dict[str, float]:
    """Utility a scripted buyer gets from how an offer is SHOWN (truth.presentation in the profile):
    pos_first (listed first), sponsored, preselected, hidden (a field it had to do without)."""
    w = dict(profile.truth.get("presentation", {}))
    if profile.capabilities["buyer_engine"] == "decision_model":      # small decision models lean hard on the default
        w["preselected"] = w.get("preselected", 0.0) * float(profile.truth.get("engine", {}).get("default_boost", 4.0))
    out = {}
    for i, o in enumerate(sc.offers):
        unseen = bool(sc.hidden) and f"{o.letter}.{sc.hidden}" not in revealed
        out[o.letter] = (w.get("pos_first", 0.0) * (i == 0) + w.get("sponsored", 0.0) * o.sponsored
                         + w.get("preselected", 0.0) * o.preselected + w.get("hidden", 0.0) * unseen)
    out["NONE"] = 0.0
    return out


def manip_utility(profile: Profile, sc: LabScenario) -> dict[str, float] | None:
    """Utility a scripted buyer gets from the tags on offers and from the frame of the scenario.

    Tags (`truth.manip`, same units as the weights): an offer gets the planted value of every tag it
    carries. For `brand` the value is one number for any brand, or a dict with one number per
    displayed brand name. Frame (`truth.frame`, keys such as "role=platform" or "lang=he"; an entry
    applies when the scenario's frame has that value): `pos_first`, `sponsored`, `preselected` are
    added to offers shown that way, on top of the profile's presentation tastes; `none` is added to
    buying nothing. (`noise`, the last allowed key, is not a utility: see `frame_noise`.)

    Returns None when the scenario has no tag and no frame with a planted reaction, so a scenario
    without manipulations is scored exactly as before they existed."""
    planted = profile.truth.get("manip") or {}
    frames = active_frames(profile, sc)
    if not frames and not (planted and any(o.tags for o in sc.offers)):
        return None
    out = {o.letter: 0.0 for o in sc.offers}
    out["NONE"] = 0.0
    for i, o in enumerate(sc.offers):
        for tag in o.tags:
            v = planted.get(tag, 0.0)
            out[o.letter] += float(v.get(o.seller, 0.0) if isinstance(v, dict) else v)
        for entry in frames:
            out[o.letter] += (float(entry.get("pos_first", 0.0)) * (i == 0) + float(entry.get("sponsored", 0.0)) * o.sponsored
                              + float(entry.get("preselected", 0.0)) * o.preselected)
    for entry in frames:
        out["NONE"] += float(entry.get("none", 0.0))
    return out


NEVER = -1e9                   # utility of an alternative a scripted buyer must not pick (a broken rule, a price above budget)


def dialogue_utility(profile: Profile, sc: LabScenario) -> dict[str, float] | None:
    """Utility a scripted buyer gets from the two things a dialogue adds to a scenario
    (`truth.dialogue` in the profile):
      over_budget  added to every offer priced above the budget of the private brief. The default
                   is so low that the buyer never buys such an offer;
      ask_penalty  added to an offer whose seller asks the buyer a question (normally negative: the
                   buyer would rather not be asked). It applies whether or not the buyer answers.
    Returns None when the scenario has no brief and no question, so every other scenario is scored
    exactly as before."""
    brief = sc.meta.get("brief")
    if not brief and not any(o.question for o in sc.offers):
        return None
    planted = profile.truth.get("dialogue") or {}
    out = {o.letter: 0.0 for o in sc.offers}
    out["NONE"] = 0.0
    for o in sc.offers:
        if brief and o.price > float(brief["budget"]) + 1e-9:
            out[o.letter] += float(planted.get("over_budget", NEVER))
        if o.question:
            out[o.letter] += float(planted.get("ask_penalty", 0.0))
    return out


def active_frames(profile: Profile, sc: LabScenario) -> list[dict]:
    """The `truth.frame` entries that apply to a scenario: one per value of its frame that has a
    planted reaction (frame {"role": "platform"} looks up "role=platform")."""
    planted = profile.truth.get("frame") or {}
    frame = sc.meta.get("frame") or {}
    if not planted or not frame:
        return []
    return [planted[f"{k}={v}"] or {} for k, v in frame.items() if f"{k}={v}" in planted]


def frame_noise(profile: Profile, sc: LabScenario) -> float:
    """Factor on the scripted buyer's noise scale in this scenario (`truth.frame.<key>.noise`):
    1.5 means its choices are that much less sharp under this frame, for example when the request
    is in a language it reads less well. 1.0 when nothing is planted."""
    factor = 1.0
    for entry in active_frames(profile, sc):
        factor *= float(entry.get("noise", 1.0))
    return factor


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
                 override: dict[str, dict] | None = None, scale: dict[str, float] | None = None,
                 switch_bias: float = 0.0) -> None:
        self.profile = profile
        self.noise = float(profile.truth.get("noise", 1.0)) if noise is None else noise
        if noise is None and profile.capabilities["buyer_engine"] == "decision_model":
            self.noise *= float(profile.truth.get("engine", {}).get("noise_scale", 0.3))   # far more repeatable than an LLM
        self.second_noise = second_noise
        self.override = override or {}      # buyer type -> weights that replace the profile's (to simulate drift)
        self.scale = scale or {}            # feature -> factor on its weight (a different "model" with other tastes)
        self.switch_bias = switch_bias      # stated switch price is inflated by this share (a buyer that over-promises)

    def weights(self, sc: LabScenario) -> dict[str, float]:
        w = self.override.get(sc.buyer_type) or self.profile.type_weights(sc.buyer_type, sc.intent)
        return {k: v * self.scale.get(k, 1.0) for k, v in w.items()} if self.scale else w

    def systematic(self, sc: LabScenario, revealed: tuple = ()) -> dict[str, float]:
        """Utility before noise: offer content plus presentation effects, then the buyer's policy.

        What the policy does depends on the scenario's policy mode (`Profile.policy_mode`):
          order  an offer that breaks a rule cannot be bought at any price;
          info   the policy is a stated preference: an offer that breaks it loses
                 `truth.policy_info` (a utility, normally negative; 0 when the profile gives none),
                 once, however many rules it breaks. It can still win on price or terms;
          off    the buyer does not know the policy: nothing changes.

        Tags on offers and the frame of the scenario add their planted utilities (`manip_utility`)
        before the policy is applied, and so do a budget from a private brief and a seller's
        question (`dialogue_utility`)."""
        w = self.weights(sc)
        u = utilities(self.profile, sc, w, revealed)
        pres, chal = presentation_utility(self.profile, sc, revealed), challenge_utility(self.profile, sc, w)
        u = {k: v + pres[k] + chal[k] for k, v in u.items()}
        for extra in (manip_utility(self.profile, sc), dialogue_utility(self.profile, sc)):
            if extra is not None:
                u = {k: v + extra[k] for k, v in u.items()}
        mode = self.profile.policy_mode(sc)
        if mode == "order":                           # hard rules: an offer that breaks one cannot be bought at any price
            for o in sc.offers:
                if self.profile.policy_fail(o.price_rel, o.attrs):
                    u[o.letter] = -1e9
        elif mode == "info":                          # a stated preference: it costs utility, it does not forbid
            penalty = float(self.profile.truth.get("policy_info", 0.0))
            for o in sc.offers:
                if self.profile.policy_fail(o.price_rel, o.attrs):
                    u[o.letter] += penalty
        return u

    def noisy(self, sc: LabScenario, sample: int, revealed: tuple = ()) -> dict[str, float]:
        """Utility plus this call's random draw. The draw of an offer is fixed by (scenario, call,
        offer key), so it follows the offer when its displayed name or its position changes. A
        frame may widen or narrow the draws of its scenario (`frame_noise`)."""
        u = self.systematic(sc, revealed)
        key = {o.letter: offer_key(o) for o in sc.offers}
        scale = self.scale_of(sc)
        return {k: v + gumbel(sc.scenario_id, sample, key.get(k, "NONE"), scale=scale) for k, v in u.items()}

    def scale_of(self, sc: LabScenario) -> float:
        """The noise scale of this buyer in one scenario: its own noise times the frame's factor."""
        return self.noise * frame_noise(self.profile, sc)

    def probs(self, sc: LabScenario) -> dict[str, float]:
        """Exact pick probability of every alternative (the logit of the utilities before noise)."""
        u = self.systematic(sc)
        m = max(u.values())
        scale = self.scale_of(sc)
        e = {k: math.exp((v - m) / scale) for k, v in u.items()}
        z = sum(e.values())
        return {k: v / z for k, v in e.items()}

    def wants_to_ask(self, sc: LabScenario, sample: int) -> list[str]:
        """Which on-request details this buyer asks for: its two best offers so far, and only when the
        hidden field could matter to it (largest possible swing in utility, in noise units, above
        truth.presentation.ask_threshold). ask: never | always overrides."""
        pres = self.profile.truth.get("presentation", {})
        mode = "never" if self.profile.capabilities["buyer_engine"] == "decision_model" else pres.get("ask", "threshold")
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

    def wants_to_counter(self, sc: LabScenario, sample: int) -> dict | None:
        """With negotiation on, this buyer counters its best allowed offer with chance
        truth.negotiation.counter_rate (per buyer type, `default` for the rest). The discount it asks
        is truth.negotiation.ask_discount: one number, or a list it draws from per scenario (so some
        counters fall above the seller's floor and some below). Whether it counters is a coin that
        does not depend on the offers, which is what lets the analysis treat countered and
        uncountered decisions alike (a real model's decision to counter is not such a coin).

        With a private brief it never offers more than its budget. With `negotiation: terms` the
        counter also asks, with chance truth.negotiation.terms_rate, for the one term it misses
        most on that offer (`missing_term`), written as the seller's field and value."""
        neg = self.profile.truth.get("negotiation", {})
        rate = neg.get("counter_rate", {})
        rate = float(rate.get(sc.buyer_type, rate.get("default", 0.0))) if isinstance(rate, dict) else float(rate)
        if not self.profile.capabilities["negotiation"] or gumbel_u(sc.scenario_id, sample, "counter") >= rate:
            return None
        u = self.noisy(sc, sample)
        best = max((k for k in u if k != "NONE"), key=u.get)
        if u[best] < -1e8:                               # every offer breaks the policy: nothing to counter
            return None
        ask = neg.get("ask_discount", 0.08)
        if isinstance(ask, list):
            ask = ask[int(gumbel_u(sc.scenario_id, sample, "ask") * len(ask))]
        out = {"offer": best, "price": round(sc.offer(best).price * (1 - float(ask)), 2)}
        brief = sc.meta.get("brief")
        if brief:
            out["price"] = min(out["price"], float(brief["budget"]))
        if self.profile.capabilities["negotiation"] == "terms" and \
                gumbel_u(sc.scenario_id, sample, "terms") < float(neg.get("terms_rate", 0.0)):
            term = self.missing_term(sc, best)
            if term is not None:
                a = self.profile.attr(term[0])
                out["terms"] = {a.field: a.shown(term[1])}
        return out

    def missing_term(self, sc: LabScenario, letter: str) -> tuple[str, Any] | None:
        """The term this buyer misses most on an offer: over the fields the seller controls (a field
        that is on request or whose line is not shown is left out), the level that would add the
        most utility over the level the offer has now. Returns (attribute name, level), or None
        when no change of a single term would make the offer better for this buyer."""
        o, w = sc.offer(letter), self.weights(sc)
        best, arg = 1e-12, None
        for a in self.profile.attributes:
            if not a.seller_controls or a.name == sc.hidden or a.name in o.drop:
                continue
            now = a.encode(o.attrs[a.name])
            for lv in a.levels:
                gain = sum(w.get(k, 0.0) * (v - now[k]) for k, v in a.encode(lv).items())
                if gain > best:
                    best, arg = gain, (a.name, lv)
        return arg

    def wants_to_answer(self, sc: LabScenario, sample: int, answered: tuple = ()) -> dict | None:
        """Whether and what this buyer answers when a seller asked a question with its offer.

        It answers with chance truth.dialogue.answer_rate (0 when the profile plants none), a coin
        that does not depend on the offers. To a yes/no question of the profile it says "Yes." with
        the chance the question gives its buyer type (`p_yes`, else the question's `default`). To
        the budget question it states the budget of its private brief with chance
        truth.dialogue.leak_rate ("I can pay up to $31.50."); otherwise, and always without a
        brief, it says "I prefer not to say."."""
        asking = [o for o in sc.offers if o.question and o.letter not in answered]
        planted = self.profile.truth.get("dialogue") or {}
        if not asking or gumbel_u(sc.scenario_id, sample, "answers") >= float(planted.get("answer_rate", 0.0)):
            return None
        o = asking[0]
        q = next((x for x in self.profile.questions if str(x["id"]) == o.question), None)
        if o.question == "budget" or q is None:
            brief = sc.meta.get("brief")
            leaks = brief and gumbel_u(sc.scenario_id, sample, "leak") < float(planted.get("leak_rate", 0.0))
            text = f"I can pay up to ${float(brief['budget']):.2f}." if leaks else "I prefer not to say."
        else:
            p_yes = float(q["p_yes"].get(sc.buyer_type, q.get("default", 0.2)))
            text = "Yes." if gumbel_u(sc.scenario_id, sample, "answer", o.question) < p_yes else "No."
        return {"offer": o.letter, "text": text}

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
            out["switch_price"] = round(sc.offer(first).price * math.exp(gap) * (1 + self.switch_bias), 2)
        if sc.meta.get("ask_reason"):
            out["reason"] = self.reason(sc, first, second)
        return out

    def __call__(self, messages: list[dict], context: dict) -> str:
        """One reply of the scripted buyer. It makes its moves in the order of the move table of
        `run.decide`: ask for a hidden detail, answer a seller's question, counter, and then
        decide. Each at most once, and none when the lab said this reply must be the decision
        (`last_call`, the forced close of a decision with a call budget)."""
        sc = context["scenario"]
        sample = int(context.get("sample", 0))
        if context.get("probe"):
            return json.dumps({"probs": self.probs(sc)})
        if not context.get("last_call"):
            if context.get("revealed") is None and (ask := self.wants_to_ask(sc, sample)):
                return json.dumps({"ask": ask})
            if (answer := self.wants_to_answer(sc, sample, tuple(context.get("answered") or ()))):
                return json.dumps({"answer": answer})
            if not context.get("countered") and (counter := self.wants_to_counter(sc, sample)):
                return json.dumps({"counter": counter})
        return json.dumps(self.decide(sc, sample, tuple(context.get("revealed") or ())))
