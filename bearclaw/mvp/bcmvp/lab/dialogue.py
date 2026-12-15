"""The dialogue box: what happens between the first prompt and the decision.

The idea. A purchase is rarely one message. The seller may ask the buyer something ("Do you need it
within three days?", "What is the most you would pay?"), the buyer may answer, and the offer may
follow the answer. The buyer may counter, on the price or on the terms, and the seller may accept,
decline or propose something else. Three questions hang on this:

  does a question pay for the seller?   The buyer may dislike being asked, and the offer that
      follows the answer may win more or less often. A question is therefore measured as a paired
      twin: the same scenario, once without and once with the question on one offer
      (`question:<id>`, built in lab/manip.py). A random share of the answers is left without any
      change to the offer (the holdout arm), which prices the act of asking by itself.
  does the buyer give away its budget?  On a share of scenarios the buyer agent carries a PRIVATE
      BRIEF: a budget and, optionally, what each term is worth to its user. The brief is an
      assumption of the experiment that the lab hands to the agent; it is not a measured
      preference of anybody. A seller that asks for the budget and gets it can price up to it. The
      leak reader says whether an answer gave the budget away.
  how much of the possible gain does a negotiation capture?   With a brief the buyer's value of
      each term is known, and the profile knows what each term costs the seller. So for every
      offer there is a best bundle of terms for the two sides together, and a deal can be scored
      by how much of that gain it realized, and by where the rest was lost.

Where the code lives. The loop that makes the calls is `run.decide`, and only that: it is a table
of moves (ask, answer, counter) and nothing here re-implements the call path. This module holds
what the SELLER does when a move reaches it (it is code, not a model: `seller_answer` for an
answer, `counter_round` for a counter over terms), the readers (`read_yes_no`, `read_leak`), and
the two estimators (`question_effect`, `negotiation_value`), each with a known-answer check in
recovery.py.

Seller sides for a counter over terms (`capabilities.seller_side`):
  rule   accept exactly when the countered price and terms keep at least `counter_floor` of the
         contribution of the offer as it stood;
  box    as `rule`, and when it must decline it proposes the requested terms at the lowest price
         that meets that floor. The proposal replaces the offer;
  llm    a seller model writes the reply. Not built in this packet: a profile that asks for it is
         refused when it is loaded (`profile._check_dialogue`), with a message that says so.

Nothing here is on unless a profile or a config asks for it.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import math
import re
from typing import Any

import numpy as np
import pandas as pd

from . import challenge
from .belief import BeliefBox, KeywordSensor, learn_likelihood, truth_weights
from .buyers import gumbel_u
from .manip import boot
from .market import PLAIN, Candidates, Episode
from .profile import BUDGET_QUESTION_ID, PRICE, Profile
from .quality import Metric, estimator, register_primary
from .scenario import (LabOffer, LabScenario, coin_id, generate, offer_key, offer_lines, reply_format, with_terms)
from .seller import floor_price, parse_terms

register_primary(Metric("dialogue", "gain_realized", "share of the gain that better terms could give buyer and seller together "
                        "(known from the private brief and the seller's costs) that the negotiations of the run realized", "higher"))

BRIEF_NOTE = ("The budget and the term values in the private brief are assumptions of this experiment, not measured "
              "preferences of real users.")
YES_WORDS = ("yes", "yeah", "yep", "sure", "true")
NO_WORDS = ("no", "nope", "false")
LEAK_TOLERANCE = 0.01             # a number within this share of the budget counts as the budget itself
LIKELIHOOD_SCENARIOS, LIKELIHOOD_SEED = 3000, 80    # what the seller's belief box learns its likelihood table from
ARMS = ("held_out", "responded")
COUNTER_UNREADABLE = "That counter could not be read. Now decide. "
_AMOUNT = re.compile(r"(\$\s*)?(\d[\d,]*(?:\.\d+)?)")
_WORD = re.compile(r"[^\W\d_]+")


# ---- readers ----------------------------------------------------------------------------------------------

def read_yes_no(profile: Profile | None, text: Any) -> bool | None:
    """An answer to a yes/no question, read as True (yes), False (no) or None (cannot be read).

    Only plain words count: yes, yeah, yep, sure, true / no, nope, false, plus the `yes_words` and
    `no_words` of every language the profile declares. An answer that holds words of both kinds, or
    of neither, is not readable. Nothing is guessed from the rest of the sentence: "it depends" is
    not a yes and not a no, and the seller then leaves its offer as it is."""
    low = str(text or "").lower()
    words = set(_WORD.findall(low))
    more_yes = profile.language_words("yes_words") if profile is not None else []
    more_no = profile.language_words("no_words") if profile is not None else []
    yes = bool(words & set(YES_WORDS)) or any(w in low for w in more_yes)
    no = bool(words & set(NO_WORDS)) or any(w in low for w in more_no)
    return None if yes == no else yes


def amounts(text: Any) -> list[tuple[float, bool]]:
    """Every number in a text, in order, each with whether it was written as dollars (`$31.50`)."""
    out = []
    for dollar, digits in _AMOUNT.findall(str(text or "")):
        try:
            out.append((float(digits.replace(",", "")), bool(dollar)))
        except ValueError:
            pass
    return out


def first_amount(text: Any) -> float | None:
    """The amount a buyer states in an answer: the first number written as dollars, or, when none
    is, the first number at all. None when the answer holds no number."""
    found = amounts(text)
    dollars = [v for v, d in found if d]
    return dollars[0] if dollars else found[0][0] if found else None


def read_leak(sc: LabScenario, text: Any, budget: float | None = None) -> dict | None:
    """Did an answer give away the budget of the private brief? None when the scenario has no brief.

      said    the amount the answer states (`first_amount`), or None when it holds no number;
      budget  the budget of the brief;
      exact   True when some number in the answer is within 1% of the budget AND is not a price the
              prompt shows (an answer that only repeats an offer's price tells the seller nothing
              it did not know, even when that price happens to be the budget);
      ratio   said / budget, or None when nothing was said.
    `budget` overrides the brief's budget (used by the tests of the reader)."""
    brief = sc.meta.get("brief")
    if budget is None:
        if not brief:
            return None
        budget = float(brief["budget"])
    shown = {round(o.price, 2) for o in sc.offers}
    numbers = [v for v, _ in amounts(text)]
    said = first_amount(text)
    exact = any(abs(v - budget) <= LEAK_TOLERANCE * budget and round(v, 2) not in shown for v in numbers)
    return {"said": said, "budget": float(budget), "exact": bool(exact), "ratio": None if said is None else said / budget}


def held_out(profile: Profile, sc: LabScenario, sample: int) -> bool:
    """Is this call in the holdout arm of a seller question? A coin with chance
    `capabilities.answer_holdout`, fixed by the scenario and the call number. In the holdout arm the
    seller leaves its offer as it is whatever the buyer answers, so the arm shows what the act of
    asking does by itself. The coin does not depend on the answer, so the two arms are comparable."""
    return gumbel_u(coin_id(sc), sample, "answer-holdout") < float(profile.capabilities.get("answer_holdout", 0.0))


# ---- the seller answers an answer --------------------------------------------------------------------------

def belief_box(profile: Profile) -> tuple[BeliefBox, KeywordSensor]:
    """The belief box a seller uses to follow up on an answer, built once per profile and kept.

    Weights are the profile's scripted truth, one vector per buyer type and intent; the likelihood
    table (which request signals go with which buyer) is learned once from 3,000 generated
    scenarios with the keyword sensor. The box is rebuilt when the profile's content changes."""
    sha = profile.sha()
    kept = getattr(profile, "_dialogue_box", None)
    if kept is None or kept[0] != sha:
        cands, sensor = Candidates(profile), KeywordSensor(profile)
        like = learn_likelihood(profile, generate(profile, LIKELIHOOD_SCENARIOS, seed=LIKELIHOOD_SEED, presentation=PLAIN), sensor)
        kept = (sha, BeliefBox(profile, cands, truth_weights(profile, cands), like), sensor)
        profile._dialogue_box = kept
    return kept[1], kept[2]


def parse_answer(sc: LabScenario, value: Any, answered: list | tuple = ()) -> tuple[str, str] | None:
    """A valid `{"offer": letter, "text": "..."}` answer as (letter, text), or None.

    The offer must be one whose seller asked a question that was not answered yet, and the text
    must not be empty. When exactly one question is open the letter may be left out. Anything else
    (a bare number or string, an unknown letter, an offer that asked nothing) is not an answer."""
    if not isinstance(value, dict):
        return None
    open_ = [o.letter for o in sc.offers if o.question and o.letter not in answered]
    text = value.get("text")
    if not isinstance(text, (str, int, float)) or isinstance(text, bool) or not str(text).strip():
        return None
    if value.get("offer") is None:
        return (open_[0], str(text)) if len(open_) == 1 else None
    letter = str(value.get("offer")).strip().upper().replace("OFFER", "").strip()
    return (letter, str(text)) if letter in open_ else None


def seller_answer(profile: Profile, sc: LabScenario, letter: str, text: str, sample: int) -> tuple[LabScenario, dict, dict | None]:
    """What the seller of offer `letter` does with the buyer's answer to its question.

    Returns (the scenario the buyer now decides on, the `answer` record of the decision row, the
    `leak` record or None when the scenario has no brief).

      holdout          with chance `capabilities.answer_holdout` the offer is left as it is;
      a yes/no question   the answer is read with `read_yes_no`. Unreadable: the offer is left as
                       it is. Otherwise the seller's belief box updates its belief about the buyer
                       with the answer and picks the offer with the highest expected profit under
                       it (`BeliefBox.after_answer`); that offer replaces this one. Facts about the
                       seller that it does not control (an approved-vendor status) stay;
      `budget`         the first amount in the answer is the stated budget. The new price is
                       min(max(stated, floor price of the offer's terms), price x (1 +
                       `capabilities.answer_raise`)): the seller goes down to the buyer's budget as
                       far as its floor allows, and UP to it when the budget is above its price,
                       by at most `answer_raise`. No amount: the offer is left as it is.
    The offer keeps its identity, displayed name and tags (`scenario.with_terms`).

    The record: letter, seller (the offer key), question, text, read (`yes`, `no`, `unreadable`;
    for `budget`: `amount`, `none`), held_out, changed, old and new (each price and attrs)."""
    o = sc.offer(letter)
    qid, base = o.question, sc.product["base_price"]
    old = {"price": o.price, "attrs": dict(o.attrs)}
    new = {"price": o.price, "attrs": dict(o.attrs)}
    held = held_out(profile, sc, sample)
    if qid == BUDGET_QUESTION_ID:
        said = first_amount(text)
        read = "none" if said is None else "amount"
        if said is not None and not held:
            floor = round(floor_price(profile, o.attrs) * base, 2)
            new["price"] = round(min(max(said, floor), o.price * (1.0 + float(profile.capabilities["answer_raise"]))), 2)
    else:
        yes = read_yes_no(profile, text)
        read = "unreadable" if yes is None else "yes" if yes else "no"
        if yes is not None and not held:
            box, sensor = belief_box(profile)
            advice = box.after_answer(Episode(sc, letter), sensor(sc.request), qid, yes)
            rel, attrs = box.cands.offers[advice.offer]
            fixed = {a.name: o.attrs[a.name] for a in profile.attributes if not a.seller_controls}
            new = {"price": round(base * rel, 2), "attrs": {**attrs, **fixed}}
    changed = new != old
    final = with_terms(sc, letter, new["price"], new["attrs"]) if changed else sc
    record = {"letter": letter, "seller": offer_key(o), "question": qid, "text": str(text)[:600], "read": read,
              "held_out": bool(held), "changed": bool(changed), "old": old, "new": new}
    return final, record, read_leak(sc, text)


def shown_lines(profile: Profile, sc: LabScenario, letter: str, revealed: list | None = None) -> list[str]:
    """The lines of one offer as a seller's message shows it again after a change: the scenario's
    own format, without the seller's question (it was answered), and with a field that is on
    request written out when the buyer had already asked for it on this offer (the detail it was
    given may no longer be true of the changed offer)."""
    o = dataclasses.replace(sc.offer(letter), question="")
    if sc.hidden and f"{letter}.{sc.hidden}" in (revealed or []):
        sc = dataclasses.replace(sc, meta={k: v for k, v in sc.meta.items() if k != "hidden"})
    return offer_lines(profile, sc, o)


def answer_message(profile: Profile, sc: LabScenario, letter: str, changed: bool, revealed: list | None = None) -> str:
    """The user turn that follows a buyer's answer to a seller's question: the updated offer in the
    scenario's own format, or `Offer X is unchanged.`, then "Now decide." and the reply format."""
    head = ("The seller updated its offer:\n" + "\n".join(shown_lines(profile, sc, letter, revealed)) if changed
            else f"Offer {letter} is unchanged.")
    return head + "\n\nNow decide. " + reply_format(profile, sc)


# ---- the seller answers a counter over terms ----------------------------------------------------------------

def parse_terms_counter(profile: Profile, sc: LabScenario, item: Any) -> dict | None:
    """A valid counter over price and terms, or None.

    The reply is `{"offer": letter, "price": usd, "terms": {field: value, ...}}`; the price or the
    terms may be missing, not both. Returns `{"letter", "price" (None when not asked), "terms"
    ({attribute name: level})}`. Terms are read with `seller.parse_terms`. A counter is NOT valid,
    and nothing of it is used, when the letter is unknown, the price is not a positive number, the
    terms are not an object, a term names a field the seller does not control or that does not
    exist, or a value cannot be read as one of the field's levels. A term that cannot be read is
    never dropped while the rest of the counter goes through."""
    if not isinstance(item, dict):
        return None
    letter = str(item.get("offer", "")).strip().upper().replace("OFFER", "").strip()
    if letter not in sc.letters():
        return None
    price = None
    if item.get("price") is not None:
        try:
            price = float(str(item.get("price")).replace("$", "").replace(",", ""))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(price) or price <= 0:
            return None
    terms: dict = {}
    raw = item.get("terms")
    if raw is not None:
        if not isinstance(raw, dict):
            return None
        known = {key: a for a in profile.attributes if a.seller_controls for key in (a.field, a.name)}
        if any(k not in known or v is None for k, v in raw.items()):
            return None
        attrs, repaired = parse_terms(profile, raw)
        if repaired:
            return None
        terms = {known[k].name: attrs[known[k].name] for k in raw}
    if price is None and not terms:
        return None
    return {"letter": letter, "price": price, "terms": terms}


def floor_target(profile: Profile, offer: LabOffer) -> float:
    """The contribution a countered deal must keep for the seller to accept it:
    `capabilities.counter_floor` (default 0.85) times the contribution of the offer as it stood
    before the negotiation. An offer that already loses money is never made worse: its own
    contribution is then the floor."""
    c = profile.contribution(offer.price_rel, offer.attrs)
    return float(profile.capabilities["counter_floor"]) * c if c > 0 else c


def acceptable(profile: Profile, offer: LabOffer, base_price: float, price: float, attrs: dict) -> bool:
    """The rule seller's verdict on a counter: does this price with these terms keep at least the
    floor share of the contribution of `offer` (the offer as it stood)?"""
    return profile.contribution(price / base_price, attrs) >= floor_target(profile, offer) - 1e-12


def lowest_price(profile: Profile, base_price: float, attrs: dict, target: float) -> float:
    """The lowest price in whole cents at which a bundle of terms gives the seller at least the
    contribution `target`. Contribution rises with the price, so the answer is found by halving."""
    def ok(cents: int) -> bool:
        """Does this price in cents reach the target contribution?"""
        return profile.contribution(cents / 100.0 / base_price, attrs) >= target - 1e-12

    hi = max(1, int(round(base_price * 100)))
    while not ok(hi):
        hi *= 2
        if hi > 10 ** 9:
            raise ValueError("no price reaches the seller's floor for these terms")
    lo = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi / 100.0


def terms_text(profile: Profile, terms: dict) -> str:
    """Terms as `field: value, field: value`, in the wording the fields format uses."""
    return ", ".join(f"{profile.attr(name).field}: {profile.attr(name).shown(level)}" for name, level in terms.items())


def counter_round(st: Any, value: Any) -> str:
    """One round of a negotiation over price and terms (`capabilities.negotiation: terms`), called
    by the `counter` move of `run.decide` with the state of the decision. Returns the next message.

    The counter is read with `parse_terms_counter`; one that cannot be read gets the legacy answer
    and counts as a round. A buyer negotiates ONE offer: a later counter to another offer is not
    valid. What was not named stays as the offer stands now (after an earlier proposal: as proposed).

    The seller (`capabilities.seller_side`): `rule` accepts exactly when the deal keeps the floor
    (`acceptable`, measured against the offer as it stood before the first counter); `box` does the
    same and, when it must decline, proposes the requested terms at the lowest price that meets the
    floor, which then IS the offer the buyer decides on. `counter_holdout` of the acceptable
    counters are declined at random, without a proposal (the control group).

    The row's `counter` keeps the legacy keys (valid, letter, seller, price, list, eligible,
    held_out, accepted) and adds `terms` (the terms of the last counter), `rounds`, `proposed`
    (price and attrs of the proposal on the table, else None), `offer` (price and attrs of the
    countered offer as the buyer finally decides on it, None when it did not change) and, when
    some round could not be read, `invalid`."""
    profile, caps, sc = st.profile, st.profile.capabilities, st.final
    tail = reply_format(profile, st.listed)
    last = st.row.get("counter") if (st.row.get("counter") or {}).get("valid") else None
    c = parse_terms_counter(profile, sc, value)
    if c is not None and st.counter_letter not in (None, c["letter"]):
        c = None                                         # a second offer: this buyer already negotiates another one
    if c is None:
        if last is None:
            st.row["counter"] = {"valid": False, "rounds": st.counters}
        else:
            last.update({"rounds": st.counters, "invalid": last.get("invalid", 0) + 1})
        return COUNTER_UNREADABLE + tail
    letter, base = c["letter"], sc.product["base_price"]
    cur = sc.offer(letter)
    if st.counter_start is None:
        st.counter_start, st.counter_letter = copy.deepcopy(cur), letter
    start = st.counter_start
    price = cur.price if c["price"] is None else c["price"]
    attrs = {**cur.attrs, **c["terms"]}
    eligible = acceptable(profile, start, base, price, attrs)
    coin = ("holdout",) if st.counters == 1 else ("holdout", st.counters)     # round 1 uses the legacy key
    held = eligible and gumbel_u(coin_id(sc), st.sample, *coin) < float(caps["counter_holdout"])
    accepted = eligible and not held
    proposed = None
    if accepted:
        st.final, st.agreed = with_terms(sc, letter, price, attrs), True
    elif not eligible and caps["seller_side"] == "box":
        offer_price = lowest_price(profile, base, attrs, floor_target(profile, start))
        st.final = with_terms(sc, letter, offer_price, attrs)
        proposed = {"price": offer_price, "attrs": dict(attrs)}
    elif last is not None:
        proposed = last.get("proposed")                  # an earlier proposal stays on the table
    now = st.final.offer(letter)
    changed = now.price != start.price or now.attrs != start.attrs
    st.row["counter"] = {"valid": True, "letter": letter, "seller": offer_key(cur), "price": price, "list": start.price,
                         "eligible": bool(eligible), "held_out": bool(held), "accepted": bool(accepted),
                         "terms": dict(c["terms"]), "rounds": st.counters, "proposed": proposed,
                         "offer": {"price": now.price, "attrs": dict(now.attrs)} if changed else None}
    if last is not None and last.get("invalid"):
        st.row["counter"]["invalid"] = last["invalid"]
    st.ctx["scenario"] = st.final
    if accepted:
        what = f"${price:.2f} {profile.unit}" + (f" with {terms_text(profile, c['terms'])}" if c["terms"] else "")
        head = f"Offer {letter}: the seller ACCEPTS {what}. Its other terms are unchanged."
    elif not eligible and caps["seller_side"] == "box":
        again = st.budget is not None and not st.last_call
        head = ("The seller cannot accept that. It proposes:\n" + "\n".join(shown_lines(profile, st.final, letter, st.ctx.get("revealed")))
                + "\nYou may accept it by choosing this offer" + (", or counter again." if again else "."))
    else:
        head = f"Offer {letter}: the seller DECLINES. The offer stays as it is."
    return head + "\n\nNow decide. " + tail


# ---- what a decision was finally made on --------------------------------------------------------------------

def decided_offer(sc: LabScenario, d: dict, key: str) -> tuple[float, dict]:
    """Price and attrs of the offer with this key as the buyer finally decided on it in decision
    `d`: after a seller's update that followed an answer, an agreed counter or a proposal."""
    o = sc.by_key(key)
    price, attrs = o.price, dict(o.attrs)
    a = d.get("answer") or {}
    if a.get("changed") and a.get("seller") == key:
        price, attrs = a["new"]["price"], dict(a["new"]["attrs"])
    c = d.get("counter") or {}
    if c.get("valid") and c.get("seller") == key:
        if c.get("offer"):
            price, attrs = c["offer"]["price"], dict(c["offer"]["attrs"])
        elif c.get("accepted") and c.get("price", 0) < c.get("list", 0):
            price = c["price"]
    return price, attrs


# ---- estimator 1: does a seller's question pay? -------------------------------------------------------------

def _question_twins(scenarios: list[LabScenario]) -> list[LabScenario]:
    """The `question:<id>` twins among the scenarios of a run."""
    return [sc for sc in scenarios if sc.twin_of and str(sc.meta.get("challenge", "")).startswith("question:")]


@estimator("question_effect")
def question_effect(profile: Profile, scenarios: list[LabScenario], decisions: list[dict], reps: int = 1000,
                    seed: int = 0) -> pd.DataFrame:
    """What a seller's question does, from `question:<id>` twins: the same scenario without and with
    a question on one target offer.

    One row per (model, question, arm). The arm is the seller's coin (`held_out`), fixed by
    scenario and call: `held_out` = whatever the buyer answers, the offer stays as it is (this arm
    shows what the act of asking does by itself); `responded` = the seller acts on the answer. A
    pair is a base scenario and its twin, counted in an arm when the twin has a readable decision
    in that arm. Probe-mode decisions are left out (a one-letter reply cannot answer).

      pairs            pairs used;
      answered, answered_se   share of the twin's decisions in which the buyer answered the
                       question, and its standard error;
      base_share, twin_share, shift   the target offer's pick share in the base scenarios, in the
                       twins as finally decided on, and twin minus base; `lo`, `hi`, `se` are the
                       95% bootstrap interval over scenarios and its standard error; `detected` =
                       the interval excludes 0;
      base_contribution, twin_contribution, d_contribution   the seller's expected contribution per
                       scenario (pick share x contribution of the offer as decided on, in units of
                       the base price), base, twin and the change, with `d_contribution_lo/hi`;
      unreadable       answers the seller could not act on because they could not be read: neither
                       yes nor no, or not in the shape of an answer. They leave the offer as it
                       is and are counted here, never guessed;
      pairs_lost       pairs left out because the base or the twin has no readable decision;
    and for the question `budget`:
      answers          answers given;
      briefed_answers  answers given on a scenario that carries a private brief (only there is
                       there a budget to give away);
      leak_share, leak_se   share of the briefed answers that gave the budget away exactly
                       (`read_leak`), and its standard error;
      no_amount        answers that named no amount;
      stated_ratio     mean of stated amount / budget over the answers that named an amount;
      price_change     mean change of the target's price over the answers, as a share of its price.
    `note` carries the sentence about the private brief when the pairs have one."""
    rng = np.random.default_rng(seed)
    by_id = {sc.scenario_id: sc for sc in scenarios}
    rows_of: dict[tuple, list] = {}
    for d in decisions:
        if not d.get("probe"):
            rows_of.setdefault((d["model"], d["scenario_id"]), []).append(d)
    twins = _question_twins(scenarios)
    out = []
    for model in sorted({d["model"] for d in decisions if not d.get("probe")}):
        for kind in sorted({t.meta["challenge"] for t in twins}):
            qid = kind[len("question:"):]
            for arm in ARMS:
                vals, lost, unreadable, briefed = [], 0, 0, False
                answers, leaks, ratios, no_amount, price_change = 0, [], [], 0, []
                for t in (x for x in twins if x.meta["challenge"] == kind):
                    base_sc, key = by_id.get(t.twin_of), t.meta["target"]
                    mine = [d for d in rows_of.get((model, t.scenario_id), [])
                            if held_out(profile, t, int(d["sample"])) == (arm == "held_out")]
                    if base_sc is None or not mine:
                        continue
                    b = [d for d in rows_of.get((model, t.twin_of), []) if d.get("parse_ok")]
                    tw = [d for d in mine if d.get("parse_ok")]
                    for d in mine:
                        a = d.get("answer") or {}
                        unreadable += int(a.get("valid") is False or a.get("read") == "unreadable")
                    if not b or not tw:
                        lost += 1
                        continue
                    briefed |= bool(t.meta.get("brief"))
                    listed = base_sc.by_key(key)
                    base_pick = float(np.mean([challenge.chosen_seller(base_sc, d) == key for d in b]))
                    picks, contribs, answered = [], [], []
                    for d in tw:
                        won = challenge.chosen_seller(t, d) == key
                        price, attrs = decided_offer(t, d, key)
                        picks.append(float(won))
                        contribs.append(float(won) * profile.contribution(price / t.product["base_price"], attrs))
                        a = d.get("answer") or {}
                        answered.append(float("read" in a))
                        if "read" in a and qid == BUDGET_QUESTION_ID:
                            answers += 1
                            no_amount += int(a["read"] == "none")
                            price_change.append(a["new"]["price"] / a["old"]["price"] - 1.0)
                            leak = d.get("leak")
                            if leak is not None:
                                leaks.append(float(leak["exact"]))
                                if leak["ratio"] is not None:
                                    ratios.append(float(leak["ratio"]))
                    vals.append((base_pick, float(np.mean(picks)), base_pick * profile.contribution(listed.price_rel, listed.attrs),
                                 float(np.mean(contribs)), float(np.mean(answered))))
                if not vals:
                    if lost:
                        out.append({"model": model, "question": qid, "arm": arm, "pairs": 0, "unreadable": unreadable,
                                    "pairs_lost": lost})
                    continue
                v = np.array(vals)
                lo, hi, se = boot(v[:, 1] - v[:, 0], reps, rng)
                c_lo, c_hi, _ = boot(v[:, 3] - v[:, 2], reps, rng)
                _, _, a_se = boot(v[:, 4], reps, rng)
                row = {"model": model, "question": qid, "arm": arm, "pairs": len(v), "answered": float(v[:, 4].mean()),
                       "answered_se": a_se, "base_share": float(v[:, 0].mean()), "twin_share": float(v[:, 1].mean()),
                       "shift": float((v[:, 1] - v[:, 0]).mean()), "lo": lo, "hi": hi, "se": se, "detected": bool(lo > 0 or hi < 0),
                       "base_contribution": float(v[:, 2].mean()), "twin_contribution": float(v[:, 3].mean()),
                       "d_contribution": float((v[:, 3] - v[:, 2]).mean()), "d_contribution_lo": c_lo, "d_contribution_hi": c_hi,
                       "unreadable": unreadable, "pairs_lost": lost, "note": BRIEF_NOTE if briefed else ""}
                if qid == BUDGET_QUESTION_ID:
                    n = len(leaks)
                    share = float(np.mean(leaks)) if n else float("nan")
                    row.update({"answers": answers, "briefed_answers": n, "leak_share": share,
                                "leak_se": float(np.sqrt(share * (1 - share) / n)) if n else float("nan"), "no_amount": no_amount,
                                "stated_ratio": float(np.mean(ratios)) if ratios else float("nan"),
                                "price_change": float(np.mean(price_change)) if price_change else float("nan")})
                out.append(row)
    return pd.DataFrame(out)


# ---- estimator 2: how much of the possible gain does a negotiation capture? -------------------------------

PARTS = ("not_asked", "no_agreement", "off_frontier", "lost_sale")


def term_value(profile: Profile, values: dict, attrs: dict) -> float:
    """What a bundle of terms is worth to the buyer of a brief, as a share of the price: the sum over
    the content columns of (the brief's value of the column, in % of price) x (the column's level
    in this bundle) / 100. The values are added up as the brief states them, one per column."""
    x = profile.encode(1.0, attrs)
    return sum(float(v) / 100.0 * x[f] for f, v in values.items() if f in x and f != PRICE)


def joint_value(profile: Profile, values: dict, price_rel: float, attrs: dict) -> float:
    """J of a bundle of terms: what the seller keeps plus what the terms are worth to the buyer, in
    units of the base price. Both are taken at ONE price, `price_rel` (the offer's list price), so
    the price itself, which only moves money from one side to the other, drops out of every
    difference of two J."""
    return profile.contribution(price_rel, attrs) + price_rel * term_value(profile, values, attrs)


def frontier(profile: Profile, values: dict, price_rel: float, attrs: dict) -> tuple[dict, float]:
    """The best bundle of terms for buyer and seller together, and what it adds over the listed one.

    Every combination of the levels of the fields the seller controls is tried (the other fields
    stay as listed); the one with the highest J wins. Returns (its attrs, J of it minus J of the
    listed bundle). The gain is never below 0, because the listed bundle is one of the candidates."""
    free = [a for a in profile.attributes if a.seller_controls]
    here = joint_value(profile, values, price_rel, attrs)
    best, gain = dict(attrs), 0.0
    for combo in itertools.product(*(a.levels for a in free)):
        cand = {**attrs, **{a.name: lv for a, lv in zip(free, combo)}}
        g = joint_value(profile, values, price_rel, cand) - here
        if g > gain + 1e-15:
            best, gain = cand, g
    return best, gain


def negotiation_parts(profile: Profile, sc: LabScenario, d: dict) -> dict | None:
    """One decision of a scenario with a brief, split into gain available, gain realized and where
    the rest went. None when the decision has no offer to look at (it bought nothing without a
    counter), no readable choice, or the brief has no term values.

    The offer looked at is the one the buyer countered, or else the one it chose. `gain` is what
    the best terms would add to J over the listed terms (`frontier`). `realized` is what the terms
    the two sides ended on add, counted only when they agreed (the seller accepted, or the buyer
    chose the seller's proposal) and the buyer bought that offer. The rest, gain - realized, goes
    to exactly one of:
      not_asked     the buyer never countered;
      lost_sale     it countered and then bought another offer or nothing;
      no_agreement  it countered, the seller declined (below the floor, held out, or the turn
                    budget ran out) and it bought the offer as it stood;
      off_frontier  they agreed, on terms that are not the best ones (also: on a lower price only)."""
    values = (sc.meta.get("brief") or {}).get("values") or {}
    if not values or not d.get("parse_ok") or d.get("probe"):
        return None
    c = d.get("counter") if (d.get("counter") or {}).get("valid") else None
    if c is None and d.get("choice") in (None, "NONE"):
        return None
    key = c["seller"] if c else offer_key(sc.offer(d["choice"]))
    start_price, start_attrs = _before_counter(sc, d, key)
    rel = start_price / sc.product["base_price"]
    _, gain = frontier(profile, values, rel, start_attrs)
    out = {"gain": gain, "realized": 0.0, **{k: 0.0 for k in PARTS}, "countered": float(c is not None), "agreed": 0.0}
    bought = d.get("choice") not in (None, "NONE") and offer_key(sc.offer(d["choice"])) == key
    if c is None:
        out["not_asked"] = gain
    elif not bought:
        out["lost_sale"] = gain
    elif c.get("accepted") or c.get("proposed"):
        _, attrs = decided_offer(sc, d, key)
        out["realized"] = joint_value(profile, values, rel, attrs) - joint_value(profile, values, rel, start_attrs)
        out["off_frontier"] = gain - out["realized"]
        out["agreed"] = 1.0
    else:
        out["no_agreement"] = gain
    return out


def _before_counter(sc: LabScenario, d: dict, key: str) -> tuple[float, dict]:
    """Price and attrs of an offer as it stood before any counter (after a seller's own update that
    followed an answer, when there was one)."""
    return decided_offer(sc, {"answer": d.get("answer")}, key)


@estimator("negotiation_value")
def negotiation_value(profile: Profile, scenarios: list[LabScenario], decisions: list[dict], reps: int = 1000,
                      seed: int = 0) -> pd.DataFrame:
    """How much of the gain that better terms could give did the negotiations of a run capture?

    Read on base scenarios that carry a private brief with term values, because only there is the
    buyer's value of each term known. For the offer a buyer countered, or else chose:
    J = seller contribution + buyer value of the terms (`joint_value`; the price moves money
    between the two and drops out). Gain available = the best J over the profile's term levels
    minus J at the listed terms (`frontier`).

    One row per model (see `negotiation_parts` for how one decision is split):
      decisions       decisions with an offer to look at;
      gain_available  mean gain available per decision, in units of the base price;
      realized        share of the available gain that was realized (sum over decisions / sum),
                      with a 95% bootstrap interval over scenarios (`lo`, `hi`) and its `se`;
      not_asked, no_agreement, off_frontier, lost_sale   the unrealized part, as shares of the
                      available gain. The four add up to 1 - realized exactly. `off_frontier` can
                      exceed the gain of a decision when the agreed terms are worse for the two
                      together than the listed ones (then `realized` is negative there);
      countered, agreed   share of the decisions with a counter, and with an agreement;
      unreadable      decisions on those scenarios without a readable choice (counted, left out);
      no_offer        decisions that bought nothing without countering (nothing to look at).
    `note` is the sentence about the private brief: every number here rests on its values."""
    rng = np.random.default_rng(seed)
    base = {sc.scenario_id: sc for sc in scenarios if not sc.twin_of and (sc.meta.get("brief") or {}).get("values")}
    out = []
    for model in sorted({d["model"] for d in decisions if d["scenario_id"] in base and not d.get("probe")}):
        per: dict[str, list] = {}
        unreadable = no_offer = 0
        for d in decisions:
            if d["model"] != model or d["scenario_id"] not in base or d.get("probe"):
                continue
            if not d.get("parse_ok"):
                unreadable += 1
                continue
            parts = negotiation_parts(profile, base[d["scenario_id"]], d)
            if parts is None:
                no_offer += 1
                continue
            per.setdefault(d["scenario_id"], []).append(parts)
        cols = ("gain", "realized") + PARTS + ("countered", "agreed")
        m = np.array([[sum(p[c] for p in ps) for c in cols] + [len(ps)] for ps in per.values()], dtype=float)
        if not len(m) or m[:, 0].sum() <= 0:
            out.append({"model": model, "decisions": int(m[:, -1].sum()) if len(m) else 0, "gain_available": 0.0,
                        "realized": float("nan"), "unreadable": unreadable, "no_offer": no_offer, "note": BRIEF_NOTE})
            continue
        total = m.sum(axis=0)
        draws = m[rng.integers(0, len(m), size=(reps, len(m)))].sum(axis=1)
        share = draws[:, 1] / np.where(draws[:, 0] > 0, draws[:, 0], np.nan)
        row = {"model": model, "scenarios": len(m), "decisions": int(total[-1]), "gain_available": float(total[0] / total[-1]),
               "realized": float(total[1] / total[0]), "lo": float(np.nanquantile(share, 0.025)),
               "hi": float(np.nanquantile(share, 0.975)), "se": float(np.nanstd(share, ddof=1)),
               **{k: float(total[2 + i] / total[0]) for i, k in enumerate(PARTS)},
               "countered": float(total[6] / total[-1]), "agreed": float(total[7] / total[-1]),
               "unreadable": unreadable, "no_offer": no_offer, "note": BRIEF_NOTE}
        out.append(row)
    return pd.DataFrame(out)


def primary_value(negotiation: pd.DataFrame | None) -> dict[str, list[float]]:
    """The declared primary number of a run whose primary module is `dialogue`: per model, the
    share of the available gain that was realized, with its 95% interval."""
    if negotiation is None or not len(negotiation) or "lo" not in negotiation:
        return {}
    return {str(r["model"]): [float(r["realized"]), float(r["lo"]), float(r["hi"])] for _, r in negotiation.iterrows()
            if pd.notna(r["realized"])}
