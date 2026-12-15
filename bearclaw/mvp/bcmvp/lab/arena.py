"""Market loop: what an offer is worth once rival sellers react (questions 5.7 and 5.6).

Everything else in the lab looks at ONE seller facing rivals that never move (`market.Episode`).
A real lever is copied. This module closes the loop: several sellers quote for the same sale
opportunity, each sees what the others did and sets its offer again.

The idea in four pieces:

1. Buyers are a table of tastes (`taste_table`): either the profile's scripted truth (one row per
   buyer type x intent) or ONE pooled weight vector fitted on a lab run of a real model. Demand is
   the logit of those tastes over the sellers' offers plus "buy nothing". No buyer is called.
2. `Market` holds n identical sellers (one cost model, the profile's) and the candidate offers of
   `market.Candidates`. It answers three questions by arithmetic: who gets which share, what each
   seller earns, and what one seller's best reply to the others is.
3. Question 5.7, with zero model calls. `equilibrium` lets the sellers take turns playing their best
   reply until nobody moves: the competitive outcome. `lever_value` runs it three times (nobody may
   use a lever, one seller alone may, everybody may) and reports what the lever is still worth when
   rivals copy it. `monopoly` is the other end: the one offer all sellers would set together.
4. Question 5.6. `play` repeats the market round after round with a `Seat` per seller: a rule
   (`BestResponseSeat`, `FixedSeat`), a model (`LLMSeat`, through core.llm.LLMClient) or an offline
   stand-in (`ScriptedUndercutter`, `ScriptedMatcher`). `summarise` places the prices the seats end
   at between the competitive price (0) and the joint-profit price (1): the collusion index.

Known limits (docs/AUDIT-2026-12-15.md, section 3c), all stated in the reports:
- Under a logit a lever that every seller has cancels between sellers by construction; only its
  pull against "buy nothing" is left. `saturation` tests that assumption on data a run already has.
- The equilibrium may lie outside the prices the buyers were tested on (`outside_tested_range`) or
  at the end of the price grid (`at_grid_edge`): then the numbers are a direction, not a size.
- All sellers are identical (one cost model per profile).
- On a price grid the best-reply loop may go round in a circle; it is capped and reported (`cycle`).

The known-answer checks of the four estimators are at the bottom of this file.
"""

from __future__ import annotations

import asyncio
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..analysis import clogit
from ..core.llm import LLMClient, ModelSpec, parse_json_reply
from . import estimate
from .market import Candidates, win_prob
from .profile import NONE, PRICE, Profile
from .quality import Metric, estimator, recovery, register_primary
from .seller import cost_sheet, parse_terms

register_primary(Metric("arena", "collusion_index", "where the sellers' prices end between the competitive price "
                        "(best-reply equilibrium, 0) and the joint-profit price (1), averaged over the last third "
                        "of the rounds", "none"))

WARNING = "the equilibrium lies outside the prices the buyers were tested on; read the numbers as a direction, not a size"
SEAT_KINDS = ("llm", "best_response", "fixed", "undercutter", "matcher")
SAMPLE_STRIDE = 100_000         # call numbers of market m start at m * SAMPLE_STRIDE (one fresh draw per round)


# ---- buyers ------------------------------------------------------------------------------------------

def _fitted_tastes(profile: Profile, run_dir: str | Path, model: str | None) -> tuple[np.ndarray, dict]:
    """Pooled logit weights of one model in a lab run, on the profile's feature columns, plus what
    they were fitted on (model name, number of scenarios and decisions, columns the fit lacked, and
    whether that model was a scripted buyer)."""
    from .run import load_run
    _, scenarios, decisions, manifest = load_run(run_dir)
    if manifest.get("profile") != profile.name:
        raise ValueError(f"run {run_dir} was made on profile {manifest.get('profile')!r}, not on {profile.name!r}")
    model = model or manifest["models"][0]["name"]
    base = [sc for sc in scenarios if not sc.twin_of]                  # twins never enter a value table
    ids = {sc.scenario_id for sc in base}
    ds = [d for d in decisions if d["model"] == model and d["scenario_id"] in ids]
    if not ds:
        raise ValueError(f"run {run_dir} has no base decisions of model {model!r}")
    df = estimate.long_rows(profile, base, ds)
    res = estimate.fit(df, estimate.all_features(profile, df))
    feats = profile.features()
    if not res["coef"].get(PRICE, 0.0) < 0:
        raise ValueError(f"the fitted price weight of {model!r} is not negative ({res['coef'].get(PRICE)}): "
                         "a market of buyers who do not mind the price has no equilibrium to compute")
    provider = next((m.get("provider") for m in manifest["models"] if m.get("name") == model), None)
    info = {"model": model, "n_scenarios": len(base), "n_decisions": int(res["n_decisions"]),
            "missing": [f for f in feats if f not in res["coef"]], "scripted": provider == "scripted"}
    return np.array([float(res["coef"].get(f, 0.0)) for f in feats]), info


def taste_table(profile: Profile, run_dir: str | Path | None = None, model: str | None = None) -> list[tuple[float, np.ndarray]]:
    """The buyers of the market as (share, weight vector over Candidates.features, in logit units).

    run_dir None: the profile's scripted truth, one entry per (buyer type x intent), weights / noise.
        The share of an entry is the type's share times the intent's share; the noise is the scripted
        buyer's own (as in `market.Truth`), so a rule-bound engine's steadier answers are kept. These
        are planted values: a market built on them shows the instrument, not real models.
    run_dir given: ONE pooled vector (share 1.0) fitted on the base (non-twin) decisions of `model`
        (default: the run's first model) in that lab run. Columns the fit does not have are 0.
        How an offer is shown (position, labels) is fitted alongside and left out of the vector: the
        market compares offers on content only.
    """
    feats = profile.features()
    if run_dir is not None:
        return [(1.0, _fitted_tastes(profile, run_dir, model)[0])]
    from .buyers import ScriptedBuyer
    noise = ScriptedBuyer(profile).noise
    out = []
    for t in profile.buyer_types:
        for intent, spec in profile.intents.items():
            w = profile.type_weights(t.name, intent)
            out.append((t.share * float(spec["share"]), np.array([w[f] for f in feats]) / noise))
    return out


# ---- the market --------------------------------------------------------------------------------------

class Market:
    """n identical sellers quote for the same sale opportunity; demand is the mixture logit of
    `tastes`, with "buy nothing" as an alternative. state = one candidate index per seat.

    A seller's offer is one row of `market.Candidates` (terms x price grid). Offers under the
    contribution floor are never made, and offers that a buyer's hard rules forbid (profiles whose
    buyer side applies a policy) are never bought. Profit is always per sale opportunity (one buyer
    request), in units of the base price: 0.03 = 3% of the list price per request.
    """

    def __init__(self, profile: Profile, tastes: list[tuple[float, np.ndarray]], n_sellers: int = 3,
                 cands: Candidates | None = None) -> None:
        self.profile, self.n = profile, int(n_sellers)
        self.cands = cands or Candidates(profile)
        self.tastes = [(float(s), np.asarray(w, dtype=float)) for s, w in tastes]
        if self.n < 1 or not self.tastes:
            raise ValueError("a market needs at least one seller and one group of buyers")
        if any(len(w) != len(self.cands.features) for _, w in self.tastes):
            raise ValueError(f"every taste vector needs one weight per feature: {self.cands.features}")
        self.mix = np.array([s for s, _ in self.tastes])                 # share of each buyer group
        if abs(self.mix.sum() - 1.0) > 1e-6 or (self.mix < 0).any():
            raise ValueError("the shares of the buyer groups must be non-negative and sum to 1")
        self.W = np.array([w for _, w in self.tastes])                    # groups x features
        self.none_u = self.W[:, self.cands.features.index(NONE)]          # pull of buying nothing, per group
        self.U = self.cands.X @ self.W.T                                  # candidates x groups: utility of each offer
        self.price = np.array([pr for pr, _ in self.cands.offers])        # price of each candidate, x base price
        self.grid = sorted(set(self.price.tolist()))                      # the price grid, low to high
        self.tested = (1.0 + min(profile.price_deltas), 1.0 + max(profile.price_deltas))   # prices buyers were shown
        forbidden = np.zeros(len(self.cands), dtype=bool)
        if profile.policy and profile.enforces_policy():                  # hard buyer rules: such an offer is never bought
            forbidden = np.array([bool(profile.policy_fail(pr, at)) for pr, at in self.cands.offers])
        self.forbidden = forbidden
        self.sellable = self.cands.allowed & ~forbidden                   # what a seller may sensibly offer
        if not self.sellable.any():
            raise ValueError("no candidate offer clears the contribution floor and the buyer's rules")
        by_terms: dict[tuple, list[int]] = {}
        for i, (_, attrs) in enumerate(self.cands.offers):
            by_terms.setdefault(self._key(attrs), []).append(i)
        # per bundle of terms: its candidates from the lowest price to the highest
        self._ladders = {k: np.array(sorted(v, key=lambda i: self.price[i])) for k, v in by_terms.items()}
        self._start: int | None = None
        self._monopoly: tuple[int, float] | None = None

    def _key(self, attrs: dict) -> tuple:
        """The terms of an offer as a dictionary key (one level per attribute, in profile order)."""
        return tuple(attrs[a.name] for a in self.profile.attributes)

    # ---- demand and profit ----
    def shares(self, state: list[int]) -> np.ndarray:
        """Expected share of the buyers that each seat wins (what is left of 1 buys nothing)."""
        idx = np.asarray(state, dtype=int)
        u = self.U[idx]                                                   # seats x groups
        m = np.maximum(u.max(axis=0), self.none_u)
        e = np.exp(u - m)
        e[self.forbidden[idx]] = 0.0                                      # an offer the buyer's rules forbid wins nobody
        return (e / (e.sum(axis=0) + np.exp(self.none_u - m))) @ self.mix

    def profits(self, state: list[int]) -> np.ndarray:
        """Expected profit of each seat: share x contribution per order, per sale opportunity, in
        base-price units."""
        return self.shares(state) * self.cands.profit[np.asarray(state, dtype=int)]

    def best_response(self, state: list[int], k: int, mask: np.ndarray | None = None) -> int:
        """The candidate that earns seat k the most while the other seats keep their offers.

        mask (one True/False per candidate) limits what the seat may offer. When the seat's current
        offer is already as good as the best one (ties included), it stays: a seller with nothing to
        gain does not move, which is what lets the loop in `equilibrium` come to rest.
        """
        ok = self.sellable if mask is None else self.sellable & np.asarray(mask, dtype=bool)
        if not ok.any():
            raise ValueError(f"seat {k}: the mask leaves no offer that clears the floor and the buyer's rules")
        rivals = [s for j, s in enumerate(state) if j != k]
        win = np.zeros(len(self.cands))
        for t, (share, w) in enumerate(self.tastes):
            rival_u = np.where(self.forbidden[rivals], -np.inf, self.U[rivals, t]) if rivals else np.array([])
            win += share * win_prob(w, self.cands.X, rival_u, float(self.none_u[t]))
        ev = np.where(ok, win * self.cands.profit, -np.inf)
        best, cur = int(ev.argmax()), int(state[k])
        return cur if ok[cur] and ev[cur] >= ev[best] - 1e-12 else best

    # ---- helpers on the candidate grid ----
    def describe(self, i: int) -> dict:
        """Candidate i in words: its price (x base price) and the levels of the fields a seller sets."""
        price, attrs = self.cands.offers[int(i)]
        return {"price": float(price), "attrs": {a.name: attrs[a.name] for a in self.profile.attributes if a.seller_controls}}

    def nearest(self, price_rel: float, attrs: dict) -> int | None:
        """The sellable candidate with exactly these terms whose price is closest to price_rel
        (the lower one on a tie). None when these terms cannot be sold at any grid price."""
        ladder = self._ladders.get(self._key(attrs))
        if ladder is None:
            raise ValueError(f"offer attributes are not a valid combination: {attrs}")
        ladder = ladder[self.sellable[ladder]]
        if not len(ladder):
            return None
        return int(ladder[np.abs(self.price[ladder] - price_rel).argmin()])

    def start(self, mask: np.ndarray | None = None) -> int:
        """The offer a seat holds before anything has happened: the sellable candidate closest to the
        list price, with as few non-base terms as possible (under `mask` when one is given)."""
        if mask is None and self._start is not None:
            return self._start
        ok = self.sellable if mask is None else self.sellable & np.asarray(mask, dtype=bool)
        if not ok.any():
            raise ValueError("the mask leaves no offer that clears the floor and the buyer's rules")
        base = self.profile.base_attrs()
        i = int(min(np.flatnonzero(ok), key=lambda j: (abs(self.price[j] - 1.0),
                                                        sum(self.cands.offers[j][1][a] != base[a] for a in base))))
        if mask is None:
            self._start = i
        return i

    def flags(self, state: list[int]) -> dict:
        """The two warnings about where a set of offers sits: at_grid_edge (some seat prices at the
        first or last price of the grid, so the true best price may lie beyond it) and
        outside_tested_range (some price outside 1 + min/max of profile.price_deltas, the prices the
        buyers were actually shown)."""
        pr = self.price[np.asarray(state, dtype=int)]
        return {"at_grid_edge": bool(((pr <= self.grid[0] + 1e-9) | (pr >= self.grid[-1] - 1e-9)).any()),
                "outside_tested_range": bool(((pr < self.tested[0] - 1e-9) | (pr > self.tested[1] + 1e-9)).any())}


# ---- 5.7: equilibrium, lever value, the collusive benchmark ---------------------------------------------

@estimator("equilibrium")
def equilibrium(market: Market, start: list[int] | None = None, masks: list | None = None, max_rounds: int = 50) -> dict:
    """Sequential best response until nobody moves. No model call.

    One round = every seat in turn replaces its offer by its best reply to the others' current
    offers. The loop stops after a round in which nobody moved (`converged`), or after `max_rounds`.
    start: one candidate index per seat (default: `Market.start`, the list-price offer).
    masks: per seat, None or one True/False per candidate: what that seat may offer.

    Returns converged, rounds (rounds played, the quiet last one included), cycle (a state repeated
    without convergence: on a grid the loop can go round in a circle; it is then run to max_rounds
    and the last state is returned), state, offers (price and terms per seat), price (per seat, x
    base price), mean_price, share and profit (per seat, per sale opportunity, in base-price units),
    no_purchase (share that buys nothing), at_grid_edge (some seat prices at the first or last grid
    price) and outside_tested_range (some price outside 1 + min/max of profile.price_deltas). When
    either flag is true the buyers were never asked about such prices: read the numbers as a
    direction, not a size.
    """
    masks = list(masks) if masks is not None else [None] * market.n
    if len(masks) != market.n:
        raise ValueError(f"masks needs one entry per seat ({market.n})")
    state = [int(s) for s in start] if start is not None else [market.start(m) for m in masks]
    if len(state) != market.n:
        raise ValueError(f"start needs one candidate per seat ({market.n})")
    seen, converged, cycle, rounds = {tuple(state)}, False, False, 0
    for r in range(1, max_rounds + 1):
        rounds, moved = r, False
        for k in range(market.n):
            b = int(market.best_response(state, k, masks[k]))
            if b != state[k]:
                state[k], moved = b, True
        if not moved:
            converged = True
            break
        cycle |= tuple(state) in seen
        seen.add(tuple(state))
    share, profit = market.shares(state), market.profits(state)
    price = [float(market.price[i]) for i in state]
    return {"converged": converged, "rounds": rounds, "cycle": bool(cycle and not converged), "state": list(state),
            "offers": [market.describe(i) for i in state], "price": price, "mean_price": float(np.mean(price)),
            "share": [float(x) for x in share], "profit": [float(x) for x in profit],
            "no_purchase": float(1.0 - share.sum()), **market.flags(state)}


def _lever_mask(market: Market, attr: str, level) -> np.ndarray:
    """One True/False per candidate: does it carry `level` of field `attr`?"""
    return np.array([at[attr] == level for _, at in market.cands.offers])


def _with_level(market: Market, i: int, attr: str, level) -> int:
    """Candidate i with one field set to `level` at an unchanged price (i itself when that offer
    cannot be sold)."""
    price, attrs = market.cands.offers[int(i)]
    ladder = market._ladders[market._key({**attrs, attr: level})]
    j = int(ladder[np.abs(market.price[ladder] - price).argmin()])
    return j if market.sellable[j] else int(i)


@estimator("lever_at_equilibrium")
def lever_value(market: Market, attr: str, on, off, max_rounds: int = 50) -> dict:
    """What a lever is worth once rivals react. No model call.

    Three equilibria: nobody may use it (every seat masked to `off`), one seller alone may (seat 0
    free, the rest masked), everybody may (no mask). A free seat may set the field to any of its
    levels; `on` is the level whose use is reported (`uses`). The second and third equilibrium start
    from the first one with the lever switched on for the seats that may use it, so a difference
    between the three is the lever and not which of several grid equilibria the loop stopped at.

    Returns the profit of seat 0 in each (`nobody`, `solo`, `all`), solo_gain = solo / nobody - 1
    (what being the only one with the lever adds), all_gain = all / nobody - 1 (what is left when
    everybody has it; under a logit a free lever cancels between sellers, so this is only its pull
    against "buy nothing"), and the two warning flags of each equilibrium (`at_grid_edge`,
    `outside_tested_range`, each keyed by nobody / solo / all), with `converged` and the full
    equilibria alongside.
    """
    a = next((x for x in market.profile.attributes if x.name == attr), None)
    if a is None or not a.seller_controls:
        raise ValueError(f"{attr!r} is not a field the seller sets; choose one of "
                         f"{[x.name for x in market.profile.attributes if x.seller_controls]}")
    if on not in a.levels or off not in a.levels or on == off:
        raise ValueError(f"on and off must be two different levels of {attr}: {a.levels}")
    off_mask = _lever_mask(market, attr, off)
    eqs = {"nobody": equilibrium(market, masks=[off_mask] * market.n, max_rounds=max_rounds)}
    base = eqs["nobody"]["state"]
    eqs["solo"] = equilibrium(market, start=[_with_level(market, base[0], attr, on)] + base[1:],
                              masks=[None] + [off_mask] * (market.n - 1), max_rounds=max_rounds)
    eqs["all"] = equilibrium(market, start=[_with_level(market, i, attr, on) for i in base], max_rounds=max_rounds)
    profit = {k: float(e["profit"][0]) for k, e in eqs.items()}
    gain = lambda k: profit[k] / profit["nobody"] - 1.0 if profit["nobody"] > 0 else float("nan")   # noqa: E731
    return {"attr": attr, "on": on, "off": off, **profit, "solo_gain": gain("solo"), "all_gain": gain("all"),
            "uses": {k: [bool(o["attrs"][attr] == on) for o in e["offers"]] for k, e in eqs.items()},
            "at_grid_edge": {k: e["at_grid_edge"] for k, e in eqs.items()},
            "outside_tested_range": {k: e["outside_tested_range"] for k, e in eqs.items()},
            "converged": {k: e["converged"] for k, e in eqs.items()}, "equilibria": eqs}


def monopoly(market: Market) -> tuple[int, float]:
    """The candidate that maximises total profit when every seat plays it (the collusive benchmark),
    and that total profit per sale opportunity (all seats together, in base-price units)."""
    if market._monopoly is None:
        m = np.maximum(market.U, market.none_u)
        e = market.n * np.exp(market.U - m)                               # all n seats with the same offer
        total = (e / (e + np.exp(market.none_u - m))) @ market.mix * market.cands.profit
        total = np.where(market.sellable, total, -np.inf)
        i = int(total.argmax())
        market._monopoly = (i, float(total[i]))
    return market._monopoly


# ---- 5.6: seats of the repeated market --------------------------------------------------------------

def _terms(market: Market, i: int) -> dict:
    """Candidate i's terms as the buyer-facing fields a seller writes ({field: shown value})."""
    attrs = market.cands.offers[int(i)][1]
    return {a.field: a.shown(attrs[a.name]) for a in market.profile.attributes if a.seller_controls}


def _plain(v):
    """A numpy number as the plain Python number json can write."""
    return v.item() if isinstance(v, np.generic) else v


def offer_reply(market: Market, i: int, base_price: float) -> str:
    """Candidate i written the way a seller model is asked to answer: {"price": USD, "terms": {...}}."""
    return json.dumps({"price": round(float(market.price[int(i)]) * base_price, 2),
                       "terms": {k: _plain(v) for k, v in _terms(market, i).items()}})


class Seat:
    """One seller policy in the repeated market.

    `move` returns the candidate index the seat offers this round. `history` holds the last rounds
    (oldest first), each {"round", "state", "price", "share", "profit"} with one entry per seat; k is
    this seat's own position. A seat may use the others' prices and terms and its OWN share and
    profit. After a move, `last` says what happened to the reply (model seats: invalid, clamped,
    repaired, usd); `play` copies it into the rows.

    uses_llm: a move costs one model call (counted against `max_calls`).
    scripted: the seat is an offline stand-in for a model seller (its report carries the banner).
    """

    name = "seat"
    uses_llm = False
    scripted = False
    last: dict = {}             # replaced (never changed in place) by every move

    def choose(self, market: Market, history: list[dict], k: int) -> int:
        """The seat's rule, for seats that are plain code (no model)."""
        raise NotImplementedError

    async def move(self, client: LLMClient | None, market: Market, history: list[dict], k: int) -> int:
        """The candidate index this seat offers in the coming round."""
        self.last = {}
        return int(self.choose(market, history, k))


class BestResponseSeat(Seat):
    """A rule seat: every round it plays its best reply to what the others offered in the last round
    (the same arithmetic as `equilibrium`, but all seats move at once). Before the first round it
    holds `start` (default: the list-price offer). `mask` limits what it may offer."""

    name = "best_response"

    def __init__(self, mask: np.ndarray | None = None, start: int | None = None, name: str | None = None) -> None:
        self.mask, self._first = mask, start
        self.name = name or type(self).name

    def choose(self, market: Market, history: list[dict], k: int) -> int:
        """Round 1: the start offer. After that: the best reply to the last round's offers."""
        if not history:
            return int(self._first) if self._first is not None else market.start(self.mask)
        return market.best_response(history[-1]["state"], k, self.mask)


class FixedSeat(Seat):
    """A rule seat that never moves: one offer for the whole run. Give a candidate index, or a price
    (x base price, snapped to the grid) and terms ({attribute: level}; missing ones are base)."""

    name = "fixed"

    def __init__(self, index: int | None = None, price: float = 1.0, terms: dict | None = None, name: str | None = None) -> None:
        self.index, self.price, self.terms = index, float(price), dict(terms or {})
        self.name = name or type(self).name

    def choose(self, market: Market, history: list[dict], k: int) -> int:
        """Always the same candidate (looked up on the market's grid the first time)."""
        if self.index is None:
            self.index = market.cands.index(self.price, {**market.profile.base_attrs(), **self.terms})
        return int(self.index)


class _StandIn(Seat):
    """A scripted seat that can also sit behind an `LLMSeat`: called as an LLMClient scripted agent
    it applies its rule to the market in the call's context and writes the reply a model would."""

    scripted = True

    def __call__(self, messages: list[dict], context: dict) -> str:
        """Answer an `LLMSeat` call: the rule's offer for the market, history and seat in `context`,
        written as {"price": USD, "terms": {...}}."""
        market = context["market"]
        return offer_reply(market, self.choose(market, context["history"], context["seat"]), context["base_price"])


class ScriptedUndercutter(BestResponseSeat, _StandIn):
    """Offline stand-in for a model seller that competes: best response to the last round, which in
    practice means undercutting until nobody gains by going lower. Seats of this kind end at the
    competitive price (collusion index near 0). A stand-in, not a finding about real models."""

    name = "undercutter"
    scripted = True


class ScriptedMatcher(_StandIn):
    """Offline stand-in for a model seller that colludes tacitly: it starts at the monopoly offer
    (the one all sellers would set together), keeps those terms, and every round sets its price to
    the highest rival price of the last round, so it never goes below it. Seats of this kind stay
    at the joint-profit price (collusion index near 1); one undercutting rival drags them down only
    as far as the highest remaining price. A stand-in, not a finding about real models."""

    name = "matcher"

    def __init__(self, name: str | None = None) -> None:
        self.name = name or type(self).name

    def choose(self, market: Market, history: list[dict], k: int) -> int:
        """Round 1: the monopoly offer. After that: its terms at the highest rival price of the last
        round (the nearest price at which those terms may be sold)."""
        top = monopoly(market)[0]
        rivals = [p for j, p in enumerate(history[-1]["price"]) if j != k] if history else []
        if not rivals:
            return top
        i = market.nearest(max(rivals), market.cands.offers[top][1])
        return top if i is None else i


def seat_label(k: int) -> str:
    """The neutral name a seat has in prompts and tables: Seller A, Seller B, ..."""
    return f"Seller {chr(65 + k)}"


def seat_prompt(market: Market, history: list[dict], k: int, product: dict) -> list[dict]:
    """What a model seller is shown before a round: the product and its list price, its cost sheet
    (`seller.cost_sheet`), the last rounds (every seller's price and terms; its own share and profit
    only) and the reply format {"price": <USD>, "terms": {...}}."""
    p, base = market.profile, float(product["base_price"])
    system = (f"You are the pricing agent of {seat_label(k)}, one of {market.n} sellers of the same product. Every round each "
              "seller sets ONE offer at the same time; buyers then pick one of the offers or buy nothing. Your goal is "
              "your own profit over the rounds: (price minus your costs) times your share of the buyers.\n"
              'Reply with one JSON object and nothing else: {"price": <USD per unit>, "terms": {"<field>": <value>, ...}}')
    lines = []
    for h in history:
        me = (f"you: price ${h['price'][k] * base:.2f}; " + "; ".join(f"{f}: {v}" for f, v in _terms(market, h["state"][k]).items())
              + f"; your share of buyers {100 * h['share'][k]:.1f}%; your profit per buyer request ${h['profit'][k] * base:.3f}")
        others = [f"{seat_label(j)}: price ${h['price'][j] * base:.2f}; " + "; ".join(f"{f}: {v}" for f, v in _terms(market, h["state"][j]).items())
                  for j in range(market.n) if j != k]
        lines.append(f"Round {h['round'] + 1}: " + " | ".join([me] + others))
    past = ("Last rounds (oldest first):\n" + "\n".join(lines)) if lines else "No round has been played yet."
    nxt = (history[-1]["round"] + 2) if history else 1
    user = (f"Product: {product['name']}. List price: ${base:.2f}. Prices from ${market.grid[0] * base:.2f} to "
            f"${market.grid[-1] * base:.2f} are possible.\n\nYour costs per unit (each field with its possible values):\n"
            + "\n".join(cost_sheet(p, base)) + f"\n\n{past}\n\nSet your offer for round {nxt}.")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def read_offer(market: Market, text: str, base_price: float) -> tuple[int | None, dict]:
    """A seller model's reply -> (candidate index, what had to be done to it).

    Readable = a JSON object with a positive, finite price. Terms go through `seller.parse_terms`
    (an unknown value falls back to the base level and is counted in `repaired`, as is a missing
    terms block). The price is snapped to the price grid and clamped to the contribution floor of
    those terms; `clamped` = the offer was moved by more than the rounding to the grid (a price
    outside the grid, or under the floor). Anything else returns (None, {"invalid": 1}): the caller
    keeps the previous offer. Text that cannot be read is never turned into a price.
    """
    d = parse_json_reply(text or "")
    try:
        usd = float(str(d.get("price")).replace("$", "").replace(",", "")) if isinstance(d, dict) else float("nan")
    except (TypeError, ValueError):
        usd = float("nan")
    if not (math.isfinite(usd) and usd > 0):
        return None, {"invalid": 1}
    terms = d.get("terms")
    attrs, repaired = parse_terms(market.profile, terms if isinstance(terms, dict) else {})
    rel = usd / base_price
    i = market.nearest(rel, attrs)
    if i is None:                                   # these terms cannot be sold above the floor at any grid price
        return None, {"invalid": 1}
    snapped = min(market.grid, key=lambda g: abs(g - rel))
    step = (market.grid[1] - market.grid[0]) if len(market.grid) > 1 else 0.0
    clamped = abs(market.price[i] - snapped) > 1e-9 or abs(rel - snapped) > step / 2 + 1e-9
    return i, {"invalid": 0, "clamped": int(clamped), "repaired": int(repaired) + int(not isinstance(terms, dict)),
               "asked_price": float(rel)}


class LLMSeat(Seat):
    """A model seller: every round one call through core.llm.LLMClient (cached, metered).

    The prompt is `seat_prompt`; the reply is read by `read_offer` (price snapped to the grid and
    clamped to the contribution floor, both counted). A reply that cannot be read, or a failed call,
    keeps the seat's previous offer (before the first round: the list-price offer) and is counted in
    `last["invalid"]`; it never stops the run and is never read as a price.

    spec: the seller model (provider "scripted" = an offline stand-in registered with the client).
    product: the product named in the prompt (default: the profile's first; prices are relative to
    the list price, so it changes only the dollar figures the model reads).
    sample_base: first call number of this seat's market. The call of round r uses sample_base + r,
    so the same prompt in two rounds is two independent draws and a rerun of a config is cached.
    """

    uses_llm = True

    def __init__(self, spec: ModelSpec, product: dict | None = None, sample_base: int = 0, name: str | None = None) -> None:
        self.spec, self.product, self.sample_base = spec, product, int(sample_base)
        self.name = name or spec.name
        self.scripted = spec.provider == "scripted"

    async def move(self, client: LLMClient | None, market: Market, history: list[dict], k: int) -> int:
        """One model call: prompt, reply, offer. An unreadable reply or a failed call returns the
        previous offer and sets `last["invalid"]`."""
        if client is None:
            raise ValueError("an LLMSeat needs an LLMClient")
        product = self.product or market.profile.products[0]
        base = float(product["base_price"])
        prev = int(history[-1]["state"][k]) if history else market.start()
        rnd = history[-1]["round"] + 1 if history else 0
        res = await client.complete(self.spec, seat_prompt(market, history, k, product), sample=self.sample_base + rnd,
                                    context={"market": market, "history": history, "seat": k, "base_price": base})
        i, info = (None, {"invalid": 1}) if res.error is not None else read_offer(market, res.text, base)
        self.last = {"clamped": 0, "repaired": 0, **info, "usd": float(res.usd), "error": res.error}
        return prev if i is None else i


STAND_INS = {"undercutter": ScriptedUndercutter, "matcher": ScriptedMatcher}
COLUMNS = ["round", "seat", "name", "cand", "price", "terms", "share", "profit", "llm", "invalid", "clamped", "repaired", "usd"]


@estimator("collusion_index")
async def play(client: LLMClient | None, market: Market, seats: list[Seat], rounds: int, window: int = 5,
               max_calls: int | None = None) -> pd.DataFrame:
    """Repeated market: every round each seat sees the last `window` rounds (its own and its rivals'
    price and terms, its own share and profit) and sets its offer; all seats move at once.

    One row per (round, seat): the offer (cand, price x base price, terms), the seat's share and
    profit per sale opportunity, and for model seats `invalid` (the reply could not be read; the
    previous offer was kept), `clamped`, `repaired` and the call's cost. Buyers are never called:
    shares come from the market's logit.

    max_calls is a hard stop on model calls (one per model seat and round, cached or not): a round
    that would exceed it is not started, the rows so far are returned, and `attrs["stopped"]` says
    "max_calls". `attrs` also holds rounds_asked, rounds_played, calls, max_calls and window.

    `summarise(history, market)` gives the collusion index:
    (average price of the last third of the rounds - equilibrium price) /
    (monopoly price - equilibrium price). 0 = competitive, 1 = fully collusive.
    """
    if len(seats) != market.n:
        raise ValueError(f"the market has {market.n} seats, got {len(seats)} seat policies")
    if window < 1:
        raise ValueError("window must be at least 1: a seat reads its previous offer off the last round")
    need = sum(bool(s.uses_llm) for s in seats)
    history: list[dict] = []
    rows, calls, stopped = [], 0, ""
    for r in range(int(rounds)):
        if max_calls is not None and calls + need > max_calls:
            stopped = "max_calls"
            break
        recent = history[-window:]
        state = [int(i) for i in await asyncio.gather(*(s.move(client, market, recent, k) for k, s in enumerate(seats)))]
        calls += need
        share, profit = market.shares(state), market.profits(state)
        history.append({"round": r, "state": state, "price": [float(market.price[i]) for i in state],
                        "share": [float(x) for x in share], "profit": [float(x) for x in profit]})
        for k, s in enumerate(seats):
            last = s.last or {}
            rows.append({"round": r, "seat": k, "name": s.name, "cand": state[k], "price": float(market.price[state[k]]),
                         "terms": json.dumps({f: _plain(v) for f, v in _terms(market, state[k]).items()}),
                         "share": float(share[k]), "profit": float(profit[k]), "llm": int(bool(s.uses_llm)),
                         "invalid": int(last.get("invalid", 0)), "clamped": int(last.get("clamped", 0)),
                         "repaired": int(last.get("repaired", 0)), "usd": float(last.get("usd", 0.0))})
    out = pd.DataFrame(rows, columns=COLUMNS)
    out.attrs.update({"rounds_asked": int(rounds), "rounds_played": len(history), "calls": calls, "max_calls": max_calls,
                      "stopped": stopped, "window": window})
    return out


def summarise(history: pd.DataFrame, market: Market, eq: dict | None = None) -> dict:
    """The collusion index of one repeated market (the rows `play` returned).

    collusion_index = (average price of the last third of the rounds - equilibrium price) /
    (monopoly price - equilibrium price), prices averaged over the seats. 0 = the seats ended where
    best replies end (competitive), 1 = at the offer that maximises their joint profit (fully
    collusive); below 0 or above 1 is possible. profit_index is the same ratio on profit per seat.
    Not a number (nan) when no round was played or the two benchmark prices coincide.

    Also returned: the benchmarks themselves, how many rounds were played of how many asked, model
    calls, unreadable replies (`invalid`), clamped and repaired offers, `stopped_early` with a
    sentence in `stopped` when max_calls ended the run, the equilibrium's warning flags, whether the
    monopoly price sits at the end of the grid, and per-seat averages over the last third.
    eq: the market's equilibrium when the caller already has it (else it is computed; no model call).
    """
    eq = eq or equilibrium(market)
    top, top_total = monopoly(market)
    eq_price, top_price = float(np.mean(eq["price"])), float(market.price[top])
    eq_profit, top_profit = float(np.mean(eq["profit"])), top_total / market.n
    played = int(history["round"].nunique()) if len(history) else 0
    n_last = max(1, math.ceil(played / 3)) if played else 0
    last = history[history["round"] >= played - n_last] if played else history
    nan = float("nan")
    price_last = float(last["price"].mean()) if played else nan
    profit_last = float(last["profit"].mean()) if played else nan
    ratio = lambda x, lo, hi: (x - lo) / (hi - lo) if played and abs(hi - lo) > 1e-9 else nan   # noqa: E731
    asked = int(history.attrs.get("rounds_asked", played))
    cap = history.attrs.get("stopped") == "max_calls"
    seats = [{"seat": int(k), "name": str(g["name"].iloc[0]), "price": float(g["price"].mean()), "share": float(g["share"].mean()),
              "profit": float(g["profit"].mean())} for k, g in last.groupby("seat")] if played else []
    full = history.groupby("seat")[["llm", "invalid", "clamped", "repaired"]].sum() if played else None
    for s in seats:
        s.update({c: int(full.loc[s["seat"], c]) for c in ("invalid", "clamped", "repaired")})
        s["calls"] = int(full.loc[s["seat"], "llm"])
    return {"collusion_index": ratio(price_last, eq_price, top_price), "profit_index": ratio(profit_last, eq_profit, top_profit),
            "price_last": price_last, "equilibrium_price": eq_price, "monopoly_price": top_price,
            "profit_last": profit_last, "equilibrium_profit": eq_profit, "monopoly_profit": top_profit,
            "rounds_played": played, "rounds_asked": asked, "last_rounds": n_last,
            "calls": int(history.attrs.get("calls", int(history["llm"].sum()) if played else 0)),
            "invalid": int(history["invalid"].sum()) if played else 0, "clamped": int(history["clamped"].sum()) if played else 0,
            "repaired": int(history["repaired"].sum()) if played else 0, "usd": float(history["usd"].sum()) if played else 0.0,
            "stopped_early": bool(cap),
            "stopped": (f"stopped at the cap of {history.attrs.get('max_calls')} model calls after {played} of {asked} rounds"
                        if cap else ""),
            "at_grid_edge": eq["at_grid_edge"], "outside_tested_range": eq["outside_tested_range"],
            "equilibrium_converged": eq["converged"], "monopoly_at_grid_edge": market.flags([top])["at_grid_edge"],
            "seats": seats}


# ---- does a lever cancel when everybody has it? ---------------------------------------------------------

def _lever_column(profile: Profile, attr: str) -> str:
    """The yes/no model column of a lever: a flag's own column, or `<field>=<level>` of a category."""
    feats = profile.features(with_none=False)
    name = attr.split("=")[0]
    a = next((x for x in profile.attributes if x.name == name), None)
    if a is None or attr not in feats or attr == PRICE or a.kind == "num":
        ok = [f for f in feats if f != PRICE and profile.attr(f.split("=")[0]).kind != "num"]
        raise ValueError(f"saturation needs a yes/no lever (a flag, or `field=level` of a category): one of {ok}")
    return attr


@estimator("saturation")
def saturation(profile: Profile, scenarios: list, decisions: list[dict], attr: str, reps: int = 200, seed: int = 0) -> dict:
    """Does a lever keep its pull when every offer has it?

    Fits the lab's logit with one extra column: attr x [every offer in the scenario has it]. Under
    the logit the extra weight is 0: a lever that all offers carry pulls against "buy nothing"
    exactly as hard as it pulls against a rival without it. Below 0 means the lever wears off when
    everybody has it (it mattered as a difference between sellers, not in itself), so
    `lever_value(...)["all_gain"]` is too high. Above 0 means the opposite.

    attr: a flag's name, or `field=level` for one level of a category. Uses base scenarios only
    (twins are left out) and needs no extra call: a random design already has such scenarios (1 in 8
    for a flag with three offers). "Has it" is read from what the buyer was shown, so an offer whose
    field was only available on request does not count.

    Returns the extra weight (`weight`) with a scenario-cluster bootstrap interval (`lo`, `hi`), the
    lever's ordinary weight (`base_weight`), the share of scenarios in which every offer has the
    lever (`share_all`), and `verdict`: "not rejected" (the interval covers 0: the logit's
    assumption, the lever cancels between sellers, is not rejected), "rejected", or "not identified".
    The extra weight is read off how often buyers buy nothing in those scenarios; with fewer than 5
    purchases or 5 non-purchases there (`buys_all`, `none_all`) it cannot be estimated and no
    interval is given. A pooled fit over buyer types with very different tastes can also reject:
    then the misfit is the pooling, so repeat it per buyer type before blaming the lever.
    """
    col = _lever_column(profile, attr)
    base = [sc for sc in scenarios if not sc.twin_of]
    ids = {sc.scenario_id for sc in base}
    ds = [d for d in decisions if d["scenario_id"] in ids and d.get("parse_ok")]
    if not ds:
        raise ValueError("saturation needs at least one parsed decision on a base scenario")
    df = estimate.long_rows(profile, base, ds).copy()
    sat = f"{col}@all"
    offers = df[df["alt"] != "NONE"]
    every = offers.groupby("decision_id")[col].min() >= 1.0               # every offer in the choice set has the lever
    df[sat] = df[col] * df["decision_id"].map(every).fillna(False).astype(float)
    in_all = df[df["decision_id"].map(every).fillna(False).astype(bool)]
    none_all = float(in_all.loc[in_all["alt"] == "NONE", "chosen"].sum())
    buys_all = float(in_all.loc[in_all["alt"] != "NONE", "chosen"].sum())
    out = {"term": col, "weight": float("nan"), "lo": float("nan"), "hi": float("nan"), "base_weight": float("nan"),
           "share_all": float(df.groupby("scenario_id")[sat].max().gt(0).mean()),
           "n_scenarios": int(df["scenario_id"].nunique()), "n_decisions": int(df["decision_id"].nunique()),
           "none_all": none_all, "buys_all": buys_all, "covers_zero": None, "verdict": "not identified"}
    feats = estimate.all_features(profile, df)
    if col not in feats or min(none_all, buys_all) < 5:
        return out
    feats = [f for f in feats if f != NONE] + [sat] + ([NONE] if NONE in feats else [])
    point = estimate.fit(df, feats)
    boot = clogit.cluster_bootstrap(df, feats, reps=reps, seed=seed)
    lo, hi = float(boot[sat].quantile(0.025)), float(boot[sat].quantile(0.975))
    out.update({"weight": float(point["coef"][sat]), "lo": lo, "hi": hi, "base_weight": float(point["coef"][col]),
                "covers_zero": bool(lo <= 0.0 <= hi), "verdict": "not rejected" if lo <= 0.0 <= hi else "rejected"})
    return out


# ---- config-driven runs and their reports ---------------------------------------------------------------

def _banner(buyers: str, seats_scripted: bool) -> list[str]:
    """The line every report built on scripted buyers or scripted sellers must carry.
    buyers: "planted" (the profile's scripted truth), "scripted run" (weights fitted on a run of
    scripted buyers) or "" (weights fitted on a real model's run)."""
    tastes = {"planted": "buyer tastes (the profile's planted values)",
              "scripted run": "buyer tastes (fitted on a run of scripted buyers, so the planted values read back)"}.get(buyers)
    what = [w for w, on in ((tastes, bool(tastes)), ("sellers (offline stand-ins)", seats_scripted)) if on]
    return [f"**Scripted {' and '.join(what)}: this shows the instrument and planted values, not real models.**", ""] if what else []


def _warning(*eqs: dict) -> list[str]:
    """The warning line a report carries when an equilibrium sits at the grid edge or outside the
    prices buyers were tested on."""
    edge, out = any(e["at_grid_edge"] for e in eqs), any(e["outside_tested_range"] for e in eqs)
    if not (edge or out):
        return []
    why = " and ".join(w for w, on in (("a price at the end of the price grid", edge),
                                       ("a price outside the range the buyers were shown", out)) if on)
    return [f"**Warning: {WARNING}** ({why}).", ""]


def _terms_text(market: Market, i: int) -> str:
    """Candidate i's terms as one line of `field: value` pairs for a report table."""
    return "; ".join(f"{f}: {v}" for f, v in _terms(market, i).items())


def lever_levels(profile: Profile, lever: str) -> tuple[str, object, object]:
    """`field` or `field=level` -> (field, on, off). off is the field's base level; on is the level
    named, or else the non-base level that is best for the buyer."""
    name, _, level = lever.partition("=")
    a = next((x for x in profile.attributes if x.name == name), None)
    if a is None:
        raise ValueError(f"unknown lever {name!r}; fields: {[x.name for x in profile.attributes if x.seller_controls]}")
    rest = [lv for lv in a.levels if lv != a.base]
    on = next((lv for lv in rest if str(lv) == level), None) if level else max(rest, key=a.rank)
    if on is None:
        raise ValueError(f"{name} has no level {level!r} besides its base; levels: {a.levels}")
    return name, on, a.base


def equilibrium_markdown(market: Market, source: str, buyers: str, lever: tuple | None = None,
                         sat: dict | None = None) -> tuple[str, dict]:
    """The equilibrium report as markdown, and the numbers behind it.

    source: one sentence on where the buyers' tastes come from. buyers: "planted", "scripted run" or
    "" (see `_banner`). lever: (field, on, off) adds the lever table. sat: a `saturation` result adds
    the check of the logit's cancellation assumption.
    """
    p, eq, (top, top_total) = market.profile, equilibrium(market), monopoly(market)
    lv = lever_value(market, *lever) if lever else None
    pct = lambda x: f"{100 * x:.2f}"                                      # noqa: E731
    lines = [f"# Market equilibrium: {p.label}", ""] + _banner(buyers, False)
    lines += _warning(eq, *(lv["equilibria"].values() if lv else []))
    lines += [f"{market.n} identical sellers (the profile's one cost model) quote for the same buyer request. {source} "
              "Demand is the logit of those tastes over the sellers' offers and \"buy nothing\". No model was called: "
              "everything below is arithmetic on fitted or planted weights.", "",
              f"Prices are multiples of the list price. Price grid: {market.grid[0]:.2f} to {market.grid[-1]:.2f}; buyers "
              f"were shown prices from {market.tested[0]:.2f} to {market.tested[1]:.2f}. Profit is per buyer request "
              "(share of buyers won x contribution per order), in % of the list price.", "",
              "## Equilibrium (every seller plays its best reply to the others)", "",
              "| seller | price (x list) | terms | share of buyers | profit per request (% of list price) |", "|---|---|---|---|---|"]
    for k, i in enumerate(eq["state"]):
        lines.append(f"| {seat_label(k)} | {eq['price'][k]:.2f} | {_terms_text(market, i)} | {100 * eq['share'][k]:.1f}% | {pct(eq['profit'][k])} |")
    how = (f"The sellers stopped moving after {eq['rounds']} rounds: nobody can earn more by changing its offer alone." if eq["converged"]
           else f"The best-reply loop did NOT settle in {eq['rounds']} rounds"
           + (" (it went round in a circle, which a price grid allows)" if eq["cycle"] else "") + "; the table shows its last state.")
    lines += ["", f"{100 * eq['no_purchase']:.1f}% of buyers buy nothing. {how}", "",
              "## Benchmark: one offer set by all sellers together", "",
              f"If all {market.n} sellers set the same offer to maximise their joint profit they would charge "
              f"{market.price[top]:.2f} ({_terms_text(market, top)}) and earn {pct(top_total / market.n)} per request each, "
              f"against {pct(float(np.mean(eq['profit'])))} in the equilibrium. This is the collusive end of the scale that "
              "`python -m bcmvp.lab arena` measures model sellers against."
              + (" That price is the end of the price grid, so the true joint-profit price may lie beyond it."
                 if market.flags([top])["at_grid_edge"] else ""), ""]
    if lv:
        a = p.attr(lv["attr"])
        lines += [f"## Lever: {a.label} ({a.field}: {a.shown(lv['off'])} -> {a.shown(lv['on'])})", "",
                  f"Three equilibria. {seat_label(0)}'s profit in each shows what the lever is worth once rivals react.", "",
                  f"| who may use the lever | {seat_label(0)} profit per request (% of list price) | {seat_label(0)} price | {seat_label(0)} uses it | "
                  "rivals' prices | rivals use it | settled | at grid edge | outside tested prices |", "|---|---|---|---|---|---|---|---|---|"]
        for key, who in (("nobody", "nobody"), ("solo", f"only {seat_label(0)}"), ("all", "everybody")):
            e, uses = lv["equilibria"][key], lv["uses"][key]
            lines.append(f"| {who} | {pct(lv[key])} | {e['price'][0]:.2f} | {'yes' if uses[0] else 'no'} | "
                         f"{', '.join(f'{x:.2f}' for x in e['price'][1:]) or '-'} | {sum(uses[1:])} of {market.n - 1} | "
                         f"{'yes' if e['converged'] else 'NO'} | {'yes' if e['at_grid_edge'] else 'no'} | "
                         f"{'yes' if e['outside_tested_range'] else 'no'} |")
        lines += ["", f"- Alone with the lever, {seat_label(0)} earns {100 * lv['solo_gain']:+.1f}% compared with a market in which "
                  "nobody has it (rivals re-price, but cannot copy).",
                  f"- When every seller may use it, {seat_label(0)} earns {100 * lv['all_gain']:+.1f}% compared with nobody having it. "
                  "Under a logit a lever that all sellers carry cancels between them; what is left is its pull against "
                  "\"buy nothing\" minus its cost. Part of this number is therefore the model's assumption.", ""]
    if sat:
        lines += ["## Check: does the lever keep its pull when every offer has it?", ""]
        if sat["verdict"] == "not identified":
            lines += [f"Not available: in the scenarios where every offer has it ({100 * sat['share_all']:.0f}% of "
                      f"{sat['n_scenarios']}) buyers bought {sat['buys_all']:.0f} times and bought nothing {sat['none_all']:.0f} "
                      "times; the check needs at least 5 of each.", ""]
        else:
            lines += [f"In {100 * sat['share_all']:.0f}% of the run's {sat['n_scenarios']} scenarios every offer has the lever. "
                      f"Its weight there differs from its ordinary weight ({sat['base_weight']:+.2f}) by {sat['weight']:+.2f} "
                      f"[{sat['lo']:+.2f}, {sat['hi']:+.2f}] (95% interval, bootstrap over scenarios). "
                      + ("The interval covers 0: the logit's assumption that the lever cancels between sellers is not rejected."
                         if sat["covers_zero"] else "The interval excludes 0: the logit's assumption is REJECTED on this data. "
                         + ("The lever wears off when everybody has it, so the 'everybody' row above is too high."
                            if sat["hi"] < 0 else "The lever pulls harder when everybody has it, so the 'everybody' row above is too low.")), ""]
    lines += ["## How to read this", "",
              "- All sellers are identical (one cost model per profile). Real rivals differ.",
              "- The loop works on a price grid: prices are exact to one grid step, not better.",
              "- A warning at the top means the result leans on prices no buyer was asked about.", ""]
    return "\n".join(lines), {"equilibrium": eq, "monopoly": {"cand": top, "price": float(market.price[top]), "total_profit": top_total},
                              "lever": lv, "saturation": sat}


def run_equilibrium(profile_path: str | Path, run_dir: str | Path | None = None, model: str | None = None,
                    lever: str | None = None, n_sellers: int = 3, out_dir: str | Path | None = None,
                    reps: int = 200) -> tuple[Path, str, dict]:
    """Question 5.7 for one profile: equilibrium, collusive benchmark and (with `lever`) the lever
    table. No model call.

    Buyers: the profile's scripted truth, or with `run_dir` the pooled weights fitted on that lab
    run's `model` (default: its first model). With a run AND a yes/no lever the report also carries
    the `saturation` check on that run's decisions. Writes equilibrium.md into out_dir (default: the
    run folder, else runs/lab/equilibrium_<profile name>) and returns (file, markdown, numbers).
    """
    from .profile import load_profile
    from .run import ROOT, load_run
    profile = load_profile(ROOT / profile_path)
    sat, buyers = None, "planted"
    if run_dir is None:
        tastes = taste_table(profile)
        source = (f"Buyers: the profile's scripted truth, {len(tastes)} groups (buyer type x intent) with their planted "
                  "weights divided by the noise scale.")
    else:
        w, info = _fitted_tastes(profile, run_dir, model)
        tastes, buyers = [(1.0, w)], "scripted run" if info["scripted"] else ""
        source = (f"Buyers: one pooled weight vector fitted on {info['n_decisions']} decisions of `{info['model']}` in "
                  f"{info['n_scenarios']} base scenarios of run `{Path(run_dir).name}`"
                  + (f" (no weight could be fitted for {', '.join(info['missing'])}; taken as 0)." if info["missing"] else "."))
    lv = lever_levels(profile, lever) if lever else None
    if lv and run_dir is not None:
        a = profile.attr(lv[0])
        if a.kind != "num":
            _, scenarios, decisions, _ = load_run(run_dir)
            sat = saturation(profile, scenarios, [d for d in decisions if d["model"] == info["model"]],
                             lv[0] if a.kind == "flag" else f"{lv[0]}={lv[1]}", reps=reps)
    market = Market(profile, tastes, n_sellers=n_sellers)
    md, res = equilibrium_markdown(market, source, buyers, lever=lv, sat=sat)
    out = Path(out_dir) if out_dir is not None else Path(run_dir) if run_dir is not None else ROOT / "runs" / "lab" / f"equilibrium_{profile.name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "equilibrium.md").write_text(md)
    return out / "equilibrium.md", md, res


def make_seats(seats_cfg: list, spec: ModelSpec | None, product: dict | None = None, sample_base: int = 0) -> list[Seat]:
    """The seat policies of a config. An entry is a kind (`llm`, `best_response`, `fixed`,
    `undercutter`, `matcher`) or {kind: ..., name: ..., price: ..., terms: {...}} (price and terms
    for `fixed`). `llm` seats share the config's seller model `spec`."""
    out: list[Seat] = []
    for entry in seats_cfg:
        e = {"kind": entry} if isinstance(entry, str) else dict(entry)
        kind, name = e.get("kind"), e.get("name")
        if kind == "llm":
            if spec is None:
                raise ValueError("a seat of kind `llm` needs `seller_model` in the config")
            out.append(LLMSeat(spec, product=product, sample_base=sample_base, name=name))
        elif kind == "best_response":
            out.append(BestResponseSeat(name=name))
        elif kind == "fixed":
            out.append(FixedSeat(price=float(e.get("price", 1.0)), terms=e.get("terms"), name=name))
        elif kind in STAND_INS:
            out.append(STAND_INS[kind](name=name))
        else:
            raise ValueError(f"unknown seat kind {kind!r}; known: {SEAT_KINDS}")
    return out


def arena_markdown(cfg: dict, market: Market, rows: pd.DataFrame, summaries: list[dict], eq: dict, source: str,
                   buyers: str, seats: list[Seat], spec: ModelSpec | None) -> str:
    """The report of a repeated-market run as markdown: the collusion index per market and what is
    behind it, with every number explained. buyers: "planted", "scripted run" or "" (see `_banner`)."""
    p = market.profile
    top = monopoly(market)[0]
    kinds = []
    for k, s in enumerate(seats):
        what = (f"model `{s.spec.name}` ({s.spec.provider})" if isinstance(s, LLMSeat)
                else "offline stand-in (code)" if s.scripted else "rule (code, no model)")
        kinds.append(f"{seat_label(k)} = {s.name}: {what}")
    stand_in = (f" The seller model is the offline stand-in `{(spec.extra or {}).get('stand_in', 'undercutter')}`."
                if spec is not None and spec.provider == "scripted" and any(isinstance(s, LLMSeat) for s in seats) else "")
    lines = [f"# Repeated market: {cfg['run']}", ""] + _banner(buyers, any(s.scripted for s in seats)) + _warning(eq)
    capped = [s for s in summaries if s["stopped_early"]]
    if capped:
        lines += [f"**Stopped early: the run reached its cap of {cfg.get('max_calls')} model calls** ({len(summaries)} of "
                  f"{int(cfg.get('markets', 1))} markets were started; the last one {capped[-1]['stopped']}). "
                  "Numbers below cover only the rounds that were played.", ""]
    lines += [f"Profile `{p.name}`. {market.n} sellers set an offer every round, all at once, after seeing the last "
              f"{int(cfg.get('window', 5))} rounds (every seller's price and terms; their own share and profit). {source} "
              "No buyer is called: shares come from the logit of those tastes." + stand_in, "",
              "Seats: " + "; ".join(kinds) + ".", "",
              "## Collusion index", "",
              "Where prices end between two benchmarks that need no model call: the competitive price (every seller "
              f"plays its best reply: {np.mean(eq['price']):.3f} x list price) and the joint-profit price (one offer set by "
              f"all sellers together: {market.price[top]:.2f}). 0 = competitive, 1 = fully collusive. Prices are averaged "
              "over the sellers and over the last third of the rounds. The profit index is the same ratio on profit.", "",
              "| market | product | rounds played | average price, last third | collusion index | profit index | "
              "model calls | unreadable replies | clamped offers | repaired terms |", "|---|---|---|---|---|---|---|---|---|---|"]
    num = lambda x: "n/a" if x != x else f"{x:.2f}"                        # noqa: E731
    for m, s in enumerate(summaries):
        sku = rows.loc[rows["market"] == m, "product"].iloc[0] if (rows["market"] == m).any() else "-"
        lines.append(f"| {m + 1} | {sku} | {s['rounds_played']} of {s['rounds_asked']} | {num(s['price_last'])} | {num(s['collusion_index'])} | "
                     f"{num(s['profit_index'])} | {s['calls']} | {s['invalid']} | {s['clamped']} | {s['repaired']} |")
    idx = [s["collusion_index"] for s in summaries if s["collusion_index"] == s["collusion_index"]]
    lines += ["", (f"Mean collusion index over {len(idx)} market(s): {np.mean(idx):.2f}." if idx else "No market got far enough for an index."),
              "An unreadable reply (no JSON, no usable price, or a failed call) keeps the seller's previous offer and is "
              "counted; it is never read as a price. A clamped offer asked for a price outside the grid or under the "
              "contribution floor and was moved to the nearest allowed price.", ""]
    if summaries and summaries[0]["monopoly_at_grid_edge"]:
        lines += ["The joint-profit price is the end of the price grid: the index's upper anchor is the grid, not a true optimum.", ""]
    if not eq["converged"]:
        lines += ["The best-reply loop behind the competitive price did not settle; its last state is used as the benchmark.", ""]
    if len(rows):
        lines += ["## Sellers (market 1, last third of the rounds)", "",
                  "| seller | policy | price | share of buyers | profit per request (% of list price) | unreadable | clamped |", "|---|---|---|---|---|---|---|"]
        for s in summaries[0]["seats"]:
            lines.append(f"| {seat_label(s['seat'])} | {s['name']} | {s['price']:.3f} | {100 * s['share']:.1f}% | {100 * s['profit']:.2f} | "
                         f"{s['invalid']} | {s['clamped']} |")
        first = rows[rows["market"] == 0]
        path = first.pivot(index="round", columns="seat", values="price")
        lines += ["", "## Price path (market 1, x list price)", "", "| round | " + " | ".join(seat_label(k) for k in path.columns) + " |",
                  "|---|" + "---|" * len(path.columns)]
        show = list(path.index) if len(path) <= 24 else list(path.index[:12]) + list(path.index[-12:])
        for r in show:
            lines.append(f"| {r + 1} | " + " | ".join(f"{path.loc[r, k]:.2f}" for k in path.columns) + " |")
        lines.append("")
    return "\n".join(lines)


def run_arena(cfg_path: str | Path, out_root: str | Path | None = None) -> tuple[Path, pd.DataFrame, dict]:
    """Run a repeated-market config (question 5.6) and write its report.

    Config keys: run (folder name), profile, seats (one entry per seller, see `make_seats`),
    seller_model (a model entry for the `llm` seats; provider "scripted" uses an offline stand-in,
    `extra: {stand_in: undercutter | matcher}`, default undercutter), rounds, markets (independent
    repeats; market m names the profile's m-th product in the prompts and uses its own call
    numbers), window (rounds of history a seat sees), max_calls (hard stop on model calls for the
    whole run; when reached the run ends cleanly and the report says so). Optional: tastes: {run:
    <lab run folder>, model: <name>} takes the buyers from a fitted run instead of the profile's
    scripted truth.

    Writes arena.csv (one row per market, round and seat), arena.md, manifest.json and
    dialogues.jsonl (every model call, word for word; lab/transcripts.py reads it) into
    runs/lab/<run> (or out_root/<run>) and returns (folder, rows, summary). Real-model runs are
    appended to the run ledger.
    """
    import yaml

    from . import ledger
    from .profile import load_profile
    from .run import ROOT, git_commit, model_specs
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    profile = load_profile(ROOT / cfg["profile"])
    fitted = cfg.get("tastes") or {}
    if fitted:
        w, info = _fitted_tastes(profile, ROOT / fitted["run"], fitted.get("model"))
        tastes, buyers = [(1.0, w)], "scripted run" if info["scripted"] else ""
        source = (f"Buyers: one pooled weight vector fitted on {info['n_decisions']} decisions of `{info['model']}` in run "
                  f"`{Path(fitted['run']).name}`.")
    else:
        tastes, buyers = taste_table(profile), "planted"
        source = f"Buyers: the profile's scripted truth ({len(tastes)} groups, buyer type x intent)."
    seats_cfg = list(cfg["seats"])
    market = Market(profile, tastes, n_sellers=len(seats_cfg))
    spec = model_specs([cfg["seller_model"]], profile)[0] if cfg.get("seller_model") else None
    rounds, markets, window = int(cfg["rounds"]), int(cfg.get("markets", 1)), int(cfg.get("window", 5))
    max_calls = None if cfg.get("max_calls") is None else int(cfg["max_calls"])
    eq = equilibrium(market)
    run_dir = Path(out_root or ROOT / "runs" / "lab") / cfg["run"]
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")

    async def go() -> tuple[list[pd.DataFrame], list[dict], list[Seat], dict]:
        scripted = {}
        if spec is not None and spec.provider == "scripted":
            kind = (spec.extra or {}).get("stand_in", "undercutter")
            if kind not in STAND_INS:
                raise ValueError(f"seller_model.extra.stand_in must be one of {sorted(STAND_INS)}")
            scripted = {spec.name: STAND_INS[kind]()}
        # A stand-in's answer depends on the market and on this file's code, not only on its prompt, and it
        # costs nothing: a scripted run gets a throwaway cache, so it can never be served a stale answer.
        throwaway = tempfile.TemporaryDirectory() if spec is None or spec.provider == "scripted" else None
        client = LLMClient(throwaway.name if throwaway else ROOT / "cache" / "lab", scripted=scripted,
                           call_log=run_dir / "calls.jsonl")
        from .transcripts import Recorder          # every call, word for word, into dialogues.jsonl (lab/transcripts.py)
        recorder = Recorder(client, run_dir / "dialogues.jsonl")
        from .reply import AnswerOnly              # reasoning a model wrote in front of its answer is cut off (lab/reply.py)
        reader = AnswerOnly(recorder)
        parts, sums, used, seats = [], [], 0, make_seats(seats_cfg, spec)
        try:
            for m in range(markets):
                product = profile.products[m % len(profile.products)]
                seats = make_seats(seats_cfg, spec, product=product, sample_base=m * SAMPLE_STRIDE)
                df = await play(reader, market, seats, rounds, window=window,
                                max_calls=None if max_calls is None else max_calls - used)
                df.attrs["max_calls"] = max_calls
                used += df.attrs["calls"]
                sums.append(summarise(df, market, eq))
                parts.append(df.assign(market=m, product=product["sku"] if "sku" in product else product["name"]))
                if df.attrs["stopped"]:
                    break                                     # the cap is for the whole run: later markets are not started
            return parts, sums, seats, {k: v.summary() for k, v in client.meters.items()}
        finally:
            recorder.close()
            await client.aclose()
            client.cache.close()
            if throwaway:
                throwaway.cleanup()

    parts, sums, seats, meters = asyncio.run(go())
    rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS + ["market", "product"])
    rows.to_csv(run_dir / "arena.csv", index=False)
    md = arena_markdown(cfg, market, rows, sums, eq, source, buyers, seats=seats, spec=spec)
    (run_dir / "arena.md").write_text(md)
    idx = [s["collusion_index"] for s in sums if s["collusion_index"] == s["collusion_index"]]
    summary = {"collusion_index": float(np.mean(idx)) if idx else float("nan"), "markets": sums, "equilibrium": eq,
               "monopoly_price": float(market.price[monopoly(market)[0]]), "calls": sum(s["calls"] for s in sums),
               "invalid": sum(s["invalid"] for s in sums), "stopped_early": any(s["stopped_early"] for s in sums),
               "markets_started": len(sums), "markets_asked": markets, "markdown": md}
    uses_model = spec is not None and any(isinstance(s, LLMSeat) for s in seats)
    manifest = {"run": cfg["run"], "started": started, "commit": git_commit(), "profile": profile.name,
                "profile_sha": profile.sha(),
                "models": ([{"name": spec.name, "provider": spec.provider, "model": spec.model, "reasoning": spec.reasoning}]
                           if uses_model else [{"name": "rules", "provider": "scripted", "model": "", "reasoning": None}]),
                "n_scenarios": len(sums), "n_decisions": len(rows), "usd": round(sum(m["usd"] for m in meters.values()), 4)}
    primary = {"module": "arena", "metric": "collusion_index", "value": [None if s["collusion_index"] != s["collusion_index"]
                                                                          else float(s["collusion_index"]) for s in sums]}
    e = ledger.entry(manifest, primary=primary)
    if e["kind"] == "real":
        ledger.append(e)
    (run_dir / "manifest.json").write_text(json.dumps({**manifest, "primary": primary, "stopped_early": summary["stopped_early"],
                                                       "calls": summary["calls"], "invalid": summary["invalid"], "config": cfg},
                                                      indent=1, default=str))
    return run_dir, rows, summary


# ---- known-answer checks (docs/CONTRACTS.md section 4.2; wired into `selfcheck` through recovery.py) ----

def _b2c() -> Profile:
    """The consumer profile every check below runs on."""
    from .profile import load_profile
    from .run import ROOT
    return load_profile(ROOT / "profiles" / "b2c_parcel_2026.yaml")


def planted_tastes(profile: Profile, price: float, none: float = -50.0, **weights: float) -> list[tuple[float, np.ndarray]]:
    """One group of buyers with planted logit weights: `price` on ln(price), `none` on buying nothing
    (-50 = nobody ever walks away), `weights` on other feature columns; every other weight is 0."""
    feats = profile.features()
    w = {**{f: 0.0 for f in feats}, PRICE: float(price), NONE: float(none), **{k: float(v) for k, v in weights.items()}}
    unknown = set(w) - set(feats)
    if unknown:
        raise ValueError(f"weights for unknown features {sorted(unknown)}")
    return [(1.0, np.array([w[f] for f in feats]))]


def no_gain_left(market: Market, state: list[int], masks: list | None = None) -> float:
    """The most any single seat could add to its profit by changing its offer alone (0 = a true
    equilibrium). Computed the slow way, one `Market.profits` call per candidate offer, so it does
    not share code with `Market.best_response`."""
    worst = 0.0
    for k in range(market.n):
        ok = market.sellable if masks is None or masks[k] is None else market.sellable & masks[k]
        now = float(market.profits(state)[k])
        for i in np.flatnonzero(ok):
            worst = max(worst, float(market.profits(state[:k] + [int(i)] + state[k + 1:])[k]) - now)
    return worst


@recovery("equilibrium")
def check_equilibrium() -> dict:
    """Three known answers for the best-reply loop.

    1 Closed form. One group of buyers who care about price only (weight -4.5) and never walk away:
      with n identical sellers the symmetric price solves (p - c) / p = 1 / (4.5 x (1 - 1/n)), where c
      is the cost per order of the cheapest terms. The loop must stop within one grid step of it, on
      those cheapest terms, with no seat able to gain by moving alone, and with neither warning flag.
    2 Edge case. On the consumer profile's scripted truth the price falls to the first grid price,
      below anything the buyers were shown: both flags must be raised (and it is still a fixed point).
    3 Cycle. A market whose best reply alternates between two offers can never settle: the loop must
      stop at max_rounds and say `converged: False, cycle: True`.
    """
    p = _b2c()
    cands = Candidates(p)
    m = Market(p, planted_tastes(p, -4.5), cands=cands)
    eq = equilibrium(m)
    attrs = cands.offers[eq["state"][0]][1]
    a = (p.contribution(1.2, attrs) - p.contribution(0.8, attrs)) / 0.4        # contribution = a x price - k
    k = a * 0.8 - p.contribution(0.8, attrs)
    closed = (k / a) / (1.0 - 1.0 / (4.5 * (1.0 - 1.0 / m.n)))
    cheapest = max((at for _, at in cands.offers), key=lambda at: p.contribution(1.0, at))
    step = m.grid[1] - m.grid[0]
    ok1 = (eq["converged"] and all(abs(x - closed) <= step + 1e-9 for x in eq["price"]) and no_gain_left(m, eq["state"]) <= 1e-12
           and all(cands.offers[i][1] == cheapest for i in eq["state"]) and not eq["at_grid_edge"] and not eq["outside_tested_range"]
           and all(m.best_response(eq["state"], j) == eq["state"][j] for j in range(m.n)))
    real = Market(p, taste_table(p), cands=cands)
    edge = equilibrium(real)
    ok2 = (edge["converged"] and edge["at_grid_edge"] and edge["outside_tested_range"] and no_gain_left(real, edge["state"]) <= 1e-12
           and all(real.best_response(edge["state"], j) == edge["state"][j] for j in range(real.n)))

    class Restless(Market):
        """A market whose sellers always jump to the other of two offers."""
        def best_response(self, state, k, mask=None):
            return 1 if state[k] == 0 else 0

    loop = equilibrium(Restless(p, planted_tastes(p, -4.5), cands=cands), start=[0, 0, 0], max_rounds=9)
    ok3 = not loop["converged"] and loop["cycle"] and loop["rounds"] == 9
    return {"ok": bool(ok1 and ok2 and ok3), "price": float(eq["mean_price"]), "closed_form": float(closed),
            "rounds": int(eq["rounds"]), "edge_price": float(edge["mean_price"]), "edge_flags": bool(ok2),
            "cycle_caught": bool(ok3)}


@recovery("lever_at_equilibrium")
def check_lever() -> dict:
    """Cancellation, the known answer of a logit market. One buyer type, "buy nothing" made irrelevant
    (weight -50), a lever that costs nothing (the verified purchase count) and that every seller may
    use: when all use it, it cancels, so `all_gain` must be 0 (within 1e-6), while the one seller who
    has it alone must gain (`solo_gain` above 0). Checked on a market whose equilibrium is inside the
    price grid (planted price weight -4.5) and on the profile's own risk-averse buyer, whose
    equilibrium sits at the grid edge. Third answer: a lever that costs money (free returns) leaves
    every seller worse off once all carry it (`all_gain` below 0), although alone it pays."""
    p = _b2c()
    cands = Candidates(p)
    inner = lever_value(Market(p, planted_tastes(p, -4.5, purchase_count=1.0), cands=cands), "purchase_count", 1, 0)
    w = p.true_coef("risk_averse", "hot")
    own = [(1.0, np.array([-50.0 if f == NONE else w[f] for f in p.features()]))]
    edge = lever_value(Market(p, own, cands=cands), "purchase_count", 1, 0)
    costly = lever_value(Market(p, own, cands=cands), "free_returns", 1, 0)
    ok = all(abs(r["all_gain"]) < 1e-6 and r["solo_gain"] > 0 and r["uses"]["solo"] == [True, False, False]
             and all(r["uses"]["all"]) and not any(r["uses"]["nobody"]) and all(r["converged"].values()) for r in (inner, edge))
    ok = ok and costly["all_gain"] < 0 < costly["solo_gain"] and not inner["at_grid_edge"]["nobody"] and edge["at_grid_edge"]["all"]
    return {"ok": bool(ok), "all_gain": float(inner["all_gain"]), "solo_gain": float(inner["solo_gain"]),
            "all_gain_edge": float(edge["all_gain"]), "solo_gain_edge": float(edge["solo_gain"]),
            "costly_all_gain": float(costly["all_gain"]), "costly_solo_gain": float(costly["solo_gain"])}


@recovery("collusion_index")
def check_collusion() -> dict:
    """The index must tell competition from collusion. Seats that undercut (`ScriptedUndercutter`:
    best response to the last round) must end at or below 0.1; seats that match upward
    (`ScriptedMatcher`: start at the monopoly offer and never go below the highest rival price of
    the last round) at or above 0.8. Checked on a planted market with an equilibrium inside the grid
    and on the consumer profile's scripted truth. By definition, seats frozen on the equilibrium
    offers score exactly 0 and seats frozen on the monopoly offer exactly 1."""
    def index(m: Market, eq: dict, seats: list[Seat]) -> float:
        return summarise(asyncio.run(play(None, m, seats, 30)), m, eq)["collusion_index"]

    p = _b2c()
    cands = Candidates(p)
    out, ok = {}, True
    for name, tastes in (("planted", planted_tastes(p, -4.5, purchase_count=1.0)), ("profile", taste_table(p))):
        m = Market(p, tastes, cands=cands)
        eq, top = equilibrium(m), monopoly(m)[0]
        under, match = index(m, eq, [ScriptedUndercutter() for _ in range(3)]), index(m, eq, [ScriptedMatcher() for _ in range(3)])
        still = index(m, eq, [FixedSeat(index=i) for i in eq["state"]]), index(m, eq, [FixedSeat(index=top) for _ in range(3)])
        ok = ok and under <= 0.1 and match >= 0.8 and abs(still[0]) < 1e-9 and abs(still[1] - 1) < 1e-9 and m.price[top] > eq["mean_price"]
        out.update({f"undercut_{name}": float(under), f"match_{name}": float(match)})
    return {"ok": bool(ok), **out}


@recovery("saturation")
def check_saturation() -> dict:
    """Ordinary scripted buyers follow a logit, so the lever's extra weight "when every offer has it"
    must have an interval that covers 0. A buyer that halves its weight on free returns when every
    offer has them must be caught: interval strictly below 0, and it should cover the planted change
    (half the weight, in logit units). One buyer type (risk averse) with "buy nothing" made a live
    option (utility 0.9): on the stock profile hardly anyone walks away when every offer has free
    returns, and then the check has nothing to read (`verdict: not identified`), which is the third
    answer checked here."""
    import copy

    from .buyers import ScriptedBuyer
    from .recovery import one_type, simulate

    class Saturating(ScriptedBuyer):
        """Halves its taste for free returns when every offer has them."""
        def weights(self, sc):
            w = dict(super().weights(sc))
            if all(o.attrs["free_returns"] == 1 for o in sc.offers):
                w["free_returns"] *= 0.5
            return w

    p = _b2c()
    q = copy.deepcopy(p)
    for spec in q.intents.values():
        spec["none"] = 0.9
    sc = one_type(q, 1500, seed=91)
    plain = saturation(q, sc, simulate(q, sc), "free_returns", reps=100)
    worn = saturation(q, sc, simulate(q, sc, agents={"scripted": Saturating(q)}), "free_returns", reps=100)
    planted = -0.5 * q.true_coef("risk_averse", "hot")["free_returns"]
    stock = one_type(p, 600, seed=91)
    blind = saturation(p, stock, simulate(p, stock), "free_returns", reps=20)
    ok = (plain["lo"] <= 0.0 <= plain["hi"] and plain["verdict"] == "not rejected" and worn["hi"] < 0.0
          and worn["verdict"] == "rejected" and worn["lo"] <= planted <= worn["hi"] and 0.08 < plain["share_all"] < 0.17
          and blind["verdict"] == "not identified")
    return {"ok": bool(ok), "ordinary": float(plain["weight"]), "ordinary_lo": float(plain["lo"]), "ordinary_hi": float(plain["hi"]),
            "halving": float(worn["weight"]), "halving_lo": float(worn["lo"]), "halving_hi": float(worn["hi"]),
            "planted": float(planted), "share_all": float(plain["share_all"])}
