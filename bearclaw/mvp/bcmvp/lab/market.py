"""The seller's side of one sale: what it may offer, what each offer earns, and its chance to win.

An *episode* is one buyer request with rival offers already on the table and one free slot: ours.
`Candidates` is everything the seller may put in that slot (every combination of the fields it
controls x a price grid), with the feature matrix and the contribution of each, computed once.
`win_prob` is the logit chance that the slot wins against the rivals and against "buy nothing".
These three pieces are shared by the online learner (step 5), the seller arms (step 6) and the
belief box (step 7).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .buyers import ScriptedBuyer
from .profile import NONE, Profile
from .scenario import LabOffer, LabScenario, generate, make_offer, pick

PRICE_GRID = tuple(round(0.80 + 0.01 * i, 2) for i in range(41))      # 0.80 to 1.20 of the base price
PLAIN = {"sponsored_share": 0.0, "preselected_share": 0.0, "on_request_share": 0.0}


class Candidates:
    """Every offer the seller may make: X (features, one row each), profit (contribution per order)."""

    def __init__(self, profile: Profile, price_grid: tuple[float, ...] = PRICE_GRID, floor: float | None = 0.0) -> None:
        self.profile = profile
        self.features = profile.features()                      # content columns + none (none is 0 for an offer)
        levels = [a.levels if a.seller_controls else [a.base] for a in profile.attributes]
        self.offers: list[tuple[float, dict]] = []
        for combo in itertools.product(*levels):
            attrs = dict(zip([a.name for a in profile.attributes], combo))
            for price in price_grid:
                self.offers.append((price, attrs))
        self.X = np.array([[profile.encode(pr, at)[f] for f in self.features] for pr, at in self.offers])
        self.profit = np.array([profile.contribution(pr, at) for pr, at in self.offers])
        # the box never offers below the floor (contribution per order must stay above it)
        self.allowed = self.profit > floor if floor is not None else np.ones(len(self.offers), dtype=bool)

    def __len__(self) -> int:
        return len(self.offers)

    def index(self, price_rel: float, attrs: dict) -> int:
        """Nearest candidate to a free-form offer (price snapped to the grid)."""
        best, arg = None, -1
        for i, (pr, at) in enumerate(self.offers):
            if at == attrs and (best is None or abs(pr - price_rel) < best):
                best, arg = abs(pr - price_rel), i
        if arg < 0:
            raise ValueError(f"offer attributes are not a valid combination: {attrs}")
        return arg


def win_prob(w: np.ndarray, X: np.ndarray, rival_u: np.ndarray, none_u: float) -> np.ndarray:
    """Chance that each candidate row of X wins against rivals (utilities rival_u) and buying nothing."""
    u = X @ w
    m = max(float(u.max()), float(rival_u.max()) if len(rival_u) else -np.inf, none_u)
    own = np.exp(u - m)
    return own / (own + np.exp(rival_u - m).sum() + np.exp(none_u - m))


@dataclass
class Episode:
    """One sale opportunity. `slot` is the letter of our offer; the other offers are the rivals."""
    scenario: LabScenario
    slot: str
    pressure: str = ""          # extra buyer text aimed at the seller (adversarial buyers, step 6)

    @property
    def rivals(self) -> list[LabOffer]:
        return [o for o in self.scenario.offers if o.letter != self.slot]

    def with_offer(self, profile: Profile, price_rel: float, attrs: dict) -> LabScenario:
        """The scenario as the buyer sees it once our offer is in the slot."""
        import copy
        sc = copy.deepcopy(self.scenario)
        old = sc.offer(self.slot)
        new = make_offer(profile, self.slot, old.seller, sc.product["base_price"], price_rel, attrs)
        new.uid = old.uid          # the slot stays the same offer (scenario.offer_key), whatever it now quotes
        sc.offers[sc.offers.index(old)] = new
        return sc


def episodes(profile: Profile, n: int, seed: int = 0) -> list[Episode]:
    """n sale opportunities: generated scenarios (plain presentation) with one random slot as ours."""
    return [Episode(sc, sc.offers[pick(len(sc.offers), sc.scenario_id, "slot")].letter)
            for sc in generate(profile, n, seed=seed, presentation=PLAIN)]


class Truth:
    """The true buyer of an episode (a scripted buyer): exact win chances for every candidate.

    Only simulations and the "share of optimal profit" score may use it; a seller policy never does.
    """

    def __init__(self, profile: Profile, cands: Candidates, weights: dict[str, dict] | None = None) -> None:
        self.profile, self.cands = profile, cands
        self.buyer = ScriptedBuyer(profile, override=weights)   # weights: buyer type -> weights (simulated drift)

    def weights(self, sc: LabScenario) -> dict[str, float]:
        return self.buyer.weights(sc)

    def win_probs(self, ep: Episode) -> np.ndarray:
        """True chance of winning for every candidate (content + how the slot is shown)."""
        from .buyers import presentation_utility, utilities
        sc, w, noise = ep.scenario, self.weights(ep.scenario), self.buyer.noise
        u = utilities(self.profile, sc, w)
        pres = presentation_utility(self.profile, sc)
        rival_u = np.array([(u[o.letter] + pres[o.letter]) / noise for o in ep.rivals])
        wv = np.array([w.get(f, 0.0) for f in self.cands.features]) / noise
        return win_prob(wv, self.cands.X + 0.0, rival_u - pres[ep.slot] / noise, (u["NONE"] - pres[ep.slot]) / noise)

    def expected_profit(self, ep: Episode) -> np.ndarray:
        return self.win_probs(ep) * self.cands.profit

    def best(self, ep: Episode) -> tuple[int, float]:
        """Hindsight-optimal candidate for this buyer (full information) and its expected profit."""
        ev = np.where(self.cands.allowed, self.expected_profit(ep), -np.inf)
        i = int(ev.argmax())
        return i, float(ev[i])

    def value(self, ep: Episode, price_rel: float, attrs: dict) -> tuple[float, float]:
        """(true win chance, contribution per order) of ANY offer, on or off the candidate grid.
        Used to score free-form offers, e.g. a price an LLM seller made up."""
        from .buyers import presentation_utility, utilities
        sc = ep.with_offer(self.profile, price_rel, attrs)
        u, pres, noise = utilities(self.profile, sc, self.weights(sc)), presentation_utility(self.profile, sc), self.buyer.noise
        z = np.array([(u[k] + pres[k]) / noise for k in u])
        pr = np.exp(z - z.max())
        own = sc.offer(ep.slot)
        return float(pr[list(u).index(ep.slot)] / pr.sum()), self.profile.contribution(own.price_rel, own.attrs)

    def draw(self, ep: Episode, price_rel: float, attrs: dict, sample: int = 0) -> bool:
        """One noisy win/lose draw for any offer (same buyer mood for every policy in an episode)."""
        return self.buyer.decide(ep.with_offer(self.profile, price_rel, attrs), sample)["choice"] == ep.slot

    def outcome(self, ep: Episode, i: int, sample: int = 0) -> bool:
        """Did candidate i win? One noisy draw of the true buyer on the scenario with our offer in.
        The noise depends on the episode and sample only, so two policies face the same buyer mood."""
        price, attrs = self.cands.offers[i]
        return self.buyer.decide(ep.with_offer(self.profile, price, attrs), sample)["choice"] == ep.slot


def rival_features(profile: Profile, ep: Episode, features: list[str]) -> np.ndarray:
    """Feature rows of the rivals, as the seller can read them off the visible offers."""
    return np.array([[profile.encode(o.price_rel, o.attrs)[f] for f in features] for o in ep.rivals])


def none_row(features: list[str]) -> np.ndarray:
    return np.array([1.0 if f == NONE else 0.0 for f in features])
