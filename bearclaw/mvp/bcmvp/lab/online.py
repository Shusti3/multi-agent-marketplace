"""Online learning for the seller: a small Bayesian logit that updates after every sale or loss.

Why not "learn like a feed algorithm"? A seller sees tens of outcomes a day, each only win or lose.
That is far too little to learn from scratch. So the learner starts from a PRIOR (the weights a lab
panel estimated for buyer agents) and lets live outcomes correct it:

  belief      weights ~ Normal(mean, cov) over the offer fields + the pull of buying nothing;
  update      after each outcome, one closed-form step (assumed-density filtering with the Fisher
              information of the win/lose outcome: a rank-one update, microseconds, no solver);
  choose      Thompson sampling: draw one weight vector from the belief, offer what is best under
              it. Uncertain fields get explored automatically, and less as the belief sharpens;
  forget      `forget` < 1 pulls the belief's precision back toward the prior every step, so old
              evidence fades and the learner can follow a buyer model that changes;
  drift alarm `DriftMonitor` (CUSUM on standardized surprises) says when live outcomes stop matching
              the belief, e.g. after a new version of a buyer agent.

The seller only ever observes: its own offer, the rival offers on the table, and win / lose.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .market import Candidates, Episode, Truth, episodes, none_row, rival_features, win_prob
from .profile import NONE, Profile
from .quality import Metric, estimator, register_primary

register_primary(Metric("online", "share_of_optimal_profit", "expected profit of the offers actually made, as a share "
                        "of the profit of the best possible offer for each buyer (full information)", "higher"))


class BayesLogit:
    """Gaussian belief over logit weights, updated from win / lose outcomes."""

    def __init__(self, features: list[str], mean: dict[str, float] | np.ndarray, sd: float | np.ndarray = 1.0,
                 forget: float = 1.0, seed: int = 0) -> None:
        self.features = features
        self.m = np.array([mean.get(f, 0.0) for f in features]) if isinstance(mean, dict) else np.array(mean, dtype=float)
        sd = np.full(len(features), sd) if np.isscalar(sd) else np.asarray(sd, dtype=float)
        self.P0 = np.diag(1.0 / sd ** 2)            # prior precision
        self.P = self.P0.copy()                     # current precision (inverse covariance)
        self.forget = forget
        self.rng = np.random.default_rng(seed)
        self.n = 0

    @property
    def cov(self) -> np.ndarray:
        return np.linalg.inv(self.P)

    def sample(self) -> np.ndarray:
        return self.rng.multivariate_normal(self.m, self.cov)

    def predict(self, x_own: np.ndarray, rivals: np.ndarray, w: np.ndarray | None = None) -> float:
        w = self.m if w is None else w
        return float(win_prob(w, x_own[None, :], rivals @ w, float(w[self.features.index(NONE)]))[0])

    def update(self, x_own: np.ndarray, rivals: np.ndarray, won: bool) -> float:
        """One outcome. Returns the win chance the belief gave it BEFORE the update (for the monitor).

        With p = chance to win and v = x_own - (probability-weighted mean of all alternatives):
        score of the outcome = v if won else -p/(1-p) v; Fisher information = p/(1-p) v v'.
        Posterior precision += information; mean += cov @ score.
        """
        alts = np.vstack([x_own[None, :], rivals, none_row(self.features)[None, :]])
        u = alts @ self.m
        pr = np.exp(u - u.max())
        pr /= pr.sum()
        p = float(np.clip(pr[0], 1e-6, 1 - 1e-6))
        v = x_own - pr @ alts
        if self.forget < 1.0:                       # stabilized forgetting: never looser than the prior
            self.P = self.forget * self.P + (1 - self.forget) * self.P0
        self.P = self.P + (p / (1 - p)) * np.outer(v, v)
        score = v if won else -(p / (1 - p)) * v
        self.m = self.m + np.linalg.solve(self.P, score)
        self.n += 1
        return p


@dataclass
class DriftMonitor:
    """Alarm when live outcomes stop matching the belief (two-sided CUSUM on surprises).

    surprise z = (won - p) / sqrt(p (1 - p)), with p the win chance the belief gave before the outcome.
    The monitor looks for a CHANGE in the surprises, not for a perfect belief: z is centred and scaled
    by its own slow running mean and spread (learned in the first `warm` outcomes), because one pooled
    belief over different buyer types is never perfectly calibrated.

    What it can and cannot see (measured, see LAB.md step 5): it fires within tens of outcomes when
    buyers change so that the seller starts LOSING. It is blind when buyers change so that the seller
    could charge MORE: the seller keeps winning, nothing surprises it, and money is left on the table.
    That direction needs direct probes of the buyer model (the canary set, step 10) and continued
    exploration (forget < 1).
    """
    threshold: float = 15.0
    slack: float = 0.25
    warm: int = 200
    alpha: float = 0.01
    hi: float = 0.0
    lo: float = 0.0
    mu: float = 0.0
    var: float = 1.0
    alarms: list = field(default_factory=list)
    t: int = 0

    def step(self, p: float, won: bool) -> bool:
        p = min(max(p, 0.02), 0.98)                 # one very unlikely outcome must not fire the alarm alone
        z = float(np.clip((float(won) - p) / np.sqrt(p * (1 - p)), -4, 4))
        self.t += 1
        if self.t <= self.warm:                     # learn the usual level and spread of surprises first
            self.mu += (z - self.mu) / self.t
            self.var += ((z - self.mu) ** 2 - self.var) / self.t
            return False
        d = (z - self.mu) / np.sqrt(max(self.var, 1e-6))
        self.hi = max(0.0, self.hi + d - self.slack)
        self.lo = max(0.0, self.lo - d - self.slack)
        fired = self.hi > self.threshold or self.lo > self.threshold
        if fired:
            self.alarms.append(self.t)
            self.hi = self.lo = 0.0
        self.mu += self.alpha * (z - self.mu)
        self.var += self.alpha * ((z - self.mu) ** 2 - self.var)
        return fired


class ThompsonSeller:
    """Seller policy without an LLM: Thompson sampling over the candidate offers."""

    name = "learner"

    def __init__(self, profile: Profile, cands: Candidates, belief: BayesLogit, explore: bool = True) -> None:
        self.profile, self.cands, self.belief, self.explore = profile, cands, belief, explore

    def choose(self, ep: Episode) -> int:
        w = self.belief.sample() if self.explore else self.belief.m
        rivals = rival_features(self.profile, ep, self.cands.features)
        p = win_prob(w, self.cands.X, rivals @ w, float(w[self.cands.features.index(NONE)]))
        return int(np.where(self.cands.allowed, p * self.cands.profit, -np.inf).argmax())

    def learn(self, ep: Episode, i: int, won: bool) -> float:
        return self.belief.update(self.cands.X[i], rival_features(self.profile, ep, self.cands.features), won)

    def on_drift(self) -> None:
        """Drift alarm: keep what was learned as the best guess, but become as unsure as at the start,
        so the next outcomes move the belief quickly and exploration resumes."""
        self.belief.P = self.belief.P0.copy()


class FixedSeller:
    """Baseline: the same offer every time (e.g. list price, base terms)."""

    name = "fixed"

    def __init__(self, cands: Candidates, price_rel: float = 1.0, attrs: dict | None = None) -> None:
        self.i = cands.index(price_rel, attrs or cands.profile.base_attrs())

    def choose(self, ep: Episode) -> int:
        return self.i

    def learn(self, ep: Episode, i: int, won: bool) -> float:
        return float("nan")


@estimator("share_of_optimal_profit")
def run_policy(policy, eps: list[Episode], truth: Truth, truth_after: Truth | None = None, drift_at: int | None = None,
               monitor: DriftMonitor | None = None, reset_on_alarm: bool = False) -> dict:
    """Play a seller policy through the episodes against the true buyers.

    Score = sum of TRUE expected profit of the offers made / sum of the best possible expected profit
    per buyer (full information). Expected profit is used for the score, so the score itself has no
    win/lose noise; the policy still learns only from the noisy win/lose draws.
    From episode `drift_at` on, buyers follow `truth_after` (a changed buyer model).
    reset_on_alarm: let a drift alarm widen the belief (policy.on_drift). Off by default: measured, it
    helps when buyers turn against the seller and hurts when they turn in its favour (LAB.md step 5).
    """
    got, best, wins, traj = 0.0, 0.0, 0, []
    for t, ep in enumerate(eps):
        tr = truth_after if (truth_after is not None and drift_at is not None and t >= drift_at) else truth
        i = policy.choose(ep)
        ev = tr.expected_profit(ep)
        won = tr.outcome(ep, i)
        p = policy.learn(ep, i, won)
        if monitor is not None and p == p and monitor.step(p, won) and reset_on_alarm and hasattr(policy, "on_drift"):
            policy.on_drift()
        got, best, wins = got + float(ev[i]), best + tr.best(ep)[1], wins + int(won)
        traj.append((float(ev[i]), tr.best(ep)[1]))
    tr_arr = np.array(traj)
    return {"policy": getattr(policy, "name", type(policy).__name__), "episodes": len(eps), "share": got / best,
            "win_rate": wins / len(eps), "profit_per_episode": got / len(eps), "trajectory": tr_arr,
            "alarms": list(monitor.alarms) if monitor is not None else []}


def share_window(result: dict, start: int, end: int) -> float:
    """Share of optimal profit over episodes [start, end)."""
    t = result["trajectory"][start:end]
    return float(t[:, 0].sum() / t[:, 1].sum())


def panel_prior(profile: Profile, coef: dict[str, float], features: list[str]) -> dict[str, float]:
    """Prior mean for the learner from a panel fit (a value table's coefficients); 0 for the rest."""
    return {f: float(coef.get(f, 0.0)) for f in features}


def fee_response(profile: Profile, fees: list[float], n: int = 400, seed: int = 0, weights: dict | None = None) -> list[dict]:
    """What a channel commission does to the seller, and how much re-pricing wins back.

    For each fee: the best offer per buyer is recomputed with the fee as a cost (the seller ADAPTS),
    and compared with keeping the fee-free best offers and just paying the fee (NAIVE).
      profit, price, win_rate   of the adapted seller (per episode, base-price units);
      kept                      adapted profit as a share of the fee-free profit;
      recovered                 share of the naive loss that adapting wins back.
    Buyers are the profile's scripted truth, or `weights` (buyer type -> fitted weights from a panel).
    """
    import copy
    eps = episodes(profile, n, seed=seed)
    base_c = Candidates(profile)
    base_t = Truth(profile, base_c, weights=weights)
    free_idx = [base_t.best(ep)[0] for ep in eps]
    out, profit0 = [], None
    for fee in fees:
        q = copy.deepcopy(profile)
        q.costs.channel_fee = fee
        c = Candidates(q)
        t = Truth(q, c, weights=weights)
        adapted, naive, price, win = 0.0, 0.0, 0.0, 0.0
        for ep, i0 in zip(eps, free_idx):
            ev = t.expected_profit(ep)
            i = int(np.where(c.allowed, ev, -np.inf).argmax())
            adapted, naive = adapted + float(ev[i]), naive + float(ev[i0])
            price, win = price + c.offers[i][0], win + float(t.win_probs(ep)[i])
        if profit0 is None:
            profit0 = adapted if fee == 0 else sum(base_t.best(ep)[1] for ep in eps)
        out.append({"fee": fee, "profit": adapted / n, "naive_profit": naive / n, "price": price / n, "win_rate": win / n,
                    "kept": adapted / profit0, "recovered": (adapted - naive) / (profit0 - naive) if profit0 - naive > 1e-12 else float("nan")})
    return out
