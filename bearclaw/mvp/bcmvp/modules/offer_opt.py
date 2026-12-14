"""Deterministic offer optimizer (no LLM at decision time).

Input: the fitted weights of a buyer agent (conditional logit from a Q1 run), the seller's cost
model and fixed attributes, a menu of terms, and a set of market contexts (competing offers).
Output: the offer (price + terms) with the highest expected contribution per buyer-agent decision,
an explanation per term (what it is worth to the agent vs what it costs the seller), and a profit
forecast corrected for the optimizer's curse.

Why enumeration and not LP: pick probability is a logistic function of the offer, so pick x margin
is not linear; a single offer has only a few hundred term combinations x a price grid, which is
solved exactly in milliseconds. A solver is needed only when many orders share stock, trucks or
batches (not here).

Optimizer's curse: the optimizer picks the offer whose estimation error flatters it most, so the
plug-in forecast is too high. Correction (bootstrap optimism): for each bootstrap draw b of the
weights, optimize under b and measure profit_b(x_b) - profit_hat(x_b); subtract the mean.

Limits: weights are only valid inside the tested design range (price -15%..+10%, the tested terms);
if NONE was (almost) never chosen the fit gives share among sellers, not buy-or-walk.

CLI: python -m bcmvp.modules.offer_opt configs/offer_opt_dry.yaml
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..analysis.clogit import cluster_bootstrap, fit
from ..design.scenarios import GROUP_REF, load_world, q1_scenarios
from .choice import Q1_FEATURES, q1_features
from .costs import CostModel

ROOT = Path(__file__).resolve().parents[2]
BASE_RATING = 4.35

# Menu of terms the seller bot may switch on. Rating, reviews and certification are NOT in the menu:
# a seller cannot change them overnight.
DEFAULT_MENU = {
    "quote": ["none", "48h", "7d"],
    "volume_tier": [0, 1],
    "free_shipping": [0, 1],
    "free_returns": [0, 1],
    "social": ["none", "info"],
    "group_disc": [None, 0.10, 0.15, 0.20],
}
PRICE_GRID = [round(x, 3) for x in np.arange(0.85, 1.1001, 0.005)]  # the tested range only


def features(price_rel: float, terms: dict, seller: dict) -> dict:
    g = terms.get("group_disc")
    return {
        "ln_price_rel": math.log(price_rel),
        "rating_c": seller["rating"] - BASE_RATING,
        "ln_reviews": math.log(seller["reviews"]),
        "certified": int(seller.get("certified", 0)),
        "quote_48h": int(terms.get("quote") == "48h"),
        "quote_7d": int(terms.get("quote") == "7d"),
        "volume_tier": int(terms.get("volume_tier", 0)),
        "free_shipping": int(terms.get("free_shipping", 0)),
        "free_returns": int(terms.get("free_returns", 0)),
        "social_info": int(terms.get("social") == "info"),
        "social_hype": int(terms.get("social") == "hype"),
        "group_any": int(g is not None),
        "group_disc_c": (g - GROUP_REF) if g is not None else 0.0,
    }


class Market:
    """Competitor contexts taken from the Q1 scenario generator: 3 rival offers, our slot random."""

    def __init__(self, worlds: list[str], n_per_world: int, seed: int):
        rng = np.random.default_rng(seed)
        self.rivals, self.slots = [], []
        for w in worlds:
            for sc in q1_scenarios(load_world(ROOT / "worlds" / f"{w}.yaml"), n_per_world, seed):
                ours = int(rng.integers(0, 4))
                rows = [(pos, q1_features(o)) for pos, o in enumerate(sc.offers) if pos != ours]
                self.rivals.append(rows)
                self.slots.append(ours)

    def rival_mass(self, coef: dict) -> np.ndarray:
        """Per context: exp(NONE) + sum over rivals of exp(utility). NONE absent from the fit = never chosen."""
        none = math.exp(coef["is_none"]) if "is_none" in coef else 0.0
        out = np.empty(len(self.rivals))
        for i, rows in enumerate(self.rivals):
            out[i] = none + sum(math.exp(sum(coef[k] * x[k] for k in Q1_FEATURES) + coef.get(f"pos_{pos}", 0.0)) for pos, x in rows)
        return out

    def own_pos(self, coef: dict) -> np.ndarray:
        return np.array([coef.get(f"pos_{s}", 0.0) for s in self.slots])


def _menu_combos(menu: dict) -> list[dict]:
    keys = list(menu)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(menu[k] for k in keys))]


class Optimizer:
    def __init__(self, market: Market, seller: dict, costs: CostModel, menu: dict | None = None,
                 price_grid: list[float] | None = None, max_terms: int | None = None):
        self.market, self.seller, self.costs = market, seller, costs
        self.prices = price_grid or PRICE_GRID
        combos = _menu_combos(menu or DEFAULT_MENU)
        if max_terms is not None:  # fewer terms = smaller optimizer's curse and a simpler explanation
            combos = [c for c in combos if self.n_on(c) <= max_terms]
        self.offers = [(p, c) for c in combos for p in self.prices]
        self.X = pd.DataFrame([features(p, c, seller) for p, c in self.offers])[Q1_FEATURES].to_numpy(float)
        self.margin = np.array([costs.contribution(p, c) for p, c in self.offers])

    @staticmethod
    def n_on(terms: dict) -> int:
        return sum(1 for k, v in terms.items() if v not in (0, None, "none"))

    def profits(self, coef: dict) -> np.ndarray:
        """Expected contribution per buyer-agent decision for every candidate offer (base-price units)."""
        b = np.array([coef[k] for k in Q1_FEATURES])
        u = self.X @ b                                         # (offers,)
        mass, pos = self.market.rival_mass(coef), self.market.own_pos(coef)
        e = np.exp(u[:, None] + pos[None, :])                  # (offers, contexts)
        pick = (e / (e + mass[None, :])).mean(1)
        return pick * self.margin

    def best(self, coef: dict) -> tuple[int, float]:
        pr = self.profits(coef)
        i = int(pr.argmax())
        return i, float(pr[i])

    def explain(self, coef: dict, i: int) -> list[dict]:
        """Per switched-on term: what it is worth to the agent (price equivalent) vs what it costs the seller."""
        p, terms = self.offers[i]
        bp = coef["ln_price_rel"]
        rows = []
        for k, v in terms.items():
            if v in (0, None, "none"):
                continue
            off = dict(terms)
            off[k] = None if k == "group_disc" else ("none" if k in ("quote", "social") else 0)
            fx, f0 = features(p, terms, self.seller), features(p, off, self.seller)
            du = sum(coef[f] * (fx[f] - f0[f]) for f in Q1_FEATURES)
            rows.append({"term": f"{k}={v}", "worth_pct_of_price": 100 * (math.exp(du / -bp) - 1) if bp < 0 else float("nan"),
                         "cost_pct_of_price": 100 * (self.costs.term_cost(terms, p) - self.costs.term_cost(off, p)) / p})
        return rows

    def recommend(self, coef: dict, boot: pd.DataFrame | None = None) -> dict:
        i, plug_in = self.best(coef)
        p, terms = self.offers[i]
        out = {"price_rel": p, "terms": terms, "forecast_plug_in": plug_in, "explain": self.explain(coef, i),
               "at_price_bound": p in (self.prices[0], self.prices[-1])}
        if boot is not None and len(boot):
            hat = self.profits(coef)
            optimism = []
            for _, r in boot.iterrows():
                cb = r.to_dict()
                if cb["ln_price_rel"] >= 0:
                    continue
                pb = self.profits(cb)
                j = int(pb.argmax())
                optimism.append(pb[j] - hat[j])
            out["optimism"] = float(np.mean(optimism)) if optimism else 0.0
            out["forecast_corrected"] = plug_in - out["optimism"]
        return out


def fit_run(exp: Path, model: str | None = None, reps: int = 200) -> tuple[dict, pd.DataFrame]:
    """Fit the pick model on a Q1 run folder; returns point weights and bootstrap draws."""
    from ..analyze import primary_sample, q1_prepare
    df = pd.read_json(exp / "decisions.jsonl", lines=True)
    if model:
        df = df[df["model"] == model]
    df, feats = q1_prepare(df)
    df = primary_sample(df)  # same sample as the registered analysis: probes and think-aloud excluded
    if df[df["is_none"] == 1]["chosen"].sum() < 5:  # NONE not identified: share among sellers only
        df, feats = df[df["is_none"] == 0], [f for f in feats if f != "is_none"]
    return fit(df, feats)["coef"], cluster_bootstrap(df, feats, reps=reps)


def main() -> None:
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
    coef, boot = fit_run(ROOT / cfg["run"], cfg.get("model"), cfg.get("reps", 200))
    market = Market(cfg["worlds"], cfg.get("contexts_per_world", 150), cfg.get("seed", 5))
    opt = Optimizer(market, cfg["seller"], CostModel(**cfg.get("costs", {})), max_terms=cfg.get("max_terms"))
    rec = opt.recommend(coef, boot)
    base_i = opt.offers.index((1.0, {k: v[0] for k, v in DEFAULT_MENU.items()}))
    rec["baseline_list_price_no_terms"] = float(opt.profits(coef)[base_i])
    if cfg.get("truth") == "scripted":  # dry runs only: what the offer really earns under the known weights
        from .scripted import TRUE_NONE, TRUE_POSITION, TRUE_Q1
        true = {**TRUE_Q1, "is_none": TRUE_NONE, **{f"pos_{j}": TRUE_POSITION[j] for j in range(3)}}
        tp = opt.profits(true)
        i = opt.offers.index((rec["price_rel"], rec["terms"]))
        rec["true_profit_of_recommendation"] = float(tp[i])
        rec["true_optimum"] = float(tp.max())
    print(json.dumps(rec, indent=1, default=str))
    (ROOT / cfg["run"] / "offer_recommendation.json").write_text(json.dumps(rec, indent=1, default=str))


if __name__ == "__main__":
    main()
