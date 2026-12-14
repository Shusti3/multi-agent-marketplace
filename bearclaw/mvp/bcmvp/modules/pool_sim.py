"""Q4: does a conditional group (batch-level pool) fill, and does the seller earn more than at a fixed price?

No LLM. Closed form for the fill probability plus a Monte Carlo that adds cancellations and the
seller's batch economics, and a variance-based sensitivity (which input matters most).

Model (per pool):
  - buyers who see the group offer arrive as Poisson(lam_per_day)
  - baseline conversion b: share of arrivals who buy at full price P when there is no group
  - with a group: each arrival joins with q = b * lift (lift = how much MORE the group offer converts,
    from Q1/Q3 for agents x Q5 human approval), and buys at full price with b * (1 - s), where s is the
    share of full-price buyers who switch to the cheaper group (cannibalisation)
  - each joiner cancels before the close with probability c (Q5)
  - the pool fills if net joiners >= N before T days; then everyone pays P(1-d)
  - if it does not fill: nobody is charged; a share f of joiners buys at full price anyway (fallback)
Seller per-unit economics:
  - unit cost c_small for normal orders, c_batch if the batch reaches MOQ thanks to the pool
  - CAC saved per pooled buyer that would otherwise have to be acquired (acq_saving)
Fixed-price baseline: the same arrivals; a share b of arrivals buy at full price P.

Closed form check: without cancellations, fill prob = P(Poisson(lam*q*T) >= N).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson


def fill_prob_closed(lam: float, q: float, T: float, N: int, c: float = 0.0) -> float:
    # thinning: net joiners ~ Poisson(lam*q*(1-c)*T) if cancellations are independent
    return float(poisson.sf(N - 1, lam * q * (1 - c) * T))


def simulate(params: dict, n_sims: int, rng: np.random.Generator) -> dict:
    lam, c, T, N = params["lam"], params["c"], params["T"], int(params["N"])
    q = min(1.0, params["b"] * params["lift"])
    P, d = params["P"], params["d"]
    b, f = params["b"], params["f"]
    arrivals = rng.poisson(lam * T, n_sims)
    joiners = rng.binomial(arrivals, q)
    net = rng.binomial(joiners, 1 - c)
    filled = net >= N
    # group revenue/margin
    unit_cost_group = np.where(filled, params["c_batch"], params["c_small"])
    group_units = np.where(filled, net, rng.binomial(joiners, f))
    group_price = np.where(filled, P * (1 - d), P)
    non_joiners = arrivals - joiners
    other_units = rng.binomial(non_joiners, min(1.0, b * (1 - params["s"]) / max(1e-9, 1 - q)))
    margin_group = (group_units * (group_price - unit_cost_group + np.where(filled, params["acq_saving"], 0.0))
                    + other_units * (P - params["c_small"]))
    # fixed price baseline on the same arrivals
    base_units = rng.binomial(arrivals, b)
    margin_fixed = base_units * (P - params["c_small"])
    return {
        "fill_prob": float(filled.mean()),
        "fill_prob_closed": fill_prob_closed(lam, q, T, N, c),
        "q_join": q,
        "margin_group": float(margin_group.mean()),
        "margin_fixed": float(margin_fixed.mean()),
        "uplift": float(margin_group.mean() - margin_fixed.mean()),
        "p_uplift_pos": float((margin_group - margin_fixed > 0).mean()),
    }


def grid(base: dict, axes: dict, n_sims: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    keys = list(axes)
    rows = []
    for vals in np.array(np.meshgrid(*[axes[k] for k in keys])).T.reshape(-1, len(keys)):
        p = {**base, **dict(zip(keys, vals))}
        rows.append({**{k: p[k] for k in keys}, **simulate(p, n_sims, rng)})
    return pd.DataFrame(rows)


def sensitivity(base: dict, ranges: dict, n: int, seed: int, n_sims: int = 400) -> pd.DataFrame:
    """First-order variance share per input (binning estimator of Var(E[Y|X_i]) / Var(Y))."""
    rng = np.random.default_rng(seed)
    draws = {k: rng.uniform(lo, hi, n) for k, (lo, hi) in ranges.items()}
    ys = []
    for i in range(n):
        p = {**base, **{k: draws[k][i] for k in ranges}}
        p["N"] = int(round(p["N"]))
        ys.append(simulate(p, n_sims, rng)["uplift"])
    y = np.array(ys)
    out = []
    for k, x in draws.items():
        bins = pd.qcut(x, 10, labels=False, duplicates="drop")
        means = pd.Series(y).groupby(bins).mean()
        out.append({"input": k, "first_order_share": float(means.var() / y.var()) if y.var() > 0 else 0.0})
    return pd.DataFrame(out).sort_values("first_order_share", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    a = ap.parse_args()
    import yaml

    cfg = yaml.safe_load(a.config.read_text())
    out = Path(__file__).resolve().parents[2] / "runs" / cfg["experiment"]
    out.mkdir(parents=True, exist_ok=True)
    g = grid(cfg["base"], cfg["axes"], cfg.get("n_sims", 2000), cfg.get("seed", 0))
    g.to_csv(out / "grid.csv", index=False)
    s = sensitivity(cfg["base"], cfg["ranges"], cfg.get("n_sens", 400), cfg.get("seed", 0))
    s.to_csv(out / "sensitivity.csv", index=False)
    ok = g[(g["fill_prob"] >= 0.8) & (g["uplift"] > 0)]
    maxdiff = float((g["fill_prob"] - g["fill_prob_closed"]).abs().max()) if cfg["base"].get("c", 0) >= 0 else None
    summary = {"cells": len(g), "viable_cells": len(ok), "max_mc_vs_closed_gap": maxdiff,
               "viable_examples": ok.sort_values("uplift", ascending=False).head(10).to_dict("records")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "viable_examples"}, indent=1))
    print(s.to_string(index=False))
    print(ok.sort_values("uplift", ascending=False).head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
