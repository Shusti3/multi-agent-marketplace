"""Conditional logit for choice data, with scenario-cluster bootstrap and price equivalents.

Data: long format, one row per alternative, columns decision_id, scenario_id, chosen, features...
Model: P(choose j | set) = exp(x_j b) / sum_k exp(x_k b). NONE enters with an indicator (ASC).

Price equivalent of a term t (how much the price may rise, in %, at equal pick probability):
    pe_t = exp(b_t / -b_lnprice) - 1     (ln price is the price variable)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _design(df: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = df.sort_values(["decision_id", "alt"]).reset_index(drop=True)
    X = df[features].to_numpy(dtype=float)
    y = df["chosen"].to_numpy(dtype=float)
    groups = pd.factorize(df["decision_id"])[0]
    return X, y, groups


def _nll_grad(b: np.ndarray, X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_groups: int, w: np.ndarray | None = None):
    """Negative log-likelihood and gradient. w = optional weight per decision (used by the bootstrap)."""
    u = X @ b
    # stable log-sum-exp per group
    gmax = np.full(n_groups, -np.inf)
    np.maximum.at(gmax, groups, u)
    e = np.exp(u - gmax[groups])
    denom = np.zeros(n_groups)
    np.add.at(denom, groups, e)
    p = e / denom[groups]
    wr = np.ones(len(y)) if w is None else w[groups]
    ll = np.sum(wr * y * (u - gmax[groups] - np.log(denom[groups])))
    # each decision has exactly one chosen row, so sum(y) per group is 1
    grad = X.T @ (wr * (y - p))
    return -ll, -grad, p


def _solve(X, y, groups, n_groups, w=None, b0=None):
    b0 = np.zeros(X.shape[1]) if b0 is None else b0
    return minimize(lambda b: _nll_grad(b, X, y, groups, n_groups, w)[:2], b0, jac=True, method="BFGS")


def fit(df: pd.DataFrame, features: list[str]) -> dict:
    d = df[df["parse_ok"] == 1] if "parse_ok" in df else df
    X, y, groups = _design(d, features)
    n_groups = groups.max() + 1
    res = _solve(X, y, groups, n_groups)
    b = res.x
    # observed information for model-based SEs: X' diag(p) X - sum_g xbar_g xbar_g'
    _, _, p = _nll_grad(b, X, y, groups, n_groups)
    xbar = np.zeros((n_groups, X.shape[1]))
    np.add.at(xbar, groups, X * p[:, None])
    H = (X * p[:, None]).T @ X - xbar.T @ xbar
    try:
        se = np.sqrt(np.diag(np.linalg.inv(H)))
    except np.linalg.LinAlgError:
        se = np.full(len(b), np.nan)
    return {"coef": dict(zip(features, b)), "se": dict(zip(features, se)), "nll": float(res.fun),
            "n_decisions": int(n_groups), "converged": bool(res.success)}


def cluster_bootstrap(df: pd.DataFrame, features: list[str], reps: int = 200, seed: int = 0) -> pd.DataFrame:
    """Resample whole scenarios (the unit of analysis) and refit; one row of coefficients per rep.

    Implemented with weights: drawing scenarios with replacement is the same as giving every
    decision of a scenario a weight equal to the number of times that scenario was drawn.
    """
    rng = np.random.default_rng(seed)
    d = df[df["parse_ok"] == 1] if "parse_ok" in df else df
    d = d.sort_values(["decision_id", "alt"]).reset_index(drop=True)
    X, y, groups = _design(d, features)
    n_groups = groups.max() + 1
    scen_of_row = pd.factorize(d["scenario_id"])[0]
    scen_of_group = np.zeros(n_groups, dtype=int)
    scen_of_group[groups] = scen_of_row
    n_scen = scen_of_row.max() + 1
    b_hat = _solve(X, y, groups, n_groups).x
    out = []
    for _ in range(reps):
        counts = rng.multinomial(n_scen, np.full(n_scen, 1.0 / n_scen)).astype(float)
        res = _solve(X, y, groups, n_groups, w=counts[scen_of_group], b0=b_hat)
        out.append(dict(zip(features, res.x)))
    return pd.DataFrame(out)


def price_equivalents(coef: dict, price_var: str = "ln_price_rel") -> dict:
    bp = coef[price_var]
    return {k: float(np.exp(v / -bp) - 1) for k, v in coef.items() if k != price_var and bp < 0}


def summarize(df: pd.DataFrame, features: list[str], reps: int = 200, seed: int = 0) -> pd.DataFrame:
    point = fit(df, features)
    boot = cluster_bootstrap(df, features, reps=reps, seed=seed)
    pe_boot = pd.DataFrame([price_equivalents(r.to_dict()) for _, r in boot.iterrows()])
    pe_point = price_equivalents(point["coef"])
    rows = []
    for f in features:
        row = {"term": f, "coef": point["coef"][f], "se_model": point["se"][f],
               "coef_lo": boot[f].quantile(0.025), "coef_hi": boot[f].quantile(0.975)}
        if f in pe_point:
            row.update({"price_equiv": pe_point[f], "pe_lo": pe_boot[f].quantile(0.025), "pe_hi": pe_boot[f].quantile(0.975)})
        rows.append(row)
    t = pd.DataFrame(rows)
    t.attrs["n_decisions"] = point["n_decisions"]
    t.attrs["point"] = point["coef"]
    t.attrs["boot"] = boot
    return t


def discount_equivalent(b_term, b_price):
    """Plain price cut (fraction of price) that moves pick probability as much as the term does."""
    return 1.0 - np.exp(b_term / b_price)  # b_price < 0
