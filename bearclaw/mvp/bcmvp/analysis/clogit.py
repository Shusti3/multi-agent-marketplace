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


def _nll_grad(b: np.ndarray, X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_groups: int):
    u = X @ b
    # stable log-sum-exp per group
    gmax = np.full(n_groups, -np.inf)
    np.maximum.at(gmax, groups, u)
    e = np.exp(u - gmax[groups])
    denom = np.zeros(n_groups)
    np.add.at(denom, groups, e)
    p = e / denom[groups]
    ll = np.sum(y * (u - gmax[groups] - np.log(denom[groups])))
    grad = X.T @ (y - p)
    return -ll, -grad, p


def fit(df: pd.DataFrame, features: list[str]) -> dict:
    d = df[df["parse_ok"] == 1] if "parse_ok" in df else df
    X, y, groups = _design(d, features)
    n_groups = groups.max() + 1
    b0 = np.zeros(X.shape[1])
    res = minimize(lambda b: _nll_grad(b, X, y, groups, n_groups)[:2], b0, jac=True, method="BFGS")
    b = res.x
    # observed information for model-based SEs
    _, _, p = _nll_grad(b, X, y, groups, n_groups)
    H = np.zeros((len(b), len(b)))
    for g in range(n_groups):
        idx = groups == g
        Xg, pg = X[idx], p[idx]
        xbar = pg @ Xg
        H += (Xg * pg[:, None]).T @ Xg - np.outer(xbar, xbar)
    try:
        se = np.sqrt(np.diag(np.linalg.inv(H)))
    except np.linalg.LinAlgError:
        se = np.full(len(b), np.nan)
    return {"coef": dict(zip(features, b)), "se": dict(zip(features, se)), "nll": float(res.fun),
            "n_decisions": int(n_groups), "converged": bool(res.success)}


def cluster_bootstrap(df: pd.DataFrame, features: list[str], reps: int = 200, seed: int = 0) -> pd.DataFrame:
    """Resample whole scenarios (the unit of analysis), refit, return one row per rep."""
    rng = np.random.default_rng(seed)
    d = df[df["parse_ok"] == 1] if "parse_ok" in df else df
    scen = d["scenario_id"].unique()
    by = {s: g for s, g in d.groupby("scenario_id")}
    out = []
    for r in range(reps):
        pick = rng.choice(scen, size=len(scen), replace=True)
        parts = []
        for i, s in enumerate(pick):
            g = by[s].copy()
            g["decision_id"] = g["decision_id"] + f"#b{i}"
            parts.append(g)
        fr = fit(pd.concat(parts, ignore_index=True), features)
        out.append(fr["coef"])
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
    return t
