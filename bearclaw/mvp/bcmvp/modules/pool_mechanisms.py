"""Group price mechanisms with NO capital of ours: all-or-nothing threshold vs continuous tiers vs
a plain pre-order discount. Exact Poisson sums, no LLM. Extends pool_sim (same inputs as q4 configs).

Model (assumptions, stated so they can be attacked):
  - L viewers in the window; a share b buys at list price P. A share (1 - s) of those is urgent and
    buys now at list in every design.
  - Demand for a SURE discount x: b * (1 - x)^(-eps). Buyers value an uncertain discount at its
    expected value (rational expectations, solved as a fixed point).
  - Unit cost is c_small, or c_batch for every pooled unit once the pool reaches N (a real batch
    saving exists only if c_batch < c_small).
  - threshold(d): joiners pay P(1-d) if at least N join; otherwise nobody is charged and a share f
    of the joiners buys at list.
  - tiers(dmax): discount = dmax * min(n, N) / N, everyone pays the final price, the deal always closes.
  - flat(x): plain pre-order at a fixed discount x, always closes, no group feature at all.

CLI: python -m bcmvp.modules.pool_mechanisms configs/q4_mechanisms.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import poisson

NN = np.arange(0, 600)


def _join_rate(x: float, m: dict) -> float:
    return m["b"] * (1 - x) ** (-m["eps"]) - m["b"] * (1 - m["s"])


def _urgent(L: float, m: dict) -> float:
    return L * m["b"] * (1 - m["s"]) * (m["P"] - m["c_small"])


def _cost(m: dict) -> np.ndarray:
    return np.where(NN >= m["N"], m["c_batch"], m["c_small"])


def list_price(L: float, m: dict) -> float:
    return L * m["b"] * (m["P"] - m["c_small"])


def threshold(L: float, d: float, m: dict, belief: float = 1.0) -> dict:
    """belief = starting belief that the group fills (1 optimistic, 0 pessimistic: two equilibria can exist)."""
    phi = belief
    for _ in range(500):
        new = float(poisson.sf(m["N"] - 1, L * _join_rate(phi * d, m)))
        if abs(new - phi) < 1e-10:
            break
        phi = 0.5 * phi + 0.5 * new
    pm = poisson.pmf(NN, L * _join_rate(phi * d, m))
    prof = np.where(NN >= m["N"], NN * (m["P"] * (1 - d) - m["c_batch"]), m["f"] * NN * (m["P"] - m["c_small"]))
    return {"profit": _urgent(L, m) + float(pm @ prof), "p_fill": phi, "expected_discount": phi * d}


def tiers(L: float, dmax: float, m: dict) -> dict:
    e = dmax / 2
    for _ in range(500):
        pm = poisson.pmf(NN, L * _join_rate(e, m))
        new = float(pm @ (dmax * np.minimum(NN, m["N"]) / m["N"]))
        if abs(new - e) < 1e-10:
            break
        e = 0.5 * e + 0.5 * new
    mu = L * _join_rate(e, m)
    pm = poisson.pmf(NN, mu)
    disc = dmax * np.minimum(NN, m["N"]) / m["N"]
    return {"profit": _urgent(L, m) + float(pm @ (NN * (m["P"] * (1 - disc) - _cost(m)))),
            "p_fill": float(poisson.sf(m["N"] - 1, mu)), "expected_discount": e}


def flat(L: float, x: float, m: dict) -> dict:
    mu = L * _join_rate(x, m)
    pm = poisson.pmf(NN, mu)
    return {"profit": _urgent(L, m) + float(pm @ (NN * (m["P"] * (1 - x) - _cost(m)))),
            "p_fill": float(poisson.sf(m["N"] - 1, mu)), "expected_discount": x}


def compare(m: dict, viewers: list[float], d: float = 0.15) -> pd.DataFrame:
    """Profit of each mechanism relative to selling at list price, per traffic level."""
    grid = np.arange(0.01, 0.401, 0.01)
    rows = []
    for L in viewers:
        base = list_price(L, m)
        th, ti, fl = threshold(L, d, m), tiers(L, d, m), flat(L, d, m)
        rows.append({
            "viewers": L, "list_profit": round(base, 1),
            "threshold_vs_list": th["profit"] / base - 1, "threshold_p_fill": th["p_fill"],
            "tiers_vs_list": ti["profit"] / base - 1, "tiers_expected_discount": ti["expected_discount"],
            "flat_preorder_vs_list": fl["profit"] / base - 1,
            "best_threshold_vs_list": max(threshold(L, x, m)["profit"] for x in grid) / base - 1,
            "best_tiers_vs_list": max(tiers(L, x, m)["profit"] for x in grid) / base - 1,
            "best_flat_vs_list": max(flat(L, x, m)["profit"] for x in np.append(0.0, grid)) / base - 1,
        })
    return pd.DataFrame(rows)


def main() -> None:
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
    for name, over in cfg["cases"].items():
        m = {**cfg["base"], **over}
        print(f"\n## {name}  (unit cost {m['c_small']} -> {m['c_batch']} at {m['N']} units, elasticity {m['eps']})\n")
        t = compare(m, cfg["viewers"], cfg.get("d", 0.15))
        print(t.to_markdown(index=False, floatfmt="+.2f"))


if __name__ == "__main__":
    main()
