"""Offer optimizer and group mechanisms: exactness and sanity rules (no LLM, no sampling noise)."""
import math

import numpy as np
import pandas as pd

from bcmvp.modules.costs import CostModel
from bcmvp.modules.offer_opt import DEFAULT_MENU, Market, Optimizer
from bcmvp.modules.pool_mechanisms import flat, list_price, threshold, tiers
from bcmvp.modules.scripted import TRUE_NONE, TRUE_POSITION, TRUE_Q1

TRUE = {**TRUE_Q1, "is_none": TRUE_NONE, **{f"pos_{j}": TRUE_POSITION[j] for j in range(3)}}
SELLER = {"rating": 4.5, "reviews": 85, "certified": 0}


def _opt(**kw):
    return Optimizer(Market(["supplements"], 60, seed=1), SELLER, CostModel(), **kw)


def test_free_term_with_value_is_on_and_costly_worthless_term_is_off():
    opt = _opt()
    i, _ = opt.best(TRUE)
    price, terms = opt.offers[i]
    assert terms["social"] == "info"      # worth +0.2 utility, costs nothing
    assert terms["volume_tier"] == 0      # worth 0 to the agent, costs 1% of price
    assert opt.prices[0] <= price <= opt.prices[-1]


def test_pick_probability_matches_direct_formula():
    opt = _opt()
    i = opt.offers.index((1.0, {k: v[0] for k, v in DEFAULT_MENU.items()}))
    m = opt.market
    u = sum(TRUE[k] * v for k, v in zip(["rating_c", "ln_reviews"], [4.5 - 4.35, math.log(85)]))
    e = np.exp(u + m.own_pos(TRUE))
    direct = float((e / (e + m.rival_mass(TRUE))).mean()) * CostModel().contribution(1.0, {})
    assert abs(opt.profits(TRUE)[i] - direct) < 1e-12


def test_max_terms_cap_and_curse_correction_sign():
    opt = _opt(max_terms=2)
    assert all(Optimizer.n_on(t) <= 2 for _, t in opt.offers)
    rng = np.random.default_rng(0)
    boot = pd.DataFrame([{k: v + rng.normal(0, 0.15) for k, v in TRUE.items()} for _ in range(40)])
    boot["ln_price_rel"] = -abs(boot["ln_price_rel"])
    rec = opt.recommend(TRUE, boot)
    assert rec["optimism"] >= 0 and rec["forecast_corrected"] <= rec["forecast_plug_in"]


def test_full_cost_is_below_naive_margin():
    cm = CostModel(net_days=60)
    assert cm.contribution(1.0, {"free_returns": 1, "free_shipping": 1}) < 1.0 - cm.unit_cost - cm.ship_cost


def test_group_mechanisms_sanity():
    m = {"P": 40.0, "c_small": 22.0, "c_batch": 17.0, "N": 20, "b": 0.05, "s": 0.8, "f": 0.3, "eps": 2.22}
    assert abs(flat(420, 0.0, {**m, "c_batch": 22.0})["profit"] - list_price(420, m)) < 1e-6   # no discount, no saving = list
    thin = threshold(70, 0.15, {**m, "c_batch": 22.0})
    assert thin["p_fill"] < 0.05 and thin["profit"] < list_price(70, m)                         # thin traffic never fills
    assert tiers(420, 0.15, m)["profit"] > tiers(420, 0.15, {**m, "c_batch": 22.0})["profit"]   # batch saving helps
