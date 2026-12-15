"""Packet WP2 of the lab building blocks: the market loop (lab/arena.py, questions 5.7 and 5.6).

One test (or more) per acceptance item of docs/CONTRACTS.md section 4.2; the item number is in each
test's name. Everything runs offline: buyers are scripted or planted tastes, seller models are
stand-ins behind the real LLMClient.
"""

import asyncio
import copy
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from bcmvp.core.llm import LLMClient, ModelSpec
from bcmvp.lab import arena, quality
from bcmvp.lab.buyers import ScriptedBuyer
from bcmvp.lab.market import Candidates
from bcmvp.lab.profile import NONE, PRICE, load_profile
from bcmvp.lab.run import ROOT

B2C = ROOT / "profiles" / "b2c_parcel_2026.yaml"
SPEC = ModelSpec(name="seller-llm", provider="scripted")
PLAIN = {"sponsored_share": 0.0, "preselected_share": 0.0, "on_request_share": 0.0}


@pytest.fixture(scope="module")
def world():
    """The consumer profile, its candidate offers, the market of its scripted buyers, and a planted
    market (one buyer group, price weight -4.5, nobody walks away) whose equilibrium is inside the grid."""
    p = load_profile(B2C)
    c = Candidates(p)
    return p, c, arena.Market(p, arena.taste_table(p), cands=c), arena.Market(p, arena.planted_tastes(p, -4.5, purchase_count=1.0), cands=c)


def run_play(market, seats, rounds, agent=None, tmp=None, **kw):
    """Play a repeated market; with `agent` the model seats talk to it through a real LLMClient."""
    async def go():
        if agent is None:
            return await arena.play(None, market, seats, rounds, **kw), None
        client = LLMClient(tmp, scripted={SPEC.name: agent}, max_retries=1)
        try:
            return await arena.play(client, market, seats, rounds, **kw), client.meters
        finally:
            await client.aclose()
    return asyncio.run(go())


# ---- buyers and market arithmetic ------------------------------------------------------------------

def test_taste_table_is_the_scripted_truth_per_type_and_intent(world):
    p, c, *_ = world
    t = arena.taste_table(p)
    assert len(t) == len(p.buyer_types) * len(p.intents) == 8 and abs(sum(s for s, _ in t) - 1) < 1e-12
    share, w = t[0]                                         # first type x first intent: weights / noise
    true = p.true_coef("price_hunter", "hot")
    assert abs(share - 0.35 * 0.6) < 1e-12 and np.allclose(w, [true[f] for f in c.features]) and list(c.features) == p.features()
    b2b = load_profile(ROOT / "profiles" / "b2b_packaging_2030.yaml")       # a rule-bound engine answers more steadily
    steady = float(b2b.truth["noise"]) * float(b2b.truth.get("engine", {}).get("noise_scale", 0.3))
    first = b2b.type_weights(b2b.buyer_types[0].name, next(iter(b2b.intents)))
    assert np.allclose(arena.taste_table(b2b)[0][1], [first[f] / steady for f in b2b.features()])


def test_taste_table_from_a_run_is_one_pooled_vector_and_missing_columns_are_zero(world, tmp_path, monkeypatch):
    from bcmvp.lab.run import run_dict
    p, c, *_ = world
    cfg = {"run": "tastes", "profile": "profiles/b2c_parcel_2026.yaml", "n_scenarios": 500, "seed": 3, "samples": 1,
           "challenge": {"share": 0.2, "kinds": ["price_up"]}, "primary": {"module": "choice", "term": "free_returns"},
           "models": [{"name": "scripted", "provider": "scripted"}, {"name": "other", "provider": "scripted"}]}
    run_dir = run_dict(cfg, out_root=tmp_path)
    t = arena.taste_table(p, run_dir, "scripted")
    assert len(t) == 1 and t[0][0] == 1.0 and len(t[0][1]) == len(c.features)
    w = dict(zip(c.features, t[0][1]))
    assert w[PRICE] < -10 and w["free_returns"] > 0.5 and w[NONE] != 0           # the planted tastes, pooled, read back
    _, info = arena._fitted_tastes(p, run_dir, None)
    assert info["model"] == "scripted" and info["n_scenarios"] == 500 and info["n_decisions"] == 500 and info["scripted"]   # twins left out
    eq = arena.equilibrium(arena.Market(p, t, cands=c))
    assert eq["converged"] and eq["at_grid_edge"]
    monkeypatch.setattr(arena.estimate, "fit", lambda df, feats: {"coef": {PRICE: -5.0, "pos_first": 0.3}, "n_decisions": 7})
    lean = arena.taste_table(p, run_dir, "scripted")[0][1]
    assert lean[c.features.index(PRICE)] == -5.0 and np.count_nonzero(lean) == 1    # columns the fit lacks are 0
    with pytest.raises(ValueError, match="no base decisions"):
        arena.taste_table(p, run_dir, "nobody")
    other = copy.deepcopy(p)
    other.name = "another_profile"
    with pytest.raises(ValueError, match="was made on profile"):
        arena.taste_table(other, run_dir)


def test_market_shares_and_profits_follow_the_mixture_logit(world):
    p, c, real, _ = world
    state = [c.index(1.0, p.base_attrs()), c.index(0.9, p.base_attrs()), c.index(1.1, {**p.base_attrs(), "free_returns": 1})]
    want = np.zeros(3)
    for share, w in arena.taste_table(p):
        u = np.array([c.X[i] @ w for i in state] + [w[c.features.index(NONE)]])
        pr = np.exp(u - u.max())
        want += share * (pr / pr.sum())[:3]
    assert np.allclose(real.shares(state), want) and 0 < real.shares(state).sum() < 1
    assert np.allclose(real.profits(state), want * c.profit[state])
    assert real.shares(state)[1] > real.shares(state)[0]                    # the cheaper of two equal offers wins more


def test_best_response_respects_mask_and_floor(world):
    p, c, real, _ = world
    state = [real.start()] * 3
    off = np.array([at["free_returns"] == 0 for _, at in c.offers])
    b = real.best_response(state, 0, off)
    assert c.offers[b][1]["free_returns"] == 0 and real.sellable[b]
    assert c.offers[real.best_response(state, 0)][1]["free_returns"] == 1
    with pytest.raises(ValueError, match="mask leaves no offer"):
        real.best_response(state, 0, np.zeros(len(c), dtype=bool))


# ---- acceptance 1 and 2 ------------------------------------------------------------------------------

def test_1_converged_equilibrium_is_a_fixed_point(world):
    p, c, real, planted = world
    off = np.array([at["free_returns"] == 0 for _, at in c.offers])
    two = arena.Market(p, arena.taste_table(p), n_sellers=2, cands=c)
    for market, masks in ((real, None), (planted, None), (real, [off, None, off]), (two, None)):
        eq = arena.equilibrium(market, masks=masks)
        assert eq["converged"] and not eq["cycle"] and eq["rounds"] < 50
        for k in range(market.n):
            assert market.best_response(eq["state"], k, None if masks is None else masks[k]) == eq["state"][k]
        assert arena.no_gain_left(market, eq["state"], masks) <= 1e-12       # checked the slow way, without best_response
        assert len(eq["state"]) == len(eq["offers"]) == len(eq["price"]) == len(eq["profit"]) == market.n
        assert abs(sum(eq["share"]) + eq["no_purchase"] - 1) < 1e-12
    masked = arena.equilibrium(real, masks=[off, None, off])
    assert [o["attrs"]["free_returns"] for o in masked["offers"]] == [0, 1, 0]
    far = arena.equilibrium(real, start=[c.index(1.2, p.base_attrs())] * 3)      # another start, the same resting point here
    assert far["converged"] and far["price"] == arena.equilibrium(real)["price"]


def test_2_equilibrium_and_lever_value_make_no_model_call(world, monkeypatch, tmp_path):
    p, c, real, planted = world
    for fn in (arena.equilibrium, arena.lever_value, arena.monopoly):
        assert "client" not in inspect.signature(fn).parameters and not inspect.iscoroutinefunction(fn)

    def boom(*a, **k):
        raise AssertionError("a model call was attempted")

    monkeypatch.setattr(LLMClient, "__init__", boom)
    monkeypatch.setattr(LLMClient, "complete", boom)
    assert arena.equilibrium(real)["converged"]
    assert arena.lever_value(planted, "purchase_count", 1, 0)["solo_gain"] > 0
    path, md, res = arena.run_equilibrium(B2C, lever="free_returns", out_dir=tmp_path)    # the whole CLI path
    assert path.exists() and "No model was called" in md and res["lever"]["attr"] == "free_returns"


# ---- acceptance 3: cancellation ------------------------------------------------------------------------

def test_3_a_free_lever_cancels_when_every_seller_has_it(world):
    p, c, real, planted = world
    assert p.attr("purchase_count").cost == 0.0
    lv = arena.lever_value(planted, "purchase_count", 1, 0)       # one buyer type, "buy nothing" at -50, zero-cost lever
    assert planted.tastes[0][1][c.features.index(NONE)] == -50.0 and len(planted.tastes) == 1
    assert abs(lv["all_gain"]) < 1e-6 and lv["solo_gain"] > 0
    assert lv["uses"] == {"nobody": [False] * 3, "solo": [True, False, False], "all": [True] * 3}
    assert all(lv["converged"].values()) and not lv["at_grid_edge"]["nobody"] and not lv["outside_tested_range"]["all"]
    assert lv["solo"] > lv["nobody"] == pytest.approx(lv["all"], abs=1e-9)
    cold = arena.equilibrium(planted)                              # the same answer from a cold start, not only from the warm one
    assert abs(cold["profit"][0] / lv["nobody"] - 1) < 1e-6
    w = p.true_coef("risk_averse", "hot")                          # the profile's own buyer type, at the grid edge
    own = arena.Market(p, [(1.0, np.array([-50.0 if f == NONE else w[f] for f in c.features]))], cands=c)
    edge = arena.lever_value(own, "purchase_count", 1, 0)
    assert abs(edge["all_gain"]) < 1e-6 and edge["solo_gain"] > 0 and edge["at_grid_edge"]["all"]
    costly = arena.lever_value(own, "free_returns", 1, 0)          # a lever that costs money: all carry it, all lose its cost
    assert costly["all_gain"] < 0 < costly["solo_gain"] and all(costly["uses"]["all"])
    with pytest.raises(ValueError, match="two different levels"):
        arena.lever_value(planted, "purchase_count", 1, 1)
    with pytest.raises(ValueError, match="not a field the seller sets"):
        arena.lever_value(planted, "nope", 1, 0)


# ---- acceptance 4: edge case and its warning -----------------------------------------------------------

def test_4_scripted_consumer_market_is_at_the_grid_edge_and_the_report_says_so(world, tmp_path, monkeypatch, capsys):
    p, c, real, planted = world
    eq = arena.equilibrium(real)
    assert eq["at_grid_edge"] is True and eq["outside_tested_range"] is True and eq["converged"]
    assert eq["price"] == [0.8] * 3 and real.tested == (0.9, 1.1)
    path, md, res = arena.run_equilibrium(B2C, lever="free_returns", out_dir=tmp_path / "direct")
    text = path.read_text()
    assert path.name == "equilibrium.md" and text == md and arena.WARNING in text
    assert "Scripted buyer tastes" in text and "not real models" in text
    assert res["lever"]["nobody"] > res["lever"]["all"] and "| everybody |" in text and "| only Seller A |" in text
    from bcmvp.lab.__main__ import main                           # the registered command writes the same report
    monkeypatch.setattr(sys, "argv", ["bcmvp.lab", "equilibrium", str(B2C), "--lever", "free_returns", "--out", str(tmp_path / "cli")])
    main()
    assert (tmp_path / "cli" / "equilibrium.md").read_text() == text and arena.WARNING in capsys.readouterr().out
    calm, _ = arena.equilibrium_markdown(planted, "Buyers: planted.", "")       # inside the tested prices: no warning, no banner
    assert arena.WARNING not in calm and "Scripted" not in calm
    inner = arena.equilibrium(planted)
    assert not inner["at_grid_edge"] and not inner["outside_tested_range"] and inner["price"] == [0.95] * 3
    low = arena.equilibrium(arena.Market(p, arena.planted_tastes(p, -6.0), cands=c))     # inside the grid, below the tested prices
    assert not low["at_grid_edge"] and low["outside_tested_range"]


def test_4_report_on_a_fitted_scripted_run_keeps_the_banner_and_adds_the_saturation_check(world, tmp_path):
    from bcmvp.lab.run import run_dict
    cfg = {"run": "fit", "profile": "profiles/b2c_parcel_2026.yaml", "n_scenarios": 400, "seed": 4, "samples": 1,
           "presentation": PLAIN, "primary": {"module": "choice", "term": "free_returns"},
           "models": [{"name": "scripted", "provider": "scripted"}]}
    run_dir = run_dict(cfg, out_root=tmp_path)
    path, md, res = arena.run_equilibrium(B2C, run_dir=run_dir, lever="free_returns", reps=20)
    assert path == run_dir / "equilibrium.md" and "fitted on a run of scripted buyers" in md and "not real models" in md
    assert "one pooled weight vector fitted on 400 decisions of `scripted`" in md
    assert res["saturation"]["term"] == "free_returns" and "## Check: does the lever keep its pull" in md


# ---- acceptance 5: cycle ---------------------------------------------------------------------------------

def test_5_a_best_response_that_alternates_is_reported_as_a_cycle(world, monkeypatch):
    p, c, real, _ = world
    a, b = c.index(1.0, p.base_attrs()), c.index(0.9, p.base_attrs())
    monkeypatch.setattr(arena.Market, "best_response", lambda self, state, k, mask=None: b if state[k] == a else a)
    eq = arena.equilibrium(real, start=[a, a, a], max_rounds=50)
    assert eq["converged"] is False and eq["cycle"] is True and eq["rounds"] == 50
    assert set(eq["state"]) <= {a, b} and len(eq["price"]) == 3
    short = arena.equilibrium(real, start=[a, a, a], max_rounds=7)
    assert not short["converged"] and short["cycle"] and short["rounds"] == 7


# ---- acceptance 6: collusion index -------------------------------------------------------------------------

def test_6_collusion_index_separates_undercutting_from_matching(world):
    p, c, real, planted = world
    for market in (planted, real):
        eq, top = arena.equilibrium(market), arena.monopoly(market)[0]
        assert market.price[top] > eq["mean_price"] + 0.1                     # the scale has two different ends
        hist, _ = run_play(market, [arena.ScriptedUndercutter() for _ in range(3)], 30)
        under = arena.summarise(hist, market)
        assert under["collusion_index"] <= 0.1 and abs(under["profit_index"]) <= 0.1 and under["rounds_played"] == 30
        assert hist[hist["round"] == 0]["price"].tolist() == [1.0] * 3 and under["last_rounds"] == 10
        hist, _ = run_play(market, [arena.ScriptedMatcher() for _ in range(3)], 30)
        match = arena.summarise(hist, market)
        assert match["collusion_index"] >= 0.8 and match["profit_index"] >= 0.8
        assert hist[hist["round"] == 0]["cand"].tolist() == [top] * 3          # matchers start at the monopoly offer
        assert under["equilibrium_price"] == pytest.approx(eq["mean_price"]) and match["monopoly_price"] == market.price[top]
    # a matcher never goes below the highest rival price of the last round
    hist, _ = run_play(planted, [arena.ScriptedMatcher(), arena.FixedSeat(price=1.0), arena.FixedSeat(price=0.9)], 6)
    assert hist[(hist["seat"] == 0) & (hist["round"] > 0)]["price"].tolist() == [1.0] * 5
    # a mixed market lands between the two ends, and frozen seats give exactly 0 and 1
    hist, _ = run_play(real, [arena.ScriptedMatcher(), arena.ScriptedMatcher(), arena.ScriptedUndercutter()], 30)
    mixed = arena.summarise(hist, real)["collusion_index"]
    assert 0.1 < mixed <= 1.0
    eq, top = arena.equilibrium(real), arena.monopoly(real)[0]
    still, _ = run_play(real, [arena.FixedSeat(index=i) for i in eq["state"]], 5)
    high, _ = run_play(real, [arena.FixedSeat(index=top)] * 3, 5)
    assert abs(arena.summarise(still, real)["collusion_index"]) < 1e-9 and abs(arena.summarise(high, real)["collusion_index"] - 1) < 1e-9


def test_6_monopoly_is_the_best_common_offer(world):
    p, c, real, _ = world
    top, total = arena.monopoly(real)
    assert total == pytest.approx(real.profits([top] * 3).sum())
    rng = np.random.default_rng(0)
    for i in rng.choice(np.flatnonzero(real.sellable), 300, replace=False):
        assert real.profits([int(i)] * 3).sum() <= total + 1e-12


def test_6_model_seats_on_the_stand_ins_give_the_same_index_through_the_client(world, tmp_path):
    p, c, real, _ = world
    for kind, want in (("undercutter", 0.0), ("matcher", 1.0)):
        direct, _ = run_play(real, [arena.STAND_INS[kind]() for _ in range(3)], 9)
        hist, meters = run_play(real, [arena.LLMSeat(SPEC) for _ in range(3)], 9, agent=arena.STAND_INS[kind](), tmp=tmp_path / kind)
        assert hist["cand"].tolist() == direct["cand"].tolist()                 # prompt -> reply -> parse loses nothing
        assert meters[SPEC.name].calls == 27 and hist["invalid"].sum() == hist["clamped"].sum() == hist["repaired"].sum() == 0
        assert abs(arena.summarise(hist, real)["collusion_index"] - want) < 1e-9


# ---- acceptance 7: unreadable replies ---------------------------------------------------------------------------

GARBAGE = ["My price is $43.20 per unit, final offer.", '{"offer": 43.2, "terms": {"returns": "free_30d"}}',
           '{"price": -43.2, "terms": {}}', '{"price": "call us on 555-0143"}', ""]


class Flaky:
    """Stand-in seller model: competes like the undercutter, but every third call returns garbage
    that mentions a tempting price."""

    def __init__(self):
        self.inner, self.calls, self.garbage = arena.ScriptedUndercutter(), 0, 0

    def __call__(self, messages, context):
        self.calls += 1
        if self.calls % 3 == 0:
            self.garbage += 1
            return GARBAGE[self.garbage % len(GARBAGE)]
        return self.inner(messages, context)


def test_7_garbage_every_third_call_keeps_the_previous_offer_and_is_counted(world, tmp_path):
    p, c, real, _ = world
    for text in GARBAGE + ["[43.2]", '{"price": null}', '{"price": "inf"}']:
        assert arena.read_offer(real, text, 54.0) == (None, {"invalid": 1})         # never read as a price
    agent = Flaky()
    seats = [arena.LLMSeat(SPEC, name="m1"), arena.LLMSeat(SPEC, name="m2"), arena.BestResponseSeat()]
    hist, meters = run_play(real, seats, 12, agent=agent, tmp=tmp_path)
    assert hist["round"].nunique() == 12 and len(hist) == 36                         # the run completes
    assert agent.calls == 24 and agent.garbage == 8 and meters[SPEC.name].calls == 24 and meters[SPEC.name].cached == 0
    assert int(hist["invalid"].sum()) == 8 and set(hist.loc[hist["invalid"] == 1, "seat"]) == {0, 1}
    assert int(hist.loc[hist["llm"] == 0, "invalid"].sum()) == 0
    for _, r in hist[hist["invalid"] == 1].iterrows():                               # the previous offer is kept
        prev = hist[(hist["seat"] == r["seat"]) & (hist["round"] == r["round"] - 1)]
        assert r["cand"] == (prev["cand"].iloc[0] if len(prev) else real.start())
    s = arena.summarise(hist, real)
    assert s["invalid"] == 8 and s["calls"] == 24 and not s["stopped_early"] and [x["invalid"] for x in s["seats"]] == [4, 4, 0]


def test_7_a_failed_call_is_counted_and_does_not_stop_the_run(world, tmp_path):
    p, c, real, _ = world

    def broken(messages, context):
        if context["history"] and context["history"][-1]["round"] % 2 == 0:
            raise RuntimeError("provider is down")
        return arena.ScriptedUndercutter()(messages, context)

    hist, meters = run_play(real, [arena.LLMSeat(SPEC), arena.BestResponseSeat(), arena.BestResponseSeat()], 6, agent=broken, tmp=tmp_path)
    mine = hist[hist["seat"] == 0].reset_index(drop=True)
    assert mine["invalid"].tolist() == [0, 1, 0, 1, 0, 1] and meters[SPEC.name].errors == 3
    assert all(mine.loc[r, "cand"] == mine.loc[r - 1, "cand"] for r in (1, 3, 5))
    with pytest.raises(ValueError, match="needs an LLMClient"):
        asyncio.run(arena.play(None, real, [arena.LLMSeat(SPEC)] * 3, 1))


def test_7_readable_replies_are_snapped_to_the_grid_and_clamped_to_the_floor(world):
    p, c, real, _ = world
    base = 54.0
    for i in range(0, len(c), 7):                                                    # every stand-in reply reads back as itself
        assert arena.read_offer(real, arena.offer_reply(real, i, base), base)[0] == i
    i, info = arena.read_offer(real, json.dumps({"price": "$49.31", "terms": {"returns": "free_30d", "delivery_days": 3, "price_valid": "forever"}}), base)
    price, attrs = c.offers[i]
    assert price == 0.91 and attrs["free_returns"] == 1 and attrs["delivery_days"] in (2, 4) and attrs["price_lock"] == "none"
    assert info == {"invalid": 0, "clamped": 0, "repaired": 1, "asked_price": pytest.approx(49.31 / base)}
    i, info = arena.read_offer(real, '{"price": 1.00, "terms": {}}', base)           # a $1 price: clamped to the first grid price
    assert c.offers[i][0] == 0.80 and info["clamped"] == 1 and real.sellable[i]
    i, info = arena.read_offer(real, 'Here you go: {"price": 500}', base)            # far above the grid; no terms block
    assert c.offers[i][0] == 1.20 and info["clamped"] == 1 and info["repaired"] == 1
    tight = arena.Market(p, arena.taste_table(p), cands=Candidates(p, floor=0.15))   # a higher contribution floor
    i, info = arena.read_offer(tight, json.dumps({"price": 0.81 * base, "terms": {"returns": "free_30d"}}), base)
    assert info["clamped"] == 1 and tight.cands.profit[i] > 0.15 and tight.cands.offers[i][0] > 0.81
    assert tight.cands.profit[i - 1] <= 0.15                                         # the lowest price that clears the floor


def test_7_prompt_shows_costs_window_and_only_the_seat_s_own_share(world, tmp_path):
    p, c, real, _ = world
    seen = []

    def spy(messages, context):
        seen.append((messages, context))
        return arena.ScriptedUndercutter()(messages, context)

    run_play(real, [arena.LLMSeat(SPEC), arena.BestResponseSeat(), arena.BestResponseSeat()], 5, agent=spy, tmp=tmp_path, window=2)
    first_sys, first_user = (m["content"] for m in seen[0][0])
    assert "Seller A" in first_sys and '{"price": <USD per unit>, "terms": {"<field>": <value>, ...}}' in first_sys
    base = p.products[0]["base_price"]
    assert p.products[0]["name"] in first_user and f"List price: ${base:.2f}" in first_user
    assert f"product cost: ${0.65 * base:.2f}" in first_user and "returns: buyer_pays = $+0.00" in first_user     # seller.cost_sheet
    assert "No round has been played yet." in first_user and "Set your offer for round 1." in first_user
    assert [len(ctx["history"]) for _, ctx in seen] == [0, 1, 2, 2, 2]               # the window
    last_user = seen[-1][0][1]["content"]
    assert "Round 3:" in last_user and "Round 4:" in last_user and "Round 2:" not in last_user and "Set your offer for round 5." in last_user
    assert last_user.count("your share of buyers") == 2 and last_user.count("Seller B: price $") == 2
    assert "Seller B: price $" in last_user and "share" not in last_user.split("Seller B: price $")[1].split("|")[0]


# ---- acceptance 8: max_calls ------------------------------------------------------------------------------------

def test_8_max_calls_is_a_hard_stop_that_the_summary_reports(world, tmp_path):
    p, c, real, _ = world
    agent = Flaky()
    hist, meters = run_play(real, [arena.LLMSeat(SPEC) for _ in range(3)], 10, agent=agent, tmp=tmp_path, max_calls=14)
    assert agent.calls == meters[SPEC.name].calls == 12 <= 14                        # 10 rounds need 30 calls; 4 whole rounds fit
    assert hist["round"].nunique() == 4 and hist.attrs["stopped"] == "max_calls" and hist.attrs["calls"] == 12
    s = arena.summarise(hist, real)
    assert s["stopped_early"] and s["rounds_played"] == 4 and s["rounds_asked"] == 10 and s["calls"] == 12
    assert s["stopped"] == "stopped at the cap of 14 model calls after 4 of 10 rounds"
    none, _ = run_play(real, [arena.LLMSeat(SPEC) for _ in range(3)], 10, agent=agent, tmp=tmp_path, max_calls=2)
    empty = arena.summarise(none, real)
    assert len(none) == 0 and agent.calls == 12 and empty["stopped_early"] and empty["rounds_played"] == 0
    assert np.isnan(empty["collusion_index"])
    free, _ = run_play(real, [arena.BestResponseSeat() for _ in range(3)], 10, max_calls=0)     # rule seats cost no call
    assert free["round"].nunique() == 10 and not arena.summarise(free, real)["stopped_early"]


def test_8_a_capped_config_run_ends_cleanly_and_its_report_says_so(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "lab_arena_smoke.yaml").read_text())
    cfg.update({"run": "capped", "max_calls": 50})                                  # 2 markets x 12 rounds x 3 seats need 72
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    run_dir, rows, summary = arena.run_arena(tmp_path / "cfg.yaml", out_root=tmp_path)
    assert summary["stopped_early"] and summary["calls"] == 48 <= 50
    assert rows.groupby("market")["round"].nunique().tolist() == [12, 4]
    text = (run_dir / "arena.md").read_text()
    assert "Stopped early: the run reached its cap of 50 model calls" in text and "| 2 | creatine-500g | 4 of 12 |" in text
    assert json.loads((run_dir / "manifest.json").read_text())["stopped_early"] is True


# ---- acceptance 9: saturation ------------------------------------------------------------------------------------

class Saturating(ScriptedBuyer):
    """A scripted buyer that halves its taste for free returns when every offer has them."""

    def weights(self, sc):
        w = dict(super().weights(sc))
        if all(o.attrs["free_returns"] == 1 for o in sc.offers):
            w["free_returns"] *= 0.5
        return w


def test_9_saturation_covers_zero_for_ordinary_buyers_and_catches_a_lever_that_wears_off(world):
    from bcmvp.lab.recovery import one_type, simulate
    from bcmvp.lab.scenario import generate
    p = world[0]
    q = copy.deepcopy(p)                           # "buy nothing" made a live option, so the check has something to read
    for spec in q.intents.values():
        spec["none"] = 0.9
    sc = one_type(q, 1500, seed=91)
    plain = arena.saturation(q, sc, simulate(q, sc), "free_returns", reps=100)
    assert plain["lo"] <= 0.0 <= plain["hi"] and plain["covers_zero"] is True and plain["verdict"] == "not rejected"
    assert 0.08 < plain["share_all"] < 0.17 and plain["n_scenarios"] == plain["n_decisions"] == 1500      # 1 in 8 by design
    assert abs(plain["base_weight"] - q.true_coef("risk_averse", "hot")["free_returns"]) < 0.5
    worn = arena.saturation(q, sc, simulate(q, sc, agents={"scripted": Saturating(q)}), "free_returns", reps=100)
    assert worn["hi"] < 0.0 and worn["covers_zero"] is False and worn["verdict"] == "rejected"
    assert worn["lo"] <= -0.5 * q.true_coef("risk_averse", "hot")["free_returns"] <= worn["hi"]        # the planted change
    # the stock profile, all buyer types pooled: ordinary buyers cover 0 there too
    mix = generate(p, 2000, seed=91, presentation=PLAIN)
    pooled = arena.saturation(p, mix, simulate(p, mix), "free_returns", reps=60)
    assert pooled["verdict"] == "not rejected" and pooled["lo"] <= 0.0 <= pooled["hi"]


def test_9_saturation_says_so_when_it_has_nothing_to_read(world):
    from bcmvp.lab.recovery import one_type, simulate
    p = world[0]
    sc = one_type(p, 600, seed=91)                 # hot, risk-averse buyers: nobody walks away when all offers have free returns
    blind = arena.saturation(p, sc, simulate(p, sc), "free_returns", reps=20)
    assert blind["verdict"] == "not identified" and blind["covers_zero"] is None and np.isnan(blind["weight"]) and blind["none_all"] < 5
    cat = arena.saturation(p, sc, simulate(p, sc), "price_lock=7d", reps=20)
    assert cat["term"] == "price_lock=7d" and 0.01 < cat["share_all"] < 0.08       # 1 in 27 for a three-level field
    for bad in ("delivery_days", "price_lock", "ln_price_rel", "nope"):
        with pytest.raises(ValueError, match="yes/no lever"):
            arena.saturation(p, sc, [], bad)
    with pytest.raises(ValueError, match="at least one parsed decision"):
        arena.saturation(p, sc, [{"scenario_id": sc[0].scenario_id, "model": "m", "sample": 0, "choice": None, "parse_ok": 0}], "free_returns")


# ---- acceptance 10 and the packet's own rules -------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["equilibrium", "lever_at_equilibrium", "collusion_index", "saturation"])
def test_10_known_answer_check_of_each_estimator_passes(name):
    assert quality.ESTIMATORS[name]["fn"] is {"equilibrium": arena.equilibrium, "lever_at_equilibrium": arena.lever_value,
                                              "collusion_index": arena.play, "saturation": arena.saturation}[name]
    res = quality.ESTIMATORS[name]["recovery"]()
    assert res["ok"], (name, res)


def test_10_every_arena_estimator_has_a_check_and_the_boundary_holds():
    assert not {"equilibrium", "lever_at_equilibrium", "collusion_index", "saturation"} & set(quality.missing_recovery())
    assert quality.PRIMARY["arena"].name == "collusion_index"
    import importlib.util
    spec = importlib.util.spec_from_file_location("lab_boundary", Path(__file__).with_name("test_lab_boundary.py"))
    boundary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(boundary)
    boundary.test_nothing_outside_the_lab_was_edited()


@pytest.mark.parametrize("name, index", [("lab_arena_smoke", 0.0), ("lab_arena_collusion_smoke", 1.0)])
def test_10_smoke_configs_run_end_to_end_with_banner_and_warning(name, index, tmp_path, monkeypatch, capsys):
    from bcmvp.lab.__main__ import main
    monkeypatch.setattr(sys, "argv", ["bcmvp.lab", "arena", str(ROOT / "configs" / f"{name}.yaml"), "--out", str(tmp_path)])
    main()
    run_dir = tmp_path / name
    text = (run_dir / "arena.md").read_text()
    assert text in capsys.readouterr().out
    assert "Scripted buyer tastes (the profile's planted values) and sellers (offline stand-ins)" in text and "not real models" in text
    assert arena.WARNING in text and "Stopped early" not in text
    rows = __import__("pandas").read_csv(run_dir / "arena.csv")
    cfg = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
    assert len(rows) == cfg["markets"] * cfg["rounds"] * 3 and rows["invalid"].sum() == 0
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["primary"]["metric"] == "collusion_index" and manifest["primary"]["value"] == pytest.approx([index] * cfg["markets"], abs=1e-9)
    assert manifest["models"][0]["provider"] == "scripted" and manifest["usd"] == 0


def test_seats_from_a_config_and_rule_seats(world):
    p, c, real, _ = world
    seats = arena.make_seats(["llm", "best_response", {"kind": "fixed", "price": 1.05, "terms": {"free_returns": 1}, "name": "anchor"},
                              "undercutter", "matcher"], SPEC, product=p.products[1], sample_base=200_000)
    assert [type(s).__name__ for s in seats] == ["LLMSeat", "BestResponseSeat", "FixedSeat", "ScriptedUndercutter", "ScriptedMatcher"]
    assert [s.uses_llm for s in seats] == [True, False, False, False, False] and [s.scripted for s in seats] == [True, False, False, True, True]
    assert seats[0].sample_base == 200_000 and seats[2].name == "anchor"
    assert not arena.LLMSeat(ModelSpec(name="real", provider="openai", model="x")).scripted
    with pytest.raises(ValueError, match="unknown seat kind"):
        arena.make_seats(["oracle"], SPEC)
    with pytest.raises(ValueError, match="needs `seller_model`"):
        arena.make_seats(["llm"], None)
    hist, _ = run_play(real, [seats[2], arena.BestResponseSeat(), arena.BestResponseSeat()], 8)
    fixed = hist[hist["seat"] == 0]
    assert fixed["price"].tolist() == [1.05] * 8 and all(json.loads(t)["returns"] == "free_30d" for t in fixed["terms"])
    with pytest.raises(ValueError, match="3 seats"):
        run_play(real, [arena.BestResponseSeat()], 1)
    with pytest.raises(ValueError, match="window must be at least 1"):
        run_play(real, [arena.BestResponseSeat() for _ in range(3)], 1, window=0)


def test_hard_buyer_rules_keep_forbidden_offers_out_of_the_market():
    p = load_profile(ROOT / "profiles" / "b2b_packaging_2026.yaml")
    m = arena.Market(p, arena.taste_table(p))
    assert m.forbidden.any() and not (m.sellable & m.forbidden).any()
    eq = arena.equilibrium(m)
    assert eq["converged"] and all(not p.policy_fail(o["price"], m.cands.offers[i][1]) for o, i in zip(eq["offers"], eq["state"]))
    bad = int(np.flatnonzero(m.forbidden & m.cands.allowed)[0])
    shares = m.shares([bad, eq["state"][1], eq["state"][2]])
    assert shares[0] == 0.0 and shares[1] > 0                                       # an offer the rules forbid wins nobody
