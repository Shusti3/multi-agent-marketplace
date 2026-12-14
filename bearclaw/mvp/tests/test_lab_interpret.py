"""Step 9 of the lab: interpretability report (eight readings of how a buyer agent decides)."""

import copy

import pandas as pd
import yaml

from bcmvp.lab import challenge, interpret, recovery
from bcmvp.lab.buyers import ScriptedBuyer
from bcmvp.lab.profile import PRICE, load_profile
from bcmvp.lab.run import ROOT, model_specs, run_dict, scripted_agents
from bcmvp.lab.scenario import generate

B2C = ROOT / "profiles" / "b2c_parcel_2026.yaml"
PLAIN = {"sponsored_share": 0.0, "preselected_share": 0.0, "on_request_share": 0.0}


def three_offers(p):
    """One scenario whose three offers are identical except for what a test changes."""
    sc = copy.deepcopy(generate(p, 1, seed=3, presentation=PLAIN)[0])
    for o, rel in zip(sc.offers, (1.00, 1.10, 1.20)):
        o.attrs = {a.name: a.base for a in p.attributes}
        o.price_rel, o.price = rel, round(rel * sc.product["base_price"], 2)
    return sc


def test_margin_of_defeat_is_the_price_gap_when_only_price_differs():
    p = load_profile(B2C)
    sc = three_offers(p)
    a, b, c = sc.offers
    c.attrs["free_returns"] = 1                                   # C: dearest, but with free returns
    coef = {PRICE: -10.0, "free_returns": 3.0, "none": -5.0}
    d = {"scenario_id": sc.scenario_id, "model": "m", "sample": 0, "parse_ok": 1, "choice": a.letter}
    got = interpret.margin_of_defeat(p, [sc], [d], "m", coef)
    rows = got["rows"].set_index("loser")
    assert abs(rows.loc[b.seller, "cut"] - (1 - 1.00 / 1.10)) < 1e-9 and rows.loc[b.seller, "cause"] == "price"
    # C trails by 10*ln(1.2) - 3 < 0: on paper it was better than the winner, so it lost by chance
    assert rows.loc[c.seller, "cut"] == 0.0 and rows.loc[c.seller, "cause"] == "chance"
    assert got["by_chance"] == 0.5 and got["losses"] == 2 and got["no_purchase"] == 0.0
    # the winner had free returns instead: the loser is behind on that field, and the cut is what the field is worth
    d2 = {**d, "choice": c.letter}
    rows = interpret.margin_of_defeat(p, [sc], [d2], "m", {**coef, "free_returns": 30.0})["rows"].set_index("loser")
    assert rows.loc[a.seller, "cause"] == "free_returns" and rows.loc[a.seller, "cut"] > 0.5
    assert bool(rows.loc[a.seller, "below_cost"])                  # no price cut can pay for that: below cost


def test_line_attribution_matches_the_fitted_model_on_scripted_buyers():
    p = load_profile(B2C)
    base = generate(p, 900, seed=5, presentation=PLAIN)
    sc = base + challenge.make_twins(p, base, share=1.0, kinds=["drop_line"])
    ds = recovery.simulate(p, sc, samples=2)
    coef, _ = interpret.fit_model(p, sc, ds, "scripted")
    t = interpret.line_attribution(p, sc, ds, "scripted", coef).set_index("field")
    assert t.loc["free_returns", "read"] and t.loc["free_returns", "observed"] < -0.05
    assert (t["observed"] < 0.02).all() and (t["implied"] < 0).all()            # hiding a benefit never helps
    assert ((t["lo"] - 0.05 <= t["implied"]) & (t["implied"] <= t["hi"] + 0.05)).all()   # observed and implied agree
    assert interpret.line_attribution(p, base, ds, "scripted", coef).empty      # no twins, no reading


def test_say_do_needs_rich_price_twins_and_scores_over_all_calls():
    p = load_profile(B2C)
    plain = generate(p, 200, seed=6, presentation=PLAIN, rich_share=0.0)
    sc = plain + challenge.make_twins(p, plain, share=1.0, kinds=["price_up"])
    assert interpret.say_do(sc, recovery.simulate(p, sc), "scripted").empty     # no stated switch price to score
    rich = generate(p, 600, seed=6, presentation=PLAIN, rich_share=1.0)
    sc = rich + challenge.make_twins(p, rich, share=1.0, kinds=["price_up"])
    t = interpret.say_do(sc, recovery.simulate(p, sc, samples=2), "scripted").set_index("step")
    assert set(t.index) == {"all", 0.05, 0.1, 0.2} and int(t.loc["all", "pairs"]) == 600
    assert t.loc[0.05, "do"] > t.loc[0.2, "do"] and t.loc[0.05, "say"] > t.loc[0.2, "say"]   # a larger rise keeps fewer


def test_talk_vs_weight_flags_talked_up_fields_and_silent_movers():
    p = load_profile(B2C)
    sc = generate(p, 500, seed=7, presentation=PLAIN)
    ds = recovery.simulate(p, sc)
    coef, df = interpret.fit_model(p, sc, ds, "scripted")
    liar = pd.DataFrame([{"model": "scripted", "field": f, "share": s} for f, s in
                         (("price", 0.02), ("price_lock", 0.9), ("free_returns", 0.05), ("delivery_days", 0.03))])
    t = interpret.talk_vs_weight(p, liar, coef, df).set_index("field")
    assert t.loc["price_lock", "label"] == "talked up" and t.loc["price", "label"] == "silent mover"
    assert abs(t["talk"].sum() - 1) < 1e-9 and abs(t["weight"].sum() - 1) < 1e-9 and t["weight"].idxmax() == "price"


def test_loss_split_lines_add_up_to_all_the_possible_profit():
    s = pd.DataFrame({"policy": ["pooled", "belief", "belief_ask", "oracle_type"], "share": [0.80, 0.86, 0.90, 0.97]})
    t = interpret.loss_split(s)
    assert abs(t["share"].sum() - 1) < 1e-12 and list(t["share"].round(2)) == [0.80, 0.06, 0.04, 0.07, 0.03]


def test_dial_separates_sharper_from_different_tastes():
    p = load_profile(B2C)
    sc = generate(p, 1200, seed=8, presentation=PLAIN)
    ds = (recovery.simulate(p, sc, samples=2, model="low") + recovery.simulate(p, sc, samples=2, model="high", agents={"high": ScriptedBuyer(p, noise=0.15)})
          + recovery.simulate(p, sc, samples=2, model="other", agents={"other": ScriptedBuyer(p, scale={"free_returns": 2.5})}))
    steadier = interpret.dial(p, sc, ds, "low", "high", reps=80)
    assert steadier["sharpness"] > 1.15 and not steadier["table"]["differs"].any()          # steadier, same tastes
    f = steadier["facts"].set_index("model")
    assert f.loc["high", "flip_rate"] < f.loc["low", "flip_rate"]
    other = interpret.dial(p, sc, ds, "low", "other", reps=80)["table"].set_index("term")
    assert other.loc["free_returns", "differs"] and other.loc["free_returns", "shift"] > 0.03
    assert not other.drop(index="free_returns")["differs"].any()


def test_scripted_stand_in_models_can_differ_by_config():
    p = load_profile(B2C)
    specs = model_specs([{"name": "a", "provider": "scripted"},
                         {"name": "b", "provider": "scripted", "extra": {"scripted": {"noise": 0.1, "scale": {"ln_price": 0.5}, "switch_bias": 0.1}}}], p)
    agents = scripted_agents(p, specs)
    assert agents["a"].noise == 0.3 and agents["b"].noise == 0.1 and agents["b"].scale == {PRICE: 0.5} and agents["b"].switch_bias == 0.1
    sc = generate(p, 1, seed=1)[0]
    assert agents["b"].weights(sc)[PRICE] == 0.5 * agents["a"].weights(sc)[PRICE]
    assert specs[0].extra != specs[1].extra                        # so the call cache never mixes them up


def test_report_end_to_end_and_missing_inputs_are_named(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "lab_interpret_smoke.yaml").read_text())
    cfg.update({"run": "interp", "n_scenarios": 500})
    rep = interpret.write(run_dict(cfg, out_root=tmp_path))
    md = rep["markdown"]
    assert (tmp_path / "interp" / "interpret.md").read_text() == md and "Scripted buyers only" in md
    for title in ("## 1. What one line", "## 2. Margin of defeat", "## 3. Say-do gap", "## 4. What the agent talks about",
                  "## 5. Where the possible profit goes", "## 6. Does one offer policy", "## 7. Terms that get an offer filtered",
                  "## 8. Reasoning dial"):
        assert title in md
    assert "Not available" not in md and "No screens found" in md
    assert set(rep["models"]) == {"scripted", "scripted-think", "scripted-other"} and len(rep["transfer"]) == 9
    sd = pd.concat(v["say_do"] for v in rep["models"].values()).set_index(["model", "step"])
    assert sd.loc[("scripted-other", "all"), "verdict"] == "says more than it does"       # planted: states limits 10% too high
    assert sd.loc[("scripted", "all"), "verdict"] == "consistent at this sample"
    # a plain run (one model, no twins, no interpret block): the readings that cannot be made say so
    bare = {"run": "bare", "profile": cfg["profile"], "n_scenarios": 200, "seed": 1, "primary": cfg["primary"],
            "models": [{"name": "scripted", "provider": "scripted"}]}
    md = interpret.write(run_dict(bare, out_root=tmp_path))["markdown"]
    assert md.count("Not available") == 5 and "## 2. Margin of defeat" in md
