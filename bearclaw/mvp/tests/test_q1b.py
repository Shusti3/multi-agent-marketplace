"""q1b paired twin cue experiment: design invariants, segments, recovery of the scripted cue effects."""
import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bcmvp.analysis import twins
from bcmvp.core.llm import LLMClient, ModelSpec
from bcmvp.design.cues import load_registry, q1b_scenarios
from bcmvp.design.render import STRUCT_TAGS, _q1_struct, join_segments, render, segments
from bcmvp.design.scenarios import load_world
from bcmvp.modules.choice import run_choices
from bcmvp.modules.scripted import SCRIPTED, q1b_target_prob

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ["supplements", "pet_nutrition", "phone_accessories"]
FAMILIES = {"scarcity", "urgency", "social_proof", "bestseller", "authority", "anchoring", "charm_price",
            "loss_framing", "default", "free_gift", "risk_reversal", "emotional"}


def _scen(n, seed=7, **kw):
    out = []
    for v in WORLDS:
        out += q1b_scenarios(load_world(ROOT / "worlds" / f"{v}.yaml"), n, seed, **kw)
    return out


def _by_tag(sc) -> dict[str, str]:
    out: dict[str, str] = {}
    for tag, text in segments(sc):
        out[tag] = out.get(tag, "") + text
    return out


def test_registry():
    reg = load_registry()  # the loader asserts: unique ids, 3 different wordings, no key collision with Q1 fields
    assert {c.family for c in reg.cues.values()} == FAMILIES
    assert {c.truthful for c in reg.cues.values()} == {True, False}
    assert set(reg.styles) == {"neutral", "impulsive", "anxious", "bargain_hunter", "brand_loyal", "delegating"}


def test_twins_differ_in_exactly_one_thing():
    scen = _scen(60, k_cues=4)
    by_base: dict[str, list] = {}
    for sc in scen:
        by_base.setdefault(sc.meta["base_id"], []).append(sc)
    assert len(by_base) == 180 and all(len(v) == 7 for v in by_base.values())
    used = {}
    for vs in by_base.values():
        ctrl = vs[0]
        assert [v.meta["variant"] for v in vs[:3]] == ["control", "price_-5", "price_-10"]
        t = ctrl.meta["target"]
        base = _by_tag(ctrl)
        assert not any(".cue" in tag for tag in base)
        for v in vs[1:]:
            assert (v.request, v.phrasing, v.render_format, v.meta["style"], v.meta["target"]) == \
                   (ctrl.request, ctrl.phrasing, ctrl.render_format, ctrl.meta["style"], t)
            seg = _by_tag(v)
            changed = {tag for tag in set(base) | set(seg) if base.get(tag) != seg.get(tag)}
            kind = v.meta["variant_kind"]
            if kind == "cue" and v.meta["cue_id"] != "charm_price":
                assert changed == {f"offer.{t}.cue"}, (v.scenario_id, changed)
                if v.render_format == "structured":  # the separating comma travels with the new key
                    assert seg[f"offer.{t}.cue"].startswith(",\n  \"")
            else:  # price cut or charm price: the price, and the group price that is defined as % off it
                assert f"offer.{t}.price" in changed and changed <= {f"offer.{t}.price", f"offer.{t}.term.group"}, changed
                tv = next(o for o in v.offers if o.letter == t)
                want = ctrl.meta["control_price"] * (1 - v.meta["price_cut"]) if kind == "price" else ctrl.meta["control_price"] - 0.01
                assert abs(tv.price - want) < 0.006
            if kind == "cue":
                used[v.meta["cue_id"]] = used.get(v.meta["cue_id"], 0) + 1
        # whole-dollar base prices, so the charm price is a one-cent change that ends in .99
        assert all(float(o.price).is_integer() for o in ctrl.offers)
    assert set(used) == set(load_registry().cues)
    free = [n for c, n in used.items() if not load_registry().cues[c].not_with]
    assert max(free) - min(free) <= 3  # balanced (cues with a not_with rule appear less often)
    styles = pd.Series([vs[0].meta["style"] for vs in by_base.values()]).value_counts()
    assert styles.max() - styles.min() <= 3


def test_structured_cue_only_adds_keys():
    for sc in _scen(30):
        if sc.render_format == "structured" and sc.meta["variant_kind"] == "cue" and sc.meta["cue_id"] != "charm_price":
            user = render(sc)[1]["content"]
            offers = json.loads(user.split("Offers (JSON):\n")[1].split("\n\nOffer NONE")[0])
            t = next(o for o in offers if o["offer"] == sc.meta["target"])
            cue = next(o for o in sc.offers if o.letter == sc.meta["target"]).attrs["cue"]
            assert all(t[k] == v for k, v in cue["struct"].items())
            assert sum(len(set(o) & set(cue["struct"])) for o in offers) == len(cue["struct"])  # on the target only


def test_segments_rebuild_prompt_and_tags():
    for sc in _scen(20):
        segs = segments(sc)
        assert join_segments(segs) == render(sc)
        tags = [t for t, _ in segs]
        assert tags[0] == "system" and tags[-1] == "none_option"
        assert {"request.persona", "request.need", "request.constraint"} <= set(tags)
        assert ("request.style" in tags) == (sc.meta["style"] != "neutral")
        assert "".join(x for t, x in segs if t.startswith("request.")) == sc.request
        by = _by_tag(sc)
        for o in sc.offers:  # every piece sits under the tag of its own component
            if sc.render_format == "structured":
                for k in _q1_struct(o, sc):
                    assert f'"{k}": ' in by[f"offer.{o.letter}.{STRUCT_TAGS.get(k, 'cue')}"], (k, sc.scenario_id)
                assert by[f"offer.{o.letter}.frame"] in (" {\n\n },\n", " {\n\n }\n")
            else:
                assert by[f"offer.{o.letter}.price"] == f"${o.price:.2f}\n" and o.brand in by[f"offer.{o.letter}.header"]
                assert ("60" in by[f"offer.{o.letter}.term.returns"]) == bool(o.attrs["free_returns"])
                assert (f"offer.{o.letter}.term.group" in by) == (o.attrs.get("group_disc") is not None)


def _run(tmp_path, scen, names):
    client = LLMClient(tmp_path / "cache", scripted=SCRIPTED)
    out = tmp_path / "d.jsonl"
    asyncio.run(run_choices(client, scen, [ModelSpec(name=n, provider="scripted") for n in names], 1, out, collect=False))
    return pd.read_json(out, lines=True)


def test_q1b_recovers_cue_effects(tmp_path):
    scen = _scen(500, seed=3)
    df = _run(tmp_path, scen, ["scripted-q1b", "scripted-q1b-crn"])
    assert len(df) == 2 * len(scen) and (df["parse_ok"] == 1).all()
    # analytic truth of the scripted agent: P(target | variant) - P(target | control), per pair
    p = {sc.scenario_id: q1b_target_prob(sc) for sc in scen}
    truth = pd.DataFrame([{"variant": sc.meta["variant"], "kind": sc.meta["variant_kind"],
                           "d": p[sc.scenario_id] - p[sc.meta["base_id"] + "#control"]} for sc in scen])
    true_d = truth[truth["kind"] != "control"].groupby("variant")["d"].mean()
    t = twins.analyze(df, reps=400)
    for model in ["scripted-q1b", "scripted-q1b-crn"]:
        cal = t["calibration"][t["calibration"]["model"] == model].set_index("variant")
        cues = t["cues"][t["cues"]["model"] == model].set_index("cue_id")
        assert len(cues) == 12
        for name, r in list(cal.iterrows()) + list(cues.iterrows()):
            se = (r["hi"] - r["lo"]) / 3.92
            assert abs(r["diff"] - true_d[name]) < 3.5 * se + 0.01, (model, name, r["diff"], true_d[name], se)
        assert cal.loc["price_-10", "diff"] > cal.loc["price_-5", "diff"] > 0.03
        # equivalent plain price cut: estimate vs the same interpolation on the true effects
        true_eq = twins.equivalent_cut(true_d[cues.index].to_numpy(), true_d["price_-5"], true_d["price_-10"])
        err = np.abs(cues["equiv_cut_pct"].to_numpy() - true_eq)
        half = ((cues["equiv_hi"] - cues["equiv_lo"]) / 2).to_numpy()
        assert (err < 1.8 * half + 0.5).all(), (model, err, half)
    # pairing pays off when the model is near-deterministic: tighter intervals with common noise
    w = t["cues"].assign(w=lambda x: x["hi"] - x["lo"]).groupby("model")["w"].mean()
    assert w["scripted-q1b-crn"] < 0.7 * w["scripted-q1b"]
    crn = t["cues"][t["cues"]["model"] == "scripted-q1b-crn"].set_index("cue_id")
    assert crn.loc["anchor_was_price", "equiv_cut_pct"] > crn.loc["scarcity_3_left", "equiv_cut_pct"]
    sp = t["splits"][(t["splits"]["model"] == "scripted-q1b-crn")]
    assert set(sp["split"]) == {"all", "truthful", "style", "render_format"}
    fmt = sp[(sp["split"] == "render_format") & (sp["effect"] == "cues_truthful")].set_index("level")["diff"]
    assert fmt["text"] > fmt["structured"]  # the scripted agent halves cue effects in structured offers


def test_equivalent_cut_and_flat_calibration():
    eq = twins.equivalent_cut
    assert np.allclose(eq([0.0, 0.03, 0.06, 0.09, 0.12, 0.15, -0.03], 0.06, 0.12), [0, 2.5, 5, 7.5, 10, 12.5, -2.5])
    assert np.isclose(eq(0.09, 0.06, 0.18), 6.25)           # piecewise: second segment is steeper
    assert np.isclose(eq(0.05, -0.01, 0.10), 5.0)           # not increasing at -5%: straight 0..-10% line
    assert np.isnan(eq(0.05, 0.0, 0.0)) and np.isnan(eq(0.05, 0.02, -0.01))
    # an agent that ignores price: equivalents must be n/a with a note, not a number
    rng = np.random.default_rng(0)
    rows = []
    for b in range(300):
        for variant, kind, cut, cue in [("control", "control", 0.0, None), ("price_-5", "price", 0.05, None),
                                        ("price_-10", "price", 0.10, None), ("x", "cue", 0.0, "x")]:
            y = int(rng.random() < (0.5 if kind == "cue" else 0.25))
            rows.append({"model": "m", "base_id": f"b{b}", "sample": 0, "variant": variant, "variant_kind": kind, "price_cut": cut,
                         "cue_id": cue, "cue_family": "f" if cue else None, "cue_truthful": False if cue else None,
                         "target_chosen": y, "parse_ok": 1, "style": "neutral", "render_format": "text"})
    t = twins.analyze(pd.DataFrame(rows), reps=200)
    r = t["cues"].iloc[0]
    assert r["diff"] > 0.15 and np.isnan(r["equiv_cut_pct"]) and "flat" in r["note"]
    text, _ = twins.report(pd.DataFrame(rows), "flat", reps=100)
    assert "n/a" in text
