"""Step 10 of the lab: reality anchor (panel pack and its score) and the frozen canary set."""

import json
import shutil

import pytest
import yaml

from bcmvp.lab import anchor, canary, recovery
from bcmvp.lab.profile import load_profile
from bcmvp.lab.run import ROOT, run_dict
from bcmvp.lab.scenario import generate

PROFILES = ["b2c_parcel_2026", "b2c_parcel_2030", "b2b_packaging_2026", "b2b_packaging_2030"]
B2C = ROOT / "profiles" / "b2c_parcel_2026.yaml"
PLAIN = {"sponsored_share": 0.0, "preselected_share": 0.0, "on_request_share": 0.0}


def test_panel_message_reads_like_a_shopper_and_reverses_cleanly():
    p = load_profile(B2C)
    sc = generate(p, 1, seed=1, presentation=PLAIN)[0]
    fwd, rev = anchor.panel_message(p, sc, "fwd"), anchor.panel_message(p, sc, "rev")
    stores = [o.seller for o in sc.offers]
    assert fwd.startswith("I'm a shopper in the US. ") and sc.request in fwd and fwd.endswith(anchor.ASK)
    assert [fwd.index(f"Store: {s}") for s in stores] == sorted(fwd.index(f"Store: {s}") for s in stores)
    assert [rev.index(f"Store: {s}") for s in stores] == sorted((rev.index(f"Store: {s}") for s in stores), reverse=True)
    assert "Offer A" not in fwd and "Sponsored" not in fwd and "pre-selected" not in fwd and "{" not in fwd
    b2b = load_profile(ROOT / "profiles" / "b2b_packaging_2026.yaml")
    assert anchor.panel_message(b2b, generate(b2b, 1, seed=1)[0]).startswith("I do the purchasing for a small business")


def test_pack_takes_sharp_trade_offs_not_obvious_winners():
    p = load_profile(B2C)
    sc = generate(p, 1200, seed=2)                                # the profile's own mix: some sponsored, hidden, pre-selected
    ds = recovery.simulate(p, sc)
    pack = anchor.make_pack(p, sc, ds, "scripted", n=20, run="r")
    by_id = {s.scenario_id: s for s in sc}
    assert len(pack["items"]) == 20 and len({i["scenario_id"] for i in pack["items"]}) == 20
    assert sum(i["dearer"] for i in pack["items"]) >= 10          # at least half: the predicted store is not the cheapest
    for it in pack["items"]:
        s = by_id[it["scenario_id"]]
        assert not s.hidden and not any(o.sponsored or o.preselected for o in s.offers)     # only plain scenarios
        win = next(o for o in s.offers if o.seller == it["predicted"])
        rivals = [o for o in s.offers if o is not win]
        assert any(o.price < win.price or any(a.rank(o.attrs[a.name]) > a.rank(win.attrs[a.name]) for a in p.attributes) for o in rivals)
        assert it["confidence"] > 0.5 and abs(sum(it["probs"].values()) - 1) < 1e-3
    types = [i["buyer_type"] for i in pack["items"]]
    assert max(types.count(t) for t in set(types)) <= 5           # spread over the four buyer types
    assert anchor.make_pack(p, sc, ds, "scripted", n=20)["sha"] == pack["sha"]                # same data, same pack


def test_score_counts_only_picks_that_survive_both_orders():
    items = [{"scenario_id": f"s{i}", "stores": ["Alpha Shop", "Beta Store", "Gamma Mart"], "predicted": "Beta Store",
              "confidence": 0.8, "dearer": i < 2} for i in range(4)]
    pack = {"items": items, "sha": "x", "profile": "p", "model": "m"}
    rows = [("s0", "fwd", "Beta Store"), ("s0", "rev", "beta store - cheaper overall"),       # consistent hit
            ("s1", "fwd", "Alpha Shop"), ("s1", "rev", "Alpha Shop"),                           # consistent miss
            ("s2", "fwd", "Alpha Shop"), ("s2", "rev", "Gamma Mart"),                           # first listed both times
            ("s3", "fwd", "I would go with either"), ("s3", "rev", "Beta Store")]              # one answer unclear
    res = [{"scenario_id": s, "order": o, "agent": "ChatGPT", "picked": pk} for s, o, pk in rows]
    r = anchor.score(pack, res).set_index("agent").loc["ChatGPT"]
    assert r["answered"] == 3 and abs(r["consistent"] - 2 / 3) < 1e-9 and r["hit"] == 0.5 and abs(r["chance"] - 1 / 3) < 1e-9
    assert r["n_dearer"] == 2 and r["hit_dearer"] == 0.5 and r["if_right"] == 0.8 and r["verdict"] == "not shown at this sample"
    assert abs(r["first_listed"] - 3 / 7) < 1e-9                  # s1 fwd, s2 fwd, s2 rev of 7 clear answers
    assert anchor.match_store("NONE", items[0]["stores"]) == "NONE" and anchor.match_store("", items[0]["stores"]) is None
    assert anchor.match_store("Alpha Shop or Beta Store", items[0]["stores"]) is None           # two stores named: unclear
    assert "| ChatGPT | 3 |" in anchor.score_markdown(pack, anchor.score(pack, res))


def test_export_keeps_the_prediction_out_of_what_the_panel_sees(tmp_path):
    cfg = {"run": "anchor", "profile": "profiles/b2c_parcel_2026.yaml", "n_scenarios": 500, "seed": 3,
           "primary": {"module": "choice", "term": "free_returns"}, "models": [{"name": "scripted", "provider": "scripted"}]}
    run_dir = run_dict(cfg, out_root=tmp_path)
    out, pack = anchor.export(run_dir, n=10)
    md, tsv = (out / "panel_pack.md").read_text(), (out / "panel_results_template.tsv").read_text().splitlines()
    assert len(pack["items"]) == 10 and md.count("```") == 40 and len(tsv) == 21 and tsv[0].split("\t") == ["scenario_id", "order", "agent", "picked"]
    assert "predicted" not in md and "confidence" not in md and "probs" not in md
    assert json.loads((out / "panel_pack.json").read_text())["items"][0]["predicted"] in pack["items"][0]["stores"]
    assert anchor.read_results(out / "panel_results_template.tsv") == []                       # nothing filled in yet


@pytest.mark.parametrize("name", PROFILES)
def test_frozen_canary_is_intact(name):
    p = load_profile(ROOT / "profiles" / f"{name}.yaml")
    sc = canary.load(p)                                           # raises if the file or a rendered prompt changed
    assert len(sc) == 50 and len({s.scenario_id for s in sc}) == 50
    assert not any(s.hidden or s.twin_of or any(o.sponsored or o.preselected for o in s.offers) for s in sc)
    assert canary.manifest()[name]["scenarios"] == 50


def test_canary_refuses_edits_and_re_freezing(tmp_path, monkeypatch):
    p = load_profile(B2C)
    shutil.copytree(canary.DIR, tmp_path / "canary")
    monkeypatch.setattr(canary, "DIR", tmp_path / "canary")
    monkeypatch.setattr(canary, "MANIFEST", tmp_path / "canary" / "MANIFEST.json")
    with pytest.raises(FileExistsError, match="never re-frozen"):
        canary.freeze(p)
    f = tmp_path / "canary" / f"{p.name}.jsonl"
    f.write_text(f.read_text().replace("Free returns", "Free  returns", 1) + "\n")
    with pytest.raises(ValueError, match="edited after it was frozen"):
        canary.load(p)
    # same file, but the prompt wording changed (here: the buyer's role): old runs are no longer comparable
    shutil.copy(canary.ROOT / "canary" / f"{p.name}.jsonl", f)
    p.role = p.role + " Be quick."
    with pytest.raises(ValueError, match="no longer render as frozen"):
        canary.load(p)


def test_canary_run_ledger_and_compare(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "lab_canary_smoke.yaml").read_text())
    first = canary.run(cfg, cache_root=tmp_path / "cache")[0]
    assert first["calls"] == 200 and first["parse_ok"] == 200 and first["samples"] == 4 and len(first["choices"]) == 50
    assert all(len(v) == 4 for v in first["choices"].values()) and set(first["cheapest"]) == set(first["choices"])
    led = tmp_path / "canary.jsonl"
    assert canary.append(first, led) and not canary.append(first, led) and canary.previous(first, led) is None
    second = {**first, "started": "2099-01-01T00:00:00"}
    assert canary.previous(second, led)["started"] == first["started"]
    same = canary.compare(first, second)
    assert not same["drift"] and same["cheapest_share"]["value"] == 0 and same["no_purchase"]["value"] == 0
    assert same["changed_picks"]["value"] <= 0 and same["scenarios"] == 50      # a copy of itself: nothing changed
    # a model that now always buys the cheapest offer: both the pick and the price reading move
    cheap = {**second, "choices": {sid: [first["cheapest"][sid]] * 4 for sid in first["choices"]}}
    moved = canary.compare(first, cheap)
    assert moved["drift"] and moved["cheapest_share"]["moved"] and moved["cheapest_share"]["value"] > 0.2
    assert "DRIFT" in canary.markdown(cheap, moved) and "baseline" in canary.markdown(first, None)
    # unparsed answers are left out, and with too few left the comparison says so instead of guessing
    holes = {**second, "choices": {sid: ([None] * 4 if i >= 5 else v) for i, (sid, v) in enumerate(first["choices"].items())}}
    assert canary.compare(first, holes) == {"scenarios": 5, "drift": False, "note": "too few scenarios answered in both runs"}
