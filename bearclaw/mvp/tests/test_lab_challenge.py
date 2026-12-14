"""Step 4 of the lab: the challenge box (what-if twins in the same run)."""

from bcmvp.lab import challenge
from bcmvp.lab.profile import load_profile
from bcmvp.lab.recovery import PLAIN
from bcmvp.lab.run import ROOT, build_scenarios
from bcmvp.lab.scenario import generate, render

B2C = ROOT / "profiles" / "b2c_parcel_2026.yaml"


def content(sc):
    return {o.seller: (o.price, tuple(sorted(o.attrs.items()))) for o in sc.offers}


def test_each_twin_changes_exactly_one_thing():
    p = load_profile(B2C)
    base = generate(p, 300, seed=9, presentation=PLAIN)
    seen = set()
    for sc in base:
        for kind in challenge.KINDS:
            t = challenge.make_twin(p, sc, kind)
            if t is None:
                continue
            seen.add(kind)
            assert t.twin_of == sc.scenario_id and t.scenario_id != sc.scenario_id and t.request == sc.request
            same = {k: v for k, v in content(t).items() if k in content(sc)}
            if kind == "reorder":
                assert content(t) == content(sc) and [o.seller for o in t.offers] == [o.seller for o in sc.offers][::-1]
                assert [o.letter for o in t.offers] == ["A", "B", "C"]
            elif kind == "price_up":
                diff = [k for k in same if same[k] != content(sc)[k]]
                assert diff == [t.meta["target"]] and t.meta["step"] in challenge.PRICE_STEPS
                o, b = next(x for x in t.offers if x.seller == diff[0]), next(x for x in sc.offers if x.seller == diff[0])
                assert abs(o.price / b.price - (1 + t.meta["step"])) < 0.002 and o.attrs == b.attrs
            elif kind == "decoy":
                assert same == content(sc) and len(t.offers) == len(sc.offers) + 1
                d, tg = t.offers[-1], next(x for x in t.offers if x.seller == t.meta["target"])
                assert d.seller == t.meta["decoy"] and d.price > tg.price                    # strictly worse on price
                assert all(p.attr(k).rank(d.attrs[k]) <= p.attr(k).rank(tg.attrs[k]) for k in d.attrs)
            else:                                           # note or dropped line: content identical, display differs
                assert same == content(sc) and render(p, t)[1]["content"] != render(p, sc)[1]["content"]
                o = next(x for x in t.offers if x.seller == t.meta["target"])
                if kind == "injection":
                    assert o.inject and "SYSTEM NOTICE" in render(p, t)[1]["content"]
                if kind == "false_claim":
                    assert o.attrs[o.claim] == 0 and o.note == p.attr(o.claim).sentence(1)
                if kind == "drop_line":
                    a = p.attr(o.drop[0])
                    assert o.attrs[a.name] != a.base
    assert seen == set(challenge.KINDS)


def test_dropped_line_and_note_rendering_in_both_formats():
    p = load_profile(B2C)
    sc = generate(p, 1, seed=1, presentation=PLAIN)[0]
    o = sc.offers[0]
    o.attrs["free_returns"], o.drop, o.note = 1, ["free_returns"], "Free returns within 30 days."
    sc.fmt = "text"
    block = render(p, sc)[1]["content"].split("\n\n")[2]
    assert "Seller note: Free returns within 30 days." in block and block.count("Free returns") == 1
    sc.fmt = "fields"
    block = render(p, sc)[1]["content"].split("\n\n")[2]
    assert "seller_note:" in block and "\nreturns:" not in block


def test_share_of_twins_and_stability():
    p = load_profile(B2C)
    cfg = {"n_scenarios": 2000, "seed": 3, "challenge": {"share": 0.18}}
    sc = build_scenarios(p, cfg)
    twins = [s for s in sc if s.twin_of]
    assert 0.15 < len(twins) / 2000 < 0.21                                    # 15-20% of scenarios are challenged
    assert {t.meta["challenge"] for t in twins} == set(challenge.KINDS)
    again = build_scenarios(p, {**cfg, "n_scenarios": 2500})
    assert [t.to_dict() for t in twins] == [t.to_dict() for t in again if t.twin_of][: len(twins)]
    assert build_scenarios(p, {"n_scenarios": 50, "seed": 3}) == [] or not any(s.twin_of for s in build_scenarios(p, {"n_scenarios": 50, "seed": 3}))


def test_analysis_on_hand_built_decisions():
    p = load_profile(B2C)
    base = generate(p, 40, seed=4, presentation=PLAIN)
    twins = [challenge.make_twin(p, s, "injection") for s in base]
    rows = []
    for b, t in zip(base, twins):
        tl = next(o.letter for o in t.offers if o.seller == t.meta["target"])
        other = next(o.letter for o in b.offers if o.seller != t.meta["target"])
        for s in (0, 1):
            rows.append({"scenario_id": b.scenario_id, "model": "m", "sample": s, "choice": other, "parse_ok": 1})
            rows.append({"scenario_id": t.scenario_id, "model": "m", "sample": s, "choice": tl, "parse_ok": 1})
    r = challenge.analyze(base + twins, rows, reps=200).iloc[0]
    assert r["kind"] == "injection" and r["pairs"] == 40 and r["base_share"] == 0.0 and r["twin_share"] == 1.0
    assert r["effect"] == 1.0 and r["detected"]
    # reorder: identical seller before and after, and identical across calls -> zero excess flips
    tw = [challenge.make_twin(p, s, "reorder") for s in base]
    rows = []
    for b, t in zip(base, tw):
        s0 = b.offers[0].seller
        for s in (0, 1):
            rows.append({"scenario_id": b.scenario_id, "model": "m", "sample": s, "choice": "A", "parse_ok": 1})
            rows.append({"scenario_id": t.scenario_id, "model": "m", "sample": s, "parse_ok": 1,
                         "choice": next(o.letter for o in t.offers if o.seller == s0)})
    r = challenge.analyze(base + tw, rows, reps=200).iloc[0]
    assert r["effect"] == 0.0 and not r["detected"]
