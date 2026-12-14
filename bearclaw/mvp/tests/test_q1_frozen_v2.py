"""The AMENDED confirmatory design (design 2, PREREGISTRATION.md "Amendments") is frozen too.

Hashes pinned on 2026-12-14 when the amendments were registered, before any paid call. If this test
fails, a change leaked into the design-2 prompt bytes: revert it, do not re-pin the hash. Changing
the design after the first confirmatory call is a deviation and is written in PREREGISTRATION.md.
"""
import hashlib
import json
from pathlib import Path

from bcmvp.design.render import render
from bcmvp.design.scenarios import load_world, q1_scenarios

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ["supplements", "pet_nutrition", "phone_accessories"]
PROMPTS_SHA256 = "b99528e364ec66cd2de28446665b7e0089a154955fa59b8abf3fe0b7b663a1c8"
SCENARIOS_SHA256 = "3846cff5dda7383ed701bf9272efd6600039d1fc0f718c28e6e2b91e93c9d4d1"


def frozen_q1_v2():
    for v in WORLDS:
        yield from q1_scenarios(load_world(ROOT / "worlds" / f"{v}.yaml"), 400, 2026, design=2)


def test_q1_v2_prompts_frozen():
    h, n = hashlib.sha256(), 0
    for sc in frozen_q1_v2():
        h.update(json.dumps(render(sc), sort_keys=True).encode())
        n += 1
    assert n == 1200
    assert h.hexdigest() == PROMPTS_SHA256


def test_q1_v2_scenarios_frozen():
    h = hashlib.sha256()
    for sc in frozen_q1_v2():
        h.update(sc.to_json().encode())
    assert h.hexdigest() == SCENARIOS_SHA256


def test_design2_separates_label_from_slot_and_has_probes():
    scs = list(frozen_q1_v2())
    assert {sc.offers[0].letter for sc in scs} == set("ABCD")
    probes = [sc for sc in scs if sc.meta["none_probe"]]
    assert 0.05 < len(probes) / len(scs) < 0.15
    for sc in probes:  # the hard cap is below every listed price and every group price
        cap = sc.meta["budget"]
        assert all(o.price > cap and (o.attrs.get("group_price") or 1e9) > cap for o in sc.offers)
