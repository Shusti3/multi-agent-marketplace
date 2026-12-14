"""The confirmatory Q1 design is pre-registered: its scenarios and prompts must stay byte-identical.

Hashes were computed on commit 636c9b0 (before the q1b / segments / audit / telemetry work). If this
test fails, a change leaked into the Q1 prompt bytes: revert it, do not re-pin the hash.
"""
import hashlib
import json
from pathlib import Path

from bcmvp.design.render import render
from bcmvp.design.scenarios import load_world, q1_scenarios

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ["supplements", "pet_nutrition", "phone_accessories"]
PROMPTS_SHA256 = "4e7318764e0a75f9905e3e09a7a184bd227a31b916fb5af1a51ea6eece0ae646"
SCENARIOS_SHA256 = "8013f432cdfc460323903bbf0d308b5627465c0cc13f0a86192550d9ba1827c8"


def frozen_q1():
    for v in WORLDS:
        yield from q1_scenarios(load_world(ROOT / "worlds" / f"{v}.yaml"), 400, 2026)


def test_q1_prompts_frozen():
    h, n = hashlib.sha256(), 0
    for sc in frozen_q1():
        h.update(json.dumps(render(sc), sort_keys=True).encode())
        n += 1
    assert n == 1200
    assert h.hexdigest() == PROMPTS_SHA256


def test_q1_scenarios_frozen():
    h = hashlib.sha256()
    for sc in frozen_q1():
        h.update(sc.to_json().encode())
    assert h.hexdigest() == SCENARIOS_SHA256
