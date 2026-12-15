"""Boundary test: the lab never edits the locked experiment or the code it shares with it.

Every file that is NOT part of the lab is pinned by its sha256 (tests/test_lab_boundary_manifest.json,
written on commit eb4edc9). The lab may change only:
  bcmvp/lab/, profiles/, configs/, canary/, docs/, tests/test_lab_*, LAB.md, README.md and new
  top-level files that did not exist then.
If this test fails, a file of the locked experiment (or a shared module such as core/llm.py or
modules/choice.py) was edited. Revert the edit; put the change inside bcmvp/lab/ instead.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("test_lab_boundary_manifest.json")
PINNED_DIRS = ["bcmvp", "worlds", "scripts"]
PINNED_FILES = ["PREREGISTRATION.md"]
LAB = "bcmvp/lab/"


def pinned_files() -> dict[str, str]:
    out = {}
    paths = [p for d in PINNED_DIRS for p in sorted((ROOT / d).rglob("*"))] + [ROOT / f for f in PINNED_FILES]
    for p in paths:
        rel = p.relative_to(ROOT).as_posix()
        if p.is_file() and "__pycache__" not in rel and not rel.startswith(LAB):
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted((ROOT / "tests").glob("test_*.py")):          # the locked experiment's own tests
        if not p.name.startswith("test_lab_"):
            out[p.relative_to(ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def test_nothing_outside_the_lab_was_edited():
    want = json.loads(MANIFEST.read_text())
    have = pinned_files()
    changed = sorted(k for k in want if have.get(k) != want[k])
    added = sorted(k for k in have if k not in want)
    assert not changed, f"files outside the lab boundary were edited or removed: {changed}"
    assert not added, f"new files were added outside the lab boundary: {added}"
