"""Golden test: the legacy behaviour of the lab, pinned before the three building blocks were built.

What is pinned (hashes computed on commit eb4edc9, before any building-block code existed):
  scenarios   every generated scenario and challenge twin, projected on the fields that existed then;
  prompts     the exact messages sent for those scenarios (plain and probe mode);
  decisions   what scripted buyers answer, call by call, projected on the fields that existed then.

New code may ADD fields to offers, scenarios and decision rows. It may not change any legacy field
of a legacy scenario shape. If this test fails, a change altered old behaviour (a moved random
draw, a twin that changed, a parser that reads differently, a reworded prompt). Find the cause and
fix it. Re-pinning a hash is a deviation: it needs a line in docs/DEVIATIONS.md saying why.
"""
import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from bcmvp.core.llm import LLMClient
from bcmvp.lab.profile import load_profile
from bcmvp.lab.run import build_scenarios, model_specs, run_decisions, scripted_agents
from bcmvp.lab.scenario import render

ROOT = Path(__file__).resolve().parents[1]

OFFER_KEYS = ["letter", "seller", "price", "price_rel", "attrs", "sponsored", "preselected", "note", "drop", "claim", "inject"]
SCENARIO_KEYS = ["scenario_id", "profile", "product", "qty", "buyer_type", "intent", "request", "fmt", "meta"]
ROW_KEYS = ["scenario_id", "model", "sample", "calls", "probe", "error", "raw", "choice", "parse_ok", "second",
            "switch_price", "reason", "asked", "counter", "probs", "prob_mass"]
CFG = {"n_scenarios": 240, "seed": 11, "reason_share": 0.15, "rich_share": 0.8, "challenge": {"share": 0.35},
       "models": [{"name": "scripted", "provider": "scripted"}, {"name": "scripted-probe", "provider": "scripted"}]}

GOLDEN = {
    "b2c_parcel_2026": ("e3c09472b9993cab89bf", "63f3f090d91b7232729d", "3909d9c16bb6e48eca7e"),
    "b2c_parcel_2030": ("de698d50a87269591868", "7e727ea6a8b05f03b7b5", "8d018ad5243ecd2c05ae"),
    "b2b_packaging_2026": ("8e002454184ecc163290", "182920d46bf7ad66189c", "603bd1b607964272b25f"),
    "b2b_packaging_2030": ("eb46e520a7e97ffcec2d", "7f185ed91cf57967ff9b", "f87bdf43487bbc00361d"),
}


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:20]


def fingerprint(name: str, cache_dir: Path) -> tuple[str, str, str]:
    profile = load_profile(ROOT / "profiles" / f"{name}.yaml")
    scenarios = build_scenarios(profile, CFG)
    sc_view = [{**{k: getattr(sc, k) for k in SCENARIO_KEYS},
                "offers": [{k: getattr(o, k) for k in OFFER_KEYS} for o in sc.offers]} for sc in scenarios]
    prompts = [[render(profile, sc), render(profile, sc, probe=True)] for sc in scenarios]
    models = model_specs(CFG["models"], profile)

    async def go() -> list[dict]:
        client = LLMClient(cache_dir, scripted=scripted_agents(profile, models))
        try:
            return await run_decisions(client, profile, scenarios, models, 2, probe_models={"scripted-probe"})
        finally:
            await client.aclose()

    rows = sorted(({k: r[k] for k in ROW_KEYS if k in r} for r in asyncio.run(go())),
                  key=lambda r: (r["model"], r["scenario_id"], r["sample"]))
    return _sha(sc_view), _sha(prompts), _sha(rows)


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_legacy_behaviour_is_unchanged(name, tmp_path):
    scenarios, prompts, decisions = fingerprint(name, tmp_path / "cache")
    assert scenarios == GOLDEN[name][0], "generated scenarios or twins changed (seed drift?)"
    assert prompts == GOLDEN[name][1], "prompt bytes of legacy scenarios changed"
    assert decisions == GOLDEN[name][2], "scripted decisions changed (engine, parser or scripted buyer)"
