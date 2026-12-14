"""Estimator check: the Q1 analysis must recover the weights of the scripted agent."""
import asyncio
from pathlib import Path

import pandas as pd

from bcmvp.analysis.clogit import fit
from bcmvp.analyze import q1_prepare
from bcmvp.core.llm import LLMClient, ModelSpec
from bcmvp.design.scenarios import load_world, q1_scenarios
from bcmvp.modules.choice import run_choices
from bcmvp.modules.scripted import SCRIPTED, TRUE_Q1

ROOT = Path(__file__).resolve().parents[1]


def test_q1_recovers_weights(tmp_path):
    scen = []
    for v in ["supplements", "pet_nutrition", "phone_accessories"]:
        scen += q1_scenarios(load_world(ROOT / "worlds" / f"{v}.yaml"), 600, seed=3)
    client = LLMClient(tmp_path / "cache", scripted=SCRIPTED)
    out = tmp_path / "d.jsonl"
    asyncio.run(run_choices(client, scen, [ModelSpec(name="scripted-q1", provider="scripted")], 1, out))
    df, feats = q1_prepare(pd.read_json(out, lines=True))
    feats = [f for f in feats if f != "is_none"]  # NONE never chosen by the scripted agent
    df = df[df["is_none"] == 0]
    r = fit(df, feats)
    for k, v in TRUE_Q1.items():
        assert abs(r["coef"][k] - v) < 3.5 * r["se"][k] + 0.05, (k, r["coef"][k], v, r["se"][k])
