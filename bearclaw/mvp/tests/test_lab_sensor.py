"""Question 6.1: a model in the sensor's seat of the belief box (`bcmvp/lab/sensor.py`).

Everything here runs on the offline stand-in (`sensor.ScriptedSensor`), which labels with the
keyword sensor. That gives a known answer: a stand-in that drops nothing must score exactly like
the keyword reference row, one that misses signals must score lower, and unreadable replies,
budget refusals and unsafe model entries must be counted or stopped, never read as labels.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from bcmvp.core.llm import LLMResult, ModelSpec
from bcmvp.lab import belief, sensor
from bcmvp.lab.profile import load_profile
from bcmvp.lab.run import ROOT

B2C = "profiles/b2c_parcel_2026.yaml"


def config(tmp_path: Path, models: list[dict], **more) -> dict:
    """A small sensor config with its own fresh cache folder."""
    return {"run": "sensor_test", "profile": B2C, "train": 120, "test": 60, "seed": 80, "hint_noise": 0.4,
            "models": models, "cache_dir": str(tmp_path / "cache"), **more}


def run(tmp_path: Path, models: list[dict], **more) -> tuple[Path, pd.DataFrame, dict]:
    run_dir, table = sensor.run_dict(config(tmp_path, models, **more), out_root=tmp_path / "out")
    return run_dir, table.set_index("sensor"), json.loads((run_dir / "manifest.json").read_text())


EXACT = {"name": "exact", "provider": "scripted"}
MISSES = {"name": "misses", "provider": "scripted", "extra": {"scripted": {"drop": 0.4}}}


def test_exact_stand_in_equals_the_keyword_row_and_a_sensor_that_misses_scores_lower(tmp_path):
    run_dir, t, manifest = run(tmp_path, [EXACT, MISSES])
    exact, ref, misses, floor = t.loc["exact"], t.loc[sensor.KEYWORD], t.loc["misses"], t.loc[sensor.FLOOR]
    for col in sensor.METRICS:
        assert exact[col] == ref[col], col                       # the known answer: identical on every metric
    assert exact["readable"] == 1.0 and exact["agree_keyword"] == 1.0 and exact["labelled"] == exact["unique"]
    assert misses["readable"] == 1.0                              # it answered every request, it only saw less
    assert misses["agree_keyword"] < 0.7 and misses["p_true"] < exact["p_true"] and misses["top_is_true"] < exact["top_is_true"]
    assert floor["p_true"] < misses["p_true"] and floor["top_is_true"] < exact["top_is_true"]
    assert floor["lift_belief"] == 0.0 and floor["share_belief"] == ref["share_pooled"]
    assert exact["top_lo"] <= exact["top_is_true"] <= exact["top_hi"]
    assert list(t["kind"]) == ["model", "model", "reference", "floor"]
    assert manifest["primary"]["module"] == "sensor" and manifest["primary"]["metric"] == "top_is_true"
    assert manifest["primary"]["value"]["exact"][0] == exact["top_is_true"]
    md = (run_dir / "sensor.md").read_text()
    assert "offline stand-in" in md and "assumptions" in md and "reference, not the truth" in md
    assert "40% of the requests do not reveal the buyer type" in md
    assert not (ROOT / "ledger" / "runs.jsonl").exists() or "sensor_test" not in (ROOT / "ledger" / "runs.jsonl").read_text()


def test_one_call_per_model_and_unique_request_and_one_label_line_each(tmp_path):
    cfg = config(tmp_path, [EXACT, MISSES])
    d = sensor.dry(cfg)
    run_dir, t, manifest = run(tmp_path, [EXACT, MISSES])
    unique = int(t.loc["exact", "unique"])
    assert d["unique_requests"] == unique == manifest["n_unique"] and d["calls_at_most"] == 2 * unique
    assert d["input_tokens"] > 0 and d["train"] == 120 and d["test"] == 60
    for name in ("exact", "misses"):
        meter = manifest["meters"][name]
        assert meter["calls"] == unique == d["calls_at_most"] / 2 and meter["cached"] == 0 and meter["errors"] == 0
    lines = [json.loads(x) for x in (run_dir / "labels.jsonl").open()]
    assert len(lines) == 2 * unique and len({(x["model"], x["request"]) for x in lines}) == 2 * unique
    assert all(set(x) == {"model", "request", "acts", "keyword", "raw", "error"} for x in lines)
    assert all(x["acts"] == x["keyword"] for x in lines if x["model"] == "exact")
    assert len([x for x in (run_dir / "calls.jsonl").open()]) == 2 * unique


def test_unreadable_replies_show_up_in_readable_and_count_as_no_signal(tmp_path):
    garbled = {"name": "garbled", "provider": "scripted", "extra": {"scripted": {"garbage": 0.3}}}
    run_dir, t, _ = run(tmp_path, [garbled])
    g, ref = t.loc["garbled"], t.loc[sensor.KEYWORD]
    assert 0.55 < g["readable"] < 0.85 and g["errors"] == 0
    assert g["unreadable"] == g["unique"] - g["labelled"] > 0
    assert g["p_true"] < ref["p_true"]                           # lost labels cost belief on the truth
    lines = [json.loads(x) for x in (run_dir / "labels.jsonl").open()]
    bad = [x for x in lines if x["acts"] is None]
    assert len(bad) == g["unreadable"] and all(x["error"] is None and x["raw"] for x in bad)


def test_a_run_twice_gives_the_same_table(tmp_path):
    run_dir, _, first = run(tmp_path, [EXACT, MISSES])
    before = (run_dir / "sensor.csv").read_text()
    run_dir, _, second = run(tmp_path, [EXACT, MISSES])         # every label now comes from the cache
    assert (run_dir / "sensor.csv").read_text() == before
    assert second["meters"]["exact"]["cached"] == second["meters"]["exact"]["calls"] > 0


def test_the_run_budget_stops_the_labelling_and_the_report_says_so(tmp_path):
    run_dir, t, manifest = run(tmp_path, [EXACT, MISSES], budget={"max_calls": 50})
    assert manifest["stopped"] == "budget" and manifest["budget"]["calls"] == 50 and manifest["budget"]["refused"] > 0
    unique = manifest["n_unique"]
    assert t.loc["exact", "labelled"] + t.loc["misses", "labelled"] == 50
    assert manifest["unlabelled"] == 2 * unique - 50 == manifest["errors"]
    for name in ("exact", "misses"):
        r = t.loc[name]
        assert r["labelled"] + r["errors"] == unique and r["unreadable"] == 0 and r["readable"] < 1.0
    assert "STOPPED BY THE RUN BUDGET" in (run_dir / "sensor.md").read_text()
    lines = [json.loads(x) for x in (run_dir / "labels.jsonl").open()]
    assert sum(str(x["error"] or "").startswith("budget: ") for x in lines) == 2 * unique - 50
    with pytest.raises(ValueError, match="budget: unknown keys"):
        sensor.run_dict(config(tmp_path, [EXACT], budget={"max_usd": 1, "max_tokens": 5}), out_root=tmp_path / "out2")


def test_an_unsafe_live_model_stops_before_any_call(tmp_path, monkeypatch):
    live = {"name": "live", "provider": "openai", "model": "some-model", "base_url_env": "SENSOR_TEST_URL",
            "api_key_env": "SENSOR_TEST_KEY", "price_in": 0.0, "price_out": 0.0, "max_tokens": 200}
    monkeypatch.delenv("SENSOR_TEST_KEY", raising=False)
    with pytest.raises(ValueError, match="unpriced model"):
        sensor.run_dict(config(tmp_path, [live]), out_root=tmp_path / "out")
    with pytest.raises(ValueError, match="SENSOR_TEST_KEY .* is not set"):
        sensor.run_dict(config(tmp_path, [{**live, "price_in": 1.0, "price_out": 4.0}]), out_root=tmp_path / "out")
    assert not (tmp_path / "out").exists() and not (tmp_path / "cache").exists()      # nothing ran, nothing was written


def test_config_mistakes_are_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown keys"):
        sensor.dry(config(tmp_path, [EXACT], n_scenarios=10))
    with pytest.raises(ValueError, match="missing keys"):
        sensor.dry({"run": "x", "profile": B2C, "models": [EXACT]})
    with pytest.raises(ValueError, match="identical calls"):       # the same stand-in under two names: both calls would be paid
        sensor.run_dict(config(tmp_path, [{"name": "a", "provider": "scripted", "model": "m"},
                                          {"name": "b", "provider": "scripted", "model": "m"}]), out_root=tmp_path / "out")
    with pytest.raises(ValueError, match="unknown scripted keys"):
        sensor.run_dict(config(tmp_path, [{"name": "a", "provider": "scripted", "extra": {"scripted": {"noise": 0.1}}}]),
                        out_root=tmp_path / "out")


def test_the_prompt_is_the_llm_sensors_and_a_request_is_never_sent_twice():
    profile = load_profile(ROOT / B2C)
    spec = ModelSpec(name="probe", provider="scripted", concurrency=3)
    wanted = belief.LLMSensor(profile, spec)
    requests = [f"Find me a thing, number {i}. Keep the cost down." for i in range(8)]
    seen, in_flight, most = [], 0, 0

    class Recorder:
        async def complete(self, spec, messages, sample=0, context=None):
            nonlocal in_flight, most
            in_flight += 1
            most = max(most, in_flight)
            await asyncio.sleep(0)
            in_flight -= 1
            seen.append((messages, sample, context))
            reply = {0: '{"acts": ["price", "mood", 7]}', 1: "no json here", 2: '{"acts": "price"}'}.get(len(seen) - 1, '{"acts": []}')
            return LLMResult(reply, 0, 0, 0.0, 0.0, False, error="HTTP 500" if len(seen) == 4 else None)

    out = asyncio.run(sensor.label_requests(Recorder(), profile, spec, requests))
    assert [r["request"] for r in out] == requests and len(seen) == len(requests)
    assert sorted(m[1]["content"] for m, _, _ in seen) == sorted(requests)                 # each request once
    assert all(m == wanted.prompt(m[1]["content"]) and s == 0 and c == {"request": m[1]["content"]} for m, s, c in seen)
    assert most <= 3                                                                      # chunks of the model's concurrency
    by_reply = {r["raw"]: r for r in out}
    assert by_reply['{"acts": ["price", "mood", 7]}']["acts"] == ["price"]                # unknown labels are dropped
    assert by_reply["no json here"]["acts"] is None and by_reply['{"acts": "price"}']["acts"] is None
    assert sum(r["error"] == "HTTP 500" and r["acts"] is None for r in out) == 1


def test_the_smoke_config_is_a_valid_scripted_sensor_config():
    cfg = yaml.safe_load((ROOT / "configs" / "lab_sensor_smoke.yaml").read_text())
    assert all(m["provider"] == "scripted" for m in cfg["models"]) and "budget" not in cfg
    d = sensor.dry(cfg)
    assert d["calls_at_most"] == d["unique_requests"] * len(cfg["models"]) and d["run"] == "lab_sensor_smoke"
