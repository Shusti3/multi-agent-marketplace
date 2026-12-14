"""Step 2 of the lab: more information per call (second choice, switch price, probabilities, reasons)."""

import asyncio
import math

import yaml

from bcmvp.core.llm import LLMClient, ModelSpec
from bcmvp.lab import estimate, report
from bcmvp.lab.profile import load_profile
from bcmvp.lab.run import ROOT, parse_decision, probe_probs, run_config
from bcmvp.lab.scenario import generate, render

B2C = ROOT / "profiles" / "b2c_parcel_2026.yaml"


def test_three_reply_formats_and_reason_share():
    p = load_profile(B2C)
    sc = generate(p, 2000, seed=5, reason_share=0.15, rich_share=0.8)
    rich = [s for s in sc if s.meta["rich"]]
    assert 0.76 < len(rich) / len(sc) < 0.84
    assert 0.12 < sum(s.meta["ask_reason"] for s in rich) / len(rich) < 0.18        # 15% of calls carry a reason
    assert not any(s.meta["ask_reason"] for s in sc if not s.meta["rich"])
    with_reason = next(s for s in rich if s.meta["ask_reason"])
    plain = next(s for s in sc if not s.meta["rich"])
    assert '"second"' in render(p, with_reason)[0]["content"] and '"reason"' in render(p, with_reason)[0]["content"]
    assert '"second"' not in render(p, plain)[0]["content"]
    assert "exactly one character" in render(p, plain, probe=True)[0]["content"]


def test_parse_keeps_a_valid_choice_when_optional_fields_are_sloppy():
    p = load_profile(B2C)
    sc = generate(p, 1, seed=1)[0]
    d = parse_decision(sc, '{"choice": "Offer B", "second": "B", "switch_price": "$41.20"}')
    assert d == {"choice": "B", "parse_ok": 1, "second": None, "switch_price": 41.2}
    d = parse_decision(sc, '{"choice": "NONE", "second": "A", "switch_price": 30}')
    assert d["choice"] == "NONE" and d["second"] == "A" and d["switch_price"] is None
    assert parse_decision(sc, "I would go with the first one")["parse_ok"] == 0


def test_probe_probabilities_from_token_logprobs():
    p = load_profile(B2C)
    sc = generate(p, 1, seed=1)[0]
    top = [[" A", math.log(0.6)], ["B", math.log(0.2)], ["a", math.log(0.1)], ["N", math.log(0.05)], ["The", math.log(0.05)]]
    pp = probe_probs(sc, "A", top)
    assert abs(pp["prob_mass"] - 0.95) < 1e-9
    assert abs(pp["probs"]["A"] - 0.7 / 0.95) < 1e-9 and abs(pp["probs"]["NONE"] - 0.05 / 0.95) < 1e-9
    assert pp["probs"]["C"] == 0.0
    assert probe_probs(sc, "A", [["The", -0.1]]) is None and probe_probs(sc, "A", None) is None


def test_client_returns_first_token_logprobs_only_when_asked(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    data = {"choices": [{"message": {"content": "B"}, "logprobs": {"content": [{"token": "B", "logprob": -0.1,
            "top_logprobs": [{"token": "B", "logprob": -0.1}, {"token": "A", "logprob": -2.4}]}]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1}}
    sent = {}

    async def fake_post(self, url, headers, body):
        sent.update(body)
        return data

    monkeypatch.setattr(LLMClient, "_post", fake_post)

    async def go(extra):
        client = LLMClient(tmp_path / extra.get("tag", "c"))
        try:
            return await client.complete(ModelSpec(name="m", provider="openai", model="x", extra=extra), [{"role": "user", "content": "q"}])
        finally:
            await client.aclose()

    r = asyncio.run(go({"logprobs": True, "top_logprobs": 5}))
    assert r.logprobs == [["B", -0.1], ["A", -2.4]] and sent["logprobs"] is True and sent["top_logprobs"] == 5
    r2 = asyncio.run(go({}))
    assert r2.logprobs is None and r2.text == "B"


def test_second_choice_rows_exclude_the_first_choice():
    p = load_profile(B2C)
    sc = generate(p, 2, seed=1)
    decisions = [{"scenario_id": sc[0].scenario_id, "model": "m", "sample": 0, "choice": "B", "second": "NONE", "parse_ok": 1},
                 {"scenario_id": sc[1].scenario_id, "model": "m", "sample": 0, "choice": "NONE", "second": "A", "parse_ok": 1}]
    df = estimate.long_rows(p, sc, decisions, depth=2)
    s2 = df[df["stage"] == 2]
    assert set(s2["scenario_id"]) == {sc[0].scenario_id}                 # no second stage after "buy nothing"
    assert set(s2["alt"]) == {"A", "C", "NONE"} and s2[s2["chosen"] == 1]["alt"].tolist() == ["NONE"]
    assert df[df["stage"] == 1].groupby("decision_id")["chosen"].sum().eq(1).all()


def test_smoke_run_writes_a_full_report(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "lab_smoke_b2c.yaml").read_text())
    cfg.update({"run": "t", "n_scenarios": 500})
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    run_dir = run_config(tmp_path / "cfg.yaml", out_root=tmp_path)
    rep = report.write(run_dir, reps=30)
    md = (run_dir / "report.md").read_text()
    for part in ("Primary metric", "A/A check", "Probe mode", "Price equivalent by buyer type", "Reason audit",
                 "Stated switch price", "Scripted buyers only"):
        assert part in md, part
    assert set(rep["models"]) == {"scripted", "scripted-probe"}
    assert rep["models"]["scripted"]["depth"] == 1          # pooled over buyer types: second choices are not pooled
