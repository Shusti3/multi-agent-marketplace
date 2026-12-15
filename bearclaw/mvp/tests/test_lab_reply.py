"""A model that writes its reasoning INSIDE the reply (lab/reply.py), the way openai.gpt-oss-120b
does on Bedrock: `<reasoning>...</reasoning>` and then the answer.

The golden part: every lab command that calls a model is run twice with scripted stand-ins, once
plain and once with every reply wrapped in a hostile reasoning block (it names every offer letter,
drafts a JSON answer with the wrong choice, and starts with a letter that probe mode would read).
Both runs must give the same decisions, number for number, and the plain decisions are the ones
tests/test_lab_golden.py pins. So the reasoning text can never be read as a choice, a price or a
label, and it is never sent back to the model as its own earlier turn.

Scripted stand-ins only: this proves the reading of replies, nothing about a real model.
"""
import asyncio
import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from bcmvp.core.llm import LLMClient
from bcmvp.lab import arena, canary, reply, run, seller, sensor, transcripts
from bcmvp.lab.profile import load_profile
from bcmvp.lab.run import build_scenarios, model_specs, parse_decision, run_decisions, scripted_agents
from bcmvp.lab.scenario import render

from test_lab_golden import CFG, GOLDEN, ROW_KEYS, _sha

ROOT = Path(__file__).resolve().parents[1]
TRAP = ('<reasoning>A is the cheapest offer, B ships sooner, C has free returns, N would be buying nothing. '
        'The user wants JSON. Draft: {"choice": "A", "second": "B", "switch_price": 1, "price": 0.01, "acts": ["price"]} '
        'Hmm, {"choice": "NONE"} is also possible. Let me decide.</reasoning>\n\n')


# ---- the cut itself -----------------------------------------------------------------------------------

@pytest.mark.parametrize("text, thought, said", [
    ('<reasoning>A or C</reasoning>{"choice": "C"}', "A or C", '{"choice": "C"}'),
    ('\n  <REASONING>a</Reasoning>\n\n{"choice": "C"}\n', "a", '{"choice": "C"}'),
    ('<think>one</think><reasoning>two</reasoning> B', "one\n\ntwo", "B"),
    ('<reasoning></reasoning>B', "", "B"),
    ('<reasoning>the cap hit here, choice A {"choice": "A"}', 'the cap hit here, choice A {"choice": "A"}', ""),
    ('{"choice": "A"}', "", '{"choice": "A"}'),
    ('  {"choice": "A"} ', "", '  {"choice": "A"} '),                          # nothing cut: returned exactly as it came
    ('{"choice": "A", "reason": "<reasoning>x</reasoning>"}', "", '{"choice": "A", "reason": "<reasoning>x</reasoning>"}'),
    ("I pick B. <reasoning>later tag</reasoning>", "", "I pick B. <reasoning>later tag</reasoning>"),
    ("", "", ""),
    (None, "", ""),
])
def test_split_cuts_only_leading_blocks(text, thought, said):
    assert reply.split(text) == (thought, said)
    assert reply.answer(text) == said


def test_a_reply_that_is_only_reasoning_is_unreadable_never_a_choice():
    """The output cap hit inside the reasoning: there is no answer. The reasoning names offers and
    even drafts a JSON choice; none of it may be read."""
    profile = load_profile(ROOT / "profiles" / "b2c_parcel_2026.yaml")
    sc = build_scenarios(profile, {"n_scenarios": 3, "seed": 1})[0]
    cut_off = '<reasoning>Offer A is cheapest. Draft {"choice": "A"}. I pick A'
    assert parse_decision(sc, cut_off, profile)["parse_ok"]            # the trap: without the cut this WOULD be read as A
    row = parse_decision(sc, reply.answer(cut_off), profile)
    assert not row["parse_ok"] and row["choice"] is None


def test_answer_only_leaves_everything_but_the_text_untouched():
    @dataclasses.dataclass
    class Res:
        text: str
        usd: float = 0.5
        tokens_out: int = 77
        error: str | None = None

    class Client:
        meters = {"m": 1}

        def __init__(self, text):
            self.text = text

        async def complete(self, spec, messages, sample=0, context=None):
            return Res(self.text)

    got = asyncio.run(reply.AnswerOnly(Client(TRAP + '{"choice": "C"}')).complete(None, []))
    assert (got.text, got.usd, got.tokens_out, got.error) == ('{"choice": "C"}', 0.5, 77, None)
    same = Res('{"choice": "C"}')

    class Fixed(Client):
        async def complete(self, spec, messages, sample=0, context=None):
            return same

    assert asyncio.run(reply.AnswerOnly(Fixed("")).complete(None, [])) is same     # no block: the very same result object
    assert reply.AnswerOnly(Client("")).meters == {"m": 1}                          # other attributes pass through


# ---- golden: the pinned legacy decisions, from a model that reasons inside its reply --------------------

def test_golden_decisions_are_unchanged_when_every_reply_starts_with_reasoning(monkeypatch, tmp_path):
    """Same scenarios, models and projection as tests/test_lab_golden.py; the decisions hash must be
    the pinned one although every reply (plain and probe mode) starts with the trap block."""
    _wrap(monkeypatch)
    name = "b2c_parcel_2026"
    profile = load_profile(ROOT / "profiles" / f"{name}.yaml")
    scenarios = build_scenarios(profile, CFG)
    models = model_specs(CFG["models"], profile)

    async def go(wrap):
        client = LLMClient(tmp_path / ("a" if wrap else "b"), scripted=scripted_agents(profile, models))
        try:
            return await run_decisions(reply.AnswerOnly(client) if wrap else client, profile, scenarios, models, 2,
                                       probe_models={"scripted-probe"})
        finally:
            await client.aclose()

    def view(rows):
        return sorted(({k: r[k] for k in ROW_KEYS if k in r} for r in rows), key=lambda r: (r["model"], r["scenario_id"], r["sample"]))

    assert _sha(view(asyncio.run(go(True)))) == GOLDEN[name][2]
    bare = view(asyncio.run(go(False)))                                 # the same replies WITHOUT the cut are read differently:
    assert _sha(bare) != GOLDEN[name][2]                                # so this test would catch a missing cut
    assert all("<reasoning>" in r["raw"] for r in bare)


def _rows(run_dir):
    drop = {"latency_s", "tokens_in", "tokens_out", "usd", "cached"}
    return [{k: v for k, v in json.loads(line).items() if k not in drop} for line in (Path(run_dir) / "decisions.jsonl").open()]


def test_run_command_with_dialogue_reads_and_resends_the_answer_only(monkeypatch, tmp_path):
    """The wired path (`run.run_dict`) on the dialogue smoke config: decisions equal the plain run,
    no assistant turn that was sent back carries reasoning, the recorder keeps the full reply and
    the transcript shows the reasoning as its own turn."""
    cfg = yaml.safe_load((ROOT / "configs" / "lab_dialogue_b2c_smoke.yaml").read_text())
    cfg.update(n_scenarios=60, cache_dir=str(tmp_path / "cache_plain"))
    plain = _rows(run.run_dict(dict(cfg, run="plain"), out_root=tmp_path))
    assert any(r["calls"] > 1 for r in plain), "the smoke config must produce multi-turn decisions"

    _wrap(monkeypatch)
    run_dir = run.run_dict(dict(cfg, run="wrapped", cache_dir=str(tmp_path / "cache_wrapped")), out_root=tmp_path)
    assert _rows(run_dir) == plain
    recs = [json.loads(line) for line in (Path(run_dir) / "dialogues.jsonl").open()]
    assert recs and all(r["reply"].startswith("<reasoning>") for r in recs if r["reply"])
    sent_back = [m["content"] for r in recs for m in r["messages"] if m["role"] == "assistant"]
    assert sent_back and not any("reasoning>" in t for t in sent_back)
    out = transcripts.write(run_dir, n=6, moves=True)
    text = Path(out["path"] if isinstance(out, dict) else out).read_text()
    assert "reasoning the model wrote in front of the reply below" in text and "Let me decide." in text


def _wrap(monkeypatch):
    """From here on every reply of every client starts with the trap block."""
    base = LLMClient.complete

    async def wrapped(self, spec, messages, sample=0, context=None):
        res = await base(self, spec, messages, sample=sample, context=context)
        return dataclasses.replace(res, text=TRAP + res.text) if res.text else res

    monkeypatch.setattr(LLMClient, "complete", wrapped)


def _frame(df):
    cost = ("latency_s", "usd", "tokens_in", "tokens_out", "cached")
    return df.drop(columns=[c for c in df.columns if c in cost]).reset_index(drop=True)


def test_sellers_sensor_arena_and_canary_read_the_answer_only(monkeypatch, tmp_path):
    """The four other commands that call a model: with every reply wrapped in the trap block, each
    gives exactly the result it gives on plain replies."""
    sellers_cfg = yaml.safe_load((ROOT / "configs" / "lab_sellers_smoke.yaml").read_text())
    sellers_cfg.update(episodes=60, pressure_episodes=20)
    sensor_cfg = yaml.safe_load((ROOT / "configs" / "lab_sensor_smoke.yaml").read_text())
    sensor_cfg.update(train=120, test=60)
    arena_cfg = yaml.safe_load((ROOT / "configs" / "lab_arena_smoke.yaml").read_text())
    canary_cfg = yaml.safe_load((ROOT / "configs" / "lab_canary_smoke.yaml").read_text())

    def all_four(tag):
        out = tmp_path / tag
        out.mkdir()
        (out / "sellers.yaml").write_text(yaml.safe_dump(dict(sellers_cfg, run="sellers")))
        s_dir, sellers_df = seller.run_config(out / "sellers.yaml", out_root=out)
        n_dir, sensor_df = sensor.run_dict(dict(sensor_cfg, run="sensor", cache_dir=str(out / "cache")), out_root=out)
        (out / "arena.yaml").write_text(yaml.safe_dump(dict(arena_cfg, run="arena")))
        a_dir, arena_df, _ = arena.run_arena(out / "arena.yaml", out_root=out)
        entries = canary.run(canary_cfg, cache_root=out / "canary")
        keep = [{k: e[k] for k in ("model", "choices", "cheapest") if k in e} for e in entries]
        replies = [json.loads(line)["reply"] for d in (s_dir, a_dir) for line in (Path(d) / "dialogues.jsonl").open()]
        return _frame(sellers_df), _frame(sensor_df), _frame(arena_df), keep, replies

    plain = all_four("plain")
    assert plain[4] and not any(r.startswith("<reasoning>") for r in plain[4])
    _wrap(monkeypatch)
    wrapped = all_four("wrapped")
    assert wrapped[4] and all(r.startswith("<reasoning>") for r in wrapped[4] if r)     # the wrapper was really on
    for a, b in zip(plain[:3], wrapped[:3]):
        pd.testing.assert_frame_equal(a, b)
    assert plain[3] == wrapped[3] and plain[3]
