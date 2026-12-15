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


# ---- two spellings a real model used (first contact run; docs/DEVIATIONS.md, row "RUN 2026-12-15") ------
#
# The three replies the lab could not read in the first contact run, word for word where the report
# gave them (the "..." of the report is left out):
SEEN_OFFER_C = '{"choice": "OFFER_C"}'                       # deepseek
SEEN_FIRST = '{"first": "B", "second": "C"}'                 # deepseek, rich reply format
SEEN_ASK = '{"ask": ["C.delivery_days"]}'                    # qwen, where no (further) ask was possible


def _old_letter(raw):
    """What the four move readers computed before `reply.offer_letter` existed."""
    return str(raw).strip().upper().replace("OFFER", "").strip()


def _scenario(rich=True, letters=3):
    profile = load_profile(ROOT / "profiles" / "b2c_parcel_2026.yaml")
    for sc in build_scenarios(profile, {"n_scenarios": 60, "seed": 1, "rich_share": 1.0 if rich else 0.0}):
        if len(sc.letters()) >= letters:
            return profile, sc
    raise AssertionError("no scenario with enough offers")


def test_the_three_replies_of_the_contact_run():
    """OFFER_C is offer C; "first" stands in for a missing "choice"; an ask is never a decision."""
    profile, sc = _scenario()
    assert {"B", "C"} <= set(sc.letters())
    row = parse_decision(sc, SEEN_OFFER_C, profile)
    assert (row["choice"], row["parse_ok"]) == ("C", 1)
    row = parse_decision(sc, SEEN_FIRST, profile)
    assert (row["choice"], row["parse_ok"], row["second"]) == ("B", 1, "C")
    row = parse_decision(sc, SEEN_ASK, profile)
    assert (row["choice"], row["parse_ok"]) == (None, 0)                # asking is not deciding, and is never "NONE"


@pytest.mark.parametrize("raw, read", [
    ("OFFER_C", "C"), ("offer_c", "C"), ("Offer-C", "C"), ("Option: B", "B"), ("seller#A", "A"), ("OFFER_C.", "C"),
    (" offer _ b ", "B"),
    ("C", "C"), ("Offer C", "C"), ("(C)", "C"), ("none", "NONE"),                       # read before, read the same now
    ("OFFER_Z", None), ("OFFER_AB", None), ("OFFER_A_B", None), ("OFFER_", None), ("_C", None), ("A_C", None),
    ("offer_none", None), ("the offer_C is best", None), ("OFFERS_C", None), (None, None), (3, None), (["C"], None),
])
def test_separator_spelling_of_a_choice(raw, read):
    """One word, one separator, one letter of this scenario. Everything else is decided by
    `normalize_choice` alone, exactly as before."""
    letters = {"A", "B", "C", "NONE"}
    assert run.read_choice(None, raw, letters) == read
    if not isinstance(raw, str) or reply.tidy_choice(raw) == raw:
        assert read == run.normalize_choice(raw, letters)              # untouched values: the shared reader's verdict


def test_the_new_readings_only_add():
    """Every value the old expressions read as a letter is read as the same letter now. Checked on
    every string of up to three parts built from words, separators and letters."""
    words = ["", "offer", "Offer", "OFFER", "option", "seller", "none", "NONE", "no purchase"]
    seps = ["", " ", "_", "-", ":", "#", ".", "(", '"', "  "]
    tails = ["", "A", "b", "C", "D", "Z", "AB", "A.", "C)", "c is best", "NONE", "1"]
    letters = {"A", "B", "C", "NONE"}
    seen = added = 0
    for w in words:
        for s in seps:
            for t in tails:
                raw = w + s + t
                old, new = run.normalize_choice(raw, letters), run.read_choice(None, raw, letters)
                if old is not None:
                    assert new == old, raw
                    seen += 1
                added += int(old is None and new is not None)
                if _old_letter(raw) in letters:
                    assert reply.offer_letter(raw) == _old_letter(raw), raw
    assert seen > 50 and added > 10                                    # the grid holds both kinds of value


@pytest.mark.parametrize("text, choice", [
    ('{"first": "B", "second": "C"}', "B"),
    ('{"first": "OFFER_B"}', "B"),
    ('{"choice": "A", "first": "B"}', "A"),                             # "choice" wins when it is there
    ('{"choice": null, "first": "B"}', None),                           # a "choice" key that says nothing is not replaced
    ('{"choice": "both", "first": "B"}', None),
    ('{"second": "C"}', None),
    ('{"First": "B"}', None),                                           # keys are read as written, like "choice"
    ('{"first": "B and C"}', None),
])
def test_first_stands_in_only_for_a_missing_choice(text, choice):
    profile, sc = _scenario()
    row = parse_decision(sc, text, profile)
    assert row["choice"] == choice and row["parse_ok"] == int(choice is not None)


def test_moves_name_their_offer_in_the_same_spelling():
    """A model that writes OFFER_C for its choice writes it inside its moves too: the counter, the
    answer and the ask must then be the move they were, not a dropped one."""
    from bcmvp.lab import dialogue
    from bcmvp.lab.scenario import parse_ask, parse_counter
    profile = load_profile(ROOT / "profiles" / "b2c_parcel_2026.yaml")
    scs = build_scenarios(profile, {"n_scenarios": 200, "seed": 1})
    sc = next(s for s in scs if s.hidden and "C" in s.letters())
    name = profile.attr(sc.hidden).name
    for spelled in ("C", "Offer C", "OFFER_C", "offer-c"):
        assert parse_counter(sc, {"offer": spelled, "price": 1.5}) == ("C", 1.5), spelled
        assert parse_ask(profile, sc, [f"{spelled}.{name}"]) == [f"C.{name}"], spelled
    assert parse_counter(sc, {"offer": "OFFER_Z", "price": 1.5}) is None
    assert parse_ask(profile, sc, ["OFFER_Z." + name, "OFFER_AB"]) == []
    asked = dataclasses.replace(sc, offers=[dataclasses.replace(o, question="How many do you need?" if o.letter == "B" else o.question)
                                            for o in sc.offers])
    assert dialogue.parse_answer(asked, {"offer": "OFFER_B", "text": "ten"}) == ("B", "ten")
    assert dialogue.parse_answer(asked, {"offer": "OFFER_C", "text": "ten"}) is None       # C asked nothing


def _respell(text, first):
    """A scripted reply rewritten the way the real model wrote it: every offer letter as OFFER_X, and
    (with `first`) the "choice" key of a rich reply as "first". Probe replies and non-JSON are left."""
    try:
        d = json.loads(text)
    except (TypeError, ValueError):
        return text
    if not isinstance(d, dict) or "probs" in d:
        return text

    def up(v):
        return f"OFFER_{v}" if isinstance(v, str) and len(v) == 1 and v.isalpha() else v

    out = {}
    for k, v in d.items():
        if k in ("choice", "second"):
            out["first" if first and k == "choice" and "second" in d else k] = up(v)
        elif k in ("counter", "answer") and isinstance(v, dict):
            out[k] = {kk: up(vv) if kk == "offer" else vv for kk, vv in v.items()}
        elif k == "ask" and isinstance(v, list):
            out[k] = [f"OFFER_{i}" if isinstance(i, str) and i[:1].isalpha() and i[1:2] in (".", "") else i for i in v]
        else:
            out[k] = v
    return json.dumps(out)


def _spell(monkeypatch, first=True):
    """From here on every reply of every client is written in the real model's spelling."""
    base = LLMClient.complete

    async def spelled(self, spec, messages, sample=0, context=None):
        res = await base(self, spec, messages, sample=sample, context=context)
        return dataclasses.replace(res, text=_respell(res.text, first)) if res.text else res

    monkeypatch.setattr(LLMClient, "complete", spelled)


@pytest.mark.parametrize("name, moves", [("b2c_parcel_2026", {"asked"}), ("b2b_packaging_2026", {"counter"})])
def test_golden_decisions_are_unchanged_in_the_real_models_spelling(monkeypatch, tmp_path, name, moves):
    """Same scenarios, models and projection as tests/test_lab_golden.py, on a profile whose buyers
    ask and on one whose buyers counter (the legacy one-shot counter). With every reply respelled
    (OFFER_X for every letter, "first" for "choice" in rich replies) the decisions are the pinned
    ones, apart from `raw`, which keeps the reply as it came. With the old readers the same replies
    are mostly unreadable, so this test would catch a reading that went missing."""
    profile = load_profile(ROOT / "profiles" / f"{name}.yaml")
    scenarios = build_scenarios(profile, CFG)
    models = model_specs(CFG["models"], profile)

    async def go(tag):
        client = LLMClient(tmp_path / tag, scripted=scripted_agents(profile, models))
        try:
            return await run_decisions(client, profile, scenarios, models, 2, probe_models={"scripted-probe"})
        finally:
            await client.aclose()

    def view(rows, raw=True):
        keys = [k for k in ROW_KEYS if raw or k != "raw"]
        return sorted(({k: r[k] for k in keys if k in r} for r in rows), key=lambda r: (r["model"], r["scenario_id"], r["sample"]))

    plain = asyncio.run(go("plain"))
    assert _sha(view(plain)) == GOLDEN[name][2]                         # the pinned hash, before anything is respelled
    for key in moves:                                                   # the profile really produces the move under test
        assert sum(bool(r.get(key)) for r in plain) > 10, key
    _spell(monkeypatch)
    spelled = asyncio.run(go("spelled"))
    assert view(spelled, raw=False) == view(plain, raw=False)
    raws = [r["raw"] for r in spelled if not r["probe"]]
    assert sum("OFFER_" in t for t in raws) > 0.6 * len(raws) and sum('"first"' in t for t in raws) > 0.3 * len(raws)

    from bcmvp.lab import dialogue, scenario
    monkeypatch.setattr(run, "tidy_choice", lambda raw: raw)            # the readers as they were before
    monkeypatch.setattr(run, "choice_value", lambda parsed: parsed.get("choice"))
    for module in (scenario, dialogue):
        monkeypatch.setattr(module, "offer_letter", _old_letter)
    old = asyncio.run(go("old"))
    lost = sum(1 for a, b in zip(view(old, raw=False), view(plain, raw=False)) if a != b)
    assert lost > 0.5 * len([r for r in plain if not r["probe"]])


@pytest.mark.parametrize("config, made, marks", [
    ("lab_dialogue_b2c_smoke.yaml", {"ask", "answer"}, ('"ask": ["OFFER_', '"answer": {"offer": "OFFER_')),
    ("lab_terms_b2b_smoke.yaml", {"counter"}, ('"counter": {"offer": "OFFER_',)),
])
def test_dialogue_run_is_unchanged_in_the_real_models_spelling(monkeypatch, tmp_path, config, made, marks):
    """The wired path (`run.run_dict`) on the two dialogue smoke configs (asks and answers to a
    seller's question with a turn budget; counters on price and terms): with every letter spelled
    OFFER_X, in decisions and inside moves, the rows equal the plain run."""
    cfg = yaml.safe_load((ROOT / "configs" / config).read_text())
    cfg.update(n_scenarios=80, cache_dir=str(tmp_path / "cache_plain"))

    def rows(run_dir):
        return [{k: v for k, v in r.items() if k != "raw"} for r in _rows(run_dir)]

    plain = rows(run.run_dict(dict(cfg, run="plain"), out_root=tmp_path))
    moved = {m for r in plain for m in r["moves"]}
    assert made <= moved, f"{config} must produce {made}, got {moved}"
    _spell(monkeypatch)
    run_dir = run.run_dict(dict(cfg, run="spelled", cache_dir=str(tmp_path / "cache_spelled")), out_root=tmp_path)
    assert rows(run_dir) == plain
    recs = [json.loads(line)["reply"] for line in (Path(run_dir) / "dialogues.jsonl").open()]
    for mark in marks:                                                  # the moves really went out in the new spelling
        assert any(mark in t for t in recs), mark


def test_a_second_ask_is_still_not_a_move(tmp_path):
    """Checked for the qwen reply of the contact run: the prompt allows ONE ask. Without a turn
    budget a buyer that asks again has not decided: the row ends `unreadable` with the first ask
    recorded, no further call is made, and nothing is guessed. (With a turn budget the same reply
    gets the forced close, tests/test_lab_dialogue*.)"""
    profile = load_profile(ROOT / "profiles" / "b2c_parcel_2026.yaml")
    sc = next(s for s in build_scenarios(profile, {"n_scenarios": 200, "seed": 1}) if s.hidden and len(s.letters()) >= 3)
    name = profile.attr(sc.hidden).name
    said = iter([json.dumps({"ask": [f"A.{name}", f"B.{name}"]}), json.dumps({"ask": [f"C.{name}"]})])
    spec = model_specs([{"name": "asker", "provider": "scripted"}], profile)[0]

    async def go():
        client = LLMClient(tmp_path, scripted={"asker": lambda messages, ctx: next(said)})
        try:
            return await run.decide(client, profile, sc, spec, 0)
        finally:
            await client.aclose()

    row = asyncio.run(go())
    assert row["moves"] == ["ask"] and row["asked"] == [f"A.{name}", f"B.{name}"] and row["calls"] == 2
    assert (row["end"], row["choice"], row["parse_ok"]) == ("unreadable", None, 0)
    assert json.loads(row["raw"]) == {"ask": [f"C.{name}"]}
