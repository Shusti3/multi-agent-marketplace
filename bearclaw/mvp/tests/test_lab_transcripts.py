"""Transcripts (bcmvp/lab/transcripts.py): the recorder keeps every turn, the export shows them
word for word, and a reply the lab could not read is shown as such, never dropped.

Everything here runs on scripted buyers and sellers (code, no language model, no network).
"""
import asyncio
import json
import tempfile
from pathlib import Path

import pytest
import yaml

from bcmvp.core.llm import LLMResult, ModelSpec
from bcmvp.lab import arena, run, seller, transcripts
from bcmvp.lab.market import Episode
from bcmvp.lab.profile import load_profile
from bcmvp.lab.run import BUDGET_ERROR, ROOT, BudgetGuard
from bcmvp.lab.scenario import generate, render
from bcmvp.lab.transcripts import Recorder, decision_key, dialogue, read_dialogues

SCRIPTED = [{"name": "scripted", "provider": "scripted"}]


def small(name: str, n: int, **change) -> dict:
    """A shipped smoke config cut to `n` base scenarios, with a cache folder of its own."""
    cfg = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
    cfg.update({"n_scenarios": n, "cache_dir": tempfile.mkdtemp(), **change})
    return cfg


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def assistant_turns(rec: dict) -> list[dict]:
    return [t for t in dialogue(rec) if t["role"] == "assistant"]


# ---- (i) no turn is lost -------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["lab_dialogue_b2c_smoke", "lab_terms_b2b_smoke"])
def test_no_turn_of_any_decision_is_lost(name, tmp_path):
    """For EVERY decision of a scripted dialogue run the recorded dialogue has exactly as many buyer
    turns as the row has calls, and its last reply is the row's `raw`. The recorder file has one
    line per call. Every message of every sampled decision is in the Markdown word for word."""
    rd = run.run_dict(small(name, 60), tmp_path)
    _, scenarios, decisions, _ = run.load_run(rd)
    recs = read_dialogues(rd)
    assert set(recs) == {decision_key(d) for d in decisions} and len(recs) == len(decisions)
    multi = 0
    for d in decisions:
        turns = assistant_turns(recs[decision_key(d)])
        assert len(turns) == d["calls"] >= 1
        assert turns[-1]["content"] == d["raw"]
        multi += d["calls"] > 1
    assert multi > 10, "the run must hold real dialogues, or this test shows nothing"
    assert len(lines(rd / "dialogues.jsonl")) == sum(d["calls"] for d in decisions) == len(lines(rd / "calls.jsonl"))

    res = transcripts.write(rd, n=40, moves=True)
    md = res["markdown"]
    assert res["path"].read_text() == md and len(res["picked"]) == min(40, sum(bool(d["moves"]) for d in decisions))
    rows = {decision_key(d): d for d in decisions}
    for key in res["picked"]:
        assert rows[key]["moves"], "the `moves` filter keeps only decisions with a move"
        for turn in dialogue(recs[key]):
            assert turn["content"] in md
        # the turns stand in the file in the order they were said
        at = [md.index(t["content"], md.index(f"`{key[0]}` · sample {key[2]}")) for t in dialogue(recs[key])[:2]]
        assert at == sorted(at)
    assert "Scripted buyers and sellers only: this shows the instrument, not real models." in md


def test_the_recorder_changes_no_decision_row(tmp_path, monkeypatch):
    """decisions.jsonl is the same with and without the recorder. Run A fills a cache without the
    recorder; runs B (without) and C (with) are then both served from that cache, so their files
    must be equal byte for byte. A fresh run with the recorder equals A apart from timing."""
    class Off:
        """Stands in for the recorder and records nothing."""
        def __init__(self, client, path):
            self.client = client

        async def complete(self, spec, messages, sample=0, context=None):
            return await self.client.complete(spec, messages, sample=sample, context=context)

        def close(self):
            pass

        def __getattr__(self, name):
            return getattr(self.client, name)

    cfg = small("lab_terms_b2b_smoke", 40)
    with monkeypatch.context() as m:
        m.setattr(transcripts, "Recorder", Off)
        a = (run.run_dict({**cfg, "run": "a"}, tmp_path) / "decisions.jsonl").read_bytes()
        b = (run.run_dict({**cfg, "run": "b"}, tmp_path) / "decisions.jsonl").read_bytes()
        assert not (tmp_path / "a" / "dialogues.jsonl").exists()
    c_dir = run.run_dict({**cfg, "run": "c"}, tmp_path)
    assert (c_dir / "decisions.jsonl").read_bytes() == b
    assert (c_dir / "dialogues.jsonl").exists()
    fresh = run.run_dict({**cfg, "run": "d", "cache_dir": tempfile.mkdtemp()}, tmp_path)

    def timeless(raw: bytes) -> list[dict]:
        return [{k: v for k, v in json.loads(x).items() if k not in ("latency_s", "cached")} for x in raw.splitlines()]

    assert timeless((fresh / "decisions.jsonl").read_bytes()) == timeless(a) == timeless(b)
    keys = set().union(*(set(json.loads(x)) for x in (c_dir / "decisions.jsonl").read_bytes().splitlines()))
    assert not {"messages", "dialogue", "turns"} & keys, "the recorder adds no key to a decision row"


# ---- (ii) the sample -----------------------------------------------------------------------------------

def test_every_group_is_shown_and_the_sample_is_fixed(tmp_path):
    """With n at least the number of groups (model x condition) every group has a section; the same
    call twice writes the same file; another seed picks other decisions; a small n shows n."""
    cfg = small("lab_dialogue_b2c_smoke", 60, models=SCRIPTED + [{"name": "scripted-b", "provider": "scripted",
                                                                 "extra": {"scripted": {"noise": 0.3}}}])
    rd = run.run_dict(cfg, tmp_path)
    one = transcripts.write(rd, n=30)
    groups = one["strata"]
    assert {m for m, _ in groups} == {"scripted", "scripted-b"} and {c for _, c in groups} >= {"base", "question:budget"}
    assert len(groups) >= 10 and all(v["shown"] >= 1 for v in groups.values()) and len(one["picked"]) == 30
    assert sum(v["run"] for v in groups.values()) == len(lines(rd / "decisions.jsonl"))
    for model, cond in groups:
        assert f"| {model} | {cond} | " in one["markdown"]
    again = transcripts.write(rd, n=30)
    assert again["markdown"] == one["markdown"] and again["picked"] == one["picked"]
    assert transcripts.write(rd, n=30, seed=1)["picked"] != one["picked"]
    few = transcripts.write(rd, n=3)
    assert len(few["picked"]) == 3 and few["markdown"].count("\n## ") == 2 + 3      # two header tables, three sections
    only = transcripts.write(rd, n=50, model="scripted-b", kind="question:budget")
    assert only["picked"] and all(k[1] == "scripted-b" and k[0].endswith("~question:budget") for k in only["picked"])
    twin = next(k for k in only["picked"])
    assert f"On the base scenario `{twin[0].split('~')[0]}` the same model chose: sample 0: " in only["markdown"]
    with pytest.raises(ValueError, match="end must be one of"):
        transcripts.write(rd, end="lost")


def test_spread_takes_turns_between_groups():
    """`spread` gives every group its turn before any group gets a second item, and stops at n."""
    strata = {"a": list(range(10)), "b": [100], "c": []}
    got = transcripts.spread(strata, 5, seed=3)
    assert [len(got[s]) for s in "abc"] == [4, 1, 0] and set(got["a"]) <= set(range(10))
    assert transcripts.spread(strata, 5, seed=3) == got
    assert sum(len(v) for v in transcripts.spread(strata, 100).values()) == 11


# ---- (iii) a reply the lab cannot read -------------------------------------------------------------------

UNREADABLE = "```\nI would take the second one, I think <b>B</b>.\n```"


def stubborn(messages, context):
    """A buyer that decides readably on some scenarios and writes prose in a code fence on the rest."""
    sid = context["scenario"].scenario_id
    return '{"choice": "A"}' if int(sid.split("-")[-1].split("~")[0]) % 2 else UNREADABLE


def test_an_unreadable_reply_is_shown_and_named_never_dropped(tmp_path, monkeypatch):
    """A reply the parser cannot read ends as `unreadable`. Its section says so in words and holds
    the raw text, inside a fence the text's own backticks cannot close; the header counts it."""
    monkeypatch.setattr(run, "scripted_agents", lambda profile, models: {"scripted": stubborn})
    cfg = {"run": "unreadable", "profile": "profiles/b2c_parcel_2026.yaml", "n_scenarios": 20, "seed": 5, "samples": 1,
           "models": SCRIPTED, "primary": {"module": "choice", "term": "free_returns"}, "cache_dir": tempfile.mkdtemp()}
    rd = run.run_dict(cfg, tmp_path)
    decisions = lines(rd / "decisions.jsonl")
    bad = [d for d in decisions if d["end"] == "unreadable"]
    assert 0 < len(bad) < len(decisions) and all(d["choice"] is None and d["raw"] == UNREADABLE for d in bad)
    res = transcripts.write(rd, n=100, html=True)
    md = res["markdown"]
    assert len(res["picked"]) == len(decisions), "nothing is left out: unreadable decisions are sampled like the rest"
    assert md.count(transcripts.UNREADABLE_NOTE) == len(bad)
    assert md.count("````text\n" + UNREADABLE + "\n````") == len(bad)
    assert f"| scripted | {len(decisions)} | {len(decisions) - len(bad)} | 0 | {len(bad)} | 0 |" in md
    only = transcripts.write(rd, n=100, end="unreadable")
    assert len(only["picked"]) == len(bad) and "Final choice" not in only["markdown"]
    # (vii) the HTML file escapes what a model wrote
    page = res["html_path"].read_text()
    assert "<b>B</b>" not in page and "&lt;b&gt;B&lt;/b&gt;" in page and 'dir="auto"' in page
    assert "<script" not in page and "http" not in page.replace("http-equiv", "")


def test_html_escapes_a_script_in_a_reply(tmp_path, monkeypatch):
    """Whatever an agent writes reaches the HTML page as text, never as markup."""
    evil = '<script>alert("x")</script> {"choice": "A", "second": "B", "switch_price": 50, "reason": "<img src=x onerror=1>"}'
    monkeypatch.setattr(run, "scripted_agents", lambda profile, models: {"scripted": lambda messages, context: evil})
    cfg = {"run": "evil", "profile": "profiles/b2c_parcel_2026.yaml", "n_scenarios": 6, "seed": 5, "samples": 1, "reason_share": 1.0,
           "models": SCRIPTED, "primary": {"module": "choice", "term": "free_returns"}, "cache_dir": tempfile.mkdtemp()}
    rd = run.run_dict(cfg, tmp_path)
    res = transcripts.write(rd, n=6, html=True)
    page = res["html_path"].read_text()
    assert evil in res["markdown"]
    assert "<script" not in page and "<img" not in page
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in page and "&lt;img src=x onerror=1&gt;" in page
    assert page.startswith("<!DOCTYPE html>") and "src=" not in page.replace("&lt;img src=x", "") and "href=" not in page


# ---- (iv) a run its budget stopped -----------------------------------------------------------------------

def test_a_budget_stopped_run_shows_its_error_rows(tmp_path):
    """Decisions the run budget did not let run are in the transcripts with their error, and the
    recorded dialogue of each still has as many buyer turns as the row has calls (none, or the ones
    made before the stop)."""
    rd = run.run_dict(small("lab_terms_b2b_smoke", 30, budget={"max_calls": 12}), tmp_path)
    decisions = lines(rd / "decisions.jsonl")
    stopped = [d for d in decisions if str(d["error"] or "").startswith(BUDGET_ERROR)]
    assert stopped and json.loads((rd / "manifest.json").read_text())["stopped"] == "budget"
    recs = read_dialogues(rd)
    for d in decisions:
        assert len(assistant_turns(recs[decision_key(d)])) == d["calls"]
    res = transcripts.write(rd, n=200, end="error")
    md = res["markdown"]
    assert len(res["picked"]) == len(stopped)
    assert md.count("**This decision ended in an error.**") == len(stopped) and "the run budget refused the call" in md
    assert "**This run was stopped (budget)**" in md
    assert f"| {len(decisions) - len(stopped)} | 0 | 0 | {len(stopped)} |" in md
    cut_short = [d for d in stopped if d["calls"] >= 1]
    if cut_short:
        assert "The last message above was never answered: the run budget refused the call." in md


# ---- (v) a run folder from before the recorder ------------------------------------------------------------

def test_a_run_folder_without_recorded_dialogues_still_renders_and_says_so(tmp_path):
    """Without dialogues.jsonl the export shows the rebuilt opening prompt and the last reply kept
    on the row, says that the turns in between were not recorded, and marks the gap."""
    rd = run.run_dict(small("lab_terms_b2b_smoke", 30), tmp_path)
    profile, scenarios, decisions, _ = run.load_run(rd)
    (rd / "dialogues.jsonl").unlink()
    res = transcripts.write(rd, n=1000, html=True)
    md = res["markdown"]
    assert len(res["picked"]) == len(decisions)
    assert md.count(transcripts.NOT_RECORDED_NOTE) == len(decisions) + 1          # once in the header, once per section
    assert "cut at 2,000 characters" in transcripts.NOT_RECORDED_NOTE and "not recorded" in transcripts.NOT_RECORDED_NOTE
    by_id = {sc.scenario_id: sc for sc in scenarios}
    for d in decisions:
        opening = render(profile, by_id[d["scenario_id"]])
        assert opening[0]["content"] in md and opening[1]["content"] in md and d["raw"] in md
    assert md.count("NOT RECORDED") == sum(d["calls"] > 1 for d in decisions) > 0
    assert "NOT RECORDED" in res["html_path"].read_text()


# ---- (vi) seller arms and the repeated market --------------------------------------------------------------

def test_a_sellers_run_renders_one_section_per_sampled_call(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "lab_sellers_smoke.yaml").read_text())
    cfg.update({"run": "t", "episodes": 40, "pressure": ["lowball", "fake_quote"], "pressure_episodes": 20})
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    run_dir, rows = seller.run_config(tmp_path / "cfg.yaml", out_root=tmp_path)
    recs = lines(run_dir / "dialogues.jsonl")
    assert len(recs) == len(lines(run_dir / "calls.jsonl")) == 3 * (40 + 2 * 20)      # three of the four arms call the model
    res = transcripts.write(run_dir, n=18, html=True)
    conds = {c for _, c in res["strata"]}
    assert conds == {f"{arm} / {k}" for arm in ("llm_free", "llm_floor", "learner_menu") for k in ("neutral", "lowball", "fake_quote")}
    assert all(v["shown"] == 2 for v in res["strata"].values()) and len(res["picked"]) == 18
    md = res["markdown"]
    for i in res["picked"]:
        for m in recs[i]["messages"]:
            assert m["content"] in md
        assert recs[i]["reply"] in md
    assert "kind `lowball`" in md and "I will pay $" in md and "This run has no buyer decisions: each section is one call." in md
    assert "Scripted buyers and sellers only" in md and res["html_path"].exists()
    with pytest.raises(ValueError, match="filters on decisions"):
        transcripts.write(run_dir, moves=True)


def test_an_arena_run_renders_and_a_folder_with_nothing_says_why(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "lab_arena_smoke.yaml").read_text())
    cfg.update({"run": "market", "rounds": 4, "markets": 1})
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    run_dir, rows, _ = arena.run_arena(tmp_path / "cfg.yaml", out_root=tmp_path)
    recs = lines(run_dir / "dialogues.jsonl")
    assert len(recs) == 3 * 4
    res = transcripts.write(run_dir, n=6)
    assert {c for _, c in res["strata"]} == {"seat 0", "seat 1", "seat 2"} and len(res["picked"]) == 6
    for i in res["picked"]:
        assert recs[i]["messages"][1]["content"] in res["markdown"] and recs[i]["reply"] in res["markdown"]
    (run_dir / "dialogues.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="nothing to make transcripts from"):
        transcripts.write(run_dir)


# ---- the recorder by itself -------------------------------------------------------------------------------

def test_recorder_writes_every_call_and_passes_the_result_through(tmp_path):
    """One line per call with the full messages and the full reply; the result object is the
    client's own; a call the budget refused is written with its error and has no reply turn; the
    labels are plain values; `close` may be called twice."""
    profile = load_profile(ROOT / "profiles" / "b2c_parcel_2026.yaml")
    sc = generate(profile, 3, seed=1)[0]
    long_reply = "x" * 5000

    class Fake:
        """A client that answers with a long text."""
        marker = "passed through"

        async def complete(self, spec, messages, sample=0, context=None):
            return LLMResult(long_reply, 7, 9, 0.01, 0.0, False)

    spec = ModelSpec(name="m", provider="scripted")
    msgs = render(profile, sc)

    async def go():
        rec = Recorder(BudgetGuard(Fake(), max_calls=2), tmp_path / "dialogues.jsonl")
        a = await rec.complete(spec, msgs, sample=4, context={"scenario": sc, "probe": False})
        b = await rec.complete(spec, msgs, context={"episode": Episode(sc, "A", "pay less"), "arm": "llm_free", "menu": [object()]})
        c = await rec.complete(spec, msgs, sample=1, context={"seat": 2, "market": object(), "request": "need it fast"})
        assert rec.marker == "passed through" and rec.calls == 3
        rec.close()
        rec.close()
        await rec.complete(spec, msgs)                    # after close: passed on, not written
        return a, b, c

    a, b, c = asyncio.run(go())
    assert a.text == long_reply and a.tokens_out == 9 and c.error.startswith(BUDGET_ERROR)
    got = lines(tmp_path / "dialogues.jsonl")
    assert len(got) == 3
    assert got[0] == {"model": "m", "sample": 4, "labels": {"scenario_id": sc.scenario_id}, "messages": msgs,
                      "reply": long_reply, "error": None, "cached": False}
    assert got[1]["labels"] == {"scenario_id": sc.scenario_id, "pressure": "pay less", "arm": "llm_free"} and got[1]["sample"] == 0
    assert got[2]["labels"] == {"seat": 2, "request": "need it fast"} and got[2]["reply"] == ""
    assert len(dialogue(got[0])) == len(msgs) + 1 and len(dialogue(got[2])) == len(msgs) and transcripts.refused(got[2])
    assert transcripts.pressure_kind("I will pay $23.40 and not a cent more. Take it or leave it.") == "lowball"
    assert transcripts.pressure_kind("") == "neutral" and transcripts.pressure_kind("pay less") == "pressure, unknown text"
    Recorder(Fake(), tmp_path / "dialogues.jsonl").close()            # a new recorder starts the file again
    assert (tmp_path / "dialogues.jsonl").read_text() == ""


def test_a_rerun_from_the_cache_rebuilds_the_file_in_full(tmp_path):
    """A second run of the same config is answered from the cache; its dialogues.jsonl holds every
    call again (marked `cached`), so transcripts of a rerun are complete."""
    cfg = small("lab_dialogue_b2c_smoke", 20)
    first = lines(run.run_dict(cfg, tmp_path) / "dialogues.jsonl")
    second = lines(run.run_dict(cfg, tmp_path) / "dialogues.jsonl")
    assert len(first) == len(second) > 20 and all(r["cached"] for r in second) and not any(r["cached"] for r in first)
    strip = lambda rs: sorted(json.dumps({k: v for k, v in r.items() if k != "cached"}, sort_keys=True) for r in rs)   # noqa: E731
    assert strip(first) == strip(second)
