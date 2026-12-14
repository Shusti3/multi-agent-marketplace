"""End to end on a small scripted q1b run: run -> analyze -> audit -> telemetry, through the CLIs."""
import asyncio
import json

import pandas as pd
import yaml

from bcmvp import run as bcrun
from bcmvp.design.render import join_segments


def test_q1b_end_to_end_cli(tmp_path, capsys, monkeypatch):
    """run -> analyze -> audit -> telemetry on a small scripted q1b run."""
    from bcmvp import analyze, telemetry
    from bcmvp.analysis import audit

    cfg = {"experiment": "q1b_t", "question": "q1b", "verticals": ["supplements"], "n_per_vertical": 60, "seed": 5,
           "samples": 1, "k_cues": 3, "out_dir": str(tmp_path / "runs"), "cache_dir": str(tmp_path / "cache"),
           "models": [{"name": "scripted-q1b-crn", "provider": "scripted", "concurrency": 8}]}
    cfg_path = tmp_path / "q1b_t.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    exp = asyncio.run(bcrun.main_async(cfg_path, None))
    dec = pd.read_json(exp / "decisions.jsonl", lines=True)
    assert len(dec) == 60 * 6 and {"target_chosen", "choice", "reason", "option", "cue_id", "cue_family", "cue_wording",
                                  "style", "latency_s", "tokens_in", "usd", "cached"} <= set(dec.columns)
    # prompts.jsonl: joining the segment texts reproduces every prompt exactly
    msgs = {}
    for line in (exp / "scenarios.jsonl").read_text().splitlines():
        s = json.loads(line)
        msgs[s["scenario_id"]] = s["messages"]
    n = 0
    for line in (exp / "prompts.jsonl").read_text().splitlines():
        pr = json.loads(line)
        assert join_segments([tuple(x) for x in pr["segments"]]) == msgs[pr["scenario_id"]]
        n += 1
    assert n == len(msgs) == 360
    for mod, argv in ((analyze, ["analyze", str(exp), "--reps", "100"]), (audit, ["audit", str(exp)]),
                      (telemetry, ["telemetry", str(exp)])):
        monkeypatch.setattr("sys.argv", argv)
        mod.main()
    out = capsys.readouterr().out
    assert "equivalent plain price cut" in out and "calls_per_s" in out
    report = (exp / "report.md").read_text()
    assert "## scripted-q1b-crn" in report and "## Reason audit" in report
    assert len((exp / "audit.jsonl").read_text().splitlines()) == 360
    monkeypatch.setattr("sys.argv", ["analyze", str(exp), "--reps", "50"])
    analyze.main()  # rebuilding the report keeps one audit section
    assert (exp / "report.md").read_text().count("## Reason audit") == 1
