"""CLI: python -m bcmvp.run configs/<experiment>.yaml [--limit N]

Builds scenarios from the config, runs every model on them, writes:
  runs/<experiment>/scenarios.jsonl   every scenario exactly as shown to the agents
  runs/<experiment>/prompts.jsonl     every prompt as tagged segments [[tag, text], ...]; the "system"
                                      segment is the system message, the rest joined is the user message
  runs/<experiment>/decisions.jsonl   Q1/Q3: one row per alternative per decision; q1b: one row per decision
  runs/<experiment>/calls.jsonl       telemetry, one line per LLM call (appended; see bcmvp.telemetry)
  runs/<experiment>/manifest.json     git commit, config hash, models, seeds, cost meter
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import time
from pathlib import Path

import yaml

from .core.llm import LLMClient, ModelSpec
from .design.cues import q1b_scenarios
from .design.render import join_segments, segments
from .design.scenarios import load_world, q1_scenarios, q3_scenarios
from .modules.choice import run_choices
from .modules.scripted import SCRIPTED

ROOT = Path(__file__).resolve().parents[1]


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], cwd=ROOT) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def build_scenarios(cfg: dict) -> list:
    out = []
    gen = {"q1": q1_scenarios, "q3": q3_scenarios, "q1b": q1b_scenarios}[cfg["question"]]
    kw = {k: cfg[k] for k in ("k_cues", "cues", "styles") if k in cfg} if cfg["question"] == "q1b" else {}
    if cfg["question"] == "q1" and "design" in cfg:
        kw["design"] = int(cfg["design"])
    for v in cfg["verticals"]:
        world = load_world(ROOT / "worlds" / f"{v}.yaml")
        out += gen(world, cfg["n_per_vertical"], cfg["seed"], **kw)
    return out


def check_confirmatory(cfg: dict) -> None:
    """PREREGISTRATION.md: 4 models from 3+ providers, each with its reasoning setting stated (fix 3)."""
    models = [m for m in cfg.get("models", []) if m.get("provider") != "scripted"]
    problems = []
    if len(models) != 4:
        problems.append(f"needs exactly 4 models, has {len(models)}")
    if len({m.get("maker") or m.get("base_url_env") or m.get("provider") for m in models}) < 3:
        problems.append("needs models from at least 3 providers (set `maker:` when several share one endpoint)")
    problems += [f"model {m.get('name')} has no 'reasoning' setting" for m in models if not m.get("reasoning")]
    if int(cfg.get("design", 1)) < 2:
        problems.append("confirmatory run must use design 2 (amended pre-registration)")
    if problems:
        raise SystemExit("confirmatory config rejected: " + "; ".join(problems))


async def main_async(cfg_path: Path, limit: int | None) -> Path:
    cfg = yaml.safe_load(cfg_path.read_text())
    exp_dir = ROOT / cfg.get("out_dir", "runs") / cfg["experiment"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    if cfg.get("confirmatory"):
        check_confirmatory(cfg)
    scenarios = build_scenarios(cfg)
    if limit:
        scenarios = scenarios[:limit]
    with (exp_dir / "scenarios.jsonl").open("w") as f, (exp_dir / "prompts.jsonl").open("w") as fp:
        for sc in scenarios:
            segs = segments(sc)
            f.write(json.dumps({"scenario_id": sc.scenario_id, "messages": join_segments(segs), "scenario": json.loads(sc.to_json())}) + "\n")
            fp.write(json.dumps({"scenario_id": sc.scenario_id, "segments": segs}) + "\n")
    models = [ModelSpec(**m) for m in cfg["models"]]
    client = LLMClient(ROOT / cfg.get("cache_dir", "cache"), scripted=SCRIPTED, call_log=exp_dir / "calls.jsonl")
    t0 = time.time()
    try:
        await run_choices(client, scenarios, models, cfg.get("samples", 1), exp_dir / "decisions.jsonl", collect=False)
    finally:
        await client.aclose()
    manifest = {
        "experiment": cfg["experiment"],
        "git": git_commit(),
        "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "config": cfg,
        "n_scenarios": len(scenarios),
        "seconds": round(time.time() - t0, 1),
        "meters": {k: m.summary() for k, m in client.meters.items()},
    }
    (exp_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest["meters"], indent=1))
    return exp_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--limit", type=int, default=None, help="only the first N scenarios (pilot/smoke; q1b: 3 + k_cues per base scenario)")
    a = ap.parse_args()
    asyncio.run(main_async(a.config, a.limit))


if __name__ == "__main__":
    main()
