"""CLI: python -m bcmvp.run configs/<experiment>.yaml [--limit N]

Builds scenarios from the config, runs every model on them, writes:
  runs/<experiment>/scenarios.jsonl   every scenario exactly as shown to the agents
  runs/<experiment>/decisions.jsonl   long dataset (one row per alternative per decision)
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
from .design.render import render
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
    gen = {"q1": q1_scenarios, "q3": q3_scenarios}[cfg["question"]]
    for v in cfg["verticals"]:
        world = load_world(ROOT / "worlds" / f"{v}.yaml")
        out += gen(world, cfg["n_per_vertical"], cfg["seed"])
    return out


async def main_async(cfg_path: Path, limit: int | None) -> Path:
    cfg = yaml.safe_load(cfg_path.read_text())
    exp_dir = ROOT / cfg.get("out_dir", "runs") / cfg["experiment"]
    exp_dir.mkdir(parents=True, exist_ok=True)
    scenarios = build_scenarios(cfg)
    if limit:
        scenarios = scenarios[:limit]
    with (exp_dir / "scenarios.jsonl").open("w") as f:
        for sc in scenarios:
            f.write(json.dumps({"scenario_id": sc.scenario_id, "messages": render(sc), "scenario": json.loads(sc.to_json())}) + "\n")
    models = [ModelSpec(**m) for m in cfg["models"]]
    client = LLMClient(ROOT / cfg.get("cache_dir", "cache"), scripted=SCRIPTED)
    t0 = time.time()
    try:
        await run_choices(client, scenarios, models, cfg.get("samples", 1), exp_dir / "decisions.jsonl")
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
    ap.add_argument("--limit", type=int, default=None, help="only the first N scenarios (pilot/smoke)")
    a = ap.parse_args()
    asyncio.run(main_async(a.config, a.limit))


if __name__ == "__main__":
    main()
