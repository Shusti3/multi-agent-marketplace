"""Lab runner: profile + config -> scenarios -> decisions on disk.

Run folder (runs/lab/<run>/): manifest.json (what was asked, by which code and profile),
scenarios.jsonl, decisions.jsonl (one line per call: the parsed reply plus tokens, cost, errors).
Calls go through core.llm.LLMClient, so they are cached, metered, rate-limited and retried exactly
like the locked experiment's calls.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml

from ..core.llm import LLMClient, ModelSpec, parse_json_reply
from ..modules.choice import normalize_choice
from .buyers import ScriptedBuyer
from .profile import Profile, load_profile
from .scenario import LabScenario, generate, render

ROOT = Path(__file__).resolve().parents[2]      # bearclaw/mvp


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=5).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001 - a run outside git is still a run
        return "unknown"


def parse_decision(sc: LabScenario, text: str) -> dict:
    """Parsed fields of a buyer reply. parse_ok = a valid first choice was found."""
    parsed = parse_json_reply(text) or {}
    letters = set(sc.letters()) | {"NONE"}
    choice = normalize_choice(parsed.get("choice"), letters)
    return {"choice": choice, "parse_ok": int(choice is not None)}


async def decide(client: LLMClient, profile: Profile, sc: LabScenario, spec: ModelSpec, sample: int) -> dict:
    """One decision: one call (later steps add an optional follow-up when the buyer asks a question)."""
    res = await client.complete(spec, render(profile, sc), sample=sample, context={"scenario": sc})
    row = {"scenario_id": sc.scenario_id, "model": spec.name, "sample": sample, "calls": 1,
           "tokens_in": res.tokens_in, "tokens_out": res.tokens_out, "usd": res.usd,
           "latency_s": round(res.latency_s, 3), "cached": int(res.cached), "error": res.error,
           "raw": res.text[:2000]}
    row.update(parse_decision(sc, res.text) if res.error is None else {"choice": None, "parse_ok": 0})
    return row


async def run_decisions(client: LLMClient, profile: Profile, scenarios: list[LabScenario], models: list[ModelSpec],
                        samples: int, out_path: Path | None = None) -> list[dict]:
    """Every (scenario, model, sample). Concurrency per model is enforced inside the client."""
    jobs = [decide(client, profile, sc, spec, s) for spec in models for sc in scenarios for s in range(samples)]
    rows: list[dict] = []
    for i in range(0, len(jobs), 2000):                      # bounded batches keep memory flat on big runs
        rows += await asyncio.gather(*jobs[i:i + 2000])
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def model_specs(cfg_models: list[dict], profile: Profile | None = None) -> list[ModelSpec]:
    """Model specs of a config. A scripted buyer's answer depends on the profile's truth, not only on
    the prompt, so the profile hash goes into its cache key: editing a profile can never serve a
    stale scripted answer from the cache. Real models are keyed by the prompt alone, as before."""
    specs = [ModelSpec(**m) for m in cfg_models]
    for m in specs:
        if m.provider == "scripted" and profile is not None:
            m.extra = {**m.extra, "truth": profile.sha()}
    return specs


def scripted_agents(profile: Profile, models: list[ModelSpec]) -> dict[str, Any]:
    """A scripted buyer for every model with provider "scripted" (name is free; all share the truth)."""
    return {m.name: ScriptedBuyer(profile) for m in models if m.provider == "scripted"}


def load_run(run_dir: str | Path) -> tuple[Profile, list[LabScenario], list[dict], dict]:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    profile = load_profile(ROOT / manifest["profile_path"])
    scenarios = [LabScenario.from_dict(json.loads(line)) for line in (run_dir / "scenarios.jsonl").open()]
    decisions = [json.loads(line) for line in (run_dir / "decisions.jsonl").open()]
    return profile, scenarios, decisions, manifest


def run_config(cfg_path: str | Path, out_root: str | Path | None = None) -> Path:
    """Run a lab config end to end and return the run folder."""
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    profile = load_profile(ROOT / cfg["profile"])
    from .quality import declare_primary          # the primary metric is fixed before any call is made
    primary = declare_primary(cfg, profile)
    scenarios = build_scenarios(profile, cfg)
    models = model_specs(cfg["models"], profile)
    run_dir = Path(out_root or ROOT / "runs" / "lab") / cfg["run"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "scenarios.jsonl").write_text("".join(json.dumps(sc.to_dict()) + "\n" for sc in scenarios))
    manifest = {"run": cfg["run"], "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "commit": git_commit(),
                "profile": profile.name, "profile_path": cfg["profile"], "profile_sha": profile.sha(),
                "primary": primary, "n_scenarios": len(scenarios), "samples": int(cfg.get("samples", 1)),
                "models": [{"name": m.name, "provider": m.provider, "model": m.model, "reasoning": m.reasoning}
                           for m in models], "config": cfg}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))

    async def go() -> list[dict]:
        client = LLMClient(ROOT / "cache" / "lab", scripted=scripted_agents(profile, models),
                           call_log=run_dir / "calls.jsonl")
        try:
            return await run_decisions(client, profile, scenarios, models, int(cfg.get("samples", 1)),
                                       run_dir / "decisions.jsonl")
        finally:
            manifest["meters"] = {k: m.summary() for k, m in client.meters.items()}
            await client.aclose()

    rows = asyncio.run(go())
    manifest.update({"finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_decisions": len(rows),
                     "parse_ok": sum(r["parse_ok"] for r in rows), "errors": sum(r["error"] is not None for r in rows),
                     "usd": round(sum(r["usd"] for r in rows), 4)})
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return run_dir


def build_scenarios(profile: Profile, cfg: dict) -> list[LabScenario]:
    return generate(profile, int(cfg["n_scenarios"]), seed=int(cfg.get("seed", 0)))
