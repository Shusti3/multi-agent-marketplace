"""Canary set: the same 50 frozen scenarios, asked again whenever a model (version) changes.

Lab results are only worth keeping if the model that produced them still behaves the same. Providers
update models, sometimes under the same name. The canary answers one question cheaply: "did this
model's buying behaviour move since the last time we asked?"

  frozen set   per profile: 50 plain scenarios, stored in `canary/<profile>.jsonl` and never
               regenerated at run time. `canary/MANIFEST.json` holds the hash of the file AND of the
               rendered prompts: if anyone changes a prompt's wording, a test fails, because old and
               new canary runs would no longer be comparable.
  run          asks every prompt `samples` times (default 4; the repeats give the model's own noise)
               with a FRESH call cache, so a provider's silent update cannot be hidden by cached
               answers. One line per run in `ledger/canary.jsonl`.
  compare      three readings against the previous run of the same model, each with a bootstrap
               interval over the 50 scenarios:
                 changed_picks   how much more often the pick differs between the two runs than
                                 between two calls of one run (0 = no drift). The main detector;
                 cheapest_share  change in the share of calls that buy the cheapest offer. Below 0 =
                                 the model became less price-driven ("would pay more"), the direction
                                 the step-5 drift alarm cannot see;
                 no_purchase     change in the share of calls that buy nothing.

With 50 scenarios the canary sees large moves only (LAB.md, step 10, has the measured detection
rates). It is a smoke alarm, not a measurement: an alarm means "re-run the panel before trusting old
numbers for this model".
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ..core.llm import LLMClient
from .profile import Profile, load_profile
from .quality import estimator
from .run import ROOT, git_commit, model_specs, run_decisions, scripted_agents
from .scenario import LabScenario, generate, offer_key, render

DIR = ROOT / "canary"
MANIFEST = DIR / "MANIFEST.json"
LEDGER = ROOT / "ledger" / "canary.jsonl"
N, SEED = 50, 2026
PLAIN = {"sponsored_share": 0.0, "preselected_share": 0.0, "on_request_share": 0.0}


def build(profile: Profile) -> list[LabScenario]:
    """The canary scenarios of a profile (used once, by `freeze`)."""
    return generate(profile, N, seed=SEED, reason_share=0.0, rich_share=0.0, presentation=PLAIN)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def prompt_sha(profile: Profile, scenarios: list[LabScenario]) -> str:
    return _sha(json.dumps([render(profile, sc) for sc in scenarios], sort_keys=True))


def manifest() -> dict:
    return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}


def freeze(profile: Profile) -> Path:
    """Write the frozen set of a profile. Refuses to overwrite: a canary is only useful if it never changes."""
    path = DIR / f"{profile.name}.jsonl"
    if path.exists():
        raise FileExistsError(f"{path} exists. A canary is never re-frozen; add a new profile name for a new set.")
    scenarios = build(profile)
    DIR.mkdir(exist_ok=True)
    text = "".join(json.dumps(sc.to_dict(), sort_keys=True) + "\n" for sc in scenarios)
    path.write_text(text)
    m = manifest()
    m[profile.name] = {"file_sha": _sha(text), "prompt_sha": prompt_sha(profile, scenarios), "scenarios": len(scenarios),
                       "frozen": time.strftime("%Y-%m-%d")}
    MANIFEST.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    return path


def load(profile: Profile) -> list[LabScenario]:
    """The frozen scenarios, verified against the manifest (file and rendered prompts)."""
    path, m = DIR / f"{profile.name}.jsonl", manifest().get(profile.name)
    if m is None or not path.exists():
        raise FileNotFoundError(f"no canary for profile {profile.name}: python -m bcmvp.lab canary freeze <profile file>")
    text = path.read_text()
    if _sha(text) != m["file_sha"]:
        raise ValueError(f"canary file {path.name} was edited after it was frozen")
    scenarios = [LabScenario.from_dict(json.loads(line)) for line in text.splitlines()]
    if prompt_sha(profile, scenarios) != m["prompt_sha"]:
        raise ValueError(f"the prompts of canary {profile.name} no longer render as frozen (prompt wording or profile text "
                         "changed): old canary runs are not comparable with new ones")
    return scenarios


def run(cfg: dict, cache_root: Path | None = None) -> list[dict]:
    """Ask every canary prompt of the config's profile `samples` times (default 4) per model.
    Returns one ledger entry per model (not yet appended). Config: profile, models, samples.
    `choices` and `cheapest` store offers by their key (`scenario.offer_key`), so two runs stay
    comparable whatever the offers are called on screen."""
    profile = load_profile(ROOT / cfg["profile"])
    scenarios = load(profile)
    models = model_specs(cfg["models"], profile)
    samples = int(cfg.get("samples", 4))
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    cache = Path(cache_root or ROOT / "cache" / "canary") / started.replace(":", "")     # fresh: never reuse old answers

    async def go() -> list[dict]:
        client = LLMClient(cache, scripted=scripted_agents(profile, models))
        from .reply import AnswerOnly              # reasoning a model wrote in front of its answer is cut off (lab/reply.py)
        try:
            return await run_decisions(AnswerOnly(client), profile, scenarios, models, samples)
        finally:
            await client.aclose()

    rows = asyncio.run(go())
    by_id = {sc.scenario_id: sc for sc in scenarios}
    out = []
    for m in models:
        mine = [r for r in rows if r["model"] == m.name]
        choices: dict[str, list] = {sid: [None] * samples for sid in by_id}
        for r in mine:
            if r.get("parse_ok"):
                sc = by_id[r["scenario_id"]]
                choices[sc.scenario_id][r["sample"]] = "NONE" if r["choice"] == "NONE" else offer_key(sc.offer(r["choice"]))
        out.append({"kind": "canary", "profile": profile.name, "canary_sha": manifest()[profile.name]["file_sha"][:16],
                    "model": m.name, "model_id": m.model, "reasoning": m.reasoning, "provider": m.provider,
                    "started": started, "commit": git_commit(), "samples": samples, "calls": len(mine),
                    "parse_ok": sum(bool(r.get("parse_ok")) for r in mine), "usd": round(sum(r["usd"] for r in mine), 4),
                    "choices": choices, "cheapest": {sc.scenario_id: offer_key(min(sc.offers, key=lambda o: o.price)) for sc in scenarios}})
    return out


def read(path: Path | None = None) -> list[dict]:
    path = path or LEDGER
    return [json.loads(line) for line in path.open()] if path.exists() else []


def append(e: dict, path: Path | None = None) -> bool:
    """Append one canary run (identified by profile, model and start time; twice does nothing)."""
    path = path or LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    if any(all(x.get(k) == e[k] for k in ("profile", "model", "started")) for x in read(path)):
        return False
    with path.open("a") as f:
        f.write(json.dumps(e, sort_keys=True) + "\n")
    return True


def previous(e: dict, path: Path | None = None) -> dict | None:
    """The latest earlier run of the same model name on the same canary."""
    older = [x for x in read(path) if x["profile"] == e["profile"] and x["model"] == e["model"]
             and x["canary_sha"] == e["canary_sha"] and x["started"] < e["started"]]
    return max(older, key=lambda x: x["started"]) if older else None


READINGS = ("changed_picks", "cheapest_share", "no_purchase")
ALPHA = 0.05 / len(READINGS)      # three readings share one 5% false-alarm budget (Bonferroni)


def _boot(v: np.ndarray, reps: int, rng: np.random.Generator) -> tuple[float, float]:
    means = v[rng.integers(0, len(v), size=(reps, len(v)))].mean(axis=1)
    return float(np.quantile(means, ALPHA / 2)), float(np.quantile(means, 1 - ALPHA / 2))


@estimator("canary_drift")
def compare(before: dict, after: dict, reps: int = 2000, seed: int = 0) -> dict:
    """Did the model's behaviour move between two canary runs? See the module docstring for the three
    readings. `drift` = at least one interval excludes 0; the three intervals share one 5% false-alarm
    budget (each is a 98.3% interval). Scenarios with an unparsed answer in either run are left out
    (their count is reported)."""
    rng = np.random.default_rng(seed)
    a, b, cheapest = before["choices"], after["choices"], before["cheapest"]
    ids = [sid for sid in a if sid in b and None not in a[sid] + b[sid]]
    if len(ids) < 10:
        return {"scenarios": len(ids), "drift": False, "note": "too few scenarios answered in both runs"}
    changed, cheap, none = [], [], []
    for sid in ids:
        between = np.mean([x != y for x in a[sid] for y in b[sid]])
        within = [np.mean([x != y for i, x in enumerate(r[sid]) for y in r[sid][i + 1:]]) for r in (a, b) if len(r[sid]) > 1]
        changed.append(between - (np.mean(within) if within else 0.0))
        cheap.append(np.mean([s == cheapest[sid] for s in b[sid]]) - np.mean([s == cheapest[sid] for s in a[sid]]))
        none.append(np.mean([s == "NONE" for s in b[sid]]) - np.mean([s == "NONE" for s in a[sid]]))
    out = {"scenarios": len(ids), "skipped": len(a) - len(ids), "before": before["started"], "after": after["started"],
           "model_id_before": before.get("model_id"), "model_id_after": after.get("model_id")}
    flags = []
    for name, v in (("changed_picks", changed), ("cheapest_share", cheap), ("no_purchase", none)):
        v = np.array(v, dtype=float)
        lo, hi = _boot(v, reps, rng)
        # changed_picks can only mean drift when it is ABOVE 0 (picks cannot agree "too well")
        out[name] = {"value": float(v.mean()), "lo": lo, "hi": hi, "moved": bool(lo > 0 or (hi < 0 and name != "changed_picks"))}
        if out[name]["moved"]:
            flags.append(name)
    out["drift"], out["flags"] = bool(flags), flags
    return out


def markdown(e: dict, cmp: dict | None) -> str:
    L = [f"canary {e['profile']} | model `{e['model']}` ({e.get('model_id') or e['provider']}) | {e['started']} | "
         f"{e['parse_ok']}/{e['calls']} answers parsed | ${e['usd']}"]
    if cmp is None:
        return L[0] + "\nfirst run of this model on this canary: this is its baseline."
    if "note" in cmp:
        return L[0] + f"\n{cmp['note']}"
    L.append(f"compared with the run of {cmp['before']} ({cmp['scenarios']} scenarios):")
    text = {"changed_picks": "picks changed beyond the model's own repeat noise", "cheapest_share": "share that buys the cheapest offer",
            "no_purchase": "share that buys nothing"}
    for k, label in text.items():
        r = cmp[k]
        L.append(f"  {label}: {100 * r['value']:+.1f} points [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]" + ("  <-- moved" if r["moved"] else ""))
    L.append("DRIFT: re-run the panel before trusting older numbers for this model." if cmp["drift"] else "no drift detected.")
    return "\n".join(L)
