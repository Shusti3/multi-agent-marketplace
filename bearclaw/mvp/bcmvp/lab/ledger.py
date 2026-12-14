"""Cumulative run ledger: one line per run, kept in git (ledger/runs.jsonl).

Why: results from a model are only comparable over time if we can see every run that was made, on
which code, profile and model version, and what it cost. The ledger is append-only. Real-model runs
are appended automatically; scripted runs only when asked (they would only add noise).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .run import ROOT

LEDGER = ROOT / "ledger" / "runs.jsonl"


def entry(manifest: dict, primary: dict | None = None, extra: dict | None = None) -> dict:
    models = manifest.get("models", [])
    return {
        "run": manifest["run"], "started": manifest.get("started"), "commit": manifest.get("commit"),
        "profile": manifest.get("profile"), "profile_sha": manifest.get("profile_sha"),
        "kind": "scripted" if all(m.get("provider") == "scripted" for m in models) else "real",
        "models": [{k: m.get(k) for k in ("name", "model", "reasoning")} for m in models],
        "n_scenarios": manifest.get("n_scenarios"), "samples": manifest.get("samples"),
        "n_decisions": manifest.get("n_decisions"), "parse_ok": manifest.get("parse_ok"),
        "errors": manifest.get("errors"), "usd": manifest.get("usd"),
        "primary": primary, **(extra or {}),
    }


def append(e: dict, path: Path | None = None) -> bool:
    """Append one entry. A run is identified by (run, started): appending it twice does nothing."""
    path = path or LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    if any(x.get("run") == e["run"] and x.get("started") == e["started"] for x in read(path)):
        return False
    with path.open("a") as f:
        f.write(json.dumps(e, sort_keys=True, default=str) + "\n")
    return True


def read(path: Path | None = None) -> list[dict]:
    path = path or LEDGER
    return [json.loads(line) for line in path.open()] if path.exists() else []


def table(path: Path | None = None) -> pd.DataFrame:
    rows = [{**{k: e.get(k) for k in ("started", "run", "kind", "profile", "commit", "n_decisions", "usd")},
             "models": ", ".join(m["name"] for m in e.get("models", [])),
             "primary": (e.get("primary") or {}).get("value")} for e in read(path)]
    return pd.DataFrame(rows)
