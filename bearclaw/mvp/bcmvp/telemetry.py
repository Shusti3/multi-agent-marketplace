"""CLI: python -m bcmvp.telemetry runs/<experiment> [--run last|all|<run_id>]

Reads runs/<experiment>/calls.jsonl (one line per LLM call, written by core/llm.py) and prints, per
model: throughput (calls/s), latency p50/p95/p99, error and retry rates, cache-hit rate, tokens/s
and cost. The log is append-only; every process that wrote to it has its own run_id.

Line fields: ts (end of the call, epoch s), run_id, model, provider, key (cache key), cached,
latency_s (the successful try), total_s (queue wait + all tries + backoff), tokens_in, tokens_out,
usd, attempts (0 for a cache hit), status (HTTP status of the last try), error.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def load(exp: str | Path, run: str = "last") -> pd.DataFrame:
    df = pd.read_json(Path(exp) / "calls.jsonl", lines=True, dtype={"run_id": str})
    if run == "last":
        run = df["run_id"].iloc[-1]
    return df if run == "all" else df[df["run_id"] == run]


def _row(name: str, g: pd.DataFrame) -> dict:
    live = g[~g["cached"]]
    ok = live[live["error"].isna()]
    window = max(float(g["ts"].max() - (g["ts"] - g["total_s"]).min()), 1e-9)
    tokens = int(live["tokens_in"].sum() + live["tokens_out"].sum())
    q = ok["latency_s"].quantile([0.5, 0.95, 0.99]) if len(ok) else pd.Series([float("nan")] * 3, index=[0.5, 0.95, 0.99])
    return {
        "model": name, "calls": len(g), "window_s": round(window, 2), "calls_per_s": round(len(g) / window, 1),
        "cache_hit_rate": round(float(g["cached"].mean()), 4),
        "live_calls": len(live),
        "error_rate": round(float(live["error"].notna().mean()), 4) if len(live) else 0.0,
        "retry_rate": round(float((live["attempts"] > 1).mean()), 4) if len(live) else 0.0,  # live calls that needed more than one try
        "retries_per_call": round(float((live["attempts"] - 1).clip(lower=0).mean()), 3) if len(live) else 0.0,
        "latency_p50_s": round(float(q[0.5]), 3), "latency_p95_s": round(float(q[0.95]), 3), "latency_p99_s": round(float(q[0.99]), 3),
        "tokens_in": int(live["tokens_in"].sum()), "tokens_out": int(live["tokens_out"].sum()),
        "tokens_per_s": round(tokens / window, 1),
        "usd": round(float(live["usd"].sum()), 4),
        "usd_per_1k_calls": round(1000 * float(live["usd"].sum()) / len(live), 4) if len(live) else 0.0,
    }


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per model plus an "ALL" row (when there is more than one model)."""
    rows = [_row(m, g) for m, g in df.groupby("model")]
    if len(rows) > 1:
        rows.append(_row("ALL", df))
    return pd.DataFrame(rows)


def errors(df: pd.DataFrame) -> pd.DataFrame:
    """Failed calls by model, HTTP status and error type."""
    e = df[df["error"].notna()]
    return (e.assign(kind=e["error"].astype(str).str.split(":").str[0]).groupby(["model", "status", "kind"], dropna=False)
            .size().rename("calls").reset_index())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", type=Path)
    ap.add_argument("--run", default="last", help="last (default), all, or a run_id from calls.jsonl")
    a = ap.parse_args()
    df = load(a.exp, a.run)
    print(f"{a.exp.name}: {len(df)} calls, run(s): {', '.join(df['run_id'].unique())}\n")
    print(summarize(df).T.to_markdown(headers=[]))
    err = errors(df)
    if len(err):
        print("\nErrors:\n" + err.to_markdown(index=False))


if __name__ == "__main__":
    main()
