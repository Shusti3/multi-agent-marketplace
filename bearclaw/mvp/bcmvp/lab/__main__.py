"""Command line of the lab: python -m bcmvp.lab <command> ...   (see LAB.md)."""

from __future__ import annotations

import argparse

from . import estimate
from .run import load_run, run_config


def cmd_run(a: argparse.Namespace) -> None:
    run_dir = run_config(a.config)
    print(f"run folder: {run_dir}")
    cmd_report(argparse.Namespace(run_dir=str(run_dir), reps=a.reps))


def cmd_report(a: argparse.Namespace) -> None:
    profile, scenarios, decisions, manifest = load_run(a.run_dir)
    df = estimate.long_rows(profile, scenarios, decisions)
    print(f"{manifest['run']}: profile {profile.name}, {manifest['n_scenarios']} scenarios, "
          f"{len(decisions)} decisions, ${manifest.get('usd', 0)}")
    for model, g in df.groupby("model"):
        t = estimate.value_table(profile, g, reps=a.reps)
        print(f"\nmodel {model} ({t.attrs['n_decisions']} decisions): value of each offer field")
        print(t[["term", "coef", "price_equiv", "pe_lo", "pe_hi"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main() -> None:
    p = argparse.ArgumentParser(prog="bcmvp.lab")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a lab config and print the report")
    r.add_argument("config")
    r.add_argument("--reps", type=int, default=200)
    r.set_defaults(fn=cmd_run)
    r = sub.add_parser("report", help="report on an existing run folder")
    r.add_argument("run_dir")
    r.add_argument("--reps", type=int, default=200)
    r.set_defaults(fn=cmd_report)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
