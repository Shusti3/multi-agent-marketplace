"""Command line of the lab: python -m bcmvp.lab <command> ...   (see LAB.md)."""

from __future__ import annotations

import argparse

from . import ledger, report
from .run import run_config


def cmd_run(a: argparse.Namespace) -> None:
    run_dir = run_config(a.config)
    print(f"run folder: {run_dir}\n")
    cmd_report(argparse.Namespace(run_dir=str(run_dir), reps=a.reps, ledger=a.ledger))


def cmd_report(a: argparse.Namespace) -> None:
    rep = report.write(a.run_dir, reps=a.reps)
    print(rep["markdown"])
    e = ledger.entry(rep["manifest"], primary=rep["primary"])
    if e["kind"] == "real" or a.ledger:      # real-model runs always enter the ledger
        print("ledger: appended" if ledger.append(e) else "ledger: already there")


def cmd_ledger(a: argparse.Namespace) -> None:
    t = ledger.table()
    print(t.to_string(index=False) if len(t) else "ledger is empty")


def cmd_selfcheck(a: argparse.Namespace) -> None:
    from . import recovery
    ok = recovery.run_all(verbose=True)
    raise SystemExit(0 if ok else 1)


def cmd_fees(a: argparse.Namespace) -> None:
    from . import online
    from .profile import load_profile
    from .run import ROOT
    rows = online.fee_response(load_profile(ROOT / a.profile), [float(x) for x in a.fees.split(",")], n=a.episodes)
    print("fee    profit/episode  price  win rate  profit kept  loss won back by re-pricing")
    for r in rows:
        rec = "   n/a" if r["recovered"] != r["recovered"] else f"{100 * r['recovered']:5.0f}%"
        print(f"{100 * r['fee']:3.0f}%   {r['profit']:.4f}          {r['price']:.3f}  {100 * r['win_rate']:5.1f}%    "
              f"{100 * r['kept']:5.1f}%       {rec}")


def cmd_sellers(a: argparse.Namespace) -> None:
    from . import seller
    run_dir, _ = seller.run_config(a.config)
    print((run_dir / "sellers.md").read_text())


def main() -> None:
    p = argparse.ArgumentParser(prog="bcmvp.lab")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn, arg, hlp in (("run", cmd_run, "config", "run a lab config, write report.md, print it"),
                               ("report", cmd_report, "run_dir", "rebuild the report of an existing run folder")):
        r = sub.add_parser(name, help=hlp)
        r.add_argument(arg)
        r.add_argument("--reps", type=int, default=200, help="bootstrap repetitions")
        r.add_argument("--ledger", action="store_true", help="append to the ledger even for a scripted run")
        r.set_defaults(fn=fn)
    sub.add_parser("ledger", help="print the cumulative run ledger").set_defaults(fn=cmd_ledger)
    sub.add_parser("selfcheck", help="run every estimator on scripted data with a known answer").set_defaults(fn=cmd_selfcheck)
    r = sub.add_parser("fees", help="what a channel commission does to the seller's best offer and profit (scripted truth)")
    r.add_argument("profile")
    r.add_argument("--fees", default="0,0.1,0.2,0.3")
    r.add_argument("--episodes", type=int, default=400)
    r.set_defaults(fn=cmd_fees)
    r = sub.add_parser("sellers", help="run the four seller arms of a config and print the score tables")
    r.add_argument("config")
    r.set_defaults(fn=cmd_sellers)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
