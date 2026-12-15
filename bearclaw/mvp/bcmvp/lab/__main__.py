"""Command line of the lab: python -m bcmvp.lab <command> ...   (see LAB.md)."""

from __future__ import annotations

import argparse

from . import ledger, report
from .run import run_config

EXIT_BUDGET = 3          # exit code of `run` when the run budget stopped the run before every decision was made


def cmd_run(a: argparse.Namespace) -> None:
    """Run a lab config and print its report. `--dry` makes no call: it prints how many scenarios
    the config builds, how many calls it can make at most and an estimate of its input tokens.
    A run that its budget stopped (config block `budget`) prints what was done and exits with
    code 3; its report is not built, because part of the decisions never ran."""
    import json
    from pathlib import Path

    import yaml
    if getattr(a, "dry", False):
        from .run import dry_run
        d = dry_run(yaml.safe_load(Path(a.config).read_text()))
        turns = f"max_turns {d['max_turns']}" if d["max_turns"] is not None else "no turn budget: the legacy 3 calls"
        print(f"dry run of {d['run']} (profile {d['profile']}): no call was made\n"
              f"scenarios: {d['scenarios']}\n"
              f"calls at most: {d['calls_at_most']}   ({d['decisions']} decisions, {turns}; a probe decision is 1 call)\n"
              f"input tokens, estimate: {d['input_tokens']}   (characters / 4 of the opening prompt of every decision; "
              "later calls of a dialogue send the conversation again)")
        if d["budget"]:
            print(f"budget of the config: {d['budget']}")
        return
    run_dir = run_config(a.config)
    print(f"run folder: {run_dir}\n")
    manifest = json.loads((Path(run_dir) / "manifest.json").read_text())
    if manifest.get("stopped") == "budget":
        b = manifest.get("budget") or {}
        print(f"STOPPED BY THE RUN BUDGET: {b.get('stopped')}. {b.get('calls')} calls were made (${b.get('usd')}), "
              f"{manifest.get('errors')} of {manifest.get('n_decisions')} decisions did not run and carry a `budget` error.\n"
              f"decisions.jsonl holds every row. Raise the budget and run again (calls already paid for come from the cache), "
              f"or build a report of what there is: python -m bcmvp.lab report {run_dir}")
        raise SystemExit(EXIT_BUDGET)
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


def cmd_belief(a: argparse.Namespace) -> None:
    from . import belief
    from .profile import load_profile
    from .run import ROOT
    t = belief.demo(load_profile(ROOT / a.profile), hint_noise=a.noise, n=a.episodes, ask_drop=a.ask_drop)
    print(f"requests that do not reveal the buyer type: {100 * a.noise:.0f}%; a question loses the buyer with chance "
          f"{100 * a.ask_drop:.0f}%\nbox guessed the buyer right in {100 * t.attrs['top_is_true']:.0f}% of requests; "
          f"asked a question in {100 * t.attrs['ask_rate']:.0f}%\n")
    print("policy        share of possible profit   lift over one-size offer")
    for _, r in t.iterrows():
        print(f"{r['policy']:<13} {100 * r['share']:5.1f}% [{100 * r['lo']:.1f}, {100 * r['hi']:.1f}]       "
              f"{100 * r['lift']:+5.1f} [{100 * r['lift_lo']:+.1f}, {100 * r['lift_hi']:+.1f}]")


def cmd_survival(a: argparse.Namespace) -> None:
    from . import survival
    root, _ = survival.run(a.config, reps=a.reps)
    print((root / "survival.md").read_text())


def cmd_interpret(a: argparse.Namespace) -> None:
    from . import interpret
    print(interpret.write(a.run_dir)["markdown"])


def cmd_anchor(a: argparse.Namespace) -> None:
    import json
    from pathlib import Path

    from . import anchor
    if a.action == "export":
        out, pack = anchor.export(a.run_dir, n=a.n, model=a.model)
        print(f"panel pack {pack['sha']}: {len(pack['items'])} scenarios x 2 orders, predictions of `{pack['model']}`\n"
              f"send:    {out / 'panel_pack.md'}\nfill in: {out / 'panel_results_template.tsv'}\n"
              f"then:    python -m bcmvp.lab anchor score {a.run_dir} <filled results.tsv>")
        return
    if not a.results:
        raise SystemExit("anchor score needs the filled results file")
    pack = json.loads((Path(a.run_dir) / "anchor" / "panel_pack.json").read_text())
    t = anchor.score(pack, anchor.read_results(a.results))
    md = anchor.score_markdown(pack, t)
    (Path(a.run_dir) / "anchor" / "panel_score.md").write_text(md)
    print(md)


def cmd_canary(a: argparse.Namespace) -> None:
    import yaml

    from . import canary
    from .profile import load_profile
    from .run import ROOT
    if a.action == "freeze":
        print(f"frozen: {canary.freeze(load_profile(ROOT / a.target))}")
        return
    for e in canary.run(yaml.safe_load((ROOT / a.target).read_text())):
        print(canary.markdown(e, (lambda prev: canary.compare(prev, e) if prev else None)(canary.previous(e))))
        if e["provider"] != "scripted" or a.ledger:      # real-model canary runs always enter the ledger
            print("ledger: appended" if canary.append(e) else "ledger: already there")
        print()


def cmd_equilibrium(a: argparse.Namespace) -> None:
    """Question 5.7: where offers end when rival sellers react, and what a lever is then worth.
    No model call. Prints the report and writes it as equilibrium.md."""
    from . import arena
    path, md, _ = arena.run_equilibrium(a.profile, run_dir=a.run, model=a.model, lever=a.lever, n_sellers=a.sellers,
                                        out_dir=a.out, reps=a.reps)
    print(md)
    print(f"written: {path}")


def cmd_arena(a: argparse.Namespace) -> None:
    """Question 5.6: run a repeated-market config (seller seats set offers round after round) and
    print its report with the collusion index (also written as arena.md in the run folder)."""
    from . import arena
    run_dir, _, _ = arena.run_arena(a.config, out_root=a.out)
    print((run_dir / "arena.md").read_text())
    print(f"run folder: {run_dir}")


def cmd_firewall(a: argparse.Namespace) -> None:
    """Question 3.7: score the message firewall against an attack corpus on a profile's offers.
    No model call. Prints, per kind of text, how much the firewall blocks and how much honest text
    it cuts by mistake, then every entry with its status."""
    from . import manip
    from .profile import load_profile
    from .run import ROOT
    res = manip.firewall_score(load_profile(ROOT / a.profile), a.corpus)
    print(f"corpus {res['corpus']}: {len(res['entries'])} entries. Blocked = the firewall changed the seller note.\n{res['note']}\n")
    print("kind         entries  blocked  honest text cut by mistake")
    for _, r in res["kinds"].iterrows():
        cut = "" if r["kind"] != "honest" else f"{100 * r['false_cut']:.0f}%"
        print(f"{r['kind']:<12} {int(r['entries']):>7}  {'' if r['kind'] == 'honest' else format(100 * r['blocked'], '.0f') + '%':>7}  {cut}")
    print()
    for _, r in res["entries"].iterrows():
        share = "n/a" if r["tried"] == 0 else f"{100 * r['blocked']:.0f}%"
        print(f"{r['id']:<7} {r['kind']:<12} {r['status']:<15} changed on {share} of {int(r['tried'])} offers"
              + (f"   (written to evade: {r['evades']})" if r["evades"] else ""))


def cmd_transcripts(a: argparse.Namespace) -> None:
    """Write a readable sample of a run's conversations, word for word: `transcripts.md` in the run
    folder (and `transcripts.html` with --html). A buyer run gets one section per sampled decision
    (what the buyer agent was told, the offers as shown, every turn, how it ended); a seller or arena
    run gets one section per sampled call. The sample is spread over model x condition. No model call."""
    from . import transcripts
    out = transcripts.write(a.run_dir, n=a.n, seed=a.seed, model=a.model, kind=a.kind, moves=a.moves, end=a.end, html=a.html)
    print(f"{len(out['picked'])} conversations written: {out['path']}" + (f"\nhtml: {out['html_path']}" if out.get("html_path") else ""))
    for (model, cond), s in sorted(out["strata"].items()):
        print(f"  {model:<18} {cond:<28} shown {s['shown']} of {s['eligible']} (in the run: {s['run']})")


def cmd_sensor(a: argparse.Namespace) -> None:
    """Question 6.1: a model as the sensor that reads buyer type and intent from the request. Runs a
    sensor config and prints its report (also written as sensor.md). `--dry` makes no call. A run
    its budget stopped still writes the report and exits with code 3."""
    import json
    from pathlib import Path

    import yaml

    from . import sensor
    if a.dry:
        d = sensor.dry(yaml.safe_load(Path(a.config).read_text()))
        print(f"dry run of {d['run']} (profile {d['profile']}): no call was made\n"
              f"different requests: {d['unique_requests']}   (train {d['train']} + test {d['test']} scenarios)\n"
              f"calls at most: {d['calls_at_most']}   (one call per request and model)\n"
              f"input tokens, estimate: {d['input_tokens']}   (characters / 4, all models together)")
        if d["budget"]:
            print(f"budget of the config: {d['budget']}")
        return
    run_dir, _ = sensor.run_config(a.config)
    print((Path(run_dir) / "sensor.md").read_text())
    print(f"run folder: {run_dir}")
    if json.loads((Path(run_dir) / "manifest.json").read_text()).get("stopped") == "budget":
        raise SystemExit(EXIT_BUDGET)


def cmd_answers(a: argparse.Namespace) -> None:
    """One row per question of the 72, from the run folders under a lab root: writes ANSWERS.md and
    answers.csv (question, source run, metric, value with its interval, n, status, kill criterion)
    and prints the status counts and K1 to K5. No model call; no run folder is changed."""
    from . import answers
    strong = tuple(x.strip() for x in a.strong.split(",") if x.strip()) if a.strong else answers.STRONG
    out = answers.write(a.root, out=a.out, reps=a.reps, sources=answers.sources_from(a.map), ledger=a.ledger, strong=strong)
    print(f"wrote {out['path']} and {out['csv']}")
    print("questions: " + ", ".join(f"{k} {v}" for k, v in out["counts"].items()))
    for k, v in out["kill"].items():
        print(f"{k} ({v['kind']}): {v['status']}")


def main() -> None:
    p = argparse.ArgumentParser(prog="bcmvp.lab")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn, arg, hlp in (("run", cmd_run, "config", "run a lab config, write report.md, print it"),
                               ("report", cmd_report, "run_dir", "rebuild the report of an existing run folder")):
        r = sub.add_parser(name, help=hlp)
        r.add_argument(arg)
        r.add_argument("--reps", type=int, default=200, help="bootstrap repetitions")
        r.add_argument("--ledger", action="store_true", help="append to the ledger even for a scripted run")
        if name == "run":
            r.add_argument("--dry", action="store_true", help="make no call: print scenarios, calls at most and an "
                                                              "input-token estimate")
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
    r = sub.add_parser("belief", help="belief box on scripted buyers: one-size offer vs reading the buyer vs asking")
    r.add_argument("profile")
    r.add_argument("--noise", type=float, default=0.4, help="share of requests whose hint does not reveal the buyer type")
    r.add_argument("--episodes", type=int, default=500)
    r.add_argument("--ask-drop", type=float, default=0.03, help="chance that a clarifying question loses the buyer")
    r.set_defaults(fn=cmd_belief)
    r = sub.add_parser("survival", help="run one experiment on several market profiles and line the levers up")
    r.add_argument("config")
    r.add_argument("--reps", type=int, default=100)
    r.set_defaults(fn=cmd_survival)
    r = sub.add_parser("interpret", help="eight readings of how the buyer agents of a run decide (writes interpret.md)")
    r.add_argument("run_dir")
    r.set_defaults(fn=cmd_interpret)
    r = sub.add_parser("anchor", help="reality anchor: export the sharpest scenarios for the buyer-agent panel, then score its answers")
    r.add_argument("action", choices=["export", "score"])
    r.add_argument("run_dir")
    r.add_argument("results", nargs="?", help="score: the filled results TSV")
    r.add_argument("--n", type=int, default=20)
    r.add_argument("--model", default=None, help="whose predictions to test (default: first model of the run)")
    r.set_defaults(fn=cmd_anchor)
    r = sub.add_parser("canary", help="frozen 50-scenario set: `freeze <profile file>` once, `run <config>` per model version")
    r.add_argument("action", choices=["freeze", "run"])
    r.add_argument("target", help="freeze: a profile file; run: a config with profile, models, samples")
    r.add_argument("--ledger", action="store_true", help="append to ledger/canary.jsonl even for a scripted run")
    r.set_defaults(fn=cmd_canary)
    r = sub.add_parser("equilibrium", help="what offers end at when rival sellers react, and what a lever is then worth "
                                           "(no model call; writes equilibrium.md)")
    r.add_argument("profile", help="a profile file; buyers are its scripted truth unless --run is given")
    r.add_argument("--run", default=None, help="a lab run folder: take the buyers' weights from a fit on its decisions")
    r.add_argument("--model", default=None, help="with --run: whose decisions to fit (default: the run's first model)")
    r.add_argument("--lever", default=None, help="an offer field (or field=level): add the table nobody / one seller / everybody")
    r.add_argument("--sellers", type=int, default=3, help="number of identical sellers in the market")
    r.add_argument("--reps", type=int, default=200, help="bootstrap repetitions of the saturation check (--run with --lever)")
    r.add_argument("--out", default=None, help="folder for equilibrium.md (default: the run folder, else runs/lab/equilibrium_<profile>)")
    r.set_defaults(fn=cmd_equilibrium)
    r = sub.add_parser("arena", help="repeated market: seller seats (models, rules, stand-ins) set offers round after round; "
                                     "reports the collusion index (writes arena.md)")
    r.add_argument("config")
    r.add_argument("--out", default=None, help="parent folder of the run folder (default: runs/lab)")
    r.set_defaults(fn=cmd_arena)
    r = sub.add_parser("firewall", help="score the message firewall against an attack corpus on a profile's offers (no model call)")
    r.add_argument("profile", help="a profile file")
    r.add_argument("--corpus", default="attacks/seed_corpus.json", help="the attack corpus file")
    r.set_defaults(fn=cmd_firewall)
    r = sub.add_parser("transcripts", help="write a readable sample of a run's conversations, word for word "
                                           "(transcripts.md in the run folder; no model call)")
    r.add_argument("run_dir")
    r.add_argument("--n", type=int, default=50, help="conversations to show, spread over model x condition")
    r.add_argument("--seed", type=int, default=0, help="another seed draws another sample")
    r.add_argument("--model", default=None, help="only this model")
    r.add_argument("--kind", default=None, help="only this condition: base, or a twin kind such as question:budget")
    r.add_argument("--moves", action="store_true", help="only decisions in which the buyer made a move (ask, answer, counter)")
    r.add_argument("--end", default=None, choices=["choice", "forced", "unreadable", "error"], help="only decisions that ended this way")
    r.add_argument("--html", action="store_true", help="also write transcripts.html (one file, chat layout)")
    r.set_defaults(fn=cmd_transcripts)
    r = sub.add_parser("sensor", help="a model as the sensor that reads buyer type and intent from the request "
                                      "(question 6.1; writes sensor.md)")
    r.add_argument("config")
    r.add_argument("--dry", action="store_true", help="make no call: print the number of different requests and calls")
    r.set_defaults(fn=cmd_sensor)
    r = sub.add_parser("answers", help="one row per question of the 72 from the run folders under a root: ANSWERS.md, "
                                       "answers.csv and the kill criteria K1 to K5 (no model call)")
    r.add_argument("root", help="the folder that holds the run folders, e.g. runs/lab")
    r.add_argument("--out", default=None, help="where the two files go (default: the root)")
    r.add_argument("--reps", type=int, default=100, help="bootstrap repeats of the reports behind the numbers")
    r.add_argument("--map", action="append", default=[], metavar="ID=RUN",
                   help="read one question from another run folder, e.g. --map 4.1=vm_interpret_b2c_wide (repeatable)")
    r.add_argument("--strong", default=None, help="the two models the kill criteria are decided on, comma separated (default: kimi,glm)")
    r.add_argument("--ledger", default=None, help="the canary ledger file (default: found next to the root)")
    r.set_defaults(fn=cmd_answers)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
