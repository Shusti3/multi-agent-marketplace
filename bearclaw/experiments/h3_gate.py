"""H3 calibration gate runner.

python bearclaw/experiments/h3_gate.py --suppliers equilibrium --seeds 3            # dry run, no LLM
python bearclaw/experiments/h3_gate.py --suppliers llm --seeds 10 --ns 1 2 3 5 8    # the gate (LLM suppliers)

One run = one tender with n suppliers (fresh Postgres schema per run, kept for audit).
Writes one JSON line per run to bearclaw/runs/h3_<tag>.jsonl and prints the award/estimate curve next to
the equilibrium benchmark and the EU TED 2024 curve (bearclaw/data/params/opentender_eu.json).
"""
import argparse, asyncio, hashlib, json, math, os, socket, subprocess, sys, tempfile, time
from pathlib import Path

from magentic_marketplace.bearclaw import h3
from magentic_marketplace.experiments.run_experiment import load_businesses_from_yaml, load_customers_from_yaml
from magentic_marketplace.marketplace.agents import BusinessAgent
from magentic_marketplace.marketplace.protocol.protocol import SimpleMarketplaceProtocol
from magentic_marketplace.platform.database import connect_to_postgresql_database
from magentic_marketplace.platform.launcher import AgentLauncher, MarketplaceLauncher

ROOT = Path(__file__).resolve().parents[2]
TED = json.loads((ROOT / "bearclaw/data/params/opentender_eu.json").read_text())["award_over_estimate_median_by_bids"]
TED_N = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6-7": 6.5, "8-10": 9, "11+": 12}


POLL = 2.0


async def one_run(n, seed, a, suppliers, tag):
    name = f"h3_{tag}_n{n}_s{seed}"
    os.environ["MM_SELLER_MODE"] = "tender"
    os.environ["MM_TENDER_N"] = str(n)
    with tempfile.TemporaryDirectory() as d:
        cs = h3.world(Path(d), n, seed, a)
        businesses = load_businesses_from_yaml(Path(d) / "businesses")
        customers = load_customers_from_yaml(Path(d) / "customers")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    launcher = MarketplaceLauncher(
        protocol=SimpleMarketplaceProtocol(),
        database_factory=lambda: connect_to_postgresql_database(
            schema=name, host="localhost", port=5432, password="postgres", min_size=1, max_size=4, mode="override"),
        host="127.0.0.1", port=port, server_log_level="warning", experiment_name=name)
    t0 = time.time()
    async with launcher:
        if suppliers == "equilibrium":
            biz = [h3.EquilibriumSupplier(b, launcher.server_url, n=n) for b in businesses]
        else:
            biz = [BusinessAgent(b, launcher.server_url) for b in businesses]
        polls = 15 if suppliers == "equilibrium" else 30 + 12 * n   # LLM suppliers are rate-limited
        buyer = h3.ScriptedRFQBuyer(customers[0], launcher.server_url, n_expected=n, seed=seed,
                                    max_polls=polls, polling_interval=POLL, max_steps=polls + 10)
        async with AgentLauncher(launcher.server_url) as al:
            await al.run_agents_with_dependencies(primary_agents=[buyer], dependent_agents=biz)
    out = buyer.outcome
    cost = {f"supplier_{i:02d}": c for i, c in enumerate(cs, 1)}
    theory = {b: h3.theory_bid(c, n) for b, c in cost.items()}
    rec = {"run": name, "n": n, "seed": seed, "a": a, "suppliers": suppliers,
           "model": os.getenv("LLM_MODEL") if suppliers == "llm" else None,
           "costs": cost, "bids": out.get("bids", {}), "theory_bids": theory,
           "winner": out.get("winner"), "price": out.get("price"),
           "theory_price": min(theory.values()), "n_responded": out.get("n_responded"),
           "below_cost_bids": sum(1 for b, v in out.get("bids", {}).items() if v < cost[b] - 1e-9),
           "seconds": round(time.time() - t0, 1)}
    return rec


def summarize(recs, a):
    by = {}
    for r in recs:
        if r["price"] is not None:
            by.setdefault(r["n"], []).append(r["price"] / h3.ESTIMATE)
    rows = []
    for n in sorted(by):
        v = sorted(by[n]); med = v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2
        rows.append((n, len(v), round(med, 3), round(h3.expected_award_ratio(n, a), 3)))
    pts = [(math.log(r["n"]), math.log(r["price"] / h3.ESTIMATE)) for r in recs if r["price"]]
    if len({x for x, _ in pts}) > 1:
        mx = sum(x for x, _ in pts) / len(pts); my = sum(y for _, y in pts) / len(pts)
        slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    else:
        slope = None
    return rows, slope


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suppliers", choices=["equilibrium", "llm"], required=True)
    ap.add_argument("--ns", type=int, nargs="+", default=[1, 2, 3, 5, 8])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0, help="first seed (to resume after a quota stop)")
    ap.add_argument("--poll-seconds", type=float, default=2.0)
    ap.add_argument("--a", type=float, default=0.7, help="costs ~ U[a*estimate, estimate]")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    global POLL
    POLL = args.poll_seconds
    tag = args.tag or f"{args.suppliers}_{time.strftime('%Y%m%d_%H%M')}"
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    manifest = hashlib.sha256((ROOT / "bearclaw/data/manifest.yaml").read_bytes()).hexdigest()[:12]
    out = ROOT / f"bearclaw/runs/h3_{tag}.jsonl"
    recs = []

    async def all_runs():                       # one event loop for every run (shared rate limiter state)
        for seed in range(args.seed0, args.seed0 + args.seeds):
            for n in args.ns:                   # same seed -> same cost draws across conditions (paired design)
                rec = await one_run(n, seed, args.a, args.suppliers, tag)
                rec.update(commit=commit, data_manifest=manifest)
                recs.append(rec)
                with out.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"n={n} seed={seed} price={rec['price']} theory={rec['theory_price']} "
                      f"responded={rec['n_responded']}/{n} below_cost={rec['below_cost_bids']} {rec['seconds']}s", flush=True)

    asyncio.run(all_runs())
    rows, slope = summarize(recs, args.a)
    print("\n n | runs | sim median award/estimate | equilibrium | EU TED 2024")
    for n, k, med, th in rows:
        ted = next((v for key, v in TED.items() if key == str(n) or (
            "-" in key and int(key.split("-")[0]) <= n <= int(key.split("-")[1]))), None)
        print(f"{n:2d} | {k:4d} | {med:25.3f} | {th:11.3f} | {ted}")
    print(f"slope log(award/estimate) per log(n): sim {slope if slope is None else round(slope, 4)}; "
          "EU TED -0.1278; gate passes if sign negative and slope in [-0.25, -0.06]")


if __name__ == "__main__":
    main()
