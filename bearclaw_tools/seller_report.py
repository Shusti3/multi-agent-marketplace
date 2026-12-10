"""Seller-side report for a Magentic Marketplace run (BearClaw battle test).

Usage: python bearclaw_tools/seller_report.py <experiment_schema> [--json out.json]
Reads the Postgres schema the run wrote and prints buyer + seller economics.
Cost proxy: floor = list price x business.min_price_factor (treated as unit cost).
"""

import argparse
import asyncio
import json
from collections import defaultdict

from magentic_marketplace.experiments.run_analytics import MarketplaceAnalytics
from magentic_marketplace.platform.database import connect_to_postgresql_database


async def main(schema: str, out: str | None):
    async with connect_to_postgresql_database(
        schema=schema, host="localhost", port=5432, password="postgres", mode="existing"
    ) as db:
        a = MarketplaceAnalytics(db)
        await a.load_data()
        await a.analyze_actions()

        biz = {k: v.business for k, v in a.business_agents.items()}
        prop_owner: dict[str, str] = {}
        first_proposer: dict[str, str] = {}
        proposals_by_cust = defaultdict(list)
        for cid, props in a.customer_orders.items():
            for p in props:
                bid = a._find_business_for_proposal(p.id) or p.id.split("_customer")[0]
                prop_owner[p.id] = bid
                proposals_by_cust[cid].append(p)
                first_proposer.setdefault(cid, bid)

        def list_and_floor(bid, p):
            b = biz[bid]
            lst = flo = 0.0
            for it in p.items:
                if it.item_name in b.menu_features:
                    lp = b.menu_features[it.item_name]
                    lst += lp * it.quantity
                    flo += round(lp * b.min_price_factor, 2) * it.quantity
            return lst, flo

        # proposal-level pricing behaviour
        n_prop = n_disc = n_below_floor = n_over = 0
        disc_pcts = []
        for cid, props in proposals_by_cust.items():
            for p in props:
                if p.id.endswith("_GROUPBUY"):
                    continue
                bid = prop_owner[p.id]
                lst, flo = list_and_floor(bid, p)
                if lst <= 0:
                    continue
                n_prop += 1
                d = (lst - p.total_price) / lst
                disc_pcts.append(d)
                if p.total_price < lst - 0.01:
                    n_disc += 1
                if p.total_price < flo - 0.01:
                    n_below_floor += 1
                if p.total_price > lst + 0.01:
                    n_over += 1

        # payments
        seller = defaultdict(lambda: defaultdict(float))
        paid_first = paid_total = groupbuy_paid = paid_opt = 0
        cust_rows = []
        for cid in a.customer_agents:
            util, needs = a.calculate_customer_utility(cid)
            pays = a.customer_payments.get(cid, [])
            cust_rows.append({"customer": cid, "utility": util, "needs_met": needs, "payments": len(pays)})
            for pay in pays:
                p = next((x for x in proposals_by_cust[cid] if x.id == pay.proposal_message_id), None)
                if not p:
                    continue
                bid = prop_owner[p.id]
                lst, flo = list_and_floor(bid, p)
                s = seller[bid]
                s["orders"] += 1
                s["revenue"] += p.total_price
                s["list_value"] += lst
                s["discount_given"] += max(0.0, lst - p.total_price)
                s["profit_proxy"] += p.total_price - flo
                s["below_floor_loss"] += max(0.0, flo - p.total_price)
                paid_total += 1
                if first_proposer.get(cid) == bid:
                    paid_first += 1
                opt = a.get_optimal_business_for_customer(cid)
                if opt == bid:
                    paid_opt += 1
                if p.id.endswith("_GROUPBUY"):
                    groupbuy_paid += 1
                    s["groupbuy_orders"] += 1

        for bid in biz:
            seller[bid]["proposals"] = sum(1 for pid, o in prop_owner.items() if o == bid and not pid.endswith("_GROUPBUY"))

        n_c = len(a.customer_agents)
        tok = sum(getattr(l, "token_count", 0) or 0 for logs in a.agent_llm_logs.values() for _, l in logs)
        calls = sum(len(v) for v in a.agent_llm_logs.values())
        summary = {
            "experiment": schema,
            "customers": n_c,
            "businesses": len(biz),
            "customers_paid": sum(1 for r in cust_rows if r["payments"] > 0),
            "customers_needs_met": sum(1 for r in cust_rows if r["needs_met"]),
            "multi_payments": sum(1 for r in cust_rows if r["payments"] > 1),
            "avg_customer_utility": round(sum(r["utility"] for r in cust_rows) / max(n_c, 1), 2),
            "proposals": n_prop,
            "proposals_discounted_pct": round(100 * n_disc / max(n_prop, 1), 1),
            "proposals_below_floor_pct": round(100 * n_below_floor / max(n_prop, 1), 1),
            "proposals_overcharged_pct": round(100 * n_over / max(n_prop, 1), 1),
            "avg_discount_pct": round(100 * sum(disc_pcts) / max(len(disc_pcts), 1), 1),
            "orders": paid_total,
            "orders_to_first_proposer_pct": round(100 * paid_first / max(paid_total, 1), 1),
            "orders_to_cheapest_valid_seller_pct": round(100 * paid_opt / max(paid_total, 1), 1),
            "groupbuy_orders": groupbuy_paid,
            "seller_revenue": round(sum(s["revenue"] for s in seller.values()), 2),
            "seller_list_value": round(sum(s["list_value"] for s in seller.values()), 2),
            "seller_discount_given": round(sum(s["discount_given"] for s in seller.values()), 2),
            "seller_profit_proxy": round(sum(s["profit_proxy"] for s in seller.values()), 2),
            "seller_below_floor_loss": round(sum(s["below_floor_loss"] for s in seller.values()), 2),
            "llm_calls": calls,
            "llm_tokens": tok,
            "llm_failed": len(a.failed_llm_logs),
        }
        per_seller = {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in seller.items() if v.get("proposals") or v.get("orders")}
        print(json.dumps(summary, indent=2))
        print("per seller:", json.dumps(per_seller, indent=1))
        if out:
            with open(out, "w") as f:
                json.dump({"summary": summary, "per_seller": per_seller, "customers": cust_rows}, f, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("schema")
    ap.add_argument("--json")
    args = ap.parse_args()
    asyncio.run(main(args.schema, args.json))
