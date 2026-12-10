"""Deterministic data checks + calibration parameters (no LLM).

python bearclaw/data/profile.py --root ~/BearClaw/data [--only online_retail_ii olist]

For each dataset it writes:
  bearclaw/data/params/<dataset>.json   numbers the simulator worlds are calibrated from
  bearclaw/data/cards/<dataset>.md      human-readable data card: checks, quirks, what it can/can't support
Every check is either a reproduction of a published number (pass/fail) or a sanity rule.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent


def check(name, ok, detail):
    return {"check": name, "pass": bool(ok), "detail": detail}


def online_retail_ii(root):
    x = pd.read_excel(root / "raw/online_retail_ii/online_retail_II.xlsx", sheet_name=None,
                      dtype={"Invoice": str, "StockCode": str})
    df = pd.concat(x.values(), ignore_index=True)
    checks = [check("published row count 1,067,371", len(df) == 1067371, f"rows={len(df)}"),
              check("dates 2009-12-01..2011-12-09",
                    str(df.InvoiceDate.min().date()) == "2009-12-01" and str(df.InvoiceDate.max().date()) == "2011-12-09",
                    f"{df.InvoiceDate.min()}..{df.InvoiceDate.max()}")]
    overlap = df.duplicated().sum()
    canc = df.Invoice.str.startswith("C")
    product = df.StockCode.str.match(r"^\d{5}")
    cl = df[~canc & (df.Quantity > 0) & (df.Price > 0) & df["Customer ID"].notna() & product].drop_duplicates().copy()
    cl["rev"] = cl.Quantity * cl.Price
    inv = cl.groupby("Customer ID").Invoice.nunique()
    y1 = set(cl[cl.InvoiceDate < "2010-12-01"]["Customer ID"]); y2 = set(cl[cl.InvoiceDate >= "2010-12-01"]["Customer ID"])
    r = cl.groupby("Customer ID").rev.sum().sort_values(ascending=False)
    # volume tiers: price relative to the SKU-month list (max) price, by line quantity
    cl["relp"] = cl.Price / cl.groupby(["StockCode", cl.InvoiceDate.dt.to_period("M")]).Price.transform("max")
    bins = [0, 1, 5, 11, 23, 47, 95, 1e9]; labels = ["1", "2-5", "6-11", "12-23", "24-47", "48-95", "96+"]
    tier = cl.groupby(pd.cut(cl.Quantity, bins, labels=labels), observed=True).relp.median().round(3).to_dict()
    sd = cl.groupby(["StockCode", cl.InvoiceDate.dt.date]).agg(np_=("Price", "nunique"), nc=("Customer ID", "nunique"))
    sd = sd[sd.nc >= 2]
    ib = cl.groupby("Invoice").rev.sum()
    checks += [check("exact duplicate rows flagged (sheet overlap 2010-12-01..09)", overlap > 0, f"duplicates={overlap}"),
               check("cancellations are a minority", canc.mean() < 0.05, f"C-invoice rows={canc.mean():.2%}")]
    params = {
        "rows_raw": len(df), "rows_clean": len(cl), "customers": int(cl["Customer ID"].nunique()),
        "skus": int(cl.StockCode.nunique()), "invoices": int(cl.Invoice.nunique()),
        "missing_customer_id_share": round(float(df["Customer ID"].isna().mean()), 4),
        "repeat_customers_2plus_invoices": round(float((inv >= 2).mean()), 3),
        "year1_to_year2_retention": round(len(y1 & y2) / len(y1), 3),
        "top10pct_customer_revenue_share": round(float(r.head(len(r) // 10).sum() / r.sum()), 3),
        "invoice_value_median_gbp": round(float(ib.median()), 2), "invoice_value_mean_gbp": round(float(ib.mean()), 2),
        "price_vs_list_by_line_qty_median": tier,
        "sku_days_2plus_buyers_with_price_dispersion": round(float((sd.np_ > 1).mean()), 3),
        "invoice_interval_days_median": float(cl.groupby("Customer ID").InvoiceDate.apply(
            lambda s: s.drop_duplicates().sort_values().diff().dt.days.median()).median()),
    }
    notes = ["Volume tiers exist; per-customer haggling does not (price differences follow quantity).",
             "No lost deals in the data: win rate must be simulated.", "No cost data: margin needs an assumed cost ratio."]
    return params, checks, notes


def olist(root):
    d = root / "raw/olist/src/datasets"
    o = pd.read_csv(d / "olist_orders_dataset.csv", parse_dates=[
        "order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"])
    it = pd.read_csv(d / "olist_order_items_dataset.csv")
    rv = pd.read_csv(d / "olist_order_reviews_dataset.csv")
    checks = [check("published order count 99,441", len(o) == 99441, f"orders={len(o)}")]
    dl = o[o.order_status.eq("delivered") & o.order_delivered_customer_date.notna()].copy()
    dl["promised"] = (dl.order_estimated_delivery_date - dl.order_purchase_timestamp).dt.total_seconds() / 86400
    dl["actual"] = (dl.order_delivered_customer_date - dl.order_purchase_timestamp).dt.total_seconds() / 86400
    dl["slack"] = dl.promised - dl.actual
    late = dl.order_delivered_customer_date.dt.normalize() > dl.order_estimated_delivery_date
    rs = rv.groupby("order_id").review_score.mean()
    dl = dl.join(rs, on="order_id")
    per_seller = it.merge(dl[["order_id", "slack"]], on="order_id").groupby("seller_id").slack.agg(["median", "size"])
    per_seller = per_seller[per_seller["size"] >= 30]
    checks.append(check("no negative actual delivery times", (dl.actual >= 0).all(), f"min actual={dl.actual.min():.2f}d"))
    params = {
        "delivered_orders": len(dl), "sellers": int(it.seller_id.nunique()),
        "promised_days_median": round(float(dl.promised.median()), 1), "actual_days_median": round(float(dl.actual.median()), 1),
        "late_share": round(float(late.mean()), 4), "late_7plus_days_share": round(float((dl.slack < -7).mean()), 4),
        "review_score_on_time": round(float(dl[~late].review_score.mean()), 2),
        "review_score_late": round(float(dl[late].review_score.mean()), 2),
        "seller_median_slack_days_quantiles": per_seller["median"].quantile([.1, .5, .9]).round(1).to_dict(),
        "sellers_with_30plus_items": len(per_seller),
        "freight_share_of_item_price_median": round(float((it.freight_value / it.price).median()), 3),
    }
    notes = ["Olist pads promises (actual far shorter than promised): a 'conservative seller' baseline, not over-promising.",
             "Review score after a late delivery is the measurable cost of a broken promise.",
             "B2C marketplace: transfer to B2B only as delivery-promise behaviour, not as prices."]
    return params, checks, notes


DATASETS = {"online_retail_ii": online_retail_ii, "olist": olist}


def write(name, params, checks, notes):
    (HERE / "params").mkdir(exist_ok=True); (HERE / "cards").mkdir(exist_ok=True)
    (HERE / f"params/{name}.json").write_text(json.dumps(params, indent=2, default=str))
    lines = [f"# Data card: {name}", "", "Generated by `bearclaw/data/profile.py`; do not edit by hand.", "", "## Checks", ""]
    lines += [f"- {'PASS' if c['pass'] else 'FAIL'}: {c['check']} ({c['detail']})" for c in checks]
    lines += ["", "## Calibration parameters", "", "```json", json.dumps(params, indent=2, default=str), "```", "", "## Notes", ""]
    lines += [f"- {n}" for n in notes]
    (HERE / f"cards/{name}.md").write_text("\n".join(lines) + "\n")
    print(name, "checks:", sum(c["pass"] for c in checks), "/", len(checks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True, type=Path); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    for n in a.only or DATASETS:
        write(n, *DATASETS[n](a.root.expanduser()))
