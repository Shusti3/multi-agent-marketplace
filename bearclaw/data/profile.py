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


def dataco(root):
    d = pd.read_csv(root / "raw/dataco/DataCoSupplyChainDataset.csv", encoding="latin-1")
    checks = [check("Mendeley shape 180,519 rows x 53 columns", d.shape == (180519, 53), f"shape={d.shape}")]
    d["od"] = pd.to_datetime(d["order date (DateOrders)"], format="%m/%d/%Y %H:%M")
    sched = d.groupby("Shipping Mode")["Days for shipment (scheduled)"].agg(["min", "max"])
    fixed = bool((sched["min"] == sched["max"]).all())
    late = d["Days for shipping (real)"] > d["Days for shipment (scheduled)"]
    leak = bool((d.Late_delivery_risk == late.astype(int)).all())
    status_leak = pd.crosstab(d["Delivery Status"], d.Late_delivery_risk)
    region_late = d.groupby("Order Region").Late_delivery_risk.mean()
    orders = d.drop_duplicates("Order Id")
    daily = orders.groupby(orders.od.dt.date).size()
    masked = {c: d[c].astype(str).str.fullmatch(r"X+").mean() for c in ["Customer Email", "Customer Password"]}
    checks += [
        check("WARN realism: promised days vary within a shipping mode", not fixed, sched.to_dict("index")),
        check("WARN leakage: late label is not just real>scheduled", not leak, f"identical={leak}"),
        check("WARN realism: late rate varies by region", region_late.std() > 0.03,
              f"region late-rate range {region_late.min():.3f}-{region_late.max():.3f}"),
        check("personal columns are masked", min(masked.values()) > 0.99, {k: round(v, 4) for k, v in masked.items()}),
    ]
    params = {
        "rows": len(d), "orders": int(d["Order Id"].nunique()), "customers": int(d["Customer Id"].nunique()),
        "products": int(d["Product Card Id"].nunique()),
        "date_range": [str(d.od.min().date()), str(d.od.max().date())],
        "late_share": round(float(d.Late_delivery_risk.mean()), 4),
        "late_share_by_mode": d.groupby("Shipping Mode").Late_delivery_risk.mean().round(3).to_dict(),
        "mode_mix": d["Shipping Mode"].value_counts(normalize=True).round(3).to_dict(),
        "scheduled_days_by_mode": sched["max"].to_dict(),
        "real_days_by_mode_mean": d.groupby("Shipping Mode")["Days for shipping (real)"].mean().round(2).to_dict(),
        "orders_per_day_quantiles": daily.quantile([.1, .5, .9]).round(1).to_dict(),
        "profit_ratio_median": round(float(d["Order Item Profit Ratio"].median()), 3),
        "segment_mix": d["Customer Segment"].value_counts(normalize=True).round(3).to_dict(),
        "delivery_status_vs_label": status_leak.to_dict(),
    }
    notes = ["Looks generated: promised days are a constant per shipping mode and the late rate is flat across regions.",
             "Use only as a skeleton (shipping modes, regions, order volumes, segments); never as evidence about promises.",
             "Delivery Status and Late_delivery_risk encode the outcome: never feed them to an agent as context.",
             "Customer name/email/password columns are dropped before anything leaves raw/."]
    return params, checks, notes


def usaid_scms(root):
    s = pd.read_csv(root / "raw/usaid_scms/SCMS_Delivery_History_Dataset.csv", lineterminator="\r", encoding="utf-8-sig")
    checks = [check("shape 10,324 x 33 (USAID metadata)", s.shape == (10324, 33), f"shape={s.shape}")]
    for c in ["Scheduled Delivery Date", "Delivered to Client Date"]:
        s[c] = pd.to_datetime(s[c], format="%d-%b-%y", errors="coerce")
    s["late_days"] = (s["Delivered to Client Date"] - s["Scheduled Delivery Date"]).dt.days
    s["freight"] = pd.to_numeric(s["Freight Cost (USD)"], errors="coerce")
    ftext = s["Freight Cost (USD)"].where(s.freight.isna()).str.extract(r"^(See|Freight Included|Invoiced Separately)")[0]
    direct = s[s["Fulfill Via"].eq("Direct Drop")]
    v = direct.groupby("Vendor").agg(n=("ID", "size"), late=("late_days", lambda x: (x > 0).mean()))
    v = v[v.n >= 30]
    fs = (s.freight / s["Line Item Value"]).where(s["Line Item Value"] > 0)
    items = s[~s.Vendor.eq("SCMS from RDC")].groupby("Item Description").Vendor.nunique()
    checks += [
        check("dates parse", s.late_days.notna().mean() > 0.99, f"parsed={s.late_days.notna().mean():.3f}"),
        check("WARN realism: exact-on-schedule share below 40%", (s.late_days == 0).mean() < 0.4,
              f"on exact date={(s.late_days == 0).mean():.1%} (suggests schedule dates were reset; late rates are lower bounds)"),
    ]
    params = {
        "rows": len(s), "countries": int(s.Country.nunique()), "vendors": int(s.Vendor.nunique()),
        "years": [int(s["Scheduled Delivery Date"].dt.year.min()), int(s["Scheduled Delivery Date"].dt.year.max())],
        "line_value_total_usd": round(float(s["Line Item Value"].sum()), 0),
        "freight_numeric_share": round(float(s.freight.notna().mean()), 3),
        "freight_text_kinds": ftext.value_counts().to_dict(),
        "freight_share_of_value_median_by_mode": fs.groupby(s["Shipment Mode"]).median().round(3).to_dict(),
        "late_share_all": round(float((s.late_days > 0).mean()), 3),
        "late_share_by_fulfil": s.groupby("Fulfill Via").late_days.apply(lambda x: (x > 0).mean()).round(3).to_dict(),
        "late_days_median_when_late": float(s.late_days[s.late_days > 0].median()),
        "vendors_30plus_direct": len(v), "vendor_late_share_range": [round(float(v.late.min()), 3), round(float(v.late.max()), 3)],
        "items_with_2plus_vendors": int((items >= 2).sum()), "items_total": int(len(items)),
    }
    notes = ["Unofficial mirror; licence metadata conflicts: internal research only, do not redistribute.",
             "Warehouse (RDC) shipments hide the real vendor: H1 supplier choice uses Direct Drop rows.",
             "Freight is text in ~40% of rows: resolve 'See ASN' references, treat 'Included' as zero separate freight."]
    return params, checks, notes


def ipinyou(root):
    import warnings, rdata
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = rdata.read_rda(root / "raw/ipinyou/src/data/ipinyou.rda")
    df = pd.concat([d["ipinyou.train"].assign(day="2013-10-19"), d["ipinyou.test"].assign(day="2013-10-20")])
    df[["BiddingPrice", "PayingPrice"]] = df[["BiddingPrice", "PayingPrice"]].astype(float)
    r = df.PayingPrice / df.BiddingPrice
    checks = [check("sample size 2,363 + 2,207 impressions", len(df) == 4570, f"rows={len(df)}"),
              check("second-price rule: paying price <= bid", (df.PayingPrice <= df.BiddingPrice).all(),
                    f"violations={(df.PayingPrice > df.BiddingPrice).sum()}"),
              check("WARN coverage: more than one advertiser", df.Adid.nunique() > 1, f"advertisers={df.Adid.nunique()}")]
    slot = df.AdSlotWidth.astype(str) + "x" + df.AdSlotHeight.astype(str)
    params = {
        "impressions": len(df), "advertisers": int(df.Adid.nunique()), "exchanges": int(df.AdExchange.nunique()),
        "bid_cpm_fen_quantiles": df.BiddingPrice.quantile([.1, .5, .9]).to_dict(),
        "paying_cpm_fen_quantiles": df.PayingPrice.quantile([.1, .25, .5, .75, .9]).to_dict(),
        "paying_cpm_fen_mean": round(float(df.PayingPrice.mean()), 2),
        "paying_over_bid_quantiles": r.quantile([.1, .25, .5, .75, .9]).round(3).to_dict(),
        "paying_over_bid_mean": round(float(r.mean()), 3),
        "paying_cpm_median_by_slot": df.groupby(slot).PayingPrice.median().to_dict(),
        "paying_cpm_median_by_exchange": df.groupby("AdExchange").PayingPrice.median().to_dict(),
        "clicks": int(df.IsClick.astype(bool).sum()),
    }
    notes = ["Second-price, 2013, one buyer platform: use for the SHAPE of clearing prices relative to bids, not 2026 levels.",
             "No floor price in this sample: floors come from published studies (reserve-price experiments).",
             "Gap between bid and paying price is the surplus a first-price auction (or a sell-side agent) can capture."]
    return params, checks, notes


def opentender_eu(root):
    import tarfile
    base = root / "raw/opentender_eu"
    need = ["main", "awards", "tender_lots", "bids_statistics"]
    if not all((base / f"2024/{n}.csv").exists() for n in need):
        with tarfile.open(base / "2024.csv.tar.gz") as t:
            t.extractall(base, members=[t.getmember(f"2024/{n}.csv") for n in need], filter="data")
    main = pd.read_csv(base / "2024/main.csv", low_memory=False,
                       usecols=["ocid", "date", "tender_mainProcurementCategory", "tender_procurementMethod"])
    lots = pd.read_csv(base / "2024/tender_lots.csv", usecols=["id", "main_id", "value_amount", "value_currency"])
    aw = pd.read_csv(base / "2024/awards.csv", usecols=["relatedLots", "main_id", "main_ocid", "value_amount", "value_currency"])
    bs = pd.read_csv(base / "2024/bids_statistics.csv")
    nb = bs[bs.measure.eq("electronicBids")].groupby(["main_id", "relatedLot"]).value.max().rename("bids").reset_index()
    awl = aw.dropna(subset=["value_amount"]).groupby(["main_id", "relatedLots", "value_currency"]).value_amount.sum().reset_index()
    j = (lots.rename(columns={"id": "lot", "value_amount": "estimate", "value_currency": "cur"})
         .merge(awl.rename(columns={"relatedLots": "lot", "value_amount": "award", "value_currency": "cur"}), on=["main_id", "lot", "cur"])
         .merge(nb.rename(columns={"relatedLot": "lot"}), on=["main_id", "lot"]))
    j = j[(j.estimate > 0) & (j.award > 0) & (j.bids >= 1)]
    j["ratio"] = j.award / j.estimate
    j = j[j.ratio.between(0.2, 2.0)]  # drop unit errors (thousands vs units) before fitting
    j["bins"] = pd.cut(j.bids, [0, 1, 2, 3, 4, 5, 7, 10, 1e9], labels=["1", "2", "3", "4", "5", "6-7", "8-10", "11+"])
    by = j.groupby("bins", observed=True).ratio.agg(["median", "size"]).round(3)
    slope = np.polyfit(np.log(j.bids.clip(upper=20)), np.log(j.ratio), 1)[0]
    checks = [check("enough matched lots (estimate + award + bid count)", len(j) > 5000, f"lots={len(j)}"),
              check("direction: more bids -> lower award/estimate", by["median"].iloc[-1] < by["median"].iloc[0],
                    f"1 bid {by['median'].iloc[0]} vs 11+ bids {by['median'].iloc[-1]}"),
              check("WARN single-bid share near ECA's 42% (2021)", abs((j.bids == 1).mean() - 0.42) < 0.15,
                    f"single-bid share={(j.bids == 1).mean():.1%}")]
    params = {
        "notices": int(main.ocid.nunique()), "matched_lots": len(j), "currencies": j.cur.value_counts().head(5).to_dict(),
        "award_over_estimate_median_by_bids": by["median"].to_dict(), "lots_by_bids": by["size"].to_dict(),
        "single_bid_share": round(float((j.bids == 1).mean()), 3),
        "elasticity_log_ratio_per_log_bids": round(float(slope), 4),
        "category_mix": main.tender_mainProcurementCategory.value_counts(normalize=True).round(3).to_dict(),
        "method_mix": main.tender_procurementMethod.value_counts(normalize=True).round(3).to_dict(),
    }
    notes = ["Calibration target for H3: the simulator must reproduce the sign and roughly the size of the bids -> price curve.",
             "Bid count is the 'electronicBids' statistic, a proxy for all bids received.",
             "Estimates are set by buyers and may be strategic; award/estimate is a discount proxy, not a true market price."]
    return params, checks, notes


def brunel_logistics(root):
    x = pd.read_excel(root / "raw/brunel_logistics/supply_chain_logistics_problem.xlsx", sheet_name=None)
    o, fr, cap = x["OrderList"], x["FreightRates"], x["WhCapacities"]
    cap.columns = [c.strip() for c in cap.columns]
    checks = [check("sheets OrderList 9,215 rows and 7 sheets", len(o) == 9215 and len(x) == 7, f"orders={len(o)} sheets={len(x)}")]
    per_day = o.groupby("Order Date").size()
    plant_load = o.groupby("Plant Code").size() / max(per_day.size, 1)
    capd = cap.set_index("Plant ID")["Daily Capacity"]
    over = (plant_load / capd.reindex(plant_load.index)).dropna()
    checks.append(check("WARN coverage: more than one order date", per_day.size > 1, f"order dates={per_day.size}"))
    lane = fr.groupby(["orig_port_cd", "dest_port_cd", "svc_cd"]).rate.agg(["min", "max"])
    params = {
        "orders": len(o), "order_dates": int(per_day.size), "customers": int(o.Customer.nunique()),
        "plants": int(o["Plant Code"].nunique()), "carriers": int(fr.Carrier.nunique()),
        "service_levels": o["Service Level"].value_counts().to_dict(),
        "plant_daily_capacity_quantiles": capd.quantile([.1, .5, .9]).to_dict(),
        "plant_load_over_capacity_max": round(float(over.max()), 3) if len(over) else None,
        "lanes": len(lane), "rate_max_over_min_median_per_lane": round(float((lane["max"] / lane["min"].replace(0, np.nan)).median()), 3),
        "ship_late_day_share": round(float((o["Ship Late Day count"] > 0).mean()), 4),
        "vmi_customer_plants": len(x["VmiCustomers"]),
    }
    notes = ["Real anonymised orders with plant capacities, carrier rate cards and service levels: the H6 capacity world.",
             "Value per order is not given; department values stay an explicit, swept assumption."]
    return params, checks, notes


DATASETS = {"brunel_logistics": brunel_logistics, "opentender_eu": opentender_eu, "ipinyou": ipinyou, "online_retail_ii": online_retail_ii, "olist": olist, "dataco": dataco, "usaid_scms": usaid_scms}


def write(name, params, checks, notes):
    (HERE / "params").mkdir(exist_ok=True); (HERE / "cards").mkdir(exist_ok=True)
    (HERE / f"params/{name}.json").write_text(json.dumps(params, indent=2, default=str))
    lines = [f"# Data card: {name}", "", "Generated by `bearclaw/data/profile.py`; do not edit by hand.", "", "## Checks", ""]
    lines += [f"- {'PASS' if c['pass'] else ('WARN' if c['check'].startswith('WARN') else 'FAIL')}: "
              f"{c['check'].removeprefix('WARN ')} ({c['detail']})" for c in checks]
    lines += ["", "## Calibration parameters", "", "```json", json.dumps(params, indent=2, default=str), "```", "", "## Notes", ""]
    lines += [f"- {n}" for n in notes]
    (HERE / f"cards/{name}.md").write_text("\n".join(lines) + "\n")
    hard = [c for c in checks if not c["check"].startswith("WARN")]
    print(name, "hard checks passed:", sum(c["pass"] for c in hard), "/", len(hard),
          "| warnings:", sum(not c["pass"] for c in checks if c["check"].startswith("WARN")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True, type=Path); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    for n in a.only or DATASETS:
        write(n, *DATASETS[n](a.root.expanduser()))
