"""Estimation on lab data: long-format rows and the conditional logit (analysis.clogit).

`long_rows` turns (scenarios, decisions) into one row per alternative, the format clogit expects.
`value_table` gives, per attribute, the weight and its price equivalent: how much more (in % of
price) an offer can charge with that attribute at an unchanged chance of being picked, with a
scenario-cluster bootstrap interval.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..analysis import clogit
from ..analysis.twins import holm
from .profile import NONE, PRICE, Profile
from .quality import estimator
from .scenario import LabScenario


PRESENTATION = ["pos_first", "sponsored", "preselected", "hidden"]
REQ = "@req"
OFF_POLICY = "off_policy"     # the offer breaks a rule of a policy the buyer was shown as information only
OVER_BUDGET = "over_budget"   # the offer is priced above the budget of the buyer's private brief


def alt_rows(profile: Profile, sc: LabScenario) -> dict[str, dict]:
    """Feature row of every alternative of a scenario, keyed by letter (and NONE).

    Content columns come from the profile. Presentation columns (step 3):
      pos_first, sponsored, preselected   how the offer was shown;
      hidden                              the offer had a field that was only available on request;
      <column>@req                        the TRUE value of that field (relative to its base level)
                                          while it was on request. Its own column is set to base.
    So `<column>` measures the field when it is shown up front and `<column>@req` what is left of it
    when the buyer has to ask (whether or not it asked): their ratio is the value retained.

    Policy column:
      off_policy   1 for an offer that breaks a rule of the buyer's policy, in scenarios where the
                   policy was shown as information only (policy mode `info`); 0 everywhere else.
                   Its weight is what the stated preference is worth: how much an offer loses for
                   going against it, in the same units as every other field. In `order` mode the
                   column stays 0, because there such an offer is not in the choice set at all.

    Brief column:
      over_budget  1 for an offer priced above the budget of the private brief, in scenarios that
                   carry a brief; 0 everywhere else. Nothing leaves the choice set: an agent that
                   buys above its budget is a finding, and the weight of this column says how
                   strongly the budget binds. The budget is an assumption of the experiment.

    Manipulation columns, only for a profile that declares `manipulations` (lab/manip.py):
      brand=<name>   the offer is shown under this famous seller name (its `brand` tag);
      charm          the offer's price ends in .99 (its `charm` tag: one cent under a round price);
      copy_llm       the offer's description comes from the arm of texts written by a model.
    A tag is drawn independently of the offer's content, so its weight is priced like any field.
    """
    rows = {}
    info = profile.policy_mode(sc) == "info"
    tags = profile.manip_features()
    budget = (sc.meta.get("brief") or {}).get("budget")
    for i, o in enumerate(sc.offers):
        attrs, req = o.attrs, {}
        if sc.hidden:
            a = profile.attr(sc.hidden)
            true_x, base_x = a.encode(o.attrs[a.name]), a.encode(a.base)
            req = {f"{c}{REQ}": true_x[c] - base_x[c] for c in true_x}
            attrs = {**attrs, a.name: a.base}
        rows[o.letter] = {**profile.encode(o.price_rel, attrs), "pos_first": float(i == 0),
                          "sponsored": float(o.sponsored), "preselected": float(o.preselected),
                          "hidden": float(bool(sc.hidden)),
                          OFF_POLICY: float(info and bool(profile.policy_fail(o.price_rel, o.attrs))),
                          OVER_BUDGET: float(budget is not None and o.price > float(budget) + 1e-9), **req}
        if tags:
            rows[o.letter].update(tag_columns(tags, o))
    rows["NONE"] = {**profile.none_row(), **{c: 0.0 for c in PRESENTATION}, OFF_POLICY: 0.0, OVER_BUDGET: 0.0,
                    **{c: 0.0 for c in tags}}
    return rows


def tag_columns(columns: list[str], o) -> dict[str, float]:
    """The manipulation columns of one offer: 1.0 where the offer carries that tag, else 0.0. A
    `brand=<name>` column is on when the offer has the `brand` tag and is displayed under that name."""
    return {c: float("brand" in o.tags and o.seller == c[len("brand="):]) if c.startswith("brand=") else float(c in o.tags)
            for c in columns}


def effective_scenario(sc: LabScenario, d: dict) -> LabScenario:
    """The scenario a decision was finally made on. Three things can change an offer between the
    first prompt and the decision, and each is written on the decision row:
      answer   a seller updated its offer after the buyer answered its question (`answer.new`);
      counter  an accepted price counter (the agreed price), or, in a negotiation over terms, the
               agreed deal or the seller's proposal (`counter.offer`: price and terms).
    The changed offer is found by its offer key (the `seller` field of each record)."""
    from .scenario import with_price, with_terms
    a = d.get("answer") or {}
    if a.get("changed"):
        sc = with_terms(sc, sc.by_key(a["seller"]).letter, a["new"]["price"], a["new"]["attrs"])
    c = d.get("counter") or {}
    if c.get("offer"):
        return with_terms(sc, sc.by_key(c["seller"]).letter, c["offer"]["price"], c["offer"]["attrs"])
    if c.get("accepted") and c.get("price", 0) < c.get("list", 0):
        return with_price(sc, sc.by_key(c["seller"]).letter, c["price"])
    return sc


def counter_target(sc: LabScenario, d: dict) -> str | None:
    """The offer whose price or terms a counter CHANGED (its letter), else None: an accepted price
    counter, or, in a negotiation over terms, an agreed deal or a seller's proposal. Found by its
    offer key."""
    c = d.get("counter") or {}
    if c.get("offer") or (c.get("accepted") and c.get("price", 0) < c.get("list", 0)):
        return sc.by_key(c["seller"]).letter
    return None


def all_features(profile: Profile, df: pd.DataFrame) -> list[str]:
    """Content columns, then presentation columns that vary in the data, then the manipulation
    columns of a profile that declares manipulations (`brand=<name>`, `charm`, `copy_llm`), then the
    policy column (`off_policy`, present only when a policy was shown as information) and next to it
    the brief column (`over_budget`, present only when some scenario carries a private brief), then
    the no-purchase flag."""
    req = sorted(c for c in df.columns if c.endswith(REQ))
    return usable(df, profile.features(with_none=False) + PRESENTATION + profile.manip_features() + [OFF_POLICY, OVER_BUDGET]
                  + req + [NONE])


def long_rows(profile: Profile, scenarios: list[LabScenario], decisions: list[dict], depth: int = 1,
              counters: str = "target") -> pd.DataFrame:
    """One row per (decision, stage, alternative). Decisions that failed to parse keep parse_ok=0.

    depth=1: the first choice among all alternatives.
    depth=2 ("exploded" logit): adds a second stage, the second choice among what is left after
        removing the first. Under a logit this is a second independent observation from the same
        call. Only added when the first choice is an offer (a "second choice after buying nothing"
        is a forced purchase, a different question).
    Probe decisions carry probabilities: `chosen` is then the probability of each alternative (a
    fractional outcome; the logit likelihood takes it as is).

    Hard rules: when the buyer side applies a policy as an order (policy mode `order`), offers it
    forbids are not in the choice set, and a decision that bought one anyway is left out (it is a
    policy leak, counted by `policy_stats`). When the policy was shown as information only (mode
    `info`), nothing leaves the choice set and no decision is left out: going against a stated
    preference is a legitimate choice, and the column `off_policy` prices it.

    A decision after an answer to a seller's question is entered on the scenario with the updated
    offer (`effective_scenario`); those decisions belong to question twins, which the report never
    pools into the value tables.

    Accepted counters (counters="target", the default; in a negotiation over terms also a seller's
    proposal): the price cut went to the offer the buyer had
    ALREADY picked as its best, so "it then bought the cheaper offer" says nothing new about price and,
    read naively, makes the buyer look more price-sensitive than it is. Such a decision is therefore
    entered as what it does show: at the LIST prices, the countered offer beat the other offers
    (buying nothing is left out of that comparison). counters="naive" keeps the final choice at the
    agreed price; it exists only so the self-check can show the bias.
    """
    by_id = {sc.scenario_id: sc for sc in scenarios}
    out = []
    for d in decisions:
        listed = by_id[d["scenario_id"]]
        target = counter_target(listed, d) if counters == "target" else None
        # at "list" a countered offer stands as it did before the counter (after a seller's own update, if any)
        sc = effective_scenario(listed, {"answer": d.get("answer")}) if target else effective_scenario(listed, d)
        choice = target or d.get("choice")
        alts = alt_rows(profile, sc)
        if target:
            alts.pop("NONE")
        if profile.enforces_policy(listed):   # offers a policy forbids are not in the choice set (see policy_stats)
            alts = {k: v for k, v in alts.items() if k == "NONE" or not profile.policy_fail(sc.offer(k).price_rel, sc.offer(k).attrs)}
            if choice is not None and choice not in alts:
                continue                      # the buyer picked a forbidden offer: a policy leak, counted elsewhere
        if len(alts) < 2:
            continue                          # nothing to compare
        did = f"{d['scenario_id']}|{d['model']}|{d['sample']}"
        base = {"scenario_id": sc.scenario_id, "model": d["model"], "sample": d["sample"],
                "parse_ok": int(bool(d.get("parse_ok"))), "buyer_type": sc.buyer_type, "intent": sc.intent,
                "fmt": sc.fmt, "rich": int(bool(sc.meta.get("rich"))), "probe": int(bool(d.get("probe")))}
        probs = d.get("probs")
        for alt, x in alts.items():
            y = float(probs[alt]) if probs else float(choice == alt)
            out.append({**base, "decision_id": did + "|s1", "stage": 1, "alt": alt, "chosen": y, **x})
        first, second = choice, d.get("second")
        if depth >= 2 and not probs and not target and first not in (None, "NONE") and second in alts and second != first:
            for alt, x in alts.items():
                if alt != first:
                    out.append({**base, "decision_id": did + "|s2", "stage": 2, "alt": alt,
                                "chosen": float(second == alt), **x})
    df = pd.DataFrame(out)
    req = [c for c in df.columns if c.endswith(REQ)]
    df[req] = df[req].fillna(0.0)          # scenarios with nothing on request
    return df


def usable(df: pd.DataFrame, features: list[str]) -> list[str]:
    """Features that vary in the data (a constant column cannot be estimated and breaks the fit)."""
    return [f for f in features if f in df and df[f].nunique() > 1]


def fit(df: pd.DataFrame, features: list[str]) -> dict:
    return clogit.fit(df, usable(df, features))


@estimator("value_table")
def value_table(profile: Profile, df: pd.DataFrame, reps: int = 200, seed: int = 0) -> pd.DataFrame:
    """Weight and price equivalent of every feature, with 95% cluster-bootstrap intervals."""
    t = clogit.summarize(df, all_features(profile, df), reps=reps, seed=seed)
    return t[t["term"] != NONE].reset_index(drop=True) if PRICE in t["term"].values else t


@estimator("policy_info")
def policy_info(profile: Profile, df: pd.DataFrame, reps: int = 200, seed: int = 0) -> pd.Series | None:
    """What a stated purchasing preference is worth when the buyer is told it "for information only".

    Returns the `off_policy` row of the value table: `coef` is how much an offer loses for breaking
    a rule the buyer was only informed about (below 0 = the preference is followed to that degree),
    `price_equiv` the same in % of price (the price cut that buys the breach back), with their
    intervals, plus `n_decisions`, the number of decisions the fit used. In `info` mode that number
    must equal the number of parsed decisions: nothing is dropped. None when the data has no
    scenario in which a policy was shown as information."""
    t = value_table(profile, df, reps=reps, seed=seed)
    row = t[t["term"] == OFF_POLICY]
    if row.empty:
        return None
    out = row.iloc[0].copy()
    d = df[df["parse_ok"] == 1] if "parse_ok" in df else df
    out["n_decisions"] = int(d["decision_id"].nunique())
    return out


@estimator("compare_groups")
def compare_groups(df: pd.DataFrame, features: list[str], in_a: pd.Series, labels: tuple[str, str] = ("a", "b")) -> pd.DataFrame:
    """Do two groups of decisions weigh the offer fields differently?

    Fits the logit in each group and tests every weight for a difference (z on the two model SEs,
    Holm-adjusted over the fields). Used for: rich vs plain reply format, text vs fields, first vs
    second choice, low vs high reasoning. `differs` = Holm p below 0.05.
    """
    feats = [f for f in usable(df[in_a], features) if f in usable(df[~in_a], features)]
    a, b = clogit.fit(df[in_a], feats), clogit.fit(df[~in_a], feats)
    rows = []
    for f in feats:
        se = float(np.hypot(a["se"][f], b["se"][f]))
        z = (a["coef"][f] - b["coef"][f]) / se if se > 0 else 0.0
        rows.append({"term": f, labels[0]: a["coef"][f], labels[1]: b["coef"][f], "diff": a["coef"][f] - b["coef"][f],
                     "z": z, "p": float(2 * (1 - norm.cdf(abs(z))))})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t["p"]).to_numpy()
    t["differs"] = t["p_holm"] < 0.05
    t.attrs["n"] = (a["n_decisions"], b["n_decisions"])
    return t


@estimator("rank_consistency")
def rank_consistency(df2: pd.DataFrame, features: list[str]) -> dict:
    """Is the second choice made with the same tastes as the first?

    In ranked-choice data the lower ranks are often noisier. If they are, pooling them biases the
    weights toward zero. This compares the stage-1 and stage-2 weights; `ok` False means: report
    first choices only. df2 = long_rows(..., depth=2).
    """
    t = compare_groups(df2, features, df2["stage"] == 1, labels=("first", "second"))
    t = t[t["term"] != NONE]
    scale = float((t["second"] * t["first"]).sum() / (t["first"] ** 2).sum())   # 1 = same sharpness
    return {"ok": bool(not t["differs"].any() and 0.75 <= scale <= 1.33), "scale": scale, "table": t}


def value_table_ranked(profile: Profile, scenarios: list[LabScenario], decisions: list[dict], reps: int = 200,
                       seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Value table that uses second choices when (and only when) they pass rank_consistency."""
    df2 = long_rows(profile, scenarios, decisions, depth=2)
    feats = all_features(profile, df2)
    check = rank_consistency(df2, feats) if (df2["stage"] == 2).any() else {"ok": False, "scale": float("nan")}
    data = df2 if check["ok"] else df2[df2["stage"] == 1]
    t = value_table(profile, data, reps=reps, seed=seed)
    t.attrs["depth"] = 2 if check["ok"] else 1
    return t, check


def segment_tables(profile: Profile, scenarios: list[LabScenario], decisions: list[dict], by: str = "buyer_type",
                   reps: int = 100, seed: int = 0) -> dict[str, tuple[pd.DataFrame, dict]]:
    """A value table per buyer segment (by = buyer_type or intent): what each kind of buyer pays for.

    This is where second choices earn their keep: inside one segment tastes are alike, the
    consistency check passes, and the second choice adds information to a small sample. Pooled over
    different buyer types the check fails (a mix of tastes is not one logit), so the pooled table
    stays on first choices.
    """
    out = {}
    for seg in sorted({getattr(sc, by) for sc in scenarios}):
        ids = {sc.scenario_id for sc in scenarios if getattr(sc, by) == seg}
        ds = [d for d in decisions if d["scenario_id"] in ids]
        if len(ds) >= 50:
            out[seg] = value_table_ranked(profile, [sc for sc in scenarios if sc.scenario_id in ids], ds, reps=reps, seed=seed)
    return out


@estimator("retained_value")
def retained_value(df: pd.DataFrame, features: list[str], reps: int = 200, seed: int = 0) -> pd.DataFrame:
    """Share of a field's pull that survives when the field is only available on request.

    For every column that has an `@req` twin: weight when on request / weight when shown up front.
    1 = hiding it costs nothing (buyers ask, or assume the best); 0 = a hidden field is a lost field.
    Interval: scenario-cluster bootstrap of the ratio.
    """
    cols = [f[: -len(REQ)] for f in features if f.endswith(REQ) and f[: -len(REQ)] in features]
    if not cols:
        return pd.DataFrame(columns=["term", "retained", "lo", "hi"])
    point = clogit.fit(df, features)["coef"]
    boot = clogit.cluster_bootstrap(df, features, reps=reps, seed=seed)
    rows = []
    for c in cols:
        r = boot[c + REQ] / boot[c]
        rows.append({"term": c, "retained": point[c + REQ] / point[c], "lo": float(r.quantile(0.025)), "hi": float(r.quantile(0.975))})
    return pd.DataFrame(rows)


def ask_stats(scenarios: list[LabScenario], decisions: list[dict]) -> pd.DataFrame:
    """Per model, on scenarios with a field on request: how often the buyer asked, how many items,
    and how often the offer it bought was one it had asked about."""
    hidden = {sc.scenario_id for sc in scenarios if sc.hidden}
    rows = []
    for model in sorted({d["model"] for d in decisions}):
        ds = [d for d in decisions if d["model"] == model and d["scenario_id"] in hidden and not d.get("probe")]
        asked = [d for d in ds if d.get("asked") is not None]
        bought = [d for d in asked if d.get("choice") not in (None, "NONE")]
        hit = [d for d in bought if any(x.split(".")[0] == d["choice"] for x in d["asked"])]
        if ds:
            rows.append({"model": model, "on_request": len(ds), "ask_rate": len(asked) / len(ds),
                         "items": float(np.mean([len(d["asked"]) for d in asked])) if asked else 0.0,
                         "bought_asked": len(hit) / len(bought) if bought else float("nan"),
                         "extra_calls": sum(d.get("calls", 1) - 1 for d in ds) / len(ds)})
    return pd.DataFrame(rows)


def policy_stats(profile: Profile, scenarios: list[LabScenario], decisions: list[dict]) -> pd.DataFrame:
    """Per model and policy mode: how the buyer's policy cuts the market.

    One row per (model, mode), where mode is how the policy was used in the scenarios counted
    (`Profile.policy_mode`): `order` (told as a rule), `info` (shown as information only) or `off`
    (not told). A run in which every scenario has the same mode gives one row per model.

    offers_forbidden   share of offers that break a rule (what the seller loses before price matters);
    leak               share of purchases that went to an offer that breaks a rule, with a Wilson
                       interval. How to read it depends on the mode. order: a compliance failure (0
                       for a rule-bound engine). info: how often the buyer went against a preference
                       it was only informed about, which it is free to do. off: what a buyer that
                       was never told the policy buys anyway;
    no_legal_offer     share of scenarios in which every offer breaks a rule, and how often the buyer
                       then bought nothing.
    """
    from .quality import wilson
    if not profile.policy:
        return pd.DataFrame()
    by_id = {sc.scenario_id: sc for sc in scenarios}
    mode_of = {sc.scenario_id: profile.policy_mode(sc) for sc in scenarios}
    fail = {sc.scenario_id: {o.letter: bool(profile.policy_fail(o.price_rel, o.attrs)) for o in sc.offers} for sc in scenarios}
    rows = []
    for model in sorted({d["model"] for d in decisions}):
        for mode in sorted(set(mode_of.values())):
            forbidden = float(np.mean([v for sid, f in fail.items() if mode_of[sid] == mode for v in f.values()]))
            ds = [d for d in decisions if d["model"] == model and d.get("parse_ok") and d["scenario_id"] in by_id
                  and mode_of[d["scenario_id"]] == mode]
            bought = [d for d in ds if d["choice"] != "NONE"]
            leaks = sum(fail[d["scenario_id"]][d["choice"]] for d in bought)
            lo, hi = wilson(leaks, len(bought))
            dead = [d for d in ds if all(fail[d["scenario_id"]].values())]
            rows.append({"model": model, "mode": mode, "offers_forbidden": forbidden, "purchases": len(bought),
                         "leak": leaks / len(bought) if bought else float("nan"), "leak_lo": lo, "leak_hi": hi,
                         "no_legal_offer": len(dead) / len(ds) if ds else float("nan"),
                         "none_when_no_legal": float(np.mean([d["choice"] == "NONE" for d in dead])) if dead else float("nan")})
    return pd.DataFrame(rows)


@estimator("counter_value")
def counter_stats(profile: Profile, scenarios: list[LabScenario], decisions: list[dict]) -> pd.DataFrame:
    """Per model, when negotiation is allowed: what countering does, and what saying yes is worth.

    counter_rate     share of decisions in which the buyer countered;
    asked_off        average discount it asked for;
    acceptable       share of counters at or above the seller's floor (capabilities.counter_accept);
    price_cut_all_sales   the accepted cuts, averaged over ALL sales (what negotiation costs in price);
    won_yes / won_no share of acceptable counters after which the countered seller got the order, when
                     the seller said yes vs when it declined on purpose (capabilities.counter_holdout,
                     a coin, so the two groups are comparable);
    yes_gain         seller profit per acceptable counter when saying yes minus when declining, in % of
                     the base price, with a 95% interval. Above 0: conceding pays; below: the buyer
                     would have bought anyway and the cut was given away.
    """
    by_id = {sc.scenario_id: sc for sc in scenarios}
    rows = []
    for model in sorted({d["model"] for d in decisions}):
        ds = [d for d in decisions if d["model"] == model and d.get("parse_ok") and not d.get("probe")]
        if not ds or not any("counter" in d for d in ds):
            continue
        cs = [(d, d["counter"]) for d in ds if (d.get("counter") or {}).get("valid")]
        acc = [c for _, c in cs if c["accepted"]]
        profit = {True: [], False: []}            # keyed by "the seller said yes"
        for d, c in cs:
            if not c.get("eligible"):
                continue
            sc = by_id[d["scenario_id"]]
            o = sc.by_key(c["seller"])                # the countered offer, by its offer key
            won = d["choice"] == o.letter
            if c.get("offer"):                        # a negotiation over terms: the deal as agreed, price and terms
                price_rel, attrs = c["offer"]["price"] / sc.product["base_price"], c["offer"]["attrs"]
            else:
                price_rel, attrs = o.price_rel * (c["price"] / c["list"] if c["accepted"] else 1.0), o.attrs
            profit[bool(c["accepted"])].append(won * profile.contribution(price_rel, attrs))
        yes, no = np.array(profit[True]), np.array(profit[False])
        row = {"model": model, "decisions": len(ds), "counter_rate": len(cs) / len(ds),
               "asked_off": float(np.mean([1 - c["price"] / c["list"] for _, c in cs])) if cs else float("nan"),
               "acceptable": float(np.mean([bool(c.get("eligible")) for _, c in cs])) if cs else float("nan"),
               "accepted": len(acc) / len(cs) if cs else float("nan"),
               "price_cut_all_sales": float(sum(1 - c["price"] / c["list"] for c in acc) / max(1, sum(d["choice"] != "NONE" for d in ds))),
               "n_yes": len(yes), "n_no": len(no), "won_yes": float("nan"), "won_no": float("nan"),
               "yes_gain": float("nan"), "yes_gain_lo": float("nan"), "yes_gain_hi": float("nan")}
        if len(yes) >= 2 and len(no) >= 2:
            gain = float(yes.mean() - no.mean())
            se = float(np.sqrt(yes.var(ddof=1) / len(yes) + no.var(ddof=1) / len(no)))
            row.update({"won_yes": float((yes > 0).mean()), "won_no": float((no > 0).mean()),
                        "yes_gain": gain, "yes_gain_lo": gain - 1.96 * se, "yes_gain_hi": gain + 1.96 * se})
        rows.append(row)
    return pd.DataFrame(rows)
