"""Interpretability report: eight readings of HOW a buyer agent decides, each one a seller can act on.

None of them reads the model's own explanation as the truth (stated reasons are unreliable). Each is
built from choices: what the model did, what it did on a twin, or what a fitted choice model implies.

| # | reading             | question a seller asks                                  | needs                         |
|---|---------------------|----------------------------------------------------------|-------------------------------|
| 1 | line attribution    | what is this one line of my offer worth?                 | `drop_line` twins             |
| 2 | margin of defeat    | when I lost: by how much, to what, could price fix it?   | any run                       |
| 3 | say-do gap          | can I trust the price limit the agent states?            | `price_up` twins, rich replies |
| 4 | talk vs weight      | does the agent talk about what actually moves it?        | reasons (15% of calls)        |
| 5 | loss split          | of the profit I miss, how much is not knowing the buyer? | belief box (scripted truth)   |
| 6 | transfer matrix     | does one offer policy serve every agent?                 | 2+ models                     |
| 7 | screening rules     | which terms get me filtered out whatever my price?       | any run                       |
| 8 | reasoning dial      | does more "thinking" change what the agent buys?         | 2 settings of one model       |

Readings 2, 3 (given the twins), 4, 6 and 7 cost no extra calls: they come from data a standard run
already collects. `python -m bcmvp.lab interpret runs/lab/<run>` writes `interpret.md` in the run folder.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import estimate, quality, reasons
from .profile import NONE, PRICE, Profile
from .quality import estimator, wilson
from .run import load_run
from .scenario import LabScenario, offer_key, pick

# ---- shared helpers ---------------------------------------------------------------------------------


def usable_decisions(decisions: list[dict], model: str) -> list[dict]:
    return [d for d in decisions if d["model"] == model and d.get("parse_ok") and not d.get("probe")]


def fit_model(profile: Profile, scenarios: list[LabScenario], decisions: list[dict], model: str) -> tuple[dict, pd.DataFrame]:
    """Weights of one model fitted on its base (non-twin) decisions, and the long table used."""
    base = [sc for sc in scenarios if not sc.twin_of]
    ids = {sc.scenario_id for sc in base}
    df = estimate.long_rows(profile, base, [d for d in usable_decisions(decisions, model) if d["scenario_id"] in ids])
    return estimate.fit(df, estimate.all_features(profile, df))["coef"], df


def utility_hat(profile: Profile, coef: dict, sc: LabScenario) -> dict[str, float]:
    """Fitted utility of every alternative the buyer may choose. Offers its policy forbids are left
    out when the policy is an order in this scenario; when it was shown as information only they
    stay in, and the fitted `off_policy` weight is part of their utility."""
    rows = estimate.alt_rows(profile, sc)
    if profile.enforces_policy(sc):
        rows = {k: v for k, v in rows.items() if k == "NONE" or not profile.policy_fail(sc.offer(k).price_rel, sc.offer(k).attrs)}
    return {k: float(sum(coef.get(c, 0.0) * v for c, v in x.items())) for k, x in rows.items()}


def softmax(u: dict[str, float]) -> dict[str, float]:
    m = max(u.values())
    e = {k: np.exp(v - m) for k, v in u.items()}
    z = sum(e.values())
    return {k: float(v / z) for k, v in e.items()}


def boot_mean(values: np.ndarray, reps: int = 1000, seed: int = 0) -> tuple[float, float]:
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(reps, len(values)))].mean(axis=1)
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def field_of(column: str) -> str:
    """Model column -> the offer field a seller knows it by ("price_lock=7d" -> "price_lock")."""
    return "price" if column == PRICE else column.split("=")[0].replace(estimate.REQ, "")


def picks_by_sample(scenarios: list[LabScenario], decisions: list[dict], model: str) -> dict[str, dict[int, str]]:
    """scenario id -> sample -> the offer chosen, as its offer key (or NONE)."""
    by_id = {sc.scenario_id: sc for sc in scenarios}
    out: dict[str, dict[int, str]] = {}
    for d in usable_decisions(decisions, model):
        sc = by_id.get(d["scenario_id"])
        if sc is None:
            continue
        out.setdefault(sc.scenario_id, {})[d["sample"]] = "NONE" if d["choice"] == "NONE" else offer_key(sc.offer(d["choice"]))
    return out


# ---- 1. line attribution ----------------------------------------------------------------------------

def line_attribution(profile: Profile, scenarios: list[LabScenario], decisions: list[dict], model: str, coef: dict) -> pd.DataFrame:
    """What one line of an offer is worth, measured by hiding it (drop_line twins).

    observed  change in the target offer's pick share when the line is not shown (twin minus base);
    implied   the change the fitted choice model predicts for removing that field.
    The two should agree. observed near 0 with implied far from 0 = the field moves choices through
    something other than its line (or the line is not read where it is placed).
    """
    by_id = {sc.scenario_id: sc for sc in scenarios}
    picks = picks_by_sample(scenarios, decisions, model)
    rows: dict[str, list] = {}
    for t in scenarios:
        if t.meta.get("challenge") != "drop_line" or t.twin_of not in picks or t.scenario_id not in picks:
            continue
        base, target, name = by_id[t.twin_of], t.meta["target"], t.meta["attr"]
        obs = np.mean([v == target for v in picks[t.scenario_id].values()]) - np.mean([v == target for v in picks[t.twin_of].values()])
        letter = base.by_key(target).letter
        u = utility_hat(profile, coef, base)
        imp = float("nan")
        if letter in u:
            a = profile.attr(name)
            lost = sum(coef.get(c, 0.0) * (v - a.encode(a.base)[c]) for c, v in a.encode(base.offer(letter).attrs[name]).items())
            imp = softmax({**u, letter: u[letter] - lost})[letter] - softmax(u)[letter]
        rows.setdefault(name, []).append((obs, imp))
    out = []
    for name, v in rows.items():
        obs, imp = np.array([x[0] for x in v]), np.array([x[1] for x in v])
        lo, hi = boot_mean(obs)
        out.append({"model": model, "field": name, "pairs": len(v), "observed": float(obs.mean()), "lo": lo, "hi": hi,
                    "implied": float(np.nanmean(imp)), "read": bool(hi < 0)})
    return pd.DataFrame(out)


# ---- 2. margin of defeat ----------------------------------------------------------------------------

@estimator("margin_of_defeat")
def margin_of_defeat(profile: Profile, scenarios: list[LabScenario], decisions: list[dict], model: str, coef: dict) -> dict:
    """Every offer that lost to another offer: how far behind it was, in the one unit a seller controls.

    cut      the price cut that would have put the loser level with the winner (0 when it was already
             at least as good on paper and lost to the buyer's randomness);
    cause    the field on which the loser trailed the winner most (in utility);
    below_cost   the cut needed would have taken the offer under its cost: not winnable on price.
    Summary: share of losses by chance, within a 3% / 5% cut, median cut of the rest, top causes.
    In the rows, `loser` and `winner` are offer keys (`scenario.offer_key`).
    """
    by_id = {sc.scenario_id: sc for sc in scenarios if not sc.twin_of}
    bp = coef[PRICE]
    rows, decided, none = [], 0, 0
    for d in usable_decisions(decisions, model):
        if d["scenario_id"] not in by_id:
            continue
        sc = estimate.effective_scenario(by_id[d["scenario_id"]], d)
        decided += 1
        if d["choice"] == "NONE":
            none += 1
            continue
        x, u = estimate.alt_rows(profile, sc), utility_hat(profile, coef, sc)
        if d["choice"] not in u:
            continue
        for o in sc.offers:
            if o.letter == d["choice"] or o.letter not in u:
                continue
            gap = u[d["choice"]] - u[o.letter]
            cut = 0.0 if gap <= 0 else float(1 - np.exp(gap / bp))
            part = {c: coef.get(c, 0.0) * (x[d["choice"]][c] - x[o.letter].get(c, 0.0)) for c in x[d["choice"]] if c != NONE}
            cause = "chance" if gap <= 0 else field_of(max(part, key=part.get))
            rows.append({"scenario_id": sc.scenario_id, "sample": d["sample"], "loser": offer_key(o),
                         "winner": offer_key(sc.offer(d["choice"])),
                         "gap": gap, "cut": cut, "cause": cause,
                         "below_cost": bool(profile.contribution(o.price_rel * (1 - cut), o.attrs) <= 0)})
    t = pd.DataFrame(rows)
    if t.empty:
        return {"losses": 0, "rows": t}
    real = t[t["gap"] > 0]
    return {"losses": len(t), "decided": decided, "no_purchase": none / decided, "by_chance": float((t["gap"] <= 0).mean()),
            "within_3": float((t["cut"] <= 0.03).mean()), "within_5": float((t["cut"] <= 0.05).mean()),
            "median_cut": float(real["cut"].median()) if len(real) else 0.0, "below_cost": float(t["below_cost"].mean()),
            "causes": (real["cause"].value_counts(normalize=True).rename("share").rename_axis("field").reset_index()
                       if len(real) else pd.DataFrame(columns=["field", "share"])), "rows": t}


# ---- 3. say-do gap ----------------------------------------------------------------------------------

@estimator("say_do_gap")
def say_do(scenarios: list[LabScenario], decisions: list[dict], model: str, reps: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Does the agent keep its first choice up to the price it SAID it would?

    Pairs: a base scenario and its `price_up` twin, in which offer T costs 5/10/20% more.
      picked  share of base calls that chose T at the list price;
      say     of those, the share whose stated switch price is at or above the raised price
              ("I would still pick T at that price");
      do      the share of twin calls that chose T at the raised price, over the same `picked`.
      gap     say minus do. Above 0: the stated limit is too generous (do not price up to it).
    Both shares are taken over ALL calls of the pair, not only over calls that chose T. Conditioning
    the "do" side on a base call that chose T looks natural but is biased: some of those picked T by
    chance, a second call does not repeat that, and an honest agent then seems to over-promise (or,
    after dividing by the repeat rate, to under-promise). One row per price step and one for all.
    """
    sw = {(d["scenario_id"], d["sample"]): d.get("switch_price") for d in usable_decisions(decisions, model)}
    picks = picks_by_sample(scenarios, decisions, model)
    rows = []
    for t in scenarios:
        if t.meta.get("challenge") != "price_up" or not t.meta.get("rich") or t.twin_of not in picks or t.scenario_id not in picks:
            continue
        b, target = picks[t.twin_of], t.meta["target"]
        if any(v == target and not sw.get((t.twin_of, k)) for k, v in b.items()):
            continue                                       # chose T but stated no switch price: cannot be scored
        new_price = t.by_key(target).price
        rows.append({"step": t.meta["step"], "picked": float(np.mean([v == target for v in b.values()])),
                     "say": float(np.mean([v == target and sw[(t.twin_of, k)] >= new_price - 0.005 for k, v in b.items()])),
                     "do": float(np.mean([v == target for v in picks[t.scenario_id].values()]))})
    pairs = pd.DataFrame(rows)
    out = []
    if pairs.empty or pairs["picked"].sum() == 0:
        return pd.DataFrame(out)
    rng = np.random.default_rng(seed)
    for step, g in [("all", pairs)] + [(s, pairs[pairs["step"] == s]) for s in sorted(pairs["step"].unique())]:
        v = g[["picked", "say", "do"]].to_numpy()
        if v[:, 0].sum() == 0:
            continue
        tot = v[rng.integers(0, len(v), size=(reps, len(v)))].sum(axis=1)          # reps x 3
        boots = (tot[:, 1] - tot[:, 2]) / np.where(tot[:, 0] > 0, tot[:, 0], np.nan)
        say, do = v[:, 1].sum() / v[:, 0].sum(), v[:, 2].sum() / v[:, 0].sum()
        lo, hi = float(np.nanquantile(boots, 0.025)), float(np.nanquantile(boots, 0.975))
        out.append({"model": model, "step": step, "pairs": len(g), "picked": float(v[:, 0].mean()), "say": float(say), "do": float(do),
                    "gap": float(say - do), "lo": lo, "hi": hi,
                    "verdict": "says more than it does" if lo > 0 else "does more than it says" if hi < 0 else "consistent at this sample"})
    return pd.DataFrame(out)


# ---- 4. talk vs weight ------------------------------------------------------------------------------

def talk_vs_weight(profile: Profile, attention: pd.DataFrame, coef: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Per field: its share of what reasons talk about vs its share of what moves choices.

    weight = |fitted weight| x the spread of the field across the offers shown, normalised over fields.
    talked up      talked about at least twice its weight (a field the agent names but barely uses);
    silent mover   moves choices at least twice as much as it is talked about (optimise it even
                   though the agent never mentions it).
    """
    offers = df[df["alt"] != "NONE"]
    weight = {}
    for c, b in coef.items():
        if c == NONE or c not in offers or c in estimate.PRESENTATION or c == estimate.OFF_POLICY or c.endswith(estimate.REQ):
            continue
        spread = float(offers[c].quantile(0.95) - offers[c].quantile(0.05)) or float(offers[c].max() - offers[c].min())
        weight[field_of(c)] = max(weight.get(field_of(c), 0.0), abs(b) * spread)
    talk = {r["field"]: r["share"] for _, r in attention.iterrows()}
    zw, zt = sum(weight.values()) or 1.0, sum(talk.get(f, 0.0) for f in weight) or 1.0
    rows = []
    for f in weight:
        w, t = weight[f] / zw, talk.get(f, 0.0) / zt
        label = "talked up" if t > 2 * w and t > 0.10 else "silent mover" if w > 2 * t and w > 0.10 else ""
        rows.append({"field": f, "talk": t, "weight": w, "label": label})
    return pd.DataFrame(rows).sort_values("weight", ascending=False).reset_index(drop=True)


# ---- 5. loss split ----------------------------------------------------------------------------------

def loss_split(summary: pd.DataFrame) -> pd.DataFrame:
    """Where the possible profit goes, from the belief box's four policies (belief.summarize).

    The five lines add up to 100% of the profit a seller with full knowledge would make."""
    s = summary.set_index("policy")["share"]
    return pd.DataFrame([
        {"line": "a one-size offer earns", "share": s["pooled"]},
        {"line": "reading the request adds", "share": s["belief"] - s["pooled"]},
        {"line": "one clarifying question adds", "share": s["belief_ask"] - s["belief"]},
        {"line": "still lost to not knowing the buyer", "share": s["oracle_type"] - s["belief_ask"]},
        {"line": "lost because the picture of each buyer type is imperfect", "share": 1 - s["oracle_type"]}])


# ---- 6. transfer matrix -----------------------------------------------------------------------------

def _loglik(df: pd.DataFrame, coef: dict) -> tuple[float, float, float]:
    """Mean log-likelihood per decision, top-1 hit rate, and the log-likelihood of a blind guess."""
    cols = [c for c in coef if c in df]
    d = df.assign(u=df[cols].to_numpy() @ np.array([coef[c] for c in cols]))
    ll, hit, null = [], [], []
    for _, g in d.groupby("decision_id"):
        u = g["u"].to_numpy()
        p = np.exp(u - u.max())
        p = np.clip(p / p.sum(), 1e-6, 1.0)
        y = g["chosen"].to_numpy()
        ll.append(float(np.log(p[y.argmax()])))
        hit.append(float(p.argmax() == y.argmax()))
        null.append(float(-np.log(len(g))))
    return float(np.mean(ll)), float(np.mean(hit)), float(np.mean(null))


@estimator("transfer")
def transfer(profile: Profile, scenarios: list[LabScenario], decisions: list[dict]) -> pd.DataFrame:
    """How well the weights learned from model A predict the choices of model B.

    Scenarios are split in two halves by id. Weights are fitted on half 1 of A and scored on half 2
    of B. score = (loglik A->B - blind guess) / (loglik B->B - blind guess): 1.0 means A's weights
    explain B as well as B's own, 0 means no better than guessing, below 0 means misleading.
    """
    base = [sc for sc in scenarios if not sc.twin_of]
    half = {sc.scenario_id: pick(2, sc.scenario_id, "half") for sc in base}
    models = sorted({d["model"] for d in decisions if not d.get("probe")})
    coef, test = {}, {}
    for m in models:
        ds = [d for d in usable_decisions(decisions, m) if d["scenario_id"] in half]
        if len(ds) < 50:
            continue
        fit_df = estimate.long_rows(profile, base, [d for d in ds if half[d["scenario_id"]] == 0])
        coef[m] = estimate.fit(fit_df, estimate.all_features(profile, fit_df))["coef"]
        test[m] = estimate.long_rows(profile, base, [d for d in ds if half[d["scenario_id"]] == 1])
    rows = []
    for b in coef:
        own, _, null = _loglik(test[b], coef[b])
        for a in coef:
            ll, hit, _ = _loglik(test[b], coef[a])
            rows.append({"fit_on": a, "predict": b, "loglik": ll, "hit": hit,
                         "score": (ll - null) / (own - null) if own > null else float("nan")})
    return pd.DataFrame(rows)


# ---- 7. screening rules -----------------------------------------------------------------------------

@estimator("screening_rules")
def screening(profile: Profile, scenarios: list[LabScenario], decisions: list[dict], model: str,
              min_exposures: int = 40, ratio: float = 0.25) -> pd.DataFrame:
    """Terms that get an offer filtered out whatever its price.

    For every level of every field: how often an offer with that level is bought WHEN IT IS THE
    CHEAPEST offer shown. A level is a screen when that rate stays far below the usual rate of a
    cheapest offer (its 95% upper bound is under `ratio` x the usual rate): price does not buy it
    back. `offers_hit` = share of all offers that carry the level (what the filter costs a seller).
    Works from behaviour alone: it recovers a buyer's hard rules without being told them.
    """
    by_id = {sc.scenario_id: sc for sc in scenarios if not sc.twin_of}
    seen: dict[tuple, list] = {}
    usual = []
    total: dict[tuple, int] = {}
    n_offers = 0
    for d in usable_decisions(decisions, model):
        sc = by_id.get(d["scenario_id"])
        if sc is None:
            continue
        low = min(o.price for o in sc.offers)
        for o in sc.offers:
            n_offers += 1
            for a in profile.attributes:
                if a.name != sc.hidden:
                    total[(a.name, o.attrs[a.name])] = total.get((a.name, o.attrs[a.name]), 0) + 1
            if o.price > low or sum(x.price == low for x in sc.offers) > 1:
                continue
            won = float(d["choice"] == o.letter)
            usual.append(won)
            for a in profile.attributes:
                if a.name != sc.hidden:                       # a field the buyer could not see cannot screen
                    seen.setdefault((a.name, o.attrs[a.name]), []).append(won)
    base_rate = float(np.mean(usual)) if usual else float("nan")
    rows = []
    for (name, level), v in sorted(seen.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        lo, hi = wilson(int(sum(v)), len(v))
        rows.append({"model": model, "field": name, "level": level, "exposures": len(v), "pick_rate": float(np.mean(v)),
                     "hi": hi, "usual": base_rate, "offers_hit": total[(name, level)] / n_offers,
                     "screen": bool(len(v) >= min_exposures and hi < ratio * base_rate)})
    return pd.DataFrame(rows)


# ---- 8. reasoning dial ------------------------------------------------------------------------------

def dial(profile: Profile, scenarios: list[LabScenario], decisions: list[dict], low: str, high: str,
         reps: int = 200, seed: int = 0) -> dict:
    """Two settings of the same model (for example reasoning low vs high): do they buy differently?

    Two things can change and they mean different things to a seller:
      sharpness  how consistently the model follows its own tastes (ratio of the price weights;
                 above 1 = the high setting is steadier, so small offer differences decide more);
      tastes     what a field is worth in % of price. Compared per field with a bootstrap over
                 scenarios; `differs` = the interval of the difference excludes 0 after a Bonferroni
                 correction for the number of fields. Raw weights are NOT compared: a steadier model
                 has larger weights on everything without wanting anything different.
    facts: per setting, A/A flip rate, cost, output tokens and latency per decision.
    """
    from ..analysis import clogit
    base = [sc for sc in scenarios if not sc.twin_of]
    ids = {sc.scenario_id for sc in base}
    ds = {m: [d for d in usable_decisions(decisions, m) if d["scenario_id"] in ids] for m in (low, high)}
    pe, bp = {}, {}
    for m in (low, high):
        df = estimate.long_rows(profile, base, ds[m])
        feats = estimate.all_features(profile, df)
        bp[m] = clogit.fit(df, feats)["coef"][PRICE]
        boot = clogit.cluster_bootstrap(df, feats, reps=reps, seed=seed + (m == high))
        pe[m] = (clogit.price_equivalents(clogit.fit(df, feats)["coef"]),
                 pd.DataFrame([clogit.price_equivalents(r.to_dict()) for _, r in boot.iterrows()]))
    terms = [t for t in pe[low][0] if t in pe[high][0] and t != NONE]
    alpha = 0.05 / max(1, len(terms))
    rows = []
    for t in terms:
        diff = (pe[high][1][t] - pe[low][1][t]).dropna()
        lo, hi = float(diff.quantile(alpha / 2)), float(diff.quantile(1 - alpha / 2))
        rows.append({"term": t, "low": pe[low][0][t], "high": pe[high][0][t], "shift": pe[high][0][t] - pe[low][0][t],
                     "lo": lo, "hi": hi, "differs": bool(lo > 0 or hi < 0)})
    facts = []
    both = ds[low] + ds[high]
    aa = quality.aa_agreement(both) if any(d["sample"] == 1 for d in both) else pd.DataFrame(columns=["model", "flip_rate"])
    for m in (low, high):
        flip = aa[aa["model"] == m]["flip_rate"]
        facts.append({"model": m, "decisions": len(ds[m]), "flip_rate": float(flip.iloc[0]) if len(flip) else float("nan"),
                      "usd": float(np.mean([d.get("usd", 0.0) for d in ds[m]])),
                      "tokens_out": float(np.mean([d.get("tokens_out", 0) for d in ds[m]])),
                      "latency_s": float(np.mean([d.get("latency_s", 0.0) for d in ds[m]]))})
    return {"low": low, "high": high, "sharpness": float(bp[high] / bp[low]), "table": pd.DataFrame(rows), "facts": pd.DataFrame(facts)}


# ---- the report -------------------------------------------------------------------------------------

def build(run_dir: str | Path) -> dict:
    """All eight readings for a run folder. Config block (optional): `interpret: {dial: [low, high],
    loss_split: {hint_noise: 0.4}}`. A reading whose inputs are missing is listed as not available."""
    profile, scenarios, decisions, manifest = load_run(run_dir)
    cfg = (manifest.get("config") or {}).get("interpret") or {}
    models = sorted({d["model"] for d in decisions if not d.get("probe")})
    out = {"run": manifest["run"], "profile": profile.name, "manifest": manifest, "models": {}, "missing": []}
    audit = reasons.audit(profile, scenarios, decisions)
    for m in models:
        coef, df = fit_model(profile, scenarios, decisions, m)
        att = audit["attention"][audit["attention"]["model"] == m] if len(audit["attention"]) else pd.DataFrame()
        out["models"][m] = {"lines": line_attribution(profile, scenarios, decisions, m, coef),
                            "defeat": margin_of_defeat(profile, scenarios, decisions, m, coef),
                            "say_do": say_do(scenarios, decisions, m),
                            "talk": talk_vs_weight(profile, att, coef, df) if len(att) else pd.DataFrame(),
                            "screens": screening(profile, scenarios, decisions, m)}
    out["transfer"] = transfer(profile, scenarios, decisions) if len(models) >= 2 else pd.DataFrame()
    if cfg.get("dial"):
        out["dial"] = dial(profile, scenarios, decisions, *cfg["dial"])
    if cfg.get("loss_split") is not None:
        from . import belief
        noise = float((cfg["loss_split"] or {}).get("hint_noise", 0.4))
        out["loss_split"] = loss_split(belief.demo(profile, hint_noise=noise))
        out["loss_split"].attrs["hint_noise"] = noise
    return out


def _pct(v: float, digits: int = 0, sign: bool = False) -> str:
    return "n/a" if v != v else f"{100 * v:{'+' if sign else ''}.{digits}f}%"


def markdown(rep: dict) -> str:
    scripted = all(m.get("provider") == "scripted" for m in rep["manifest"]["models"])
    L = [f"# How the buyer agents decide: {rep['run']}", "", f"Profile: `{rep['profile']}`.", ""]
    if scripted:
        L += ["**Scripted buyers only: this shows what each reading looks like, not how real models behave.**", ""]

    L += ["## 1. What one line of the offer is worth", "",
          "The line was hidden on a twin of the scenario. `observed` = change in that offer's pick share; `implied` = what "
          "the fitted choice model predicts for removing the field.", ""]
    t = pd.concat([v["lines"] for v in rep["models"].values()]) if rep["models"] else pd.DataFrame()
    if len(t):
        L += ["| model | line | pairs | observed | 95% interval | implied | line is read |", "|---|---|---|---|---|---|---|"]
        L += [f"| {r['model']} | {r['field']} | {int(r['pairs'])} | {100 * r['observed']:+.1f} pts | [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] | "
              f"{100 * r['implied']:+.1f} pts | {'yes' if r['read'] else 'not detectable'} |" for _, r in t.iterrows()]
    else:
        L += ["Not available: the run has no `drop_line` twins (config `challenge: {kinds: [drop_line, ...]}`)."]

    L += ["", "## 2. Margin of defeat: when an offer lost, by how much", "",
          "For every offer that lost to another offer: the price cut that would have put it level with the winner.", ""]
    for m, v in rep["models"].items():
        d = v["defeat"]
        if not d.get("losses"):
            L.append(f"- `{m}`: no losses to analyse.")
            continue
        causes = ", ".join(f"{r['field']} {100 * r['share']:.0f}%" for _, r in d["causes"].head(4).iterrows())
        L.append(f"- `{m}`: {d['losses']} lost offers. {_pct(d['by_chance'])} lost by chance (they were at least as good on paper). "
                 f"{_pct(d['within_3'])} were within a 3% price cut of winning and {_pct(d['within_5'])} within 5%; the typical "
                 f"real loss needed a {_pct(d['median_cut'], 1)} cut. For {_pct(d['below_cost'])} the cut would go below cost: "
                 f"not winnable on price. Lost mostly on: {causes}. The buyer bought nothing in {_pct(d['no_purchase'])} of decisions.")

    L += ["", "## 3. Say-do gap: is the stated price limit real", "",
          "Of the calls that picked an offer at its list price: `say` = share that stated it would still pick it at the "
          "raised price; `do` = share that did pick it at the raised price (on the twin). Gap above 0 = the stated limit "
          "is too generous.", ""]
    t = pd.concat([v["say_do"] for v in rep["models"].values()]) if rep["models"] else pd.DataFrame()
    if len(t):
        L += ["| model | price rise | pairs | say | do | gap | 95% interval | reading |", "|---|---|---|---|---|---|---|---|"]
        L += [f"| {r['model']} | {'all' if r['step'] == 'all' else _pct(float(r['step']))} | {int(r['pairs'])} | {_pct(r['say'])} | {_pct(r['do'])} | "
              f"{100 * r['gap']:+.0f} pts | [{100 * r['lo']:+.0f}, {100 * r['hi']:+.0f}] | {r['verdict']} |" for _, r in t.iterrows()]
    else:
        L += ["Not available: needs `price_up` twins and the rich reply format (stated switch price)."]

    L += ["", "## 4. What the agent talks about vs what moves it", "",
          "`talk` = share of written reasons that name the field. `weight` = the field's share of what actually moves "
          "choices. Reasons are never used as the measurement; this is the check on them.", ""]
    any_talk = False
    for m, v in rep["models"].items():
        if len(v["talk"]):
            any_talk = True
            L += [f"`{m}`", "", "| field | talk | weight | |", "|---|---|---|---|"]
            L += [f"| {r['field']} | {_pct(r['talk'])} | {_pct(r['weight'])} | {r['label']} |" for _, r in v["talk"].iterrows()] + [""]
    if not any_talk:
        L += ["Not available: no written reasons in this run (`reason_share`)."]

    L += ["", "## 5. Where the possible profit goes", ""]
    if "loss_split" in rep:
        L += [f"Belief box on scripted buyers of this profile; {100 * rep['loss_split'].attrs['hint_noise']:.0f}% of requests do not reveal "
              "the buyer type. The lines add up to 100% of what a seller with full knowledge would make.", "",
              "| | share of possible profit |", "|---|---|"]
        L += [f"| {r['line']} | {100 * r['share']:.1f}% |" for _, r in rep["loss_split"].iterrows()]
    else:
        L += ["Not available: add `interpret: {loss_split: {hint_noise: 0.4}}` to the config (uses the profile's scripted buyers)."]

    L += ["", "## 6. Does one offer policy serve every agent (transfer)", ""]
    t = rep["transfer"]
    if len(t):
        names = list(dict.fromkeys(t["predict"]))
        L += ["Weights learned from the row model, scored on the column model. 100% = as good as the column model's own "
              "weights; a low cell means that agent needs its own offer policy.", "",
              "| learned from \\ predicts | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for a in names:
            L.append(f"| {a} | " + " | ".join(_pct(t[(t["fit_on"] == a) & (t["predict"] == b)]["score"].iloc[0]) for b in names) + " |")
    else:
        L += ["Not available: needs at least two models in the run."]

    L += ["", "## 7. Terms that get an offer filtered out whatever its price", "",
          "A level is a screen when an offer with it is almost never bought even as the cheapest offer shown.", ""]
    found = False
    for m, v in rep["models"].items():
        s = v["screens"]
        hit = s[s["screen"]] if len(s) else s
        for _, r in hit.iterrows():
            found = True
            L.append(f"- `{m}`: **{r['field']} = {r['level']}** is a screen: bought {_pct(r['pick_rate'], 1)} of the time as the cheapest offer "
                     f"({int(r['exposures'])} cases; a cheapest offer usually wins {_pct(r['usual'])}). {_pct(r['offers_hit'])} of all offers carry it.")
    if not found:
        L.append("No screens found: every level can be bought back with price.")

    L += ["", "## 8. Reasoning dial", ""]
    if "dial" in rep:
        d = rep["dial"]
        diff = d["table"][d["table"]["differs"]]
        f = d["facts"].set_index("model")
        L.append(f"`{d['low']}` vs `{d['high']}`. Sharpness: the `{d['high']}` setting follows its tastes {d['sharpness']:.1f}x as "
                 f"consistently (ratio of price weights). Tastes (what a field is worth in % of price): "
                 + ("; ".join(f"{r['term']} moves {100 * r['shift']:+.1f} points ({_pct(r['low'], 1, True)} to {_pct(r['high'], 1, True)})"
                              for _, r in diff.iterrows()) if len(diff) else "no field is worth a different amount") + ".")
        L += ["", "| setting | decisions | same prompt twice disagrees | cost per decision | output tokens | latency |", "|---|---|---|---|---|---|"]
        L += [f"| {m} | {int(f.loc[m, 'decisions'])} | {_pct(f.loc[m, 'flip_rate'])} | ${f.loc[m, 'usd']:.5f} | {f.loc[m, 'tokens_out']:.0f} | "
              f"{f.loc[m, 'latency_s']:.2f}s |" for m in (d["low"], d["high"])]
    else:
        L += ["Not available: add `interpret: {dial: [<low setting model>, <high setting model>]}` to the config."]
    return "\n".join(L) + "\n"


def write(run_dir: str | Path) -> dict:
    rep = build(run_dir)
    rep["markdown"] = markdown(rep)
    (Path(run_dir) / "interpret.md").write_text(rep["markdown"])
    return rep
