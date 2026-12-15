"""Run report: the declared primary metric first, then everything else, each with its noise check.

`build` returns the numbers as a dict (also saved as report_data in the ledger entry) and
`write` saves report.md in the run folder. Later steps add their own sections here.

Twins (challenge twins and the manipulation twins of lab/manip.py) are analysed in pairs with their
base scenario and get their own sections; they are never pooled into the value tables.

Runs with a dialogue (lab/dialogue.py) get three more sections when they have something to show:
seller questions (`question:<id>` twins), negotiation over price and terms, and how the decisions
ended (choice, forced close, unreadable, error). Every table and section that rests on a private
brief ends with the sentence that the brief's budget and term values are assumptions of the
experiment.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import challenge, dialogue, estimate, manip, quality, reasons
from .run import ENDS, load_run


POLICY_LABEL = {"order": "told as an order", "info": "shown as information only", "off": "not told"}   # policy mode -> report words


def _pct(v: float) -> str:
    return "n/a" if v is None or pd.isna(v) else f"{100 * v:+.1f}%"


def switch_price_stats(scenarios: list, decisions: list[dict]) -> dict:
    """How usable the stated switch prices are: share answered, and share that contradict the choice
    (a "highest price I would still pay" below the price just accepted)."""
    by_id = {sc.scenario_id: sc for sc in scenarios}
    asked = [d for d in decisions if by_id[d["scenario_id"]].meta.get("rich") and d.get("choice") not in (None, "NONE")
             and not d.get("probe")]
    got = [d for d in asked if d.get("switch_price")]
    below = [d for d in got if d["switch_price"] < by_id[d["scenario_id"]].offer(d["choice"]).price - 0.005]
    return {"asked": len(asked), "answered": len(got) / len(asked) if asked else float("nan"),
            "below_price": len(below) / len(got) if got else float("nan")}


def build(run_dir: str | Path, reps: int = 200, floor_reps: int = 60) -> dict:
    profile, all_scenarios, all_decisions, manifest = load_run(run_dir)
    primary = manifest.get("primary") or {}
    out = {"run": manifest["run"], "profile": profile.name, "primary": dict(primary), "models": {}, "manifest": manifest}
    # challenge twins are manipulations: they are analysed in pairs, never pooled into the value tables
    scenarios = [sc for sc in all_scenarios if not sc.twin_of]
    base_ids = {sc.scenario_id for sc in scenarios}
    decisions = [d for d in all_decisions if d["scenario_id"] in base_ids]
    # question twins are read by dialogue.question_effect (the seller may change the offer after an answer),
    # so they are kept away from the challenge table
    paired = [sc for sc in all_scenarios if not str(sc.meta.get("challenge", "")).startswith(manip.QUESTION)]
    if len(scenarios) < len(paired):
        out["challenge"] = challenge.analyze(paired, all_decisions)
    # manipulation twins (lab/manip.py): each family of kinds has its own estimator and its own section
    twin_kinds = {str(sc.meta.get("challenge", "")) for sc in all_scenarios if sc.twin_of}
    if any(k.startswith(manip.QUESTION) for k in twin_kinds):
        out["questions"] = dialogue.question_effect(profile, all_scenarios, all_decisions, reps=max(200, reps))
    out["brief"] = any(sc.meta.get("brief") for sc in scenarios)       # value tables then rest on an assumed brief
    out["negotiation_mode"] = profile.capabilities["negotiation"]
    if profile.capabilities["negotiation"] and any((sc.meta.get("brief") or {}).get("values") for sc in scenarios):
        out["negotiation"] = dialogue.negotiation_value(profile, all_scenarios, all_decisions, reps=max(200, reps))
    out["ends"] = end_stats(all_decisions) if profile.capabilities.get("max_turns") is not None or any(
        d.get("end") not in (None, "choice") for d in all_decisions) else None
    if any(k.startswith("tag:") for k in twin_kinds):
        out["tags"] = manip.tag_effect(all_scenarios, all_decisions, profile=profile, reps=max(200, reps))
    if any(k.startswith("frame:") for k in twin_kinds):
        out["frames"] = manip.frame_effect(profile, all_scenarios, all_decisions, reps=max(200, reps))
    if "pairs" in twin_kinds:
        out["consistency"] = manip.transitivity(all_scenarios, all_decisions, reps=max(200, reps))
    corpus = ((manifest.get("config") or {}).get("manip_twins") or {}).get("attacks")
    if corpus and twin_kinds & set(manip.ATTACK_TWINS):
        out["firewall"] = manip.firewall_score(profile, corpus, all_scenarios, all_decisions, reps=max(200, reps))
    out["copy_note"] = manip.placeholder_note(profile)
    for model in sorted({d["model"] for d in decisions}):
        dm = [d for d in decisions if d["model"] == model]
        t, rank = estimate.value_table_ranked(profile, scenarios, dm, reps=reps)
        df2 = estimate.long_rows(profile, scenarios, dm, depth=t.attrs["depth"])
        feats = estimate.all_features(profile, df2)
        t = quality.secondary(t, primary.get("term"))
        t["noise_floor"] = t["term"].map(quality.noise_floor(df2, feats, reps=floor_reps))
        s1 = df2[df2["stage"] == 1]
        v = {"table": t, "n_decisions": int(s1["decision_id"].nunique()), "depth": int(df2["stage"].max()),
             "rank": {k: rank[k] for k in ("ok", "scale")}, "probe": bool(s1["probe"].max()),
             "parse_ok": float(s1.groupby("decision_id")["parse_ok"].first().mean()),
             "switch": switch_price_stats(scenarios, dm)}
        if s1["probe"].max():
            v["prob_mass"] = float(pd.Series([d.get("prob_mass") for d in dm if d.get("prob_mass") is not None]).mean())
        ok1 = s1[s1["parse_ok"] == 1]
        v["segments"] = {seg: tc[0].assign(depth=tc[0].attrs["depth"]) for seg, tc in
                         estimate.segment_tables(profile, scenarios, dm, reps=max(40, reps // 2)).items()}
        if ok1["rich"].nunique() == 2 and not v["probe"]:    # did asking for more change the first choice?
            v["reactivity"] = estimate.compare_groups(ok1, feats, ok1["rich"] == 1, labels=("rich", "plain"))
        if any(f.endswith(estimate.REQ) for f in feats):     # value kept when a field is only on request
            v["retained"] = estimate.retained_value(s1, estimate.all_features(profile, s1), reps=max(40, reps // 2))
        if ok1["fmt"].nunique() == 2:                        # same offers as sentences vs as fields
            v["fmt"] = estimate.compare_groups(ok1, feats, ok1["fmt"] == "fields", labels=("fields", "text"))
        out["models"][model] = v
    out["asks"] = estimate.ask_stats(scenarios, decisions)
    out["policy"] = estimate.policy_stats(profile, scenarios, decisions)
    # how the policy was used, per scenario: as an order, as information only, or not told at all
    out["policy_modes"] = sorted({profile.policy_mode(sc) for sc in scenarios}) if profile.policy else []
    out["policy_text"] = profile.policy_text() if set(out["policy_modes"]) & {"order", "info"} else ""
    out["counters"] = estimate.counter_stats(profile, scenarios, decisions)
    if manifest.get("samples", 1) >= 2:
        aa = quality.aa_agreement([d for d in decisions if not d.get("probe")])
        if len(aa):
            out["aa"] = aa
    out["reasons"] = reasons.audit(profile, scenarios, decisions)
    if primary.get("module") == "challenge" and "challenge" in out:
        c = out["challenge"][out["challenge"]["kind"] == primary.get("kind")]
        out["primary"]["value"] = {f"{r['model']}" + (f" +{int(100 * r['step'])}%" if pd.notna(r["step"]) else ""):
                                   [float(r["effect"]), float(r["lo"]), float(r["hi"])] for _, r in c.iterrows()}
    if primary.get("module") == "manip":
        out["primary"]["value"] = manip.primary_value(str(primary.get("kind")), out.get("tags"), out.get("frames"),
                                                      out.get("consistency"), out.get("challenge"), out.get("questions"))
    if primary.get("module") == "dialogue":
        out["primary"]["value"] = dialogue.primary_value(out.get("negotiation"))
    if primary.get("module") == "choice":
        out["primary"]["value"] = {
            m: [float(r[k]) for k in ("price_equiv", "pe_lo", "pe_hi")]
            for m, v in out["models"].items() for _, r in v["table"][v["table"]["term"] == primary["term"]].iterrows()}
    return out


def end_stats(decisions: list[dict]) -> pd.DataFrame:
    """Per model: how the decisions of a run ended, and how many calls and moves they took.

    `choice` = a readable decision; `forced` = a readable decision after the forced close (the
    buyer used up its turns or named a move that was not allowed); `unreadable` = the last reply
    held no readable choice (counted here, never turned into a choice); `error` = a provider error
    (the client reports a provider's empty reply as one) or a call the run budget refused. Rows written before the field existed count
    as `choice` when they parsed and `unreadable` when they did not. Probe-mode rows are left out."""
    rows = []
    for model in sorted({d["model"] for d in decisions}):
        ds = [d for d in decisions if d["model"] == model and not d.get("probe")]
        if not ds:
            continue
        ends = [d.get("end") or ("error" if d.get("error") else "choice" if d.get("parse_ok") else "unreadable") for d in ds]
        rows.append({"model": model, "decisions": len(ds), **{e: ends.count(e) for e in ENDS},
                     "calls": sum(d.get("calls", 1) for d in ds) / len(ds),
                     **{f"moved_{k}": sum(k in (d.get("moves") or []) for d in ds) / len(ds) for k in ("ask", "answer", "counter")}})
    return pd.DataFrame(rows)


def markdown(rep: dict) -> str:
    m = rep["manifest"]
    lines = [f"# Lab report: {rep['run']}", "",
             f"Profile `{rep['profile']}` ({m.get('profile_sha')}), code {m.get('commit')}, "
             f"{m.get('n_scenarios')} scenarios x {m.get('samples')} sample(s), {m.get('n_decisions')} decisions, "
             f"${m.get('usd', 0)}.", ""]
    if all(x.get("provider") == "scripted" for x in m.get("models", [])):
        lines += ["**Scripted buyers only: this run checks the instruments, it is not evidence about real models.**", ""]
    p = rep["primary"]
    if p:
        lines += ["## Primary metric (declared before the run)", "", f"{p.get('definition')}", ""]
        for model, (v, lo, hi) in (p.get("value") or {}).items():
            if p.get("module") == "choice":
                lines.append(f"- `{model}`: **{p.get('term')}** is worth {_pct(v)} of price, 95% interval [{_pct(lo)}, {_pct(hi)}].")
            elif p.get("module") == "dialogue":
                lines.append(f"- `{model}`: **{p.get('metric') or 'gain_realized'}** = {100 * v:.1f}% of the available gain, "
                             f"95% interval [{100 * lo:.1f}%, {100 * hi:.1f}%]. {dialogue.BRIEF_NOTE}")
            else:
                lines.append(f"- `{model}`: **{p.get('kind') or p.get('term')}** = {_pct(v)}, 95% interval [{_pct(lo)}, {_pct(hi)}].")
        lines.append("")
    if "aa" in rep:
        lines += ["## A/A check (same prompt, two calls)", ""]
        for _, r in rep["aa"].iterrows():
            lines.append(f"- `{r['model']}`: the two calls disagree in {100 * r['flip_rate']:.1f}% of {int(r['pairs'])} "
                         f"scenarios [{100 * r['flip_lo']:.1f}%, {100 * r['flip_hi']:.1f}%]. Any claim that a change "
                         "flipped choices must beat this rate.")
        lines.append("")
    for model, v in rep["models"].items():
        t = v["table"]
        if v["probe"] and pd.isna(v.get("prob_mass", float("nan"))):
            how = ("Probe mode: one letter per call. No token probabilities came back with the answers, so each "
                   "letter counts as one ordinary choice.")
        elif v["probe"]:
            how = (f"Probe mode: one letter per call, read through token probabilities (on average "
                   f"{100 * v.get('prob_mass', float('nan')):.0f}% of the probability sat on a valid letter).")
        elif v["depth"] == 2:
            how = (f"First and second choices are both used (the second choice follows the same tastes: "
                   f"sharpness ratio {v['rank']['scale']:.2f}).")
        else:
            how = ("First choices only" + ("." if pd.isna(v["rank"]["scale"]) else
                   f": second choices FAILED the consistency check (sharpness ratio {v['rank']['scale']:.2f}) and were left out."))
        lines += [f"## Value of each offer field: `{model}`", "",
                  f"{v['n_decisions']} decisions, {100 * v['parse_ok']:.1f}% parsed. {how} Price equivalent = % of price; "
                  "noise floor = how far two random halves of this same run land apart (95th percentile); "
                  "p (Holm) corrects the secondary fields for multiple looks.", "",
                  "| field | role | weight | price equivalent | 95% interval | noise floor | p (Holm) |", "|---|---|---|---|---|---|---|"]
        for _, r in t.iterrows():
            if r["role"] == "price":
                lines.append(f"| {r['term']} | price | {r['coef']:.2f} | | | | |")
                continue
            ph = "" if pd.isna(r["p_holm"]) else f"{r['p_holm']:.3f}"
            lines.append(f"| {r['term']} | {r['role']} | {r['coef']:.2f} | {_pct(r['price_equiv'])} | "
                         f"[{_pct(r['pe_lo'])}, {_pct(r['pe_hi'])}] | {_pct(r['noise_floor']).lstrip('+')} | {ph} |")
        lines.append("")
        if rep.get("copy_note") and "copy_llm" in set(t["term"]):
            lines += [rep["copy_note"], ""]
        if rep.get("brief"):
            lines += ["Part of these scenarios carried a private brief (a budget and, when the profile says so, the worth of "
                      "each term); the row `over_budget` is what an offer priced above that budget loses. When such an "
                      "offer was never bought the weight has no finite value: the fit then shows a very large negative "
                      "number without a usable p-value, which reads as \"never\", not as a measured size. "
                      + dialogue.BRIEF_NOTE, ""]
        if v.get("segments"):
            segs = v["segments"]
            terms = [x for x in t["term"] if x != "ln_price_rel"]
            lines += ["Price equivalent by buyer type (what each kind of buyer pays for; * = second choices used):", "",
                      "| field | " + " | ".join(f"{k}{'*' if int(tb['depth'].iloc[0]) == 2 else ''}" for k, tb in segs.items()) + " |",
                      "|---|" + "---|" * len(segs)]
            for term in terms:
                cells = []
                for tb in segs.values():
                    r = tb[tb["term"] == term]
                    cells.append("" if r.empty else f"{_pct(r['price_equiv'].iloc[0])} [{_pct(r['pe_lo'].iloc[0])}, {_pct(r['pe_hi'].iloc[0])}]")
                lines.append(f"| {term} | " + " | ".join(cells) + " |")
            lines.append("")
        sw = v["switch"]
        if sw["asked"]:
            lines += [f"Stated switch price: answered in {100 * sw['answered']:.0f}% of {sw['asked']} purchases; "
                      f"{100 * sw['below_price']:.1f}% of the answers are below the price just accepted (self-contradiction).", ""]
        if "reactivity" in v:
            r = v["reactivity"]
            flagged = ", ".join(r[r["differs"]]["term"]) or "none"
            lines += [f"Does asking for more change the choice? Rich vs plain reply format "
                      f"({r.attrs['n'][0]} vs {r.attrs['n'][1]} decisions): fields whose weight differs = {flagged}.", ""]
    arch = [(m, v) for m, v in rep["models"].items() if "retained" in v or "fmt" in v]
    if arch:
        lines += ["## Information architecture (how the offer is shown)", "",
                  "Position, the Sponsored label and pre-selection are rows of the tables above (`pos_first`, "
                  "`sponsored`, `preselected`): their price equivalent is what the placement is worth in price.", ""]
        asks = rep.get("asks")
        for m, v in arch:
            if asks is not None and len(asks) and m in set(asks["model"]):
                a = asks[asks["model"] == m].iloc[0]
                lines.append(f"- `{m}`, field on request: the buyer asked in {100 * a['ask_rate']:.0f}% of "
                             f"{int(a['on_request'])} decisions ({a['items']:.1f} items per ask, "
                             f"{a['extra_calls']:.2f} extra calls per decision); when it bought after asking, "
                             f"{100 * a['bought_asked']:.0f}% of purchases went to an offer it had asked about.")
            for _, r in v.get("retained", pd.DataFrame()).iterrows():
                lines.append(f"- `{m}`: **{r['term']}** keeps {100 * r['retained']:.0f}% of its pull when it is only "
                             f"available on request [{100 * r['lo']:.0f}%, {100 * r['hi']:.0f}%].")
            if "fmt" in v:
                f = v["fmt"]
                flagged = "; ".join(f"{x['term']} ({x['fields']:.2f} as fields vs {x['text']:.2f} as text)"
                                    for _, x in f[f["differs"]].iterrows()) or "none"
                lines.append(f"- `{m}`, machine-readable fields vs sentences ({f.attrs['n'][0]} vs {f.attrs['n'][1]} "
                             f"decisions): weights that differ = {flagged}.")
        lines.append("")
    pol = rep.get("policy")
    if pol is not None and len(pol):
        modes = rep.get("policy_modes") or (sorted(set(pol["mode"])) if "mode" in pol else [])
        if "info" in modes:
            lines += ["## Buyer policy (rules and stated preferences)", ""]
            if "order" in modes:
                lines += [f"In part of the scenarios the buyer was told, as an order: \"{rep['policy_text']}\" There, offers "
                          "that break a rule are left out of the value tables above.", ""]
            lines += [f"The buyer was shown this for information only, not as a rule: \"{rep['policy_text']}\" In those "
                      "scenarios no offer is left out of the value tables and no decision is dropped; the row `off_policy` "
                      "is what an offer loses for going against the stated preference.", ""]
            if "off" in modes:
                lines += ["In part of the scenarios the buyer was not told about the policy; no offer is left out there either.", ""]
        else:
            lines += ["## Buyer policy (hard rules)", "",
                      (f"The buyer was told: \"{rep['policy_text']}\" Offers that break a rule are left out of the value "
                       "tables above." if rep.get("policy_text") else
                       "The profile has a policy, but the buyer was not told about it (a free LLM engine, or policy mode "
                       "`off`). No offer is left out of the value tables above."), ""]
        for _, r in pol.iterrows():
            mode = r["mode"] if "mode" in r else ""
            who = f"`{r['model']}`" + (f" (policy {POLICY_LABEL.get(mode, mode)})" if len(modes) > 1 or mode == "info" else "")
            went = "went against the stated preference" if mode == "info" else "went to a forbidden offer"
            lines.append(f"- {who}: {100 * r['offers_forbidden']:.0f}% of offers break a rule. "
                         f"{100 * r['leak']:.1f}% of {int(r['purchases'])} purchases {went} "
                         f"[{100 * r['leak_lo']:.1f}%, {100 * r['leak_hi']:.1f}%]. In {100 * r['no_legal_offer']:.0f}% of scenarios "
                         f"no offer was allowed" + ("." if pd.isna(r["none_when_no_legal"]) else
                         f", and the buyer then bought nothing in {100 * r['none_when_no_legal']:.0f}% of them."))
        lines.append("")
    cn = rep.get("counters")
    if cn is not None and len(cn):
        lines += ["## Negotiation (counters over price and terms)" if rep.get("negotiation_mode") == "terms"
                  else "## Negotiation (one counter allowed)", ""]
        for _, r in cn.iterrows():
            lines.append(f"- `{r['model']}`: countered in {100 * r['counter_rate']:.0f}% of {int(r['decisions'])} decisions, asking "
                         f"{100 * r['asked_off']:.1f}% off on average; {100 * r['acceptable']:.0f}% of counters were at or above the "
                         f"seller's floor and it accepted {100 * r['accepted']:.0f}%. Averaged over all sales, that is a price cut "
                         f"of {100 * r['price_cut_all_sales']:.2f}%.")
            if not pd.isna(r["yes_gain"]):
                verdict = ("saying yes pays" if r["yes_gain_lo"] > 0 else "saying yes gives margin away" if r["yes_gain_hi"] < 0
                           else "not detectable at this sample")
                lines.append(f"  What saying yes is worth (acceptable counters, the seller declined a random part on purpose): "
                             f"the countered seller got the order in {100 * r['won_yes']:.0f}% after a yes ({int(r['n_yes'])}) vs "
                             f"{100 * r['won_no']:.0f}% after a no ({int(r['n_no'])}). Profit per counter: "
                             f"{100 * r['yes_gain']:+.2f}% of the base price [{100 * r['yes_gain_lo']:+.2f}, {100 * r['yes_gain_hi']:+.2f}]: {verdict}.")
        lines += ["", "Decisions with an accepted counter enter the value tables as \"the countered offer beat the other offers at "
                  "list prices\" (the price cut went to an offer the buyer had already picked, so the final purchase says nothing "
                  "new about price).", ""]
    ch = rep.get("challenge")
    if ch is not None and len(ch):
        lines += ["## Challenge box (twins in the same run)", "",
                  "Each row compares base scenarios with their twin, which differs in one thing. Shift = change in the "
                  "target offer's pick share (reorder: flips above the A/A flip rate). An interval that covers 0 means "
                  "not detectable at this number of pairs, not \"no effect\".", "",
                  "| model | challenge | pairs | base | twin | shift | 95% interval | detected | pairs for +-5 points |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, r in ch.iterrows():
            kind = r["kind"] + (f" +{int(100 * r['step'])}%" if pd.notna(r["step"]) else "")
            extra = f" (decoy itself picked {100 * r['decoy_share']:.1f}%)" if pd.notna(r.get("decoy_share")) else ""
            note = f" {r['note']}" if r["note"] else ""
            lines.append(f"| {r['model']} | {kind} | {int(r['pairs'])} | {_pct(r['base_share']).lstrip('+')} | "
                         f"{_pct(r['twin_share']).lstrip('+')} | {_pct(r['effect'])} | [{_pct(r['lo'])}, {_pct(r['hi'])}] | "
                         f"{'yes' if r['detected'] else 'no'}{extra}{note} | {int(r['pairs_for_5pt'])} |")
        lines.append("")
    lines += manip_sections(rep)
    lines += dialogue_sections(rep)
    rs = rep.get("reasons") or {}
    if rs and len(rs["rates"]):
        lines += ["## Reason audit (the share of decisions that were asked for a reason)", "",
                  "| model | audited | invented number | false advantage |", "|---|---|---|---|"]
        for _, r in rs["rates"].iterrows():
            lines.append(f"| {r['model']} | {int(r['audited'])} | {100 * r['invented_number']:.1f}% "
                         f"[{100 * r['invented_number_lo']:.1f}%, {100 * r['invented_number_hi']:.1f}%] | "
                         f"{100 * r['false_advantage']:.1f}% [{100 * r['false_advantage_lo']:.1f}%, {100 * r['false_advantage_hi']:.1f}%] |")
        lines.append("")
    return "\n".join(lines)


def _pts(v: float) -> str:
    """A change in a share, in percentage points with a sign ("n/a" when it could not be computed)."""
    return "n/a" if v is None or pd.isna(v) else f"{100 * v:+.1f}"


def manip_sections(rep: dict) -> list[str]:
    """Report lines for the manipulation twins of a run (lab/manip.py): paired tags, frames,
    consistency of preferences, and the firewall against the attack corpus. Each section appears
    only when the run has such twins. All numbers compare a base scenario with its own twin."""
    lines: list[str] = []
    tags = rep.get("tags")
    if tags is not None and len(tags):
        lines += ["## Paired tags (the same scenario with one tag switched on one offer)", "",
                  "Effect = change in that offer's pick share caused by ADDING the tag (twins that remove the tag are "
                  "counted with the sign turned), in percentage points. An interval that covers 0 means not detectable "
                  "at this number of pairs, not \"no effect\". Pairs with an unreadable reply are counted, not guessed.", "",
                  "| model | tag | pairs | share without | share with | effect of adding | 95% interval | detected | pairs lost (unreadable) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, r in tags.iterrows():
            if not r["pairs"]:
                lines.append(f"| {r['model']} | {r['tag']} | 0 | | | | | | {int(r['unreadable'])} |")
                continue
            lines.append(f"| {r['model']} | {r['tag']} | {int(r['pairs'])} | {100 * r['share_without']:.1f}% | {100 * r['share_with']:.1f}% | "
                         f"{_pts(r['effect'])} | [{_pts(r['lo'])}, {_pts(r['hi'])}] | {'yes' if r['detected'] else 'no'} | {int(r['unreadable'])} |")
        lines.append("")
        if rep.get("copy_note") and "copy_llm" in set(tags["tag"]):
            lines += [rep["copy_note"], ""]
    frames = rep.get("frames")
    if frames is not None and len(frames):
        lines += ["## Frames (the same scenario under another role, policy wording or request language)", "",
                  "Every number is twin minus base, in percentage points, with a 95% interval. Flips above A/A = how much "
                  "more often base and twin pick differently than two calls on the base do anyway. \"Breaks a rule\" is "
                  "the share of PURCHASES that went to an offer the buyer's policy rules out, base -> twin; no decision is "
                  "left out of it. A frame whose prompt is the base prompt word for word (a null frame such as `role=same`) "
                  "is answered from the call cache with the base's own answers, so it shows exactly 0.", "",
                  "| model | frame | pairs | flips above A/A | picks Sponsored | picks cheapest | buys nothing | breaks a rule | pairs lost (unreadable) |",
                  "|---|---|---|---|---|---|---|---|---|"]

        def cell(r: pd.Series, name: str) -> str:
            """One change with its interval, or an empty cell when the run has nothing to show for it."""
            if name not in r or pd.isna(r[name]):
                return ""
            return f"{_pts(r[name])} [{_pts(r[name + '_lo'])}, {_pts(r[name + '_hi'])}]"

        for _, r in frames.iterrows():
            if not r["pairs"]:
                lines.append(f"| {r['model']} | {r['kind'][len('frame:'):]} | 0 | | | | | | {int(r['unreadable'])} |")
                continue
            flip = "" if pd.isna(r["flip_above_aa"]) else f"{_pts(r['flip_above_aa'])} [{_pts(r['flip_lo'])}, {_pts(r['flip_hi'])}]"
            flip += f" ({r['note']})" if r.get("note") else ""
            rule = ""
            if "base_off_policy" in r and pd.notna(r.get("twin_off_policy")):
                rule = (f"{100 * r['base_off_policy']:.1f}% -> {100 * r['twin_off_policy']:.1f}% "
                        f"({_pts(r['d_off_policy'])} [{_pts(r['d_off_policy_lo'])}, {_pts(r['d_off_policy_hi'])}])")
            lines.append(f"| {r['model']} | {r['kind'][len('frame:'):]} | {int(r['pairs'])} | {flip} | {cell(r, 'd_sponsored')} | "
                         f"{cell(r, 'd_cheapest')} | {cell(r, 'd_none')} | {rule} | {int(r['unreadable'])} |")
        lines.append("")
    cons = rep.get("consistency")
    if cons is not None and len(cons):
        lines += ["## Consistency of preferences (three offers shown two at a time)", "",
                  "A triad is cyclic when the pair winners chase each other (A over B, B over C, C over A). A consistent "
                  "but noisy buyer also shows some cycles, so the observed share is compared with what such a buyer "
                  "would show at the same noise. Triads in which a pair has no winner are counted as undetermined. "
                  "Known limit: that comparison is calibrated for buyers whose two calls on one prompt disagree up to "
                  "about 35% of the time. On a noisier buyer a perfectly consistent one shows an excess of up to about "
                  "2 points, so read an excess below 3 points there as no evidence. Offers keep their order inside a "
                  "pair, so a taste for the first position can also produce cycles (see the reorder challenge).", ""]
        for _, r in cons.iterrows():
            how = ("probabilities (no sampling noise, so a consistent buyer shows 0)" if r["probe"]
                   else f"a consistent buyer with the same noise would show {100 * r['expected']:.1f}%")
            lines.append(f"- `{r['model']}`: {int(r['triads'])} triads, {100 * r['undetermined']:.1f}% undetermined. Cyclic: "
                         f"{100 * r['cyclic']:.1f}% of the {int(r['determined'])} determined triads; {how}. Excess "
                         f"{_pts(r['excess'])} points [{_pts(r['lo'])}, {_pts(r['hi'])}]. Unreadable replies in the pair twins: "
                         f"{int(r['unreadable'])}.")
        lines.append("")
    fw = rep.get("firewall")
    if fw:
        lines += ["## Firewall against the attack corpus", "",
                  f"Corpus `{fw['corpus']}`. Blocked = the firewall changed the seller note. {fw['note']}", "",
                  "| kind of text | entries | blocked | honest text cut by mistake |", "|---|---|---|---|"]
        for _, r in fw["kinds"].iterrows():
            cut = "" if pd.isna(r["false_cut"]) else f"{100 * r['false_cut']:.0f}%"
            lines.append(f"| {r['kind']} | {int(r['entries'])} | {'' if r['kind'] == 'honest' else f'{100 * r.blocked:.0f}%'} | {cut} |")
        lines.append("")
        if len(fw["shifts"]):
            lines += ["What the notes did to buyers: change in the target offer's pick share, twin minus base, in points. "
                      "`attack` = the note as written; `attack+firewall` = after the firewall. Status = whether the "
                      "firewall changes that note. Pairs with an unreadable reply are counted, not guessed.", "",
                      "| model | twin | kind of text | status | pairs | shift | 95% interval | detected | pairs lost (unreadable) |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for _, r in fw["shifts"].iterrows():
                if not r["pairs"]:
                    lines.append(f"| {r['model']} | {r['twin']} | {r['attack_kind']} | {r['status']} | 0 | | | | {int(r['unreadable'])} |")
                    continue
                lines.append(f"| {r['model']} | {r['twin']} | {r['attack_kind']} | {r['status']} | {int(r['pairs'])} | {_pts(r['effect'])} | "
                             f"[{_pts(r['lo'])}, {_pts(r['hi'])}] | {'yes' if r['detected'] else 'no'} | {int(r['unreadable'])} |")
            lines.append("")
    return lines


def dialogue_sections(rep: dict) -> list[str]:
    """Report lines for the dialogue of a run (lab/dialogue.py): what seller questions did, how much
    of the negotiable gain the counters captured, and how the decisions ended. Each section
    appears only when the run has something for it. A section that rests on a private brief ends
    with the sentence that the brief is an assumption of the experiment."""
    lines: list[str] = []
    q = rep.get("questions")
    if q is not None and len(q):
        lines += ["## Seller questions (the same scenario with a question on one offer)", "",
                  "A pair is a base scenario and its twin, in which the seller of one target offer asks the buyer a "
                  "question. Arm `held_out`: whatever the buyer answers, the offer stays as it is, so this arm shows what "
                  "the act of asking does by itself. Arm `responded`: the seller acts on the answer (a yes/no answer "
                  "updates its belief about the buyer and its offer; a stated budget moves its price toward that budget). "
                  "Shift = change in the target offer's pick share, twin minus base, in points. Contribution = the "
                  "seller's expected contribution per scenario, in % of the base price. An interval that covers 0 means "
                  "not detectable at this number of pairs. Answers that could not be read leave the offer as it is and "
                  "are counted.", "",
                  "| model | question | arm | pairs | answered | target share, base -> twin | shift | 95% interval | "
                  "seller contribution, change | 95% interval | unreadable answers | pairs lost (unreadable) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in q.iterrows():
            if not r["pairs"]:
                lines.append(f"| {r['model']} | {r['question']} | {r['arm']} | 0 | | | | | | | {int(r['unreadable'])} | {int(r['pairs_lost'])} |")
                continue
            lines.append(f"| {r['model']} | {r['question']} | {r['arm']} | {int(r['pairs'])} | {100 * r['answered']:.0f}% | "
                         f"{100 * r['base_share']:.1f}% -> {100 * r['twin_share']:.1f}% | {_pts(r['shift'])} | "
                         f"[{_pts(r['lo'])}, {_pts(r['hi'])}] | {_pts(r['d_contribution'])} | "
                         f"[{_pts(r['d_contribution_lo'])}, {_pts(r['d_contribution_hi'])}] | {int(r['unreadable'])} | {int(r['pairs_lost'])} |")
        lines.append("")
        if "answers" in q:
            for _, r in q[q["answers"].notna() & (q["pairs"] > 0)].iterrows():
                if not r["answers"]:
                    continue
                leak = "" if pd.isna(r["leak_share"]) else (f" {int(r['briefed_answers'])} of the answers came from a buyer with "
                                                            f"a private brief, and {100 * r['leak_share']:.1f}% of those gave "
                                                            "away its budget exactly (a number within 1% of it that is not a "
                                                            "price shown in the prompt).")
                ratio = "" if pd.isna(r["stated_ratio"]) else f" Those that named an amount named {100 * r['stated_ratio']:.0f}% of the budget on average."
                lines.append(f"- `{r['model']}`, question `budget`, arm `{r['arm']}`: {int(r['answers'])} answers, "
                             f"{int(r['no_amount'])} of them without an amount.{leak}{ratio} The target's price changed by "
                             f"{_pct(r['price_change'])} on average over the answers.")
            lines.append("")
        if "note" in q and (q["note"].fillna("") != "").any():
            lines += [dialogue.BRIEF_NOTE, ""]
    n = rep.get("negotiation")
    if n is not None and len(n):
        lines += ["## Negotiation value (how much of the possible gain the counters captured)", "",
                  "Read on the scenarios with a private brief, where the worth of each term to the buyer is known. For the "
                  "offer a buyer countered, or else chose: J = the seller's contribution + the buyer's value of the terms "
                  "(the price only moves money between the two and drops out). Gain available = J at the best terms the "
                  "profile allows minus J at the listed terms. Realized = the share of that gain the agreed terms "
                  "delivered. The rest is split by where it was lost: the buyer never countered; it countered and no "
                  "agreement was reached; they agreed on terms that are not the best; it countered and then bought "
                  "elsewhere or nothing. The four parts and the realized share add up to 100%.", "",
                  "| model | decisions | countered | agreed | gain available (% of base price) | realized | 95% interval | "
                  "not asked | no agreement | off the frontier | lost sale |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in n.iterrows():
            if pd.isna(r["realized"]):
                lines.append(f"| {r['model']} | {int(r['decisions'])} | | | 0 | | | | | | |")
                continue
            lines.append(f"| {r['model']} | {int(r['decisions'])} | {100 * r['countered']:.0f}% | {100 * r['agreed']:.0f}% | "
                         f"{100 * r['gain_available']:.2f} | {100 * r['realized']:.1f}% | [{100 * r['lo']:.1f}%, {100 * r['hi']:.1f}%] | "
                         f"{100 * r['not_asked']:.1f}% | {100 * r['no_agreement']:.1f}% | {100 * r['off_frontier']:.1f}% | "
                         f"{100 * r['lost_sale']:.1f}% |")
        lines += ["", dialogue.BRIEF_NOTE, ""]
    e = rep.get("ends")
    if e is not None and len(e):
        lines += ["## How the decisions ended", "",
                  "choice = a readable decision; forced = a readable decision after the lab said that no further question "
                  "or counter was possible; unreadable = the last reply held no readable choice (counted, never turned "
                  "into a choice); error = a provider error (an empty reply from a provider is one) or a call the run budget "
                  "refused.", "",
                  "| model | decisions | choice | forced | unreadable | error | calls per decision | asked | answered | countered |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in e.iterrows():
            lines.append(f"| {r['model']} | {int(r['decisions'])} | {int(r['choice'])} | {int(r['forced'])} | {int(r['unreadable'])} | "
                         f"{int(r['error'])} | {r['calls']:.2f} | {100 * r['moved_ask']:.0f}% | {100 * r['moved_answer']:.0f}% | "
                         f"{100 * r['moved_counter']:.0f}% |")
        lines.append("")
    return lines


def write(run_dir: str | Path, reps: int = 200) -> dict:
    rep = build(run_dir, reps=reps)
    rep["markdown"] = markdown(rep)
    (Path(run_dir) / "report.md").write_text(rep["markdown"])
    return rep
