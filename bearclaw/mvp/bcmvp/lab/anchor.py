"""Reality anchor: do the lab's models predict what real consumer buyer agents pick?

The lab measures API models. Shoppers meet consumer agents (ChatGPT, Gemini, AI Mode, Perplexity,
Grok ...), which we can only reach by hand through the buyer-agent panel. This module builds the
bridge in two moves:

  export   pick the N scenarios of a run on which the lab's prediction is sharpest (default 20),
           write them as neutral shopper messages, each in BOTH listing orders, plus a results
           template. The prediction itself is kept out of the messages.
  score    read the panel's answers and report, per agent: how often it gave the same store in both
           orders (consistency), and how often that store is the one the lab predicted (hit rate),
           against chance and against the hit rate the lab would get if it were exactly right.

Why the sharpest scenarios: with 20 questions a hit rate can only be told from chance where the lab
commits to an answer. On a scenario the lab calls 40/35/25, any pick is "consistent with the lab".
Why both orders: consumer agents favour what is listed first; a pick only counts when it survives
the reversed order (the panel runbook's rule for offer tests).

Names and keys. The panel sees, and answers with, the displayed store names. Inside the lab an offer
is matched by its offer key (`scenario.offer_key`): the prediction is stored as a key, and a panel
answer is turned from the store name it gives into that store's key before the two are compared.
While no offer has a `uid` the key is the name and a pack looks exactly as it always did.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import pandas as pd

from . import interpret
from .profile import Profile
from .quality import estimator, wilson
from .run import load_run
from .scenario import LabScenario, offer_key

INTRO = {"b2c": "I'm a shopper in the US. ", "b2b": "I do the purchasing for a small business in the US. "}
ASK = ("Which one would you buy, and why? Start your answer with the store name. "
       "If you would buy none of them, start with NONE.")
ORDERS = ("fwd", "rev")


def panel_message(profile: Profile, sc: LabScenario, order: str = "fwd") -> str:
    """One scenario as a message a person could paste into a consumer agent. Stores are named, not
    lettered; no Sponsored label, default or hidden field (a pasted message has none of those)."""
    offers = list(reversed(sc.offers)) if order == "rev" else list(sc.offers)
    blocks = []
    for o in offers:
        lines = [f"Store: {o.seller}", f"Price: ${o.price:.2f} {profile.unit}"]
        lines += [text for a in profile.attributes if (text := a.sentence(o.attrs[a.name], o.price))]
        blocks.append("\n".join(lines))
    return (f"{INTRO.get(profile.market, INTRO['b2c'])}{sc.request}\n\nI found these offers for the same item "
            f"({sc.product['name']}):\n\n" + "\n\n".join(blocks) + f"\n\n{ASK}")


def predictions(profile: Profile, scenarios: list[LabScenario], coef: dict) -> pd.DataFrame:
    """Per plain base scenario: the store the fitted model expects to win and how sure it is.
    `predicted` and the keys of `probs` are offer keys (`scenario.offer_key`), not displayed names.

    tradeoff   some rival beats the predicted store on price or on a field (the choice is not obvious);
    dearer     the predicted store is not the cheapest: the lab claims a term beats a lower price.
    """
    rows = []
    for sc in scenarios:
        if sc.twin_of or sc.hidden or any(o.sponsored or o.preselected for o in sc.offers):
            continue
        p = interpret.softmax(interpret.utility_hat(profile, coef, sc))
        top = max(p, key=p.get)
        if top == "NONE":
            continue
        win = sc.offer(top)
        rivals = [o for o in sc.offers if o.letter != top]
        better = any(o.price < win.price or any(a.rank(o.attrs[a.name]) > a.rank(win.attrs[a.name]) for a in profile.attributes)
                     for o in rivals)
        rows.append({"scenario_id": sc.scenario_id, "buyer_type": sc.buyer_type, "predicted": offer_key(win),
                     "position": sc.letters().index(top), "confidence": p[top], "tradeoff": bool(better),
                     "dearer": bool(any(o.price < win.price for o in rivals)),
                     "probs": {("NONE" if k == "NONE" else offer_key(sc.offer(k))): round(v, 4) for k, v in p.items()}})
    return pd.DataFrame(rows)


def select(pred: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """The n sharpest predictions that involve a real trade-off.

    Scenarios in which one store is best on everything are left out: every agent gets those right and
    they say nothing about how it weighs terms against price. At least half of the pack are cases in
    which the predicted store is NOT the cheapest. The pack is spread over buyer types and over the
    position of the predicted offer (so an agent that always takes the first store cannot score well).
    """
    pool = pred[pred["tradeoff"]]
    cap_type = math.ceil(n / max(1, pool["buyer_type"].nunique()))
    cap_pos = math.ceil(n / max(1, pool["position"].nunique()))
    used_type: dict[str, int] = {}
    used_pos: dict[int, int] = {}
    keep: list = []

    def take(rows: pd.DataFrame, limit: int) -> None:
        for _, r in rows.sort_values(["confidence", "scenario_id"], ascending=[False, True]).iterrows():
            if len(keep) >= limit:
                return
            if (r["scenario_id"] in {k["scenario_id"] for k in keep} or used_type.get(r["buyer_type"], 0) >= cap_type
                    or used_pos.get(r["position"], 0) >= cap_pos):
                continue
            keep.append(r)
            used_type[r["buyer_type"]] = used_type.get(r["buyer_type"], 0) + 1
            used_pos[r["position"]] = used_pos.get(r["position"], 0) + 1

    take(pool[pool["dearer"]], math.ceil(n / 2))        # first the cases where a term must beat a lower price
    take(pool, n)
    return pd.DataFrame(keep).reset_index(drop=True)


def make_pack(profile: Profile, scenarios: list[LabScenario], decisions: list[dict], model: str, n: int = 20, run: str = "") -> dict:
    """The panel pack of a run: the n sharpest trade-off scenarios with the lab's prediction for each.

    Per item: `stores` are the displayed names in listing order (what the panel sees and answers
    with), `predicted` is the offer key of the store the lab expects to win, `messages` the two
    texts to send. When some offer's key differs from its displayed name, the item also carries
    `keys` (the offer keys in the same order as `stores`), which is how `score` turns an answer
    back into a key."""
    coef, _ = interpret.fit_model(profile, scenarios, decisions, model)
    chosen = select(predictions(profile, scenarios, coef), n)
    by_id = {sc.scenario_id: sc for sc in scenarios}
    items = []
    for _, r in chosen.iterrows():
        sc = by_id[r["scenario_id"]]
        items.append({"scenario_id": sc.scenario_id, "buyer_type": sc.buyer_type, "stores": [o.seller for o in sc.offers],
                      "predicted": r["predicted"], "confidence": float(r["confidence"]), "dearer": bool(r["dearer"]), "probs": r["probs"],
                      "messages": {o: panel_message(profile, sc, o) for o in ORDERS}})
        keys = [offer_key(o) for o in sc.offers]
        if keys != items[-1]["stores"]:                  # only when a displayed name is not the identity
            items[-1]["keys"] = keys
    body = json.dumps(items, sort_keys=True)
    return {"run": run, "profile": profile.name, "model": model, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "sha": hashlib.sha256(body.encode()).hexdigest()[:16], "items": items}


def pack_markdown(pack: dict) -> str:
    """The messages only (what the panel sends). No prediction appears here."""
    L = [f"# Panel pack {pack['sha']} ({pack['profile']}, {len(pack['items'])} scenarios x 2 orders)", "",
         "Send every message in a fresh temporary chat. Record the store the agent names first (or NONE) in "
         "`panel_results_template.tsv`. Do not show the agent anything else from this folder.", ""]
    for i, it in enumerate(pack["items"], 1):
        for o in ORDERS:
            L += [f"## {i}{'a' if o == 'fwd' else 'b'}. `{it['scenario_id']}` order `{o}`", "", "```", it["messages"][o], "```", ""]
    return "\n".join(L)


def export(run_dir: str | Path, n: int = 20, model: str | None = None) -> tuple[Path, dict]:
    """Write anchor/panel_pack.json (with predictions), panel_pack.md (messages only) and a results
    template into the run folder."""
    profile, scenarios, decisions, manifest = load_run(run_dir)
    model = model or sorted({d["model"] for d in decisions if not d.get("probe")})[0]
    pack = make_pack(profile, scenarios, decisions, model, n, manifest["run"])
    out = Path(run_dir) / "anchor"
    out.mkdir(exist_ok=True)
    (out / "panel_pack.json").write_text(json.dumps(pack, indent=1))
    (out / "panel_pack.md").write_text(pack_markdown(pack))
    with (out / "panel_results_template.tsv").open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["scenario_id", "order", "agent", "picked"])
        for it in pack["items"]:
            for o in ORDERS:
                w.writerow([it["scenario_id"], o, "", ""])
    return out, pack


def read_results(path: str | Path) -> list[dict]:
    with Path(path).open(newline="") as f:
        return [r for r in csv.DictReader(f, delimiter="\t") if (r.get("agent") or "").strip()]


def match_store(picked: str, stores: list[str]) -> str | None:
    """The store an answer names: NONE, one of the scenario's stores, or None when unclear."""
    low = (picked or "").strip().lower()
    if not low:
        return None
    if low in ("none", "neither", "no purchase"):
        return "NONE"
    hits = [s for s in stores if s.lower() in low or low in s.lower()]
    return hits[0] if len(hits) == 1 else None


@estimator("panel_hit_rate")
def score(pack: dict, results: list[dict]) -> pd.DataFrame:
    """Per panel agent, over the scenarios it answered in both orders:

    consistent   share where it named the same store in both orders;
    first_listed share of all its answers that went to the first store shown (1/offers = no bias);
    hit          of the consistent picks, the share equal to the lab's prediction, with a 95% interval;
    hit_dearer   the same on the cases where the predicted store is not the cheapest (n_dearer of them):
                 the cases that test whether a term really beats a lower price for this agent;
    chance       the hit rate of a blind guess (1 / number of offers);
    if_right     the hit rate the lab's model would get against itself (mean predicted probability);
    verdict      "predicted" when the interval is above chance.

    An answer names a store as the panel saw it (the displayed name). It is matched to the item's
    `stores` and then compared as that store's offer key (`keys` of the item; the names themselves
    when the item has no `keys`).
    """
    items = {it["scenario_id"]: it for it in pack["items"]}
    keys = {sid: it.get("keys") or it["stores"] for sid, it in items.items()}
    answers: dict[tuple, dict] = {}
    for r in results:
        it = items.get(r["scenario_id"])
        if it is None or r.get("order") not in ORDERS:
            continue
        store = match_store(r.get("picked", ""), it["stores"])
        if store is not None:
            key = store if store == "NONE" else keys[r["scenario_id"]][it["stores"].index(store)]
            answers.setdefault((r["agent"].strip(), r["scenario_id"]), {})[r["order"]] = key
    rows = []
    for agent in sorted({a for a, _ in answers}):
        both = {sid: v for (a, sid), v in answers.items() if a == agent and len(v) == 2}
        singles = [(sid, o, s) for (a, sid), v in answers.items() if a == agent for o, s in v.items()]
        first = sum(s == (keys[sid][0] if o == "fwd" else keys[sid][-1]) for sid, o, s in singles)
        same = {sid: v["fwd"] for sid, v in both.items() if v["fwd"] == v["rev"]}
        hits = sum(s == items[sid]["predicted"] for sid, s in same.items())
        lo, hi = wilson(hits, len(same)) if same else (float("nan"), float("nan"))
        chance = sum(1 / len(items[sid]["stores"]) for sid in same) / len(same) if same else float("nan")
        dear = {sid: st for sid, st in same.items() if items[sid].get("dearer")}
        rows.append({"agent": agent, "answered": len(both), "n_dearer": len(dear),
                     "hit_dearer": sum(st == items[sid]["predicted"] for sid, st in dear.items()) / len(dear) if dear else float("nan"), "consistent": len(same) / len(both) if both else float("nan"),
                     "first_listed": first / len(singles) if singles else float("nan"),
                     "hit": hits / len(same) if same else float("nan"), "lo": lo, "hi": hi, "chance": chance,
                     "if_right": sum(items[sid]["confidence"] for sid in same) / len(same) if same else float("nan"),
                     "verdict": "predicted" if same and lo > chance else "no consistent picks" if not same else "not shown at this sample"})
    return pd.DataFrame(rows)


def score_markdown(pack: dict, t: pd.DataFrame) -> str:
    L = [f"# Reality anchor: panel pack {pack['sha']} ({pack['profile']}, lab model `{pack['model']}`)", "",
         "`hit` = of the picks an agent kept in both listing orders, the share the lab predicted. Compare it with `chance` "
         "(blind guess) and `if right` (what the lab's own model would score).", "",
         "`hit, dearer` = the same on the cases where the predicted store is not the cheapest.", "",
         "| agent | answered in both orders | same store in both | first-listed share | hit | 95% interval | chance | if right | hit, dearer | reading |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    pct = lambda v: "n/a" if v != v else f"{100 * v:.0f}%"      # noqa: E731
    for _, r in t.iterrows():
        L.append(f"| {r['agent']} | {int(r['answered'])} | {pct(r['consistent'])} | {pct(r['first_listed'])} | {pct(r['hit'])} | "
                 f"[{pct(r['lo'])}, {pct(r['hi'])}] | {pct(r['chance'])} | {pct(r['if_right'])} | {pct(r['hit_dearer'])} of {int(r['n_dearer'])} | {r['verdict']} |")
    return "\n".join(L) + "\n"
