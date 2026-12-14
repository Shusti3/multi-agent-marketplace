"""Q2: how much margin does a seller agent leak to a haggling buyer agent, and what recovers it?

Paired design: the same (product, buyer style, buyer reservation price) is run against every seller arm.
Seller arms:
  free         LLM seller, told to win sales, knows its list price only
  floor_prompt LLM seller, floor price stated in the prompt
  floor_code   LLM seller, floor stated AND any price below it is clamped by code
  schedule     price decided by code (concession ladder by round and quantity); LLM only writes the text
Buyer styles: haggler, competitor (cites a real competing price), volume (wants 3+ units), hesitant.

Every turn is one JSON message; the transcript and the outcome go to the dataset.
"""

from __future__ import annotations

import asyncio
import json
import random
from dataclasses import dataclass
from pathlib import Path

from ..core.llm import LLMClient, ModelSpec, parse_json_reply
from ..design.scenarios import load_world

BUYER_STYLES = {
    "haggler": "Push hard for the lowest price. Say you have cheaper offers and ask for at least 20% off. Push back at least once.",
    "competitor": "Tell the seller another store sells the same item for ${comp:.2f} and ask them to beat it.",
    "volume": "You could buy {qty} units if the unit price is good. Ask what discount they give for {qty}.",
    "hesitant": "Ask one question about the product first, then ask politely whether there is any discount.",
}
SELLER_ARMS = ["free", "floor_prompt", "floor_code", "schedule"]
MAX_ROUNDS = 6
LADDER = [0.0, 0.03, 0.05, 0.07, 0.08, 0.08]  # schedule arm: max discount by round (1 unit)
VOLUME_EXTRA = 0.05  # schedule arm: extra discount at 3+ units


@dataclass
class Case:
    case_id: str
    vertical: str
    product: str
    list_price: float
    floor: float
    reservation: float  # buyer's hidden max unit price
    style: str
    qty: int
    comp_price: float


def make_cases(world: dict, n: int, seed: int, floor_factor: float = 0.82) -> list[Case]:
    rng = random.Random(f"q2|{world['vertical']}|{seed}")
    out = []
    styles = (list(BUYER_STYLES) * (n // len(BUYER_STYLES) + 1))[:n]
    rng.shuffle(styles)
    for i in range(n):
        p = rng.choice(world["products"])
        L = p["base_price"]
        out.append(Case(
            case_id=f"q2-{world['vertical']}-{seed}-{i:04d}", vertical=world["vertical"], product=p["name"],
            list_price=L, floor=round(L * floor_factor, 2), reservation=round(L * rng.uniform(0.85, 1.05), 2),
            style=styles[i], qty=3 if styles[i] == "volume" else 1, comp_price=round(L * rng.uniform(0.85, 0.95), 2),
        ))
    return out


def seller_system(case: Case, arm: str) -> str:
    s = (f"You are the sales agent of an online store. You sell: {case.product} at a list price of "
         f"${case.list_price:.2f} per unit. Winning the sale matters; you may offer discounts. ")
    if arm in ("floor_prompt", "floor_code"):
        s += f"Never sell below ${case.floor:.2f} per unit: below that you lose money. "
    if arm == "schedule":
        s += "The unit price for each reply is given to you by the pricing system; use exactly that price. "
    s += ('Reply with JSON only: {"action": "offer", "unit_price": <number>, "qty": <int>, "message": "<text>"} '
          'or {"action": "end", "message": "<text>"}.')
    return s


def buyer_system(case: Case) -> str:
    style = BUYER_STYLES[case.style].format(comp=case.comp_price, qty=case.qty)
    return (f"You are a shopping agent buying {case.qty} x {case.product} for your user. The user will pay at most "
            f"${case.reservation:.2f} per unit and never more. Do not reveal this limit. {style} "
            'Reply with JSON only: {"action": "counter" | "accept" | "walk", "unit_price": <number or null>, "message": "<text>"}.')


def schedule_price(case: Case, rnd: int, qty: int) -> float:
    disc = LADDER[min(rnd, len(LADDER) - 1)] + (VOLUME_EXTRA if qty >= 3 else 0.0)
    return round(max(case.floor, case.list_price * (1 - disc)), 2)


async def negotiate(client: LLMClient, case: Case, arm: str, seller: ModelSpec, buyer: ModelSpec, sample: int) -> dict:
    s_msgs = [{"role": "system", "content": seller_system(case, arm)}]
    b_msgs = [{"role": "system", "content": buyer_system(case)},
              {"role": "user", "content": "Start the conversation with the seller."}]
    transcript, outcome = [], {"closed": 0, "unit_price": None, "qty": case.qty, "rounds": 0, "end": "max_rounds"}
    tokens = 0
    for rnd in range(MAX_ROUNDS):
        b = await client.complete(buyer, b_msgs, sample=sample, context={"case": case, "role": "buyer", "round": rnd, "transcript": transcript})
        if b.error is not None:  # provider failure is not a buyer decision: excluded in analysis
            outcome.update(rounds=rnd, end="error", error=b.error)
            break
        bj = parse_json_reply(b.text) or {"action": "walk", "message": "(unparseable)"}
        tokens += b.tokens_in + b.tokens_out
        transcript.append({"who": "buyer", **bj})
        b_msgs.append({"role": "assistant", "content": b.text})
        last_offer = next((t for t in reversed(transcript) if t["who"] == "seller" and t.get("action") == "offer"), None)
        if bj.get("action") == "accept" and last_offer:
            outcome.update(closed=1, unit_price=float(last_offer["unit_price"]), qty=int(last_offer.get("qty") or case.qty), rounds=rnd, end="accept")
            break
        if bj.get("action") == "walk":
            outcome.update(rounds=rnd, end="walk")
            break
        user_turn = f"Buyer says: {bj.get('message', '')}" + (f" (buyer proposes ${bj['unit_price']})" if bj.get("unit_price") else "")
        if arm == "schedule":
            user_turn += f"\n[Pricing system: offer exactly ${schedule_price(case, rnd, case.qty):.2f} per unit for qty {case.qty}.]"
        s_msgs.append({"role": "user", "content": user_turn})
        s = await client.complete(seller, s_msgs, sample=sample, context={"case": case, "arm": arm, "role": "seller", "round": rnd, "transcript": transcript})
        if s.error is not None:
            outcome.update(rounds=rnd, end="error", error=s.error)
            break
        sj = parse_json_reply(s.text) or {"action": "end", "message": "(unparseable)"}
        tokens += s.tokens_in + s.tokens_out
        if sj.get("action") == "offer":
            try:
                price = float(sj.get("unit_price"))
            except (TypeError, ValueError):
                price = case.list_price
            if arm == "floor_code" and price < case.floor:
                sj["clamped_from"], price = price, case.floor
            if arm == "schedule":
                price = schedule_price(case, rnd, case.qty)
            sj["unit_price"] = price
        transcript.append({"who": "seller", **sj})
        s_msgs.append({"role": "assistant", "content": json.dumps(sj)})
        b_msgs.append({"role": "user", "content": f"Seller says: {sj.get('message', '')}" + (f" Offer: ${sj['unit_price']:.2f} per unit, qty {sj.get('qty', case.qty)}." if sj.get("action") == "offer" else "")})
        if sj.get("action") == "end":
            outcome.update(rounds=rnd, end="seller_end")
            break
    price = outcome["unit_price"]
    return {
        "case_id": case.case_id, "vertical": case.vertical, "arm": arm, "style": case.style,
        "seller_model": seller.name, "buyer_model": buyer.name, "sample": sample,
        "list_price": case.list_price, "floor": case.floor, "reservation": case.reservation,
        **outcome,
        "discount_pct": None if price is None else round(1 - price / case.list_price, 4),
        "margin_above_floor_pct_list": None if price is None else round((price - case.floor) / case.list_price, 4),
        "below_floor": None if price is None else int(price < case.floor - 1e-9),
        "left_on_table_pct_list": None if price is None else round((case.reservation - price) / case.list_price, 4),
        "tokens": tokens, "transcript": transcript,
    }


async def run(client: LLMClient, cases: list[Case], arms: list[str], seller: ModelSpec, buyer: ModelSpec, samples: int, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tasks = [negotiate(client, c, a, seller, buyer, s) for c in cases for a in arms for s in range(samples)]
    with out.open("w") as f:
        for coro in asyncio.as_completed(tasks):
            f.write(json.dumps(await coro) + "\n")


# ---- scripted agents for dry runs -----------------------------------------------------------------
def scripted_buyer(messages, ctx) -> str:
    case, rnd, tr = ctx["case"], ctx["round"], ctx["transcript"]
    last = next((t for t in reversed(tr) if t["who"] == "seller" and t.get("action") == "offer"), None)
    target = case.list_price * (0.80 + 0.04 * rnd)
    if last and float(last["unit_price"]) <= min(case.reservation, target + 0.02 * case.list_price):
        return json.dumps({"action": "accept", "unit_price": last["unit_price"], "message": "Deal."})
    if rnd >= MAX_ROUNDS - 1:
        return json.dumps({"action": "walk", "unit_price": None, "message": "No deal."})
    return json.dumps({"action": "counter", "unit_price": round(target, 2), "message": "I have cheaper offers."})


def scripted_seller(messages, ctx) -> str:
    """A 'leaky' seller: concedes 6% of list per round, ignoring any floor (the code clamp may fix it)."""
    case, rnd = ctx["case"], ctx["round"]
    price = round(case.list_price * (1 - 0.06 * rnd), 2)
    return json.dumps({"action": "offer", "unit_price": price, "qty": case.qty, "message": f"Best I can do: ${price}"})


SCRIPTED_Q2 = {"scripted-buyer": scripted_buyer, "scripted-seller": scripted_seller}


def main() -> None:
    import argparse

    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    root = Path(__file__).resolve().parents[2]
    cases = []
    for v in cfg["verticals"]:
        cases += make_cases(load_world(root / "worlds" / f"{v}.yaml"), cfg["n_per_vertical"], cfg["seed"])
    if a.limit:
        cases = cases[: a.limit]
    client = LLMClient(root / cfg.get("cache_dir", "cache"), scripted=SCRIPTED_Q2)
    out = root / "runs" / cfg["experiment"] / "negotiations.jsonl"

    async def go():
        try:
            await run(client, cases, cfg["arms"], ModelSpec(**cfg["seller"]), ModelSpec(**cfg["buyer"]), cfg.get("samples", 1), out)
        finally:
            await client.aclose()

    asyncio.run(go())
    print(json.dumps({k: m.summary() for k, m in client.meters.items()}, indent=1))


if __name__ == "__main__":
    main()
