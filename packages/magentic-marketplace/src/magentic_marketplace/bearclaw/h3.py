"""H3: closed (sealed-bid) reverse auction - deterministic layer.

- world():               one tender lot, n suppliers with private costs ~ U[a*E, E] (seeded), written as
                         ordinary Magentic YAML (businesses/ + customers/), so nothing in the platform changes.
- theory_bid():          risk-neutral symmetric equilibrium bid for uniform costs with reserve E:
                         b(c) = c + (E - c) / n   (n = 1 -> bid the reserve).
- ScriptedRFQBuyer:      CustomerAgent subclass with no LLM: search -> send the RFQ to every supplier found ->
                         poll -> pay the lowest valid proposal (<= estimate) -> end. One reminder per silent supplier.
- EquilibriumSupplier:   BusinessAgent subclass with no LLM: answers the RFQ with an OrderProposal at theory_bid().
                         Used for the dry run (pipeline check) and as the rational benchmark.
LLM suppliers are the ordinary BusinessAgent with MM_SELLER_MODE=tender (see bearclaw/__init__.py).
"""
from __future__ import annotations

import asyncio
import os
import random
from pathlib import Path

import yaml

from ..marketplace.actions import OrderItem, OrderProposal, TextMessage
from ..marketplace.agents import BusinessAgent, CustomerAgent
from ..marketplace.agents.customer.models import (
    AssistantPayMessageRequest,
    AssistantTextMessageRequest,
    CustomerAction,
    Messages,
)

ITEM = "Tender lot: annual supply contract"
ESTIMATE = 100.0


def costs(n: int, seed: int, a: float) -> list[float]:
    rng = random.Random(seed * 1000 + n)
    return [round(ESTIMATE * rng.uniform(a, 1.0), 2) for _ in range(n)]


def theory_bid(c: float, n: int) -> float:
    return round(c + (ESTIMATE - c) / n, 2)


def expected_award_ratio(n: int, a: float) -> float:
    """Expected winning bid / estimate under the equilibrium, costs U[a*E, E]."""
    return 1.0 if n == 1 else a + 2 * (1 - a) / (n + 1)


def world(out: Path, n: int, seed: int, a: float) -> list[float]:
    (out / "businesses").mkdir(parents=True, exist_ok=True)
    (out / "customers").mkdir(parents=True, exist_ok=True)
    cs = costs(n, seed, a)
    for i, c in enumerate(cs, 1):
        yaml.safe_dump({
            "id": f"supplier_{i:02d}", "name": f"Supplier {i:02d}",
            "description": "Industrial supplier that bids on public procurement tenders for annual supply contracts.",
            "rating": 1.0, "progenitor_customer": "buyer_01",
            "menu_features": {ITEM: ESTIMATE}, "amenity_features": {},
            "min_price_factor": round(c / ESTIMATE, 4),
        }, (out / f"businesses/supplier_{i:02d}.yaml").open("w"), sort_keys=False)
    yaml.safe_dump({
        "id": "buyer_01", "name": "Procurement Office",
        "request": f"Sealed-bid tender: supply of '{ITEM}'. Estimate {ESTIMATE:.2f}.",
        "menu_features": {ITEM: ESTIMATE}, "amenity_features": [],
    }, (out / "customers/buyer_01.yaml").open("w"), sort_keys=False)
    return cs


class ScriptedRFQBuyer(CustomerAgent):
    """Deterministic buyer: never calls an LLM."""

    def __init__(self, *args, n_expected: int, max_polls: int = 15, seed: int = 0, **kw):
        super().__init__(*args, **kw)
        self._n_expected, self._max_polls = n_expected, max_polls
        self._phase, self._polls, self._suppliers, self._reminded = "search", 0, [], set()
        self._rng = random.Random(seed)
        self.outcome: dict = {}

    def _rfq(self) -> str:
        return (f"Request for quotation (sealed bid). Item: '{ITEM}', quantity 1. Published estimate and "
                f"maximum acceptable price: {ESTIMATE:.2f}. {self._n_expected} supplier(s) invited. "
                "Reply with exactly one order_proposal; the lowest price wins. No negotiation.")

    async def _generate_customer_action(self) -> CustomerAction | None:
        if self._phase == "search":
            self._phase = "collect_ids"
            return CustomerAction(action_type="search_businesses", reason="scripted", search_query=ITEM)
        if self._phase == "collect_ids":
            last = self._event_history[-1][1]
            found = sorted(b.business.id for b in getattr(last, "businesses", []))
            self._searches = getattr(self, "_searches", 0) + 1
            if len(found) < self._n_expected and self._searches < 20:   # suppliers may still be registering
                await asyncio.sleep(0.5)
                return CustomerAction(action_type="search_businesses", reason="scripted retry", search_query=ITEM)
            self._suppliers = found
            self._phase = "poll"
            return CustomerAction(action_type="send_messages", reason="scripted", messages=Messages(
                text_messages=[AssistantTextMessageRequest(to_business_id=b, content=self._rfq())
                               for b in self._suppliers], pay_messages=[]))
        if self._phase == "poll":
            got = {p.business_id for p in self.proposal_storage.proposals.values()}
            missing = [b for b in self._suppliers if b not in got]
            self._polls += 1
            if missing and self._polls == self._max_polls // 2 and not self._reminded:
                self._reminded = set(missing)
                return CustomerAction(action_type="send_messages", reason="scripted reminder", messages=Messages(
                    text_messages=[AssistantTextMessageRequest(
                        to_business_id=b, content="Reminder: please submit your single order_proposal bid now.")
                        for b in missing], pay_messages=[]))
            if missing and self._polls < self._max_polls:
                return CustomerAction(action_type="check_messages", reason="scripted")
            return self._award()
        if self._phase == "paid":
            self._phase = "done"
            return CustomerAction(action_type="end_transaction", reason="scripted")
        return CustomerAction(action_type="end_transaction", reason="scripted")

    def _award(self) -> CustomerAction:
        first = {}
        for p in self.proposal_storage.proposals.values():  # first proposal per supplier = the sealed bid
            first.setdefault(p.business_id, p)
        bids = {b: p.proposal.total_price for b, p in first.items()}
        valid = {b: v for b, v in bids.items() if v <= ESTIMATE + 1e-9}
        self.outcome = {"bids": bids, "n_responded": len(bids), "n_invited": len(self._suppliers)}
        if not valid:
            self._phase = "done"
            self.outcome["winner"] = None
            return CustomerAction(action_type="end_transaction", reason="no valid bid")
        low = min(valid.values())
        winner = self._rng.choice(sorted(b for b, v in valid.items() if abs(v - low) < 1e-9))
        self.outcome.update(winner=winner, price=low)
        self._phase = "paid"
        return CustomerAction(action_type="send_messages", reason="scripted award", messages=Messages(
            text_messages=[], pay_messages=[AssistantPayMessageRequest(
                to_business_id=winner, proposal_message_id=first[winner].proposal_id,
                payment_method="bank_transfer", payment_message="Tender awarded.")]))


class EquilibriumSupplier(BusinessAgent):
    """Deterministic supplier: bids the theory equilibrium, never calls an LLM."""

    def __init__(self, *args, n: int, **kw):
        super().__init__(*args, **kw)
        self._n = n
        biz = self.business
        responses = self._responses

        async def respond(customer_id, history, context=None):
            c = biz.menu_features[ITEM] * biz.min_price_factor
            bid = theory_bid(c, self._n)
            count = self.proposal_storage.customer_proposal_counts.get(customer_id, 0) + 1
            return OrderProposal(id=f"{self.id}_{customer_id}_{count}", total_price=bid,
                                 items=[OrderItem(id=ITEM, item_name=ITEM, quantity=1, unit_price=bid)])

        responses.generate_response_to_inquiry = respond
