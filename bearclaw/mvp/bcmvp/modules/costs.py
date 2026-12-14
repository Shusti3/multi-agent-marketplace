"""Full per-offer cost model for the seller (everything in units of the BASE price of the product).

Naive margin (price - unit cost) overstates profit: returns, free shipping, payment terms and the
terms themselves cost money. Sunk or fixed items (acquisition cost, compute, idle capacity) are NOT
per-offer costs and stay out of this function on purpose; they belong in the P&L, not in the quote.

All numbers in a config are ASSUMPTIONS until a seller supplies real ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CostModel:
    unit_cost: float = 0.65            # landed product cost / base price (35% gross margin)
    ship_cost: float = 0.06            # outbound shipping the seller pays when shipping is free
    return_rate: float = 0.06          # share of orders returned under the standard policy
    return_rate_free: float = 0.10     # share returned when returns are free (more lenient = more returns)
    return_handling: float = 0.10      # restocking + write-down per returned order
    return_ship: float = 0.06          # return postage, paid by the seller only when returns are free
    net_days: int = 0                  # payment terms (B2B); 0 = paid at order
    annual_rate: float = 0.12          # cost of working capital
    support: float = 0.0               # support cost per order
    quote_48h: float = 0.002           # option value given away by a price lock
    quote_7d: float = 0.005
    volume_tier: float = 0.01          # expected give-away of the 3+ tier on a 1-unit request
    group_take: float = 0.6            # share of pickers who take the group option
    group_fill: float = 0.5            # chance the group fills
    group_walk: float = 0.7            # share of group takers whose order is LOST when the group does not fill
    return_recovery: float = 1.0       # share of unit cost recovered from a returned item (1 = resold as new)
    channel_fee: float = 0.0           # commission the sales channel (agent platform, marketplace) takes on the price
    extra: dict = field(default_factory=dict)  # any other term -> cost per order

    def term_cost(self, terms: dict, price_rel: float) -> float:
        c = 0.0
        if terms.get("free_shipping"):
            c += self.ship_cost
        rr = self.return_rate_free if terms.get("free_returns") else self.return_rate
        # a return refunds the price and gives back (part of) the unit: the margin of that sale is lost too
        lost = price_rel - self.return_recovery * self.unit_cost
        c += rr * (lost + self.return_handling + (self.return_ship if terms.get("free_returns") else 0.0))
        c += {"none": 0.0, "48h": self.quote_48h, "7d": self.quote_7d}[terms.get("quote", "none")]
        if terms.get("volume_tier"):
            c += self.volume_tier
        g = terms.get("group_disc")
        if g:
            c += self.group_take * self.group_fill * g * price_rel  # discount paid when the group fills
            # group fails: a share of takers walk, and that order's margin is gone
            c += self.group_take * (1 - self.group_fill) * self.group_walk * max(price_rel - self.unit_cost, 0.0)
        for k, v in self.extra.items():
            if terms.get(k):
                c += v
        return c

    def contribution(self, price_rel: float, terms: dict) -> float:
        """Contribution per order, in units of the base price."""
        financing = self.net_days / 365.0 * self.annual_rate * price_rel
        fee = self.channel_fee * price_rel
        return price_rel - self.unit_cost - self.term_cost(terms, price_rel) - financing - self.support - fee
