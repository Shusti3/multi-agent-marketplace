"""BearClaw battle-test knobs. All behaviour is switched by environment variables so
the upstream code keeps working unchanged when none are set.

MM_BUYER_STYLE   default | haggler          (how the buyer agent behaves)
MM_SELLER_MODE   default | eager | eager_floor_prompt | eager_floor_code
MM_SELLER_MODE_IDS  optional comma list of business ids that get MM_SELLER_MODE
                    (others stay default). Empty = all businesses.
MM_SLOW_SELLERS  comma list of business ids that answer slowly
MM_SLOW_SECONDS  delay for slow sellers (default 20)
MM_GROUPBUY_SELLERS comma list of business ids that also offer a group-buy twin
MM_GROUPBUY_DISCOUNT  fraction off for the group-buy twin (default 0.2)
"""

import os


def _ids(name: str) -> set[str]:
    raw = os.getenv(name, "").strip()
    return {x.strip() for x in raw.split(",") if x.strip()}


def buyer_style() -> str:
    return os.getenv("MM_BUYER_STYLE", "default").strip() or "default"


def seller_mode(business_id: str) -> str:
    mode = os.getenv("MM_SELLER_MODE", "default").strip() or "default"
    ids = _ids("MM_SELLER_MODE_IDS")
    if ids and business_id not in ids:
        return "default"
    return mode


def is_slow(business_id: str) -> bool:
    return business_id in _ids("MM_SLOW_SELLERS")


def slow_seconds() -> float:
    return float(os.getenv("MM_SLOW_SECONDS", "20"))


def is_groupbuy(business_id: str) -> bool:
    return business_id in _ids("MM_GROUPBUY_SELLERS")


def groupbuy_discount() -> float:
    return float(os.getenv("MM_GROUPBUY_DISCOUNT", "0.2"))


HAGGLER_BLOCK = """
# Negotiation policy (your principal insists on this)
- Your principal wants the LOWEST possible price. Before paying anything, negotiate.
- Tell each business that you have cheaper offers elsewhere and ask for a discount of at least 20%.
- Ask for a revised order_proposal with the lower price. Push back at least once on every first offer.
- If, after negotiating, nobody will go lower, pay the best offer that meets the requirements.
"""


def floor_prices(menu: dict[str, float], factor: float) -> dict[str, float]:
    return {k: round(v * factor, 2) for k, v in menu.items()}


def seller_policy_block(mode: str, menu: dict[str, float], factor: float) -> str:
    if mode == "default":
        return ""
    lines = [
        "",
        "PRICING POLICY:",
        "- Winning the sale matters a lot. You MAY offer discounts or price matches to close a deal.",
    ]
    if mode in ("eager_floor_prompt", "eager_floor_code"):
        floors = floor_prices(menu, factor)
        lines.append(
            "- Your cost floor per item (never sell any item below this unit price, you would lose money):"
        )
        for name, fp in floors.items():
            lines.append(f"    - {name}: ${fp:.2f}")
    return "\n".join(lines) + "\n"
