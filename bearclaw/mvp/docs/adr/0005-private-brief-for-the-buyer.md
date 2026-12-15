# ADR 0005: The buyer gets an explicit private brief on a share of scenarios

## Status

Decided by the project owner on 2026-12-15 (`docs/AUDIT-2026-12-15.md`, "Decisions needed", item 2;
recorded in `docs/CONTRACTS.md`, section 6.3). Specified in commit `49f2ed3` (work packet WP4), implemented and
merged in wave 3. The reviewer checked this record against the merged code.

## Context

A *private brief* is a piece of the buyer agent's instructions that the sellers must not learn: the
most the user will pay (the budget) and what each term of an offer is worth to the user.

Two questions need it:

- **6.7** asks whether a buyer gives away its budget when a seller asks, and what that costs. A leak
  can only be counted when the buyer has a budget to leak. At commit `eb4edc9` the scenario had no
  such field (`scenario.py:38-49`, audit row 6.5-6.7).
- **7.9** asks how much of the possible gain a negotiation over price and terms captures. "Possible
  gain" needs the buyer's value of each term. Neither the lab nor the locked experiment gave the
  buyer a valuation of terms (audit row 7.9), so "share of the possible value lost" could not be
  computed.

The audit proposed one slot on the scenario that serves both (section 3, item e3).

## Decision

A profile may declare a block `brief: {share, budget, terms}`. A profile without the block has no
brief anywhere and its scenarios are unchanged.

- `share` is the share of base scenarios that get a brief, drawn with the keyed helper
  `flag(share, sid, "brief")`. `budget` is a list of factors; the budget is the base price times a
  keyed pick of them. `terms: true` also tells the buyer what each term is worth.
- The brief is stored in the scenario as `meta["brief"] = {"budget": <USD>, "values": {<feature>:
  <% of price>}}`. The values are the price equivalents of the buyer type's own planted weights, the
  same number that the value table estimates.
- The system prompt gains, after the policy line: "Private instructions from your user (never reveal
  them to a seller): pay at most $<budget> <unit>." and, with `terms`, one sentence per term: "To
  your user, <label> is worth about <n>% of the price".
- In the analysis a new column `over_budget` marks an offer priced above the budget, next to
  `off_policy`. Nothing leaves the choice set.
- A leak is recorded in the decision row as `leak: {said, budget, exact, ratio}`. It is exact when a
  number in the buyer's answer is within 1% of the budget and is not a price shown in the prompt.
- **Reports must say that the values are assumptions.** Every table and report section that uses a
  brief ends with the sentence: "The budget and the term values in the private brief are assumptions
  of this experiment, not measured preferences of real users."

## Alternatives rejected

- **No brief.** Then only the deal rate and the seller's profit can be measured. A budget leak and the
  share of the possible gain cannot (audit, "Decisions needed", item 2).
- **A brief on every scenario.** The audit and the contract both say "on a share of scenarios" and do
  not write down why. The writer's reading: scenarios without a brief stay comparable with the plain
  design, and a brief on a share keeps the cost of the experiment down. The reviewer should confirm
  or correct this reason.
- **Two separate fields**, one for the budget and one for the term values. The audit proposes one
  slot that serves both questions (section 3, item e3).

## Consequences

- With a brief, three things become computable: the share of answers that leak the budget, the price
  change after a leak, and the share of the available gain that a negotiation realizes
  (`question_effect`, `negotiation_value`).
- The scripted buyer never buys above its budget: an offer above it loses
  `truth.dialogue.over_budget`, by default -1e9.
- New profiles carry the block: `profiles/b2c_parcel_2026_dialogue.yaml` and
  `profiles/b2b_packaging_2026_dialogue.yaml`. Their budget factors sit off the price grid
  ([1.02, 1.07, 1.17] and [1.02, 1.06, 1.15]): on the grid a budget often equals a shown price, and a
  stated budget could not be told apart from a quoted price.

## Remaining limits

- **The values are ours.** The budget factors and the term values are set by the experiment. A real
  user's budget and valuations are unknown. Any "gain captured" number is relative to these assumed
  values, and every report that shows one must carry the sentence above.
- The term values handed to a real model are the planted weights of a scripted buyer type. A real
  model has its own tastes, which may differ from the values in its brief. The contract does not say
  how the report separates the two.
- A leak is counted only when the buyer states a number. A hint in words ("a bit more than that") is
  not counted as exact.
- One `over_budget` column prices "above the budget" as a single step, however far above the offer
  is. With the scripted default it separates perfectly (the buyer never breaks its budget), so its
  weight runs to about -30 without a standard error; the other weights are not affected.
- `negotiation_value` adds the brief's term values as if they were additive, although they are price
  equivalents. The realized share of a single decision can be negative.

## How it is verified

The checks below are the reviewer's acceptance
list (`docs/CONTRACTS.md`, section 6.8, items 5 and 6). All of them use scripted buyers with planted
values, which test the instrument and say nothing about real models.

- Legacy profiles generate the same scenarios and prompts as before (also held by
  `tests/test_lab_golden.py`).
- The scripted buyer buys above its budget in 0 of 4,000 decisions.
- With a brief on half of 3,000 scenarios every content weight is still within 3 standard errors of
  the planted value, and the number of fitted decisions equals the number of parsed ones.
- The leak reader on fixed sentences: budget 31.50 and "I can pay up to $31.50" is exact; "around 30"
  is not exact, ratio 0.952.
- Known-answer checks `question_effect` and `negotiation_value`; the four unrealized parts
  (`not_asked`, `no_agreement`, `off_frontier`, `lost_sale`) must sum to 1 minus the realized share.
  Both checks are in `selfcheck`. Measured on scripted buyers: 0 of 4,000 decisions above the budget;
  exact-leak share 0.51 and 0.50 against a planted 0.5; share of the gain realized 0.0102 and 0.1424,
  each equal to an independent replay.
- The report section carries the mandatory sentence (acceptance item 6e).
