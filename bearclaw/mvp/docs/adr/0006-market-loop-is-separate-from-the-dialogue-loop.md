# ADR 0006: The market loop (seats over rounds) is separate from the dialogue loop

## Status

Accepted and in the code since commit `796e60b` (wave 1, block 3, work packet WP2,
`docs/CONTRACTS.md` section 4). The module is `bcmvp/lab/arena.py`.

## Context

Two questions are about sellers that react to each other over time.

- **5.7** asks what a lever (for example free returns) is worth once every seller has adopted it.
- **5.6** asks whether sellers that are run by models drift towards high prices without being told to
  (tacit collusion).

The audit (`docs/AUDIT-2026-12-15.md`) found at commit `eb4edc9` that rivals never moved:
`market.py:72-74` returned whatever the scenario generator had drawn, and in `seller.py:337-366` each
seller arm answered alone against frozen rivals, with no history in its prompt.

The audit also tested the idea of one engine for all conversation-like questions (section 3, item a).
It confirmed that idea for the four dialogue questions and refuted it for 5.6: "5.6 is a different
loop: no conversation, state = each seller's last offer, across many sale opportunities. It shares
its loop with 5.7."

A scratch probe in the audit showed that 5.7 needs no model call: it converged in 4 rounds in under a
second.

## Decision

A second loop, the *market loop*, is built as its own module. It does not go through `run.decide`.

- A *seat* is one seller's place in the market, held by a policy. The state of the market is one
  offer per seat. A *round* is one update of those offers.
- `arena.Market` holds identical sellers that quote for the same sale opportunity. Demand is a
  mixture of logit buyers (`arena.taste_table`: the profile's planted tastes, or one vector fitted on
  a lab run), with "buy nothing" as an alternative.
- **Equilibrium** (`arena.equilibrium`): each seat in turn moves to its best reply until nobody
  moves. No model call. `arena.lever_value` compares three such resting points: nobody may use the
  lever, one seller alone may, everybody may.
- **Repeated market** (`arena.play`): every round, each seat sees the last `window` rounds and sets
  its offer. A seat is a rule (`BestResponseSeat`, `FixedSeat`), a model (`LLMSeat`) or a scripted
  stand-in for a model (`ScriptedUndercutter`, `ScriptedMatcher`). `arena.summarise` gives the
  *collusion index*: (average price of the last third of the rounds minus the equilibrium price)
  divided by (the joint-profit price minus the equilibrium price). 0 is competitive, 1 is fully
  collusive.
- **Saturation** (`arena.saturation`) is a free check on run data: does a lever keep its pull in
  scenarios where every offer has it?
- The equilibrium of 5.7 is the competitive benchmark that 5.6 needs, so both run on the same
  `Market`.

Commands: `python -m bcmvp.lab equilibrium <profile> [--run DIR --model NAME] [--lever ATTR]
[--sellers N] [--reps N] [--out DIR]` and `python -m bcmvp.lab arena <config> [--out DIR]`.

## Alternatives rejected

- **Putting price wars into the buyer-seller dialogue** (one stateful engine for everything).
  Rejected by the audit: a dialogue is one conversation that ends in one decision; a market is many
  sale opportunities with no conversation, and its state is each seller's last offer. Forcing both
  into `run.decide` would put seller rounds into the function every buyer run depends on.
- **Reusing `bcmvp/modules/offer_opt.py`.** Rejected: it is tied to the feature list of the locked
  experiment (`offer_opt.py:57-73`, `:115`, audit section 3, item c).
- **Calling a buyer model in every round.** Rejected: the buyers stay the fitted logit, so the market
  loop makes no buyer calls. The only calls are those of model seats.

## Consequences

- 5.7 costs nothing: no call is made. 5.6 costs one call per model seat and round, capped by
  `max_calls` in the config.
- The risk for existing runs is low: `arena.py` is a new module that reads `market.py` and edits
  nothing in the buyer path.
- An unreadable reply of a model seat keeps the seat's previous offer and is counted in the `invalid`
  column. It is never read as a price.
- Reports carry the scripted banner when buyers or seats are scripted, and a fixed warning line when
  the equilibrium lies outside the prices the buyers were tested on.

## Remaining limits

From `docs/DEVIATIONS.md`, WP2, and the audit, section 3, item c.

- **Grid edge.** On `profiles/b2c_parcel_2026.yaml` with planted tastes the equilibrium price is
  0.80 of the list price, the lowest price on the grid (0.80 to 1.20). Buyers were shown prices from
  0.90 to 1.10 only. The lever numbers there show a direction, not a size.
- **Cancellation by assumption.** Under the logit a lever that every seller has cancels between
  sellers; only its pull against "buy nothing" is left. Part of the answer to 5.7 is therefore the
  model's assumption. `saturation` tests it, but with little power on the stock consumer profile
  (10 of 250 such decisions bought nothing in 2,000 scenarios). Coverage of its 95% interval on a
  correct logit was 91% over 80 seeds.
- **Identical sellers.** The profile has one cost model, so all seats have the same costs.
- **Several resting points.** On a grid the result can depend on the start and on the order of the
  seats. A cycle is reported, not resolved.
- **Policy frames are not seen.** The market asks `profile.enforces_policy()` without a scenario, and
  a fitted `off_policy` weight is not carried into the market.
- **Two matchers hold each other up** even when a third seller undercuts (index 0.88 on the consumer
  profile).
- `max_calls` counts cached calls too, so a rerun from the cache stops at the same place.
- No real seller model was run. Whether real models collude is unknown.

## How it is verified

Every number below comes from rule seats and scripted buyers with planted tastes. They show that the
instrument finds what was planted. They say nothing about real models.

- Known-answer checks in `selfcheck` (printed at commit `71f146e`): `equilibrium` (price 0.95 against
  a closed form of 0.946, 3 rounds; the edge case is flagged; a cycle is caught),
  `lever_at_equilibrium` (gain when everybody has a free lever: 0; gain for one seller alone: 0.689),
  `collusion_index` (undercutting seats about 0, matching seats 1), `saturation` (ordinary buyers
  0.097 [-0.291, 0.51]; a buyer whose taste halves -1.8 [-2.15, -1.49], planted -1.58).
- `tests/test_lab_arena.py`, 26 test functions, among them
  `test_1_converged_equilibrium_is_a_fixed_point`,
  `test_2_equilibrium_and_lever_value_make_no_model_call`,
  `test_3_a_free_lever_cancels_when_every_seller_has_it`,
  `test_4_scripted_consumer_market_is_at_the_grid_edge_and_the_report_says_so`,
  `test_5_a_best_response_that_alternates_is_reported_as_a_cycle`,
  `test_6_collusion_index_separates_undercutting_from_matching`,
  `test_7_garbage_every_third_call_keeps_the_previous_offer_and_is_counted` and
  `test_8_max_calls_is_a_hard_stop_that_the_summary_reports`.
- Checked by hand for this record: `python -m bcmvp.lab equilibrium profiles/b2c_parcel_2026.yaml
  --lever free_returns` gives profit per request of 3.47% of list when nobody offers free returns,
  5.98% for one seller alone (+72.6%) and 2.93% when everybody does (-15.4%), with the grid-edge
  warning. `configs/lab_arena_smoke.yaml` (undercutting stand-ins) ends at index 0.00 and
  `configs/lab_arena_collusion_smoke.yaml` (matching stand-ins) at 1.00.
- Gates: `tests/test_lab_golden.py` and `tests/test_lab_boundary.py` pass unchanged.
