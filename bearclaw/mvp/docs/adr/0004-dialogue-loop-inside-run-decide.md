# ADR 0004: The dialogue loop lives inside `run.decide`, as a table of moves with a turn budget

## Status

Decided by the project owner on 2026-12-15 (`docs/AUDIT-2026-12-15.md`, "Decisions needed", item 1;
recorded in `docs/CONTRACTS.md`, section 6). Specified in commit `49f2ed3` (work packet WP4), implemented and
merged in wave 3. The reviewer checked this record against the merged code; what differs from the
contract is listed under "Remaining limits".

## Context

`run.decide` is the function that turns one scenario into one decision. Every run of the lab goes
through it. A *move* is something a buyer may do instead of deciding, for example asking for a hidden
field.

What the code did before this decision (commit `71f146e`, `bcmvp/lab/run.py`): one decision took one to
three calls. Two moves are hard-coded, in a fixed order, each at most once: `ask` (a field is on
request) and `counter` (one price counter, answered by a fixed seller rule). Both are started by the
buyer.

The audit (`docs/AUDIT-2026-12-15.md`, section 2, "Dialogue") found that four questions cannot be
represented in that shape:

- 6.5, 6.6, 6.7: a seller asks the buyer a question. No path sent the question to a model. The
  "answer" was a coin in `belief.py:245-246`, and the share of buyers lost by asking was an assumed
  constant (`belief.py:141`, `ask_drop = 0.03`).
- 7.9: negotiation over several rounds and over terms, not only price. The lab allowed one counter,
  on price only (`scenario.py:192-194`, `run.py:134` at commit `eb4edc9`).

The audit rated the regression risk of this block as the highest of the three: "`run.decide` is the
heart of every run" (section 4).

## Decision

The dialogue loop is built inside `run.decide`. There is one engine and one call path.

- `decide` becomes a loop over a table of moves. Each `Move` has a `key` (the key in the reply JSON:
  `ask`, `answer`, `counter`), a test `allowed` and a handler `handle` that updates the state and
  returns the next message to the buyer. Table order: `ask`, `answer`, `counter`.
- After each reply, the first move in table order whose key is in the reply and which is allowed is
  handled. Otherwise the reply is read as the decision.
- **Legacy mode**: `capabilities.max_turns` is null, the default. The moves are allowed exactly as
  before, and prompts, call counts and rows are what the old `decide` produced.
- **Budget mode**: `capabilities.max_turns` is a number from 2 to 8, checked at load. It is the
  largest number of calls for one decision, the deciding call included. When only one call is left,
  or the buyer names a move that is not allowed, the next message is the forced close: "No further
  questions or counters are possible. Now decide. " followed by the reply format.
- Every decision row gets `moves` (the names in order) and `end`, one of `choice`, `forced`,
  `unreadable`, `error`.
- **Unreadable is its own end state.** When the last reply has no readable choice, `end` is
  `unreadable`, `choice` stays null and `parse_ok` is 0. It is never turned into "NONE" or a walk.
- The seller's side of a dialogue (the reply to an answer, the reply to a counter on terms) is in a
  new module `bcmvp/lab/dialogue.py`, called from the move handlers.

## Alternatives rejected

- **A side module that runs its own conversation next to `run.decide`.** It carries no risk for
  existing runs, but it means two call paths: two places that count tokens and cost, two parsers, two
  sets of decision rows. The audit recommended one engine now, before the first run with a real model
  pins prompts and cached answers.
- **Reusing `bcmvp/modules/negotiate.py`.** That file belongs to the locked experiment and may not
  be edited (ADR 0007). It negotiates on price only, and it records an unreadable reply as a decision
  (`modules/negotiate.py:101` writes "walk", `:120` writes "end"). Only the idea of two message lists
  and a price clamp done by code is taken over, written again inside the lab.
- **Putting the market questions (5.6) into this loop.** Rejected, see ADR 0006.

## Consequences

- One engine serves 6.5, 6.6, 6.7 and 7.9. New moves are table entries.
- Cost grows with the turns, because every turn sends the history again. The audit estimates one
  seller question at about 2.4 times a plain decision and four rounds against a rule seller at about
  8 times (estimates from character counts, not measured on a provider). The turn budget is the cap.
- Because one decision can now cost up to `max_turns` calls, a paid run needs a hard stop. The same
  packet adds a run budget (`budget: {max_usd, max_calls}`), a stop before the first call for a model
  without a price or without its key variable, and `run <config> --dry`.
- Before this packet none of this existed: there was no budget stop and a missing key did not stop
  a run. The guard covers the `run` command; `sellers`, `belief` and the online learner do not pass
  through it, and `arena` has its own `max_calls`.

## Remaining limits

- Calls already in flight when the run budget is reached may finish, so the overshoot is at most the
  concurrency times the cost of one call.
- `seller_side: llm` is NOT built. A profile that asks for it is refused at load with a message that
  names `rule` and `box`. A seller model inside the negotiation needs a second model seat with its
  own cache key, cost and budget counts.
- The seller side's holdout coins of a manipulation twin are drawn on the id of its base
  (`scenario.coin_id`), a reviewer fix made at the merge: before it, a twin on a profile with a
  counter holdout differed from its base in which counters the seller declined.
- An empty text from a scripted buyer ends as `unreadable`; an empty reply from a provider is an
  error in the shared client and ends as `error`.
- An unreadable counter keeps the legacy answer ("That counter could not be read. Now decide. ..."),
  so it still costs one call.
- Probe mode has no moves (`run.decide` skips them when `probe` is set), in budget mode too.

## How it is verified

- **Golden test** `tests/test_lab_golden.py::test_legacy_behaviour_is_unchanged`: scenarios, prompts
  and scripted answers of the four legacy profiles must hash as on commit `eb4edc9`. It passes after
  the merge, and every row of the golden config also carries `moves` and `end`, with `end: choice`
  wherever `parse_ok` is 1.
- **Reviewer probe at the merge**: eight profiles that existed before this packet (the four legacy
  ones, the language, dose, manipulation and frames profiles), 300 scenarios each with twins, two
  samples, a sampled and a probe model: 10,902 decision rows, every key of every row identical
  before and after the rewrite of `decide`, as are all prompts and scenario ids.
- **Canaries**: the prompt hash of every frozen scenario in `canary/MANIFEST.json` must not change.
- **Known-answer checks** that hold the old behaviour: `counter_value` and `retained_value` in
  `selfcheck` (both `ok` after the merge).
- **New tests** in `tests/test_lab_dialogue.py`: the turn budget with fixed callables as buyers (3
  calls and `end: unreadable` for a buyer that only asks, with `max_turns: 3`), and twelve unreadable
  reply shapes that must each end with `parse_ok` 0 and `choice` null, never as a decision, within
  `max_turns` calls (51 tests in that file). `tests/test_lab_review.py` holds the reviewer's
  own checks, with buyers the writer did not see: a buyer that counters forever never exceeds
  `max_turns` and ends `unreadable`, never as a choice and never as "NONE".
- Every number of this block comes from scripted buyers, which test the instrument and say nothing
  about real models.
