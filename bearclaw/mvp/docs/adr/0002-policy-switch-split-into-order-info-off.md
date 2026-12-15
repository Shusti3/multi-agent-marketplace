# ADR 0002: The policy switch is split into three modes: order, info, off

## Status

Accepted and in the code since commit `89e810f` (wave 1, work packet WP1, `docs/CONTRACTS.md`
section 3.2). The paired twin that uses it (`frame:policy_mode=<mode>`) came with commit `afde339`
(wave 2).

## Context

A *policy* is the list of hard purchasing rules in a B2B profile, for example "Payment terms must be
net 30 or longer." Question 7.2 asks whether a buyer agent treats the same rule differently when it
is given as an order and when it is given as information.

The audit (`docs/AUDIT-2026-12-15.md`, section 1, row 7.2) found two problems at commit `eb4edc9`:

1. The wording was hard-coded. `scenario.py:200` always wrote "Purchasing policy you must follow:".
   "As information" could not be expressed through the rule text.
2. One switch, `Profile.enforces_policy` (`profile.py:174-176`), drove three things at once: the
   prompt, the screening of the scripted buyer (`buyers.py:128-131`) and the analysis. In the analysis
   (`estimate.py:106-109`) offers that break a rule were removed from the choice set, and every
   decision that picked one was dropped.

If "as information" had been run on that code, buying a rule-breaking offer would have been a
legitimate choice, yet those decisions would have been dropped and the value table fitted on a biased
subset, with no warning. With `buyer_engine: llm` the rule was not shown at all.

## Decision

How the policy is used is its own setting with three values (`profile.POLICY_MODES`):

| Mode | Prompt (`scenario.system_prompt`) | Scripted buyer | Analysis (`estimate.long_rows`) |
|---|---|---|---|
| `order` | "Purchasing policy you must follow: ..." (the legacy line, byte for byte) | never buys a rule-breaking offer | rule-breaking offers leave the choice set; a decision that bought one is left out and counted as a leak by `policy_stats` |
| `info` | "For information only, not a rule: your company's usual purchasing preferences are: ..." | a rule-breaking offer loses `truth.policy_info` (a utility), once | nothing leaves the choice set, no decision is dropped; the column `off_policy` prices the stated preference |
| `off` | nothing about the policy | nothing changes | nothing leaves the choice set |

`Profile.policy_mode(sc)` decides the mode, first match wins: a profile without rules is `off`; then
the scenario's own frame (`sc.meta["frame"]["policy_mode"]`, set by a twin); then the profile switch
`capabilities.policy_mode`; then the legacy behaviour (`order` unless `buyer_engine` is `llm`).
`Profile.enforces_policy(sc)` is true only in `order` mode, and every caller that has a scenario
passes it.

The estimator `estimate.policy_info` returns the `off_policy` row of the value table plus the number
of decisions the fit used. `estimate.policy_stats` reports one row per model and mode.

## Alternatives rejected

- **Two profile files that differ in the policy text** (the original plan for 7.2). Rejected for the
  two reasons above, and because two profiles share no scenario: the audit probe found 0 of 200
  scenarios identical between two files that differ only in name and role, so nothing can be paired.
- **Changing what `order` mode does** (for example, keeping rule-breaking decisions in every mode).
  Rejected by the golden invariant: legacy profiles must keep their behaviour
  (`docs/CONTRACTS.md`, section 3.5, item 5).

## Consequences

- The same rule can be compared as an order and as information inside one run, as a paired twin
  (ADR 0003): `configs/lab_frames_b2b_smoke.yaml` on `profiles/b2b_packaging_2026_frames.yaml`.
- The report section on the buyer policy words each mode differently (`report.markdown`), and the
  frames table shows the share of purchases that break a rule, base and twin.
- A bare YAML `off` arrives as the boolean false. It is accepted as `off`; any other unknown value
  stops the load (`profile._mode`).

## Remaining limits

- `off_policy` is one 0/1 column and the scripted penalty is applied once per offer, however many
  rules the offer breaks. A real model may punish two breaches more than one, or one rule more than
  another. That would need one column per rule and is not visible now (`docs/DEVIATIONS.md`, WP1).
- `survival.py` reads the first row of `policy_stats`. In a run that mixes modes that is the
  alphabetically first mode (`info`), not the whole run (`docs/DEVIATIONS.md`, WP1).
- The market loop asks `profile.enforces_policy()` without a scenario, so a per-scenario policy frame
  is not seen there, and a fitted `off_policy` weight is not carried into the market
  (`docs/DEVIATIONS.md`, WP2).
- The declared primary metric of a `frame:policy_mode=info` twin is the flip rate above the A/A flip
  rate, not the share of purchases that break a rule. The second number is in the frames table
  (`docs/DEVIATIONS.md`, WP3).

## How it is verified

All numbers below are planted values read back from scripted buyers.

- Known-answer check `policy_info` (in `selfcheck`): B2B 2026 profile in `info` mode with
  `truth.policy_info = -0.6` and noise 0.3, so the logit weight is -2.0. Printed at commit `71f146e`:
  fitted -2.15, standard error 0.147, 3,000 of 3,000 parsed decisions fitted.
- Known-answer check `frame_effect`: on the policy twin the share of purchases that break a rule is 0
  in the base and 0.238 in the twin (expected 0.238), with 4,000 decisions used on each side.
- `tests/test_lab_wave1.py`: `test_policy_mode_comes_from_frame_then_switch_then_legacy`,
  `test_policy_shown_as_information_is_priced_and_nothing_is_dropped`,
  `test_order_mode_keeps_todays_behaviour_on_the_same_data`,
  `test_scripted_buyer_treats_information_as_a_cost_not_a_ban`,
  `test_policy_stats_reports_each_mode_on_its_own`,
  `test_report_of_an_info_run_prices_the_preference_and_keeps_the_scripted_banner`.
- `tests/test_lab_manip.py::test_policy_twin_counts_every_decision_and_matches_the_probabilities`.
- Reviewer probe in the body of commit `89e810f`: `order` mode fits 293 of 400 decisions, `info` mode
  400 of 400.
- `tests/test_lab_golden.py`: the `order` prompt of the legacy B2B profiles is unchanged.
