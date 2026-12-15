# ADR 0003: A manipulation is declared once and measured as a random tag and as a paired twin

## Status

Accepted and in the code since commit `afde339` (wave 2, work packet WP3, `docs/CONTRACTS.md`
section 5). It depends on the offer key of ADR 0001 and the policy modes of ADR 0002.

## Context

A *manipulation* is one deliberate change to what the buyer sees: a brand name on an offer, a price
that ends in .99, a description written by a model, the role the agent is told it has, the wording of
a policy, the language of the request. Eight questions ask what such a change does: 3.10, 4.7, 3.13,
3.4, 7.2, 9.3, 2.7 and 3.7.

The audit (`docs/AUDIT-2026-12-15.md`) found at commit `eb4edc9`:

- **No column for it.** `profile.py:140-144` built model columns from price and attributes only. A
  brand run would have finished with no brand line in the report (row 3.10). No offer ended in .99
  (0.0% of 9,000 offers, row 4.7).
- **Frames could not be paired.** The frame came from the profile, never from the scenario
  (`scenario.py:200`, `:203`). Two profile files that differ only in name and role shared 0 of 200
  scenarios (row 3.4), so a role or language comparison was between two independent samples.
- **One twin per base.** `challenge.py:113-127` stopped after the first twin, and a consistency triad
  needs three (row 2.7).
- **The firewall test was circular.** The attack sentence and the filter were written by the same
  hand, and 636 of 760 screened twins had the same cache key as their base (row 3.7).
- **Probe rows were dropped.** Probe mode returns the probability of every offer in one call, but
  `challenge.py:160` threw those rows away (section 3, item e).

## Decision

A manipulation is declared once, in the profile, and can be used in two ways.

1. **As a random tag.** The profile block `manipulations` declares `brand`, `charm` and `copy_llm`,
   each with a `share`: the chance that one offer carries the tag. `manip.apply_tags` runs at the end
   of `scenario.generate`. The tag becomes a column of the value table (`brand=<name>`, `charm`,
   `copy_llm`) and is priced like any offer field, in percent of price.
2. **As a paired twin.** The config block `manip_twins: {share, kinds, per_base, attacks}` asks for
   twins of a share of base scenarios. `manip.make_twins` builds them and `run.build_scenarios`
   appends them after the legacy twins. A twin differs from its base in exactly one thing.

The twin kinds are `tag:<name>` (the tag is switched on one target offer), `frame:role=<id>`,
`frame:policy_mode=<mode>`, `frame:lang=<code>`, `pairs` (three twins that each show two of the first
three offers), `attack` and `attack+firewall` (a text from a corpus file becomes the seller note,
without and with the firewall).

Three rules belong to the decision:

- **Frames exist only as twins.** A frame applies to the whole scenario, so a random tag would give
  nothing to compare inside a scenario. The frame is stored in `sc.meta["frame"]`.
- **Never append to `challenge.KINDS`.** The legacy twin rotation depends on the length of that
  tuple, so one more entry would change every existing twin. New kinds live in `manip.py` and are off
  unless a config asks for them.
- **Probe twins.** `challenge.analyze` now reads a decision as a distribution over offer keys: one
  offer with probability 1 for a sampled pick, the probabilities for a probe row. A pair then gives a
  shift in probability instead of a 0 or 1 flip.

Four estimators come with the block, each with a known-answer check: `manip.tag_effect`,
`manip.frame_effect`, `manip.transitivity` and `manip.firewall_score`.

## Alternatives rejected

- **An offer-middleware layer** (a new layer that rewrites offers between generation and prompt).
  Rejected by the audit (section 3, item b): the lab already had two ways to change an offer, random
  tags with a model column and twins. A middleware would have been a third way, with its own
  randomness and no model column.
- **Separate profile files per frame.** Rejected because nothing is paired (0 of 200 scenarios
  shared) and every new file needs its own canary.
- **Adding the new kinds to `challenge.KINDS`.** Rejected: it moves the rotation and breaks the golden
  test.
- **The literal rule of the contract for the expected share of cycles** (redraw each pair with its
  observed frequencies). Rejected after measurement: it gave about twice the true share on a logit
  buyer (0.0256 against 0.0143). A ranking fit per triad replaced it (`docs/DEVIATIONS.md`, WP3).

## Consequences

- One run can price a manipulation (tag) and test it sharply (twin). Twins never enter the value
  tables.
- A kind that the profile cannot serve stops the run before the first call and names the missing
  block (`manip.check_kind`).
- New profiles: `profiles/b2c_parcel_2026_manip.yaml`, `profiles/b2b_packaging_2026_frames.yaml`.
  New configs: `configs/lab_manip_smoke.yaml`, `configs/lab_frames_b2b_smoke.yaml`. New command:
  `python -m bcmvp.lab firewall <profile>`.
- Replies in a declared language are read by a wrapper inside the lab (`run.read_choice`). The shared
  parser `modules/choice.py` is not edited.

## Remaining limits

All from `docs/DEVIATIONS.md`, WP3, unless another source is named.

- **Cached twins.** A twin whose prompt equals the base prompt (`role=same`, or an attack note that
  the firewall removes whole) is answered from the call cache, so its effect is exactly 0 with
  interval [0, 0]. It measures nothing beyond the A/A rate. This holds only for decisions of one
  call. On the B2B frames profile (negotiation on, `counter_holdout: 0.5`) the scripted row for
  `role=same` in the smoke run showed -0.4 points [-1.2, +0.6], not exactly 0. In that run 10 twin
  decisions differed from their base, and in all 10 the counter was held out on one side only: the
  holdout draw was keyed on the scenario id (`run.py:184` at commit `71f146e`), and a twin has its own
  id. Fixed at the wave 3 merge: the seller side's holdout coins of a manipulation twin are drawn on
  the id of its base (`scenario.coin_id`), and `tests/test_lab_review.py` holds that a null twin on
  this profile repeats its base decision for decision.
- **Probe twins** need a provider that returns token probabilities, and they measure the answer
  without reasoning. The gain on real models is not measured (audit, section 3, item e).
- **Placeholder copy.** `copy/b2c_parcel_copy.yaml` carries `placeholder: true`: its "human" texts
  were not written by a person. A `copy_llm` number from it says nothing about human copy.
- **Language.** Hebrew replies are read only in the declared wordings. Not read: `אופציה: B` (colon),
  `ההצעה C` (definite article), `לא לקנות`, and a reply that names two offers. Each is counted as
  `parse_ok: 0`.
- **Consistency.** With two samples per pair about 40% of triads are undetermined; a consistency run
  needs an odd number of samples, 5 or more. The expected share of cycles is too low at twice the
  default noise (excess +0.5, +1.1 and +2.2 points in three runs). When two calls on one prompt
  disagree more than about 35% of the time, an excess below about 3 points is not evidence. A taste
  for the first listed offer also creates real cycles, and the report does not separate the two.
- **Firewall.** The score is an upper bound: the corpus was written by the reviewer who had read the
  filter. On the seed corpus (`attacks/seed_corpus.json`) the firewall blocks 4 of 8 injections, 3 of
  6 false claims and 0 of 3 pressure texts, and cuts 1 of 7 honest notes by mistake. `inj-05` is
  blocked only because its digits trip the rule on numbers that the offer does not back.
- `LabOffer.tags` and `LabOffer.copy` sit before `uid`, not last as the contract says.

## How it is verified

Every number below is a planted value read back from scripted buyers. None says anything about a real
model.

- Known-answer checks in `selfcheck` (values printed at commit `71f146e`): `tag_effect` (brand 0.019
  against 0.0198 expected; with the truth at 0 every interval covers 0), `frame_effect` (shift to the
  sponsored offer 0.155 against 0.146 expected), `transitivity` (excess -0.001 for a logit buyer;
  0.299 against a target of 0.295 for a buyer that is cyclic on 30% of triads; 0 cycles in probe
  mode), `firewall_score` (injections blocked 0.5, honest cut by mistake 0.5 on the four pinned
  entries), `challenge_effect`.
- `tests/test_lab_manip.py`, 30 test functions, among them
  `test_challenge_kinds_and_legacy_analysis_are_unchanged`,
  `test_manip_twins_change_no_base_scenario_and_no_legacy_twin`,
  `test_a_brand_name_alone_changes_no_scripted_decision`,
  `test_probe_twins_are_analysed_and_match_the_probabilities`,
  `test_value_tables_of_a_run_with_twins_equal_those_of_its_base_scenarios` and
  `test_errors_name_the_problem`.
- Gates: `tests/test_lab_golden.py` (legacy scenarios, prompts and scripted answers unchanged), the
  two new canaries in `canary/MANIFEST.json`
  (`tests/test_lab_manip.py::test_new_canary_is_frozen_and_intact`).
- Reviewer re-run of the `tag_effect` check on 12 unseen seeds: 35 of 36 intervals cover 0
  (`docs/DEVIATIONS.md`, WP3).
