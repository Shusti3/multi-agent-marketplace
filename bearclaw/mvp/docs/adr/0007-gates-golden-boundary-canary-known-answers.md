# ADR 0007: Four gates and a ledger keep the locked experiment untouched and catch silent measurement bugs

## Status

Accepted and in the code. The golden test and the boundary manifest came with commit `f46e81a`, the
contracts and the deviation ledger with commit `e5c607e`. The canary and the known-answer registry
are older (steps 10 and 1 of `LAB.md`) and were made binding for every work packet by
`docs/CONTRACTS.md`, section 1.

## Context

A *gate* is an automatic check that must pass before a change is accepted.

Three building blocks were about to change the centre of the lab: scenario generation, `run.decide`
and the twins. Two things could go wrong without any error message.

1. **The locked experiment could be changed.** The lab shares code with the pre-registered H1/H2
   experiment (`core/llm.py`, `modules/choice.py`, `analysis/clogit.py` and others). An edit there
   changes an experiment whose design is frozen.
2. **A measurement could change silently.** The audit (`docs/AUDIT-2026-12-15.md`) lists failures
   that complete without error and produce a wrong number: a renamed seller that flips 12.2% of the
   picks of a scripted buyer (244 of 2,000), decisions dropped without a count in the policy
   analysis, a Hebrew reason that the reason audit reads as empty.

A further finding from commit `f46e81a`: `canary/MANIFEST.json` had never been tracked, because the
root `.gitignore` ignores every `*.json`. A fresh clone failed the canary tests.

The code is also written by one agent and reviewed by another. A writer who picks the test values can
pick values that its own code passes.

## Decision

Four gates and one ledger. Every work packet must pass all of them (`docs/CONTRACTS.md`, section 1,
invariants 1, 2, 3 and 7).

1. **Golden hashes** (`tests/test_lab_golden.py::test_legacy_behaviour_is_unchanged`). For each of
   the four legacy profiles, three hashes computed on commit `eb4edc9`: the generated scenarios and
   challenge twins, the rendered prompts in plain and probe mode, and what scripted buyers answer
   call by call (240 scenarios, seed 11, two samples). Only the fields that existed then are hashed,
   so new code may add fields and may not move an old one.
2. **Boundary manifest** (`tests/test_lab_boundary.py::test_nothing_outside_the_lab_was_edited`,
   `tests/test_lab_boundary_manifest.json`). The sha256 of 42 files outside the lab: everything under
   `bcmvp/` except `bcmvp/lab/`, `worlds/`, `scripts/`, `PREREGISTRATION.md` and the tests that are
   not named `test_lab_*`. An edited, removed or added file there fails the test.
3. **Canary prompt hashes** (`canary/MANIFEST.json`, `bcmvp/lab/canary.py`). Per profile, 50 frozen
   scenarios with the hash of the file and the hash of the rendered prompts. `canary.load` refuses a
   changed file or a changed prompt, and `canary.freeze` refuses to overwrite a set. Eight profiles
   have a canary at commit `71f146e`.
4. **A known-answer check per estimator** (`bcmvp/lab/quality.py`). An *estimator* is a function that
   produces a number the lab reports; it is marked `@estimator`. Its check, marked `@recovery`, runs
   it on scripted data where the right answer is known. `tests/test_lab_quality.py::
   test_every_estimator_has_a_recovery_check` fails when an estimator has no check.
   `python -m bcmvp.lab selfcheck` runs all of them: 28 at commit `71f146e`, all `ok`.

Two rules about people complete the gates.

- **The reviewer defines the truths.** The planted values and edge cases of each check are written by
  the reviewer in the acceptance section of the packet, before the code (`docs/CONTRACTS.md`,
  sections 3.5, 4.2, 5.6 and 6.8). The writer may not replace them with easier ones (invariant 7).
- **The deviation ledger** (`docs/DEVIATIONS.md`). Every choice that the contract left open, and
  every departure from it, gets one line: packet, what was assumed or changed, where in the code,
  the risk. Re-pinning a golden hash or re-freezing a canary is a deviation and needs such a line.

One command runs the gates together: `./verify.sh` (the test suite, then `selfcheck`; it prints
`VERIFY PASS` or `VERIFY FAIL`).

## Alternatives rejected

- **Code review alone.** Rejected because the failures in question produce no error and no visibly
  odd output. They need a pinned expectation.
- **Comparing whole output files** instead of hashes of legacy fields. Rejected because every new
  field would then break the gate, and the blocks add fields on purpose.
- **Letting the writer choose the known answers.** Rejected for the reason above. The ledger shows
  why it matters: the contract's own rule for the expected share of cycles would have passed the
  reviewer's check and was wrong by a factor of about two (0.0256 against 0.0143); it was caught
  because the check was run on seeds the writer had not used (`docs/DEVIATIONS.md`, WP3).
- **Fixing shared code in place** (for example Hebrew answers in `modules/choice.py`). Rejected: that
  parser is a registered amendment of the locked experiment. The fix is a wrapper inside the lab.

## Consequences

- A change of old behaviour needs a visible act: a ledger line and a re-pinned hash. It cannot happen
  by accident.
- New profiles are new files, and each gets its own canary. Existing profile and canary files are
  never edited.
- The JSON files the gates need are tracked through `bearclaw/mvp/.gitignore`, which un-ignores
  `canary/MANIFEST.json`, `tests/test_lab_boundary_manifest.json` and `attacks/*.json`.
- Some bugs outside the boundary stay unfixed on purpose. A model entry with `maker:` still raises
  `TypeError` in the locked runner (`bcmvp/run.py:84`); the lab drops the key in its own
  `run.model_specs` instead (`docs/DEVIATIONS.md`, WP1).

## Remaining limits

- **The gates test the instrument, not the world.** Every known-answer check uses scripted buyers
  with planted tastes. A passing check says the estimator finds what was planted. It says nothing
  about real models. No real model was called.
- The golden test covers four legacy profiles and one config. Behaviour outside those shapes is not
  pinned by it.
- A known-answer check runs on a fixed seed. One seed was changed after a miss (`check_tag_effect`,
  seed 201 to 300). The evidence that this is chance and not bias is the reviewer's re-run on 12
  unseen seeds (35 of 36 intervals cover 0), not the fixed seed (`docs/DEVIATIONS.md`, WP3).
- Some known-answer settings are friendlier than a typical run: one buyer type instead of a pooled
  population, and a raised "buy nothing" utility in the saturation check (`docs/DEVIATIONS.md`, WP1
  and WP2).
- The docstring of the boundary test names a wider list of editable places (`LAB.md`, `README.md`,
  new top-level files) than invariant 1 of the contract. The test pins only the files listed above,
  so files under `tests/` that are not Python, or new top-level folders, are not checked.
- The canary sees large moves only (`LAB.md`, step 10).

## How it is verified

- Test collection at commit `71f146e`: 287 tests, of which 199 are lab tests (`test_lab_*`). The
  count was taken with `pytest --collect-only`; the suite was not run for this record. The body of
  commit `afde339` reports 287 passed and 28 known-answer checks.
- `python -m bcmvp.lab selfcheck` was run for this record on the working tree at commit `71f146e`:
  exit code 0, 28 checks, all `ok`.
- The canary guards: `tests/test_lab_anchor.py::test_frozen_canary_is_intact` and
  `::test_canary_refuses_edits_and_re_freezing`,
  `tests/test_lab_wave1.py::test_new_canary_is_frozen_and_intact`,
  `tests/test_lab_manip.py::test_new_canary_is_frozen_and_intact`.
- The commit of the VM handoff (`71f146e`) reports `VERIFY PASS` on a fresh clone of commit
  `9f8d9cd` with 249 tests and 24 checks. A run of `./verify.sh` on `71f146e` itself was not made
  for this record.
