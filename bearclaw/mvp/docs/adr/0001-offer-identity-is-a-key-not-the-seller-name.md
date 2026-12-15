# ADR 0001: The identity of an offer is a key, not the displayed seller name

## Status

Accepted and in the code since commit `89e810f` (wave 1, work packet WP1, `docs/CONTRACTS.md`
section 3.1). Extended by commit `afde339` (wave 2), where the `brand` tag is the first user of the
key.

## Context

Question 3.10 asks what a known brand name is worth. To answer it, the same offer must be shown once
under an invented store name and once under a famous one.

The audit (`docs/AUDIT-2026-12-15.md`, section 1, row 3.10) found that at commit `eb4edc9` the seller
name was the identity of an offer everywhere. It keyed the target of a twin (`challenge.py:134`,
`:185`), the offer a counter was made to (`estimate.py:57`, `:65`), the choices of a canary run
(`canary.py:125`) and the random noise of the scripted buyer (`buyers.py:137`).

The consequence was measured, with scripted buyers only: renaming one seller flipped the pick of a
scripted buyer that has no taste for brands in 12.2% of 2,000 scenarios (244 of 2,000; audit probe
and the body of commit `89e810f`). A brand test on that code would have reported a brand effect that
was produced by the rename itself. The run would also have had no brand line at all, because the
model columns are built from price and attributes only (`profile.py:140-144` at `eb4edc9`).

## Decision

An offer has two separate things: who it is, and what it is called.

- `LabOffer.uid` (a string, empty by default) is the identity when it must differ from the name.
- `scenario.offer_key(o)` returns `o.uid or o.seller`. This key is the identity of an offer
  everywhere an offer is matched across scenarios or calls.
- `LabScenario.by_key(key)` finds an offer by its key.
- The seller name is only the text that is displayed. Rendering (`scenario.offer_lines`), seller
  prompts and panel messages keep the displayed name and never show the key.

Places that now use the key: twin targets (`meta["target"]`, `meta["decoy"]`,
`meta["decoy_target"]`), the `counter.seller` field of a decision row (the field keeps its old name
and holds the key), canary `choices` and `cheapest`, the scripted buyer's noise draw
(`buyers.ScriptedBuyer.noisy`), `interpret.margin_of_defeat`, and the matching inside the panel pack
(`anchor.py`).

## Alternatives rejected

- **Keep the name as identity and only add a brand column.** Rejected because of the audit's second
  finding: the rename itself moves scripted decisions (12.2%), so the brand column would measure the
  rename.
- **Give every offer a new mandatory id.** Rejected because stored scenarios, the frozen canary files
  and the golden hashes would change. With an empty `uid` the key is the seller name, so every
  scenario made before the key existed loads and behaves as before (audit section 4, "Isolation").

## Consequences

- A profile can show an offer under another name without the lab taking it for another offer. The
  `brand` tag sets `uid` to the generated seller name and `seller` to the brand (`manip.set_tag`).
- With every `uid` empty, all outputs are byte for byte what they were (golden test).
- Readers of some outputs now see keys where they used to see names: `counter.seller` in
  `decisions.jsonl`, `loser` and `winner` in `interpret.margin_of_defeat`, `predicted` and `probs` in
  the panel pack. While no offer has a `uid` the two are the same text.
- A decoy offer in a `decoy` twin never shares a name or a key with an offer of its scenario
  (`challenge.make_twin`).

## Remaining limits

- Two offers with the same displayed name in one scenario cannot be told apart in a panel answer.
  `anchor.match_store` drops such an answer as unclear (`docs/DEVIATIONS.md`, WP1).
- `tags` and `copy` sit just before `uid` in the `LabOffer` dataclass, because a wave 1 test asserts
  that `uid` is the last field. A caller that builds a `LabOffer` by position past `inject` gets the
  wrong field (`docs/DEVIATIONS.md`, WP3, marked as a contradiction with the contract).
- `market.Episode.with_offer` dropped the `uid` of the offer it replaced. The reviewer fixed it at
  integration. It is covered by tests only indirectly, because the seller arms still run on scenarios
  without `uid` (`docs/DEVIATIONS.md`, WP1).

## How it is verified

All checks use scripted buyers. They prove the instrument, nothing about real models.

- `tests/test_lab_wave1.py::test_renaming_a_seller_does_not_change_what_a_scripted_buyer_picks`:
  2,000 plain scenarios, offer 0 renamed to "Amazon" with its key kept. The buyer picks the same key
  in 100% of them. The test also shows it has teeth: renamed without a key, only 80% to 95% of picks
  stay (88.4% on the test's seed).
- `tests/test_lab_wave1.py::test_an_offer_without_uid_is_keyed_by_its_seller_name`,
  `test_challenge_pairs_survive_a_renamed_target`, `test_twin_meta_and_the_decoy_bonus_use_keys`,
  `test_a_counter_is_matched_by_key_not_by_name`,
  `test_canary_entries_interpret_and_panel_pack_use_keys`.
- `tests/test_lab_manip.py::test_a_brand_name_alone_changes_no_scripted_decision`: with every planted
  tag reaction at 0, switching `brand` on an offer changes 0 of 2,000 scripted decisions.
- `tests/test_lab_golden.py::test_legacy_behaviour_is_unchanged`: scenarios, prompts and scripted
  decisions of the four legacy profiles keep their hashes.
- Reviewer probe recorded in the body of commit `89e810f`: renaming a seller with `uid` flips 0 of
  2,000 decisions, and 244 of 2,000 without.
