# Frozen canary sets

One file per market profile: 50 plain scenarios that are asked again whenever a model (version)
changes, to see whether its buying behaviour moved (`bcmvp/lab/canary.py`, LAB.md step 10).

## Profiles that have a frozen canary today

Read from `MANIFEST.json` after step 14. Each set has 50 scenarios.

| Profile | File | Frozen | Added in |
|---|---|---|---|
| `b2b_packaging_2026` | `b2b_packaging_2026.jsonl` | 2026-12-14 | step 10 |
| `b2b_packaging_2030` | `b2b_packaging_2030.jsonl` | 2026-12-14 | step 10 |
| `b2c_parcel_2026` | `b2c_parcel_2026.jsonl` | 2026-12-14 | step 10 |
| `b2c_parcel_2030` | `b2c_parcel_2030.jsonl` | 2026-12-14 | step 10 |
| `b2c_parcel_2026_dose` | `b2c_parcel_2026_dose.jsonl` | 2026-12-15 | step 11 (wave 1) |
| `b2c_parcel_2026_language` | `b2c_parcel_2026_language.jsonl` | 2026-12-15 | step 11 (wave 1) |
| `b2b_packaging_2026_frames` | `b2b_packaging_2026_frames.jsonl` | 2026-12-15 | step 13 (wave 2) |
| `b2c_parcel_2026_manip` | `b2c_parcel_2026_manip.jsonl` | 2026-12-15 | step 13 (wave 2) |
| `b2b_packaging_2026_dialogue` | `b2b_packaging_2026_dialogue.jsonl` | 2026-12-15 | step 14 (wave 3) |
| `b2c_parcel_2026_dialogue` | `b2c_parcel_2026_dialogue.jsonl` | 2026-12-15 | step 14 (wave 3) |


## Rules

- **Never edit or regenerate these files.** `MANIFEST.json` holds, per profile, the hash of the file
  (`file_sha`) and the hash of its rendered prompts (`prompt_sha`). `canary.load` fails when either
  changes. So does a test in each of `tests/test_lab_anchor.py`, `tests/test_lab_wave1.py` and
  `tests/test_lab_manip.py`.
- **A new profile gets a new canary.** A new profile is a new file in `profiles/` with a new
  `profile:` name. Freeze its set once: `python -m bcmvp.lab canary freeze <profile file>`. The
  command refuses to overwrite an existing set.
- **An existing canary is never re-frozen without a ledger line.** An existing profile file is not
  edited, because its prompts would no longer render as frozen and old canary runs would stop being
  comparable with new ones. If a set must ever be replaced, that is a deviation: it needs one line
  in `docs/DEVIATIONS.md` that says what changed and why, before the files change.
- **The manifest is tracked in git on purpose.** The `.gitignore` in the repository root ignores
  every `*.json`. `bearclaw/mvp/.gitignore` un-ignores `canary/MANIFEST.json` (and
  `tests/test_lab_boundary_manifest.json` and `attacks/*.json`), so a fresh clone has it. Without
  the manifest every canary test fails.

## Running

- `python -m bcmvp.lab canary run <config>` asks every prompt of the config's profile (4 times per
  model by default) with a fresh call cache, and compares with the model's previous run. Example
  config: `configs/lab_canary_smoke.yaml`.
- Real-model runs are appended to `ledger/canary.jsonl`. Scripted runs only with `--ledger`.
- Every result so far comes from scripted buyers, which test the instrument and say nothing about
  real models. No real model has run a canary. The first real run of each model is its baseline.
