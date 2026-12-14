# Frozen canary sets

One file per market profile: 50 plain scenarios that are asked again whenever a model (version)
changes, to see whether its buying behaviour moved (`bcmvp/lab/canary.py`, LAB.md step 10).

- Never edit or regenerate these files. `MANIFEST.json` holds the hash of each file and of its
  rendered prompts; `canary.load` and `tests/test_lab_anchor.py` fail when either changes.
- A new set gets a new profile name (`python -m bcmvp.lab canary freeze <profile file>`).
- Runs: `python -m bcmvp.lab canary run <config>`; real-model runs are appended to
  `ledger/canary.jsonl`.
