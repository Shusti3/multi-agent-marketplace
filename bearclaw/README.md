# BearClaw lab on Magentic Marketplace

Our fork of microsoft/multi-agent-marketplace for B2B buy-side / sell-side / internal-auction hypotheses.
The upstream platform (actions, database, analytics) is not changed; everything of ours is in this folder
and in the small, opt-in knobs listed in `bearclaw_tools/` and `magentic_marketplace/bearclaw/`.

| Path | What |
|---|---|
| `data/sources.yaml` | every dataset: source, method (http / git / browser), licence, publisher checksums |
| `data/fetch.py` | downloads or imports raw data into `<root>/raw/<dataset>/` and writes `data/manifest.yaml` (sha256 per file) |
| `data/profile.py` | deterministic checks (reproduce published numbers, sanity rules) -> `data/cards/*.md` and `data/params/*.json` |
| `hypotheses/` | one card per hypothesis (claim, market, data, conditions, metric, kill number) |
| `runs/LOG.md` | one line per experiment run: commit, data manifest hash, seeds, model, result |

Raw data is never committed. Founders keep it on the Mac in `~/BearClaw/data` (2-4 GB);
the repo keeps only the manifest, cards, parameters and generated worlds.

```bash
python bearclaw/data/fetch.py   --root ~/BearClaw/data
python bearclaw/data/profile.py --root ~/BearClaw/data
```
