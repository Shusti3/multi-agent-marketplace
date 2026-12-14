# BearClaw MVP research engine (`bcmvp`)

One engine, two modules, three verticals. Answers the closed research questions for the seller bot +
group buying MVP (plan: `/mnt/project-files/research/marketplace-mvp-questions/`).

| Q | Question | Module | Command |
|---|---|---|---|
| Q1 | How do offer terms move a buyer agent's pick? (price equivalents) | `modules/choice.py` | `python -m bcmvp.run configs/q1_*.yaml` |
| Q2 | How much margin leaks to haggling buyer agents; what recovers it? | `modules/negotiate.py` | `python -m bcmvp.modules.negotiate configs/q2_*.yaml` |
| Q3 | Does a buyer agent join a conditional group deal, rationally? | `modules/choice.py` | `python -m bcmvp.run configs/q3_*.yaml` |
| Q4 | Does a batch-level pool fill, and does the seller earn more? (no LLM) | `modules/pool_sim.py` | `python -m bcmvp.modules.pool_sim configs/q4_*.yaml` |

Analysis: `python -m bcmvp.analyze runs/<experiment> --reps 1000` writes `report.md` + csv tables.
For Q1 it ends with the pre-registered H1 / H2 verdict (`prereg_verdict.json`).

## Locked research question
`PREREGISTRATION.md`: cheapest way for a small seller to win the agent's pick. H1 = an overnight
seller-bot term is worth 5%+ of price; H2 = an optional 15% conditional group price moves picks like
a plain 7% cut; both in 3 of 4 models. The confirmatory run is `configs/q1_confirm.yaml` (fill the
4 models, commit, then run). Q1 offers carry the group price as an option beside the listed price,
so H1 and H2 come from the same 1,200 scenarios.

## Scale
One decision = one call (~620 input tokens for Q1). Online: async with per-model concurrency.
Batch (half price, no rate-limit pressure): `python -m bcmvp.batch export|submit|fetch|ingest <config>`
writes provider batch files for cache misses only and loads the results into the cache; then
`bcmvp.run` reads everything from cache. The submit/fetch calls were written from the provider
docs and have not been run against live APIs yet; export and ingest are covered by `tests/test_batch.py`.
10% of Q1 scenarios ask for reasoning before the choice (think-aloud arm) for the text analysis.

## Design rules
- Unit of analysis = scenario, not run. Repeats only measure within-scenario noise.
- Every term has 3 phrasings and 2 formats (free text / structured fields): content vs wording.
- Fictional brands (no model prior). Random, level-balanced attribute design; random order; NONE allowed.
- Neutral buyer prompt: no "must buy", no "do not wait" (the upstream Magentic prompt has both).
- Disk cache keyed by sha256(model, params, messages, sample): reruns are free; manifest per run.
- Scripted agents with known weights (`modules/scripted.py`) for dry runs. `tests/test_recovery.py`
  checks that the Q1 analysis recovers those weights.

## Precision (from scripted recovery runs; real models may be noisier or more deterministic)
Decisions per model -> 95% half-width of a term's price equivalent: 300 -> ~4%, 600 -> ~3%,
1,200 -> ~2%, 2,400 -> ~1.4%. Plan: ~1,200 decisions per model (400 per vertical).

## Keys
Set env vars named in the config (`GEMINI_API_KEY` + `GEMINI_OPENAI_BASE_URL`, `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`...). Gemini, Azure v1, Ollama and vLLM all use provider `openai`.

## Known limits
- Raw API models are not production shopping agents (no catalog retrieval/ranking layer). Validate
  20 Q1 scenarios on the real agents through the buyer-agent panel.
- Q4 inputs (traffic, lift, conversion, costs) are assumptions until seller interviews.
- Base prices in `worlds/*.yaml` are placeholders for relative pricing.
