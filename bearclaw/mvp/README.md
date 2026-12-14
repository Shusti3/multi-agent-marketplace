# BearClaw MVP research engine (`bcmvp`)

One engine, two modules, three verticals. Answers the closed research questions for the seller bot +
group buying MVP (plan: `/mnt/project-files/research/marketplace-mvp-questions/`).

| Q | Question | Module | Command |
|---|---|---|---|
| Q1 | How do offer terms move a buyer agent's pick? (price equivalents) | `modules/choice.py` | `python -m bcmvp.run configs/q1_*.yaml` |
| Q2 | How much margin leaks to haggling buyer agents; what recovers it? | `modules/negotiate.py` | `python -m bcmvp.modules.negotiate configs/q2_*.yaml` |
| Q3 | Does a buyer agent join a conditional group deal, rationally? | `modules/choice.py` | `python -m bcmvp.run configs/q3_*.yaml` |
| Q4 | Does a batch-level pool fill, and does the seller earn more? (no LLM) | `modules/pool_sim.py` | `python -m bcmvp.modules.pool_sim configs/q4_*.yaml` |

Analysis: `python -m bcmvp.analyze runs/<experiment>` writes `report.md` + csv tables.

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
