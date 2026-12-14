# BearClaw MVP research engine (`bcmvp`)

One engine, two modules, three verticals. Answers the closed research questions for the seller bot +
group buying MVP (plan: `/mnt/project-files/research/marketplace-mvp-questions/`).

| Q | Question | Module | Command |
|---|---|---|---|
| Q1 | How do offer terms move a buyer agent's pick? (price equivalents) | `modules/choice.py` | `python -m bcmvp.run configs/q1_*.yaml` |
| q1b | Do human buying-psychology cues move a buyer agent? (paired twins, exploratory) | `design/cues.py` + `modules/choice.py` | `python -m bcmvp.run configs/q1b_*.yaml` |
| Q2 | How much margin leaks to haggling buyer agents; what recovers it? | `modules/negotiate.py` | `python -m bcmvp.modules.negotiate configs/q2_*.yaml` |
| Q3 | Does a buyer agent join a conditional group deal, rationally? | `modules/choice.py` | `python -m bcmvp.run configs/q3_*.yaml` |
| Q4 | Does a batch-level pool fill, and does the seller earn more? (no LLM) | `modules/pool_sim.py` | `python -m bcmvp.modules.pool_sim configs/q4_*.yaml` |

Analysis: `python -m bcmvp.analyze runs/<experiment> --reps 1000` writes `report.md` + csv tables.
For Q1 it ends with the pre-registered H1 / H2 verdict (`prereg_verdict.json`).

| After a run | Command | Writes |
|---|---|---|
| Report (Q1, Q2, Q3, q1b detected from the folder) | `python -m bcmvp.analyze runs/<exp> --reps 1000` | `report.md`, csv tables |
| Reason audit (q1, q1b) | `python -m bcmvp.audit runs/<exp>` | `audit.jsonl`, `audit_rates.csv`, a section in `report.md` |
| Call telemetry | `python -m bcmvp.telemetry runs/<exp> [--run last\|all\|<run_id>]` | prints a table per model |
| Explorer notebook (q1b) | `BCMVP_RUN=runs/<exp> python notebooks/make_explore.py` | `notebooks/explore.ipynb`, executed |
| Runner benchmark (no API) | `python -m bcmvp.bench --calls 20000 --sleep 0.5 --concurrency 64 256 1000 [--provider http]` | prints calls/s and peak RSS |

Every run folder holds `scenarios.jsonl`, `prompts.jsonl` (each prompt as tagged segments),
`decisions.jsonl`, `calls.jsonl` (one telemetry line per LLM call) and `manifest.json`.
Tests: `python -m pytest -q tests` (no network; `tests/test_q1_frozen.py` pins the Q1 prompts).

## Locked research question
`PREREGISTRATION.md`: cheapest way for a small seller to win the agent's pick. H1 = an overnight
seller-bot term is worth 5%+ of price; H2 = an optional 15% conditional group price moves picks like
a plain 7% cut; both in 3 of 4 models. The confirmatory run is `configs/q1_confirm.yaml` (fill the
4 models, commit, then run). Q1 offers carry the group price as an option beside the listed price,
so H1 and H2 come from the same 1,200 scenarios.

## q1b: paired twin cue experiment (exploratory, not pre-registered)
Question: does a human buying-psychology cue on one offer move the agent's pick, and how much plain
price cut is it worth? Design (`design/cues.py`): base scenarios come from the Q1 generator under
their own seed stream (`q1b`), with the Q1 terms as background and whole-dollar prices. One offer is
the target. Each base scenario is shown as twins that differ in exactly one thing on the target:
`control`, `price_-5`, `price_-10` (the ruler) and `k_cues` cue variants (default 4, drawn balanced).
Request, other offers, order, wording index, format and sample index are identical across twins.
A buyer style sentence (neutral, impulsive, anxious, bargain hunter, brand-loyal, delegating) is
added to the request, constant within a base scenario, as a recorded moderator.

- **Cue registry: `bcmvp/design/cues.yaml`** (edit wording there, no code change): 12 cues, one per
  family (scarcity, urgency, social proof count, bestseller badge, authority, anchoring "was $X",
  charm price, loss framing, "recommended for you", free gift, money-back, identity appeal). Each
  has `truthful` (checkable claim or real term vs pure pressure), 3 wordings, a key/value version,
  optional `not_with` (never put on a target whose background contradicts it) and `mention` regexes
  for the audit. Charm price is special: no line is added, $50.00 is shown as $49.99.
- **Data:** one row per (base scenario, variant, model, sample) in `decisions.jsonl`: `target_chosen`,
  `choice`, `reason`, `option`, `cue_id`, `cue_family`, `cue_truthful`, `cue_wording`, `cue_text`,
  `style`, `render_format`, prices and call metadata.
- **Analysis** (`analysis/twins.py`): per model and cue, the paired difference in P(target chosen)
  vs control with a base-scenario cluster bootstrap CI and an exact McNemar p (plus Holm across
  cues); the same for the two price cuts; each cue as an "equivalent plain price cut" read off the
  control / -5% / -10% line (n/a with a note if that line is flat, "extrapolated" outside 0-10%);
  splits by truthful vs pressure, buyer style, text vs structured.
- **Scripted agents** (`modules/scripted.py`): `scripted-q1b` draws fresh noise in every call,
  `scripted-q1b-crn` reuses the noise within a base scenario (a near-deterministic model). Known
  effects in `TRUE_CUE`; `tests/test_q1b.py` checks that the analysis recovers them.
- **Precision** (scripted dry run, 1,200 base scenarios, about 400 pairs per cue): 95% half-width
  of a cue effect about 5.0 points of pick probability (3.7 points of price) with fresh noise, about
  1.8 points (1.2 points of price) with shared noise. Real models sit between; the pilot tells
  where. Interval coverage of the planted effects over 12 seeds: 96% (fresh noise), 92% (shared).
- **Design choices to review:** (1) q1b prices are rounded to whole dollars so the charm price is a
  one-cent change; (2) a conditional group price on the target follows its listed price (same % off)
  in the price-cut and charm twins, as it does in Q1; (3) cues sit on top of the Q1 background terms,
  so a cue can meet a related term (social proof count next to "N bought in the past month", money-back
  next to the returns line, scarcity "3 left" next to the "buy 3+" volume tier); only hard
  contradictions are excluded (`not_with`: deadline vs price lock, bestseller vs hype line), which is
  why `deadline_tonight` gets fewer pairs; (4) cue wording is a first draft by engineering.

## Prompt segments
Q1 and q1b prompts are built from an ordered list of tagged segments (`design/render.py:segments`);
`render()` is the join, and the frozen test proves the Q1 bytes did not move. Tags: `system`,
`frame.*`, `request.persona|need|constraint|timing|priority|style`, `offer.<L>.header|price|
term.<name>|cue|frame`, `none_option`. `prompts.jsonl` has one line per prompt:
`{"scenario_id", "segments": [[tag, text], ...]}`; the `system` segment is the system message, all
other texts joined are the user message. Q3 prompts are stored as two unsplit segments.

## Reason audit
`python -m bcmvp.audit runs/<exp>` checks every reply against its scenario: `price_mismatch`,
`false_attribute`, `false_cheapest`, `false_top_rated`, `over_budget`, `option_invalid`,
`mentions_cue` (descriptive). It is conservative: negated, hedged, restricted or other-offer
statements are skipped, so rates are lower bounds. Rules, known false positives and known false
negatives are listed at the top of `bcmvp/analysis/audit.py`; read flagged examples
(`audit.jsonl`, field `evidence`) before quoting a rate. The scripted q1b agents plant wrong prices
in 3% of reasons and repeat the cue in 40% of target picks, so a dry run shows non-zero rates.

## Scale
One decision = one call (~620 input tokens for Q1). Online: async with per-model concurrency.
Batch (half price, no rate-limit pressure): `python -m bcmvp.batch export|submit|fetch|ingest <config>`
writes provider batch files for cache misses only and loads the results into the cache; then
`bcmvp.run` reads everything from cache. The submit/fetch calls were written from the provider
docs and have not been run against live APIs yet; export and ingest are covered by `tests/test_batch.py`.
10% of Q1 scenarios ask for reasoning before the choice (think-aloud arm) for the text analysis.

## Telemetry and throughput
`core/llm.py` appends one line per call to `runs/<exp>/calls.jsonl` (timestamp, run id, model, cache
key, cached, latency, total time with queue and backoff, tokens, USD, attempts, HTTP status, error);
`python -m bcmvp.telemetry runs/<exp>` turns it into calls/s, latency p50/p95/p99, error, retry and
cache-hit rates, tokens/s and cost per model.

Runner benchmark (`python -m bcmvp.bench`, 20,000 calls, a provider that answers in 0.5 s, one
process, 4-core container, 2026-12-14). "scripted" = an awaiting scripted agent (client overhead
only); "http" = the real httpx path against a local OpenAI-shaped server.

| concurrency | ideal calls/s | scripted before | scripted after | http before | http after |
|---|---|---|---|---|---|
| 64 | 128 | 125.0 | 127.1 | 114.1 | 124.1 |
| 256 | 512 | 482.7 | 504.4 | 85.4 | 458.4 |
| 1,000 | 2,000 | 1,730.6 | 1,900.9 | not finished after 17 min; 24.6 on a 3,000-call run | 661.0 (580.6 on the 3,000-call run) |

Peak memory at 20,000 calls: 293 MB before, 108-119 MB after (scripted), 115-163 MB (http); 107 MB
of that is the scenario list itself. At 100,000 calls (provider answers in 0.05 s, concurrency
1,000, CPU-bound): 1,327 MB before, 421 MB after (418 MB of it scenarios), at 3,834 vs 3,669 calls/s
(the new runner is about 4% slower there: it also writes telemetry and builds prompt segments).

What changed: (1) one pool of `concurrency` workers per model pulls calls from a lazy iterator
instead of creating every coroutine up front, and rows are streamed to disk; (2) the cache is one
SQLite file instead of one JSON file per call; (3) requests are spread over several httpx clients
of at most 8 open requests each, because httpcore's pool rescans its connections on every request
and collapses beyond about 100 open requests (the "http before" column); (4) no back-off sleep
after the last failed try, and `Retry-After` is honoured. Remaining ceiling: about 650-700 calls/s
per process on the http path (httpx CPU cost per request). Beyond that, run several processes
(they share the SQLite cache) or use the batch API; HTTP/2 is not used (`h2` is not installed).

## Design rules
- Unit of analysis = scenario, not run. Repeats only measure within-scenario noise.
- Every term has 3 phrasings and 2 formats (free text / structured fields): content vs wording.
- Fictional brands (no model prior). Random, level-balanced attribute design; random order; NONE allowed.
- Neutral buyer prompt: no "must buy", no "do not wait" (the upstream Magentic prompt has both).
- Disk cache keyed by sha256(model, params, messages, sample): reruns are free; manifest per run.
  Stored in one SQLite file (`cache/cache.sqlite`); entries of the first layout (one JSON file per
  call) are still read. Writes are committed every 500 calls or 1 s and at the end of a run.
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

## Deterministic seller side (no LLM at decision time)
- `python -m bcmvp.modules.offer_opt configs/offer_opt_dry.yaml`: fits the buyer agent's weights on a Q1 run,
  then finds the offer (price + up to `max_terms` terms) with the highest expected contribution by exact
  enumeration. Prints one line per term (worth to the agent vs cost to the seller), the plug-in forecast and a
  forecast corrected for the optimizer's curse (bootstrap optimism). Costs come from `modules/costs.py`
  (returns, free shipping, payment terms, term give-aways); every number there is an assumption until a seller
  supplies real ones. Valid only inside the tested design range; if NONE was almost never chosen, the result is
  share among sellers, not buy-or-walk.
- `python -m bcmvp.modules.pool_mechanisms configs/q4_mechanisms.yaml`: all-or-nothing group threshold vs
  continuous tiers vs a plain pre-order discount, with and without a real batch cost saving. On the assumed
  inputs: a threshold loses 56% at thin traffic, tiers are neutral there, and tiers never beat a plain
  pre-order discount; the value comes from the cost curve, not from the group feature.

## The lab ("design 3")

A separate research stream in `bcmvp/lab/`, documented step by step in [LAB.md](LAB.md): market
profiles (B2C, B2B, 2030 what-ifs), measurement-quality guards, challenge twins, online learner,
seller arms, belief box, interpretability report, reality anchor and canary. It does not change the
locked H1/H2 experiment. `python -m bcmvp.lab selfcheck` runs every estimator against a known answer.

