# BearClaw lab ("design 3")

A research tool for one question: **what should a seller's bot offer an AI buyer agent, and how do we
know the answer is real?** It covers consumer (B2C) and business (B2B) purchases with one engine.

The lab is a separate stream from the locked H1/H2 experiment (`PREREGISTRATION.md`). It lives in
`bcmvp/lab/` and never changes a locked prompt, scenario or analysis. It reuses only the shared
plumbing: the LLM client with its cache and cost meter (`core/llm.py`), the conditional logit
(`analysis/clogit.py`) and the seller cost model (`modules/costs.py`).

**Status of evidence.** Everything below was built and checked with *scripted buyers and sellers*:
code with known tastes, no LLM. That proves the instruments measure correctly (each estimator is
tested against a known answer). It proves nothing about real models yet. No real-model call was made
for the lab. Numbers in the profiles (costs, tastes, shares) are assumptions until a real seller
supplies them.

## Build order

Each step was added on top of the previous one, with its own tests and its own commit.

| Step | What | Module | Tests |
|---|---|---|---|
| 0 | Foundation: profile-driven scenarios, scripted buyers with known tastes, runner, estimator | `lab/profile.py`, `scenario.py`, `buyers.py`, `run.py`, `estimate.py` | `tests/test_lab_foundation.py` |

## How to run

```
cd bearclaw/mvp
python -m pytest -q tests                                  # all tests, no network
python -m bcmvp.lab run configs/lab_smoke_b2c.yaml         # scripted smoke run + report
python -m bcmvp.lab report runs/lab/<run>                  # report on an existing run
```

A real-model run uses the same config with real entries under `models:` (same fields as the locked
experiment's configs: `provider`, `model`, `base_url_env`, `api_key_env`, prices, `rpm`,
`reasoning`). Keys stay in the environment, never in a file in git.

## Step 0. Foundation

**What it is.** One transaction schema for every market. A *profile* file (`profiles/*.yaml`)
describes a market; the code never branches on B2C or B2B.

A profile has four parts and four future switches:

| Part | Key in the file | Example (consumer parcel) |
|---|---|---|
| 1. Offer fields | `attributes` | free returns (yes/no), delivery days (2/4/7), price lock (none/48h/7d) |
| 2. Buyer rules | `buyer_types`, `intents`, `policy` | price hunter, risk averse, urgent, planner; hot or cold intent |
| 3. Request | `request` | "Find me {product}. {hint} {intent}" |
| 4. Seller costs | `costs` + cost of each attribute | unit cost 65% of price, returns 6% (10% when free) |

| Switch | Meaning |
|---|---|
| `structured_share` | share of offers shown as machine-readable fields instead of sentences |
| `buyer_engine` | who decides on the buyer side: free LLM, LLM under a policy, or a small decision model |
| `channel_fee` | commission the agent platform takes on the order |
| `negotiation` | whether the buyer may counter |

**Why.** A lever that works in one market may die in another. With markets as files, the same
experiment runs on each and the results line up in one table (step 8).

**How it works.**
- `profile.py` loads and validates the file. A typo (a taste weight for a field that does not exist,
  shares that do not sum to 1) stops the run. The model columns are derived from the attributes:
  `ln_price_rel`, one column per flag or number, one per non-base level of a category, and `none`
  (buy nothing).
- `scenario.py` generates scenarios. Every scenario has its own seed (`seed|profile|index`), so
  scenario 17 is the same in a run of 100 and a run of 10,000. Attribute levels are drawn
  independently and uniformly, which keeps them uncorrelated with price and with position.
  `render` produces the prompt in one of two formats: sentences (`text`) or `key: value` lines
  (`fields`).
- `buyers.py` holds the scripted buyer: it scores each offer with the true weights of its buyer type,
  adds Gumbel noise (so its choices follow an exact logit), and picks the best or nothing.
- `run.py` runs every (scenario, model, sample) through the shared client and writes
  `runs/lab/<run>/` with `manifest.json`, `scenarios.jsonl`, `decisions.jsonl`, `calls.jsonl`.
- `estimate.py` turns decisions into the long format and fits the logit. `value_table` reports each
  field's weight and its *price equivalent*: how many percent more an offer can charge with that
  field at an unchanged chance of being picked, with a 95% interval from a bootstrap over scenarios.

**Check against a known answer.** `test_scripted_buyer_tastes_are_recovered`: buyers of one type with
known weights, about 1,350 decisions; every estimated weight lands within 4 standard errors of the
truth.

**Smoke run** (`configs/lab_smoke_b2c.yaml`, 1,500 scripted decisions, all buyer types pooled):
free returns is worth 6.7% of price [4.2%, 8.6%], each extra delivery day costs 1.8%, a 7-day price
lock is worth 4.1%. These are the scripted buyers' built-in tastes read back; not a finding.

## Self-corrections during the build

Things that were wrong or weak in the first version of a step and were fixed while building.

