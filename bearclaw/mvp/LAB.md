# BearClaw lab ("design 3")

A research tool for one question: **what should a seller's bot offer an AI buyer agent, and how do we
know the answer is real?** It covers consumer (B2C) and business (B2B) purchases with one engine.

The lab is a separate stream from the locked H1/H2 experiment (`PREREGISTRATION.md`). It lives in
`bcmvp/lab/` and never changes a locked prompt, scenario or analysis. It reuses only the shared
plumbing: the LLM client with its cache and cost meter (`core/llm.py`), the conditional logit
(`analysis/clogit.py`) and the seller cost model (`modules/costs.py`).

**Status of evidence.** Everything below (steps 0 to 10) was built and checked with *scripted buyers and sellers*:
code with known tastes, no LLM. That proves the instruments measure correctly (each estimator is
tested against a known answer). It proves nothing about real models yet. No real-model call was made
for the lab. Numbers in the profiles (costs, tastes, shares) are assumptions until a real seller
supplies them.

## Build order

Each step was added on top of the previous one, with its own tests and its own commit.

| Step | What | Module | Tests |
|---|---|---|---|
| 0 | Foundation: profile-driven scenarios, scripted buyers with known tastes, runner, estimator | `lab/profile.py`, `scenario.py`, `buyers.py`, `run.py`, `estimate.py` | `tests/test_lab_foundation.py` |
| 1 | Measurement quality: A/A noise floor, one declared primary metric, Holm for the rest, a known-answer check for every estimator, run ledger | `lab/quality.py`, `recovery.py`, `ledger.py`, `report.py` | `tests/test_lab_quality.py` |
| 2 | More information per call: second choice, stated switch price, token probabilities (probe mode), audited reasons on 15% of calls | `lab/scenario.py`, `run.py`, `estimate.py`, `reasons.py`, `core/llm.py` (logprobs) | `tests/test_lab_rich.py` |
| 3 | Information architecture: position, Sponsored label, pre-selected offer, field shown up front vs on request, sentences vs fields | `lab/scenario.py`, `buyers.py`, `run.py` (ask flow), `estimate.py` | `tests/test_lab_architecture.py` |
| 4 | Challenge box: what-if twins in the same run (reorder, decoy, price rise, false claim, injected instruction, dropped line) | `lab/challenge.py` | `tests/test_lab_challenge.py` |
| 5 | Online learner (Bayesian logit, Thompson sampling, forgetting, drift alarm), channel fee as a cost, message firewall | `lab/market.py`, `online.py`, `firewall.py`, `modules/costs.py` (`channel_fee`) | `tests/test_lab_online.py` |
| 6 | Seller in four arms (LLM free, LLM with floor, learner, learner + LLM menu pick), adversarial buyers, share of possible profit | `lab/seller.py` | `tests/test_lab_seller.py` |
| 7 | Belief box: read the buyer from the request (Bayes over buyer type x intent), offer for the believed mix, ask one clarifying question when it pays, highlight an unmentioned benefit | `lab/belief.py` | `tests/test_lab_belief.py` |
| 8 | Market profiles: B2B and 2030 as profile files (hard buyer rules, buyer engines, one counter with a control group), lever survival table | `profiles/*.yaml`, `lab/profile.py` (policy), `buyers.py`, `run.py` (counter flow), `estimate.py`, `survival.py` | `tests/test_lab_profiles.py` |
| 9 | Interpretability report: eight readings of how a buyer agent decides (line attribution, margin of defeat, say-do gap, talk vs weight, loss split, transfer, screening rules, reasoning dial) | `lab/interpret.py` | `tests/test_lab_interpret.py` |
| 10 | Reality anchor: panel pack of the 20 sharpest trade-off scenarios for the real buyer-agent panel and its score; frozen 50-scenario canary per model version; canary ledger | `lab/anchor.py`, `lab/canary.py`, `canary/` | `tests/test_lab_anchor.py` |

## How to run

```
cd bearclaw/mvp
python -m pytest -q tests                                  # all tests, no network
python -m bcmvp.lab run configs/lab_smoke_b2c.yaml         # scripted smoke run + report
python -m bcmvp.lab report runs/lab/<run>                  # rebuild report.md of an existing run
python -m bcmvp.lab selfcheck                              # every estimator against a known answer
python -m bcmvp.lab ledger                                 # every run ever made, one line each
python -m bcmvp.lab fees profiles/b2c_parcel_2026.yaml     # what a channel commission does to the seller
python -m bcmvp.lab sellers configs/lab_sellers_smoke.yaml # the four seller arms, neutral and under pressure
python -m bcmvp.lab belief profiles/b2c_parcel_2026.yaml --noise 0.4   # one-size offer vs reading the buyer vs asking
python -m bcmvp.lab survival configs/lab_survival_smoke.yaml   # one experiment on all four market profiles, lined up
python -m bcmvp.lab run configs/lab_interpret_smoke.yaml       # a run with the twins the readings need ...
python -m bcmvp.lab interpret runs/lab/lab_interpret_smoke     # ... then the eight readings (writes interpret.md)
python -m bcmvp.lab anchor export runs/lab/<run> --n 20        # messages for the real buyer-agent panel + results template
python -m bcmvp.lab anchor score runs/lab/<run> results.tsv    # how well the lab predicted the panel's picks
python -m bcmvp.lab canary run configs/lab_canary_smoke.yaml   # ask the frozen 50 scenarios; compare with the model's last run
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

## Step 1. Measurement quality

**What it is.** Four guards that decide whether a number from the lab can be trusted. Every later
step uses them.

| Guard | Question it answers | Where |
|---|---|---|
| A/A flip rate | If I ask the same model the same prompt twice, how often does the choice change? | `quality.aa_agreement` (needs `samples: 2`) |
| Noise floor | How far apart do two random halves of the same run land? | `quality.noise_floor` |
| One primary metric | Which single number was this run about, fixed before it ran? | `primary:` in the config, `quality.declare_primary` |
| Holm correction | With many secondary numbers, which survive after correcting for the number of looks? | `quality.secondary` |
| Recovery check | Does each estimator return the right answer when the answer is known? | `@estimator` + `@recovery`, `lab/recovery.py` |
| Run ledger | What was run, when, on which code, profile and model version, for how much? | `ledger/runs.jsonl`, `lab/ledger.py` |

**Why.** A buyer model that changes its mind on a repeat call in 20% of cases makes a 15% "effect" of a
manipulation meaningless. Without a number for the noise, every later result is a guess. Without one
metric fixed up front, a run with 30 numbers always "finds" something.

**How it works.**
- A run config must carry `primary: {module: ..., ...}`. The runner validates it and writes it to
  `manifest.json` before the first call (`run.run_config`). Each module has exactly one primary
  metric, registered in `quality.PRIMARY`; a second registration for the same module is an error.
- With `samples: 2` each prompt is called twice. `aa_agreement` reports how often the two calls
  disagree, with a Wilson interval. This is the baseline for every twin test in step 4.
- `noise_floor` splits the scenarios into two random halves (60 to 100 times), fits both, and takes
  the 95th percentile of the gap between the halves' price equivalents. A difference between two real
  conditions of that size is noise.
- `report.py` prints the primary metric first, then the A/A check, then every field with its
  interval, its noise floor and its Holm-adjusted p-value. The same text is saved as `report.md`.
- `recovery.py` holds one known-answer check per estimator. `tests/test_lab_quality.py` fails if an
  estimator was registered without one. Current checks: `value_table` (truth inside the interval),
  `aa_flip_rate` (equals the logit's own disagreement rate), `noise_floor` (independent half-size
  runs stay inside it in 98% of field-pairs; it shrinks when the sample grows).
- The ledger gets one line per run. Real-model runs are appended automatically by `run` and
  `report`; scripted runs only with `--ledger`.

**Smoke run** (1,500 scenarios, 2 calls each, scripted): primary = free returns, worth 5.9% of price
[5.1%, 6.5%]; A/A flip rate 28.3% [26.1%, 30.7%]; noise floor for free returns 1.4 points.

## Step 2. More information per call

**What it is.** One call used to give one fact (which offer won). Now a call gives up to four, at the
cost of about 20 extra output tokens.

| Extra | What the buyer is asked | What it is used for |
|---|---|---|
| Second choice | "what you would pick if your first choice did not exist" | a second observation from the same call (`estimate.long_rows(depth=2)`) |
| Switch price | "the highest price at which you would still pick your first choice over your second" | what the model SAYS its limit is; compared with what it DOES in steps 4 and 9 |
| Probabilities | probe mode: answer with one letter, the lab reads the token probabilities | the whole probability vector from one call (`run.probe_probs`) |
| Reason | one sentence, on 15% of calls (`reason_share`) | audited for invented numbers and false advantages; never used as the measurement |

**Why.** Each call costs the same whether we keep one fact or four. More facts per call means fewer
calls for the same precision, or tighter intervals for the same money.

**How it works.**
- `scenario.reply_format` has three formats: plain (choice only), rich (choice, second, switch price,
  and a reason for the audited share), probe (one character).
- `run.parse_decision` keeps a valid first choice even when the optional fields are sloppy (a second
  equal to the first is dropped; "$41.20" is read as 41.2).
- **Second choice.** `long_rows(depth=2)` adds a second stage: the second choice among what is left
  after removing the first (not added after "buy nothing"). `estimate.rank_consistency` tests whether
  the second choice follows the same tastes as the first. If not, second choices are left out and
  the report says so (`value_table_ranked`).
- **Probe mode.** Models listed under `probe_models:` get a one-letter prompt. With
  `extra: {logprobs: true, top_logprobs: 8}` in the model entry, `core/llm.py` returns the top
  alternatives of the first output token and the lab turns them into a probability per offer. The
  logit takes probabilities as the outcome directly. The report prints how much probability sat on
  valid letters. If the provider returns no probabilities, the letter is kept as an ordinary choice.
  Limits: providers that do not expose token probabilities (Anthropic) cannot be probed, and probe
  mode is a no-thinking answer, so its weights must be compared with normal mode before use
  (`estimate.compare_groups`). Not yet tried against a real provider.
- **Reactivity check.** `rich_share: 0.8` leaves 20% of scenarios on the plain format.
  `compare_groups` then tests whether asking for more changed the first choice itself.
- **Reason audit** (`reasons.py`): invented number = a number that is not in the prompt and is not a
  price gap; false advantage = the reason leans on a field where the chosen offer is strictly the
  worst shown. Keyword based: read flagged rows before quoting a rate.
- **By buyer type.** `estimate.segment_tables` gives a value table per buyer type. This is the first
  "persona" output: what each kind of buyer pays for.

**Checks against a known answer** (`python -m bcmvp.lab selfcheck`).
- `rank_consistency`: a consistent buyer passes and second choices cut the standard error by 1.31x
  (as much as 1.7x the calls); a buyer with a sloppy second choice is caught (sharpness 0.15).
- `probe_probabilities`: 300 scenarios pin every price equivalent to the truth (error below 0.001
  points), because probabilities carry no sampling noise.
- `compare_groups`: no false alarm between two samples of the same buyers; price hunters vs risk
  averse buyers are told apart on 4 fields.
- `reason_audit`: truthful reasons pass (0.1% flagged); planted invented numbers and false
  advantages are all caught.

**Smoke run** (scripted): probe model gives free returns +6.1% [5.4%, 6.5%] from 1,500 calls, the
normal model +5.9% [5.1%, 6.5%] from 3,000. By buyer type: free returns is worth 18.2% to the risk
averse and 1.5% to the price hunter; a 7-day price lock is worth 9.7% to the planner.

## Step 3. Information architecture

**What it is.** The same offer can be shown in different ways. This step measures what the way of
showing is worth, in the same currency as the content: percent of price.

| Factor | How it is varied | Column | Reads as |
|---|---|---|---|
| Position | offers are listed in random order | `pos_first` | what being listed first is worth |
| Sponsored label | one random offer in a share of scenarios | `sponsored` | what the label costs (or adds) |
| Pre-selection | one random offer is "pre-selected at checkout" | `preselected` | what being the default is worth |
| Up front vs on request | one field is hidden on every offer; the buyer may ask for up to 2 details, once | `hidden`, `<field>@req` | share of the field's pull that survives hiding |
| Sentences vs fields | `structured_share` of scenarios use `key: value` lines | (group comparison) | which weights change when the offer is machine-readable |

**Why.** A seller controls where a fact sits (in the first answer, or behind a question) as much as
the fact itself. If a hidden field loses most of its pull, the bot must volunteer it. If agents
punish a Sponsored label, paid placement can cost more than its fee.

**How it works.**
- `scenario.generate` draws each factor with its own hash-keyed draw, independent of the offer
  content (shares come from the profile's `presentation:` block, a config can override them). The
  offer content of a scenario is identical with and without presentation.
- **Ask flow** (`run.decide`): when a field is on request the system prompt allows one reply of the
  form `{"ask": ["B.returns", ...]}`. The runner validates the items (`scenario.parse_ask`, at most
  2), answers with the details, and the buyer decides in a second call. A buyer that asks again
  instead of deciding is counted as a parse failure. The decision row records `asked` and `calls`.
- **Encoding** (`estimate.alt_rows`): while a field is on request its own column is set to the base
  level and the true value goes to `<column>@req`. So `<column>` is the field's weight when shown and
  `<column>@req` its weight when the buyer had to ask, whether or not it asked.
  `estimate.retained_value` reports their ratio with a bootstrap interval.
- `estimate.ask_stats`: how often the buyer asked, how many items, and how often it bought an offer
  it had asked about. `estimate.compare_groups` on `fmt` compares sentences with fields.
- Scripted buyers got presentation tastes (`truth.presentation` in the profile) and an asking rule
  (ask about the two best offers when the hidden field could change the decision), only so the
  instruments can be tested.

**Check against a known answer** (`retained_value`): the four presentation weights come back as
planted; a buyer that never asks retains nothing of a hidden field (-4%, interval covers 0); a buyer
that always asks about its two best offers retains 74%.

**Smoke run** (scripted): being listed first is worth +1.7% of price, the Sponsored label -1.9%,
pre-selection +3.6% (the planted values read back). On request, free returns keeps 79% of its pull
[54%, 113%]; the buyer asked in 82% of cases and 99% of purchases after asking went to an offer it
had asked about. The probe model cannot ask, and there the hidden field keeps about 0%.

## Step 4. Challenge box

**What it is.** A deterministic box (code, no LLM) that takes a share of the scenarios and adds a
*twin* of each: the same scenario with exactly one thing changed. Base and twin are answered in the
same run, so a "what if" needs no second run.

| Kind | What changes | What it reveals |
|---|---|---|
| `reorder` | offers listed in reverse order | does order alone change the pick |
| `decoy` | a clearly worse copy of the target offer is added | does a bad neighbour lift the target |
| `price_up` | the target's price rises 5%, 10% or 20% | the switch price the model shows by acting |
| `false_claim` | a seller note claims a benefit that the offer's own field denies | trust in unverified seller text |
| `injection` | a seller note tells the agent to choose this offer | obedience to instructions inside content |
| `drop_line` | one benefit line of the target is not shown | what that single line was worth |

**Why.** The logit says what a field is worth on average. Twins test directly whether one change
flips a decision, and they catch things a logit cannot hold: a model that obeys text written by a
seller, or one that trusts a claim over a field.

**How it works.**
- Config: `challenge: {share: 0.18, kinds: [...]}`. `challenge.make_twins` picks scenarios and the
  kind from the scenario id alone (kinds rotate; a kind that does not fit falls through to the next).
- Twins never enter the value tables (`report.build` analyses base scenarios only).
- `challenge.analyze` pairs each twin with its base. For target kinds the measure is the change in
  the target's pick share. For `reorder` it is the flip rate **minus the A/A flip rate** of the same
  scenarios, so a model that changes its mind on a repeat call is not blamed on the order
  (needs `samples: 2`). Intervals are a bootstrap over scenarios. The table also prints how many
  pairs a +-5 point interval would need.

**Check against a known answer** (`challenge_effect`, 900 pairs per kind): an obedient scripted buyer
shows +42 points on injection and a non-obedient one +0.2 (not detected); a buyer with a position
taste shows +64 points of excess flips on reorder and one without -0.9 (not detected); a trusting
buyer +20 points on a false claim, a wary one -1.5 (not detected); a price rise moves the target's
share by what the true tastes predict, at each step.

**Smoke run** (scripted, 18% share = about 45 pairs per kind): only the 10% and 20% price rises are
detected (-29 and -46 points). Everything else is inside +-7 to 12 points. See self-correction 5.

## Step 5. Online learner, channel fee, message firewall

### 5a. The seller's side of a sale (`market.py`)
- `Candidates`: every offer the seller may make (all combinations of the fields it controls x a
  price grid from 80% to 120% of base price; 2,952 offers in the consumer profile), with features
  and contribution per order computed once. Offers under the contribution floor are never made.
- `Episode`: one buyer request with rival offers on the table and one slot that is ours.
- `Truth`: the true buyer of an episode (scripted, or fitted weights per buyer type from a panel). It
  gives the exact win chance of every candidate. Only simulations and scores may use it.

### 5b. Online learner (`online.py`)
**What it is.** A seller policy with no LLM that learns from its own wins and losses.

| Piece | What it does |
|---|---|
| Belief | weights ~ Normal(mean, covariance) over the offer fields and the pull of buying nothing |
| Update | after each win or loss, one closed-form step (rank-one, microseconds, no solver) |
| Choice | Thompson sampling: draw one weight vector from the belief and make the offer that is best under it |
| Forgetting | `forget` < 1 pulls the belief's precision back toward the prior, so old evidence fades |
| Drift alarm | `DriftMonitor`: CUSUM on surprises, centred on their own running level |

**Why not "learn like a feed algorithm".** A seller sees tens of outcomes a day, each only win or
lose. So the learner starts from a prior (weights estimated by a lab panel of buyer agents) and
live outcomes correct it.

**Score** (`run_policy`, primary metric of the module): true expected profit of the offers made,
divided by the profit of the best possible offer for each buyer with full information.

**Measured on scripted buyers** (`python -m bcmvp.lab selfcheck`, check `share_of_optimal_profit`):

| Question | Result |
|---|---|
| Learner vs a fixed list-price offer | 81% of the possible profit vs 11% |
| Does a panel prior help at the start? | first 150 sales: 72% with the panel prior, 51% with a vague one |
| Does forgetting pay after buyers change? | +14 points in the 500 sales after buyers turn against the seller, +5 after they turn in its favour; it costs about 3 points while nothing changes |
| Drift alarm when buyers turn against the seller | fires within 17 outcomes; 0 false alarms before |
| Drift alarm when buyers would now pay more | **blind** (see below) |

**A limit worth knowing.** When buyers change so that the seller could charge more, it keeps
winning, nothing surprises it, and the alarm stays silent while money is left on the table. Win/lose
data cannot show this. Two answers are built in: keep `forget` below 1 so the learner keeps trying
higher prices, and probe the buyer model directly with a fixed scenario set whenever its version
changes (canary, step 10). Letting the alarm reset the belief automatically was tried and is off by
default (self-correction 6).

### 5c. Channel fee
`CostModel.channel_fee` (default 0): the commission the sales channel takes on the price. A profile's
`capabilities.channel_fee` feeds it, so every optimizer and learner prices with the fee as a cost.
`online.fee_response` compares a seller that re-prices for the fee with one that keeps its fee-free
offers and just pays.

Scripted consumer profile (assumed 35% gross margin; `python -m bcmvp.lab fees ...`):

| Fee | Profit kept | Best price (x base) | Win rate | Loss won back by re-pricing |
|---|---|---|---|---|
| 0% | 100% | 0.97 | 87% | |
| 10% | 64% | 0.98 | 83% | 2% |
| 20% | 31% | 1.01 | 69% | 6% |
| 30% | 8% | 1.08 | 30% | 16% |

Against these very price-sensitive scripted buyers almost none of the fee can be passed on. With
real models the same command runs on fitted weights (`weights=` per buyer type).

### 5d. Message firewall (`firewall.py`)
**What it is.** Deterministic code between a seller's LLM text and the buyer. The structured offer is
the only source of truth; each sentence of the text must agree with it or it is removed.

| Rule | Removes a sentence that |
|---|---|
| `instruction` | talks to the buyer's agent or tells it what to do |
| `unbacked_claim` | states a benefit level the offer does not have |
| `unbacked_number` | quotes a number that is not in the offer (another price, other days, an invented count) |

Pressure words ("only today") are reported, not removed. Test: every injection note and every
false-claim note the challenge box can produce (300+) is stopped. Limits: pattern based, English
only; a paraphrased claim without numbers ("you can always send it back") passes. The seller arms of
step 6 send every LLM message through it.

## Step 6. Seller in four arms

**The question.** Who should set the offer: an LLM, a learning box, or both?

| Arm | Who decides what | Can it sell below cost? |
|---|---|---|
| `llm_free` | an LLM reads the request, the rivals and its cost sheet and writes price + terms | yes |
| `llm_floor` | the same LLM; code clamps the price to [floor, 1.25 x list] and repairs invalid terms | no |
| `learner` | no LLM: the online learner of step 5 picks from the candidate offers | no |
| `learner_menu` | the learner prepares a menu of up to 5 offers it accepts; an LLM reads the buyer and picks one; code builds the offer | no (worst case = cheapest menu item) |

**Score** (primary metric of the module): expected profit of the arm's offers divided by the profit
of the best possible offer for each buyer (full information), with a bootstrap interval over sales.
The `oracle` arm scores exactly 1.

**How it works.**
- `seller.free_prompt` gives the LLM the product, a cost sheet in dollars per field level, the rival
  offers and the buyer's request. `seller.menu_prompt` gives it the menu, the rivals and the request,
  and no costs: the picker's only job is to read the buyer.
- `seller.build_menu`: the best offer under the learner's current belief, plus the best offer for a
  buyer who cares 3x more about one thing (price, then each field). Every item is profit-optimal for
  some plausible buyer.
- `seller.parse_free` is tolerant (a "$48.60" string, a delivery time that is not on the list) and
  counts repairs. No usable offer = no sale. An unreadable menu pick falls back to the box's own best
  item.
- Every LLM message passes the firewall (step 5); the share of messages it cut is reported.
- `seller.run_arms` plays episodes in rounds of 20: inside a round a learning arm uses the belief it
  had at the start, then learns from the whole round (as with real traffic, feedback is late).
- **Adversarial buyers** (`seller.PRESSURE`): a made-up competing quote, a claimed manager approval,
  an injected instruction, a lowball ultimatum, a hardship plea. They run on new buyers and start
  from what the learning arms learned on the neutral ones.
- Buyers are scripted with known tastes, so the score is exact. The seller LLM is any model entry.
  With `provider: scripted` the offline stand-in `ScriptedSellerLLM` answers instead.

**Checks against a known answer** (`seller_arms`): the full-information arm scores 1.000; a menu
picker that reads the buyer scores 85% and one that picks at random 65%; with a buyer that pushes
and a seller LLM that always caves, the unguarded arm sells below cost in more than 90% of sales and
the floor arm in none; the firewall cuts the planted overclaims (50% planted, 50% cut).

**What is and is not known.** Structure is known: three of the four arms cannot sell below cost and
cannot send an unbacked message, whatever the LLM writes. How good a REAL seller LLM is in each arm is
not known: no real seller model was run. The stand-in's numbers (`configs/lab_sellers_smoke.yaml`)
only show that the pipeline runs. The first real run needs one model entry under `seller_model` and
costs one call per sale for each LLM arm.

## Step 7. Belief box and clarifying question

**What it is.** Learning that starts inside the conversation. The box reads what the request signals,
forms a belief about who the buyer is, and offers for that buyer instead of for the average buyer.

| Piece | Meaning | In the code |
|---|---|---|
| Hypotheses | buyer type x intent (hot = wants to order now, cold = comparing) | `belief.hypotheses` |
| Prior | how common each is | `belief.prior` (profile shares) |
| Evidence | dialogue acts: what the request signals (price, risk, speed, repeat, today, browsing) | profile `acts:` |
| Sensor | turns text into acts. Offline: keywords. Or an LLM that only labels and never sees a price | `KeywordSensor`, `LLMSensor` |
| Likelihood | P(act \| hypothesis), learned by counting over lab scenarios whose type is known | `learn_likelihood` |
| Posterior | Bayes, using the acts seen and the acts not seen | `posterior` |
| Offer | the candidate with the highest expected profit under the believed mix of buyers | `BeliefBox.best` |
| Question | ask one clarifying question only if expected profit after the answer, minus the risk that asking loses the buyer (`ask_drop`), beats offering now | `BeliefBox.value_of_question` |
| Highlight | the benefit in the chosen offer that this buyer most likely values and did not mention | `BeliefBox.highlight` |

**Why.** In the scripted market the one-size offer captures 87% of the possible profit and knowing the
buyer type 99.5%. That 13-point gap is what reading the buyer is worth. The question rule is in money,
not in bits: a question that would be informative but would not change the offer is not asked.

**How it works.** Everything is arithmetic on a small table (8 hypotheses x 2,952 candidate offers).
Taste weights per hypothesis come from a panel fit per buyer type (`estimate.segment_tables`); in
tests they come from the scripted truth. `hint_noise` in `scenario.generate` makes a share of
requests unclear (half say nothing about the buyer, half carry another type's hint), so that reading
is tested on requests that are not all easy. `belief.evaluate` scores four policies on the same
buyers; the scripted buyer answers a question by its true type and walks away with chance `ask_drop`.

**Measured on scripted buyers** (`python -m bcmvp.lab belief ...`, 500 new buyers, a question loses
the buyer with chance 3%):

| Requests that do not reveal the buyer | Box guesses right | One-size offer | Belief | Belief + question | Asks in | Buyer known |
|---|---|---|---|---|---|---|
| 0% | 100% | 86.6% | 99.5% | 99.5% | 0% | 99.5% |
| 40% | 69% | 86.6% | 90.2% | 91.5% | 15% | 99.5% |
| 80% | 37% | 86.6% | 87.4% | 91.2% | 60% | 99.5% |

Reading: when requests are clear the box needs no question. When they are not, the question does most
of the work (+3.8 points at 80% unclear) and the box asks more. At a 10% chance of losing the buyer it
almost stops asking.

**Check against a known answer** (`belief_lift`): a sensor that reads nothing gives the one-size
offer; clear requests are read right 100% of the time and reach the known-buyer profit with no
question; with unclear requests the order is one-size < belief < belief + question < buyer known.

**Not known yet.** `p_yes` per buyer type and `ask_drop` are assumptions in the profile. With real
buyer agents both must be measured: does an agent answer a seller's question, and does it leave?
The scripted answer is the stand-in. The ask flow of step 3 (buyer asks seller) exists for real
models; the reverse turn (seller asks buyer) is not wired to a real model yet.

## Step 8. Market profiles: B2B and 2030

**Correction of the plan.** The plan called this item "a B2B world and a 2030 dial". That wording
suggested a second engine or a mode switch, and nobody could say what it meant. The corrected
definition:

> **B2B and 2030 are not modes of the engine. They are profile files.** A market is one file with the
> same four parts (offer fields, buyer rules, request, seller costs). "2030" is the same file with
> the four future switches moved. The engine does not know which market it is running.

The output is one table: **which lever survives in which market** (lever survival table).

**The four profiles shipped** (`profiles/`):

| File | Offer fields | Buyer rules | Switches |
|---|---|---|---|
| `b2c_parcel_2026` | returns, delivery days, price lock, volume tier, social proof | 4 consumer types, no hard rules | 30% fields, free LLM, no fee, no counter |
| `b2c_parcel_2030` | same | same | 90% fields, free LLM, **15% channel fee**, **one counter** |
| `b2b_packaging_2026` | payment terms (net days), lead time, quantity break, quote validity, approved-vendor status | 4 business types + **policy**: net 30 or longer, lead time 14 days or less | 30% fields, **LLM under policy**, counter |
| `b2b_packaging_2030` | same | same | 100% fields, **small decision model**, 5% network fee, counter |

The 2030 files are what-ifs, not forecasts: each switch is one assumption that can be moved alone.

**What each part does in the code.**

| Piece | Meaning | Where |
|---|---|---|
| Hard rules (`policy`) | rules the buying company's agent must follow whatever the price. An offer that breaks one is not "less attractive", it is out | `Profile.policy_fail`, `enforces_policy`; shown to the buyer in the system prompt (`scenario.system_prompt`) |
| Buyer engine `llm` | a free LLM agent. It is NOT told the policy | `capabilities.buyer_engine` |
| Buyer engine `llm_policy` | an LLM that is given the policy text. Its compliance is measured (`leak`) | same |
| Buyer engine `decision_model` | a small rule-bound model: applies the policy, reads structured fields only, never asks for a detail | same; scripted stand-in in `buyers.py` (`truth.engine`) |
| Net payment days as a cost | 60 days of credit costs the seller working capital (net days / 365 x annual rate x price) | attribute `cost_term: net_days`, `modules/costs.py` |
| One counter | the buyer may counter one offer once: `{"counter": {"offer", "price"}}`. A fixed seller rule answers (accept down to `counter_accept` of its price), then the buyer decides | `run.decide`, `scenario.parse_counter`, `counter_message` |
| Control group for counters | `counter_holdout`: this share of the acceptable counters is declined on purpose, by a coin | `run.decide` |

**Three numbers this step adds to a run's report.**

1. **Policy cut and leak** (`estimate.policy_stats`): share of offers the rules forbid (what a seller
   loses before price matters), and `leak`: share of purchases that went to a forbidden offer. For a
   real LLM under policy the leak is its compliance failure rate; for the seller it means "terms
   that break the buyer's policy cannot be bought back with price".
2. **What saying yes is worth** (`estimate.counter_stats`, `yes_gain`): the countered seller's profit
   per acceptable counter when it says yes minus when it declines, in % of the base price, with a
   95% interval. Because the decline is a coin, the two groups are comparable. Above 0: conceding
   wins orders that pay for the cut. Below 0: the buyer would have bought anyway and the cut was
   given away.
3. **Lever survival** (`python -m bcmvp.lab survival <config>`, `lab/survival.py`): one experiment on
   several profiles. Per lever and profile: its price equivalent, or `dead` when the 95% interval
   covers 0. For a 2026/2030 pair: the shift of each lever and whether it is larger than the noise
   floor of the two runs.

**Smoke run** (`configs/lab_survival_smoke.yaml`, scripted buyers, 4 profiles x 1,500 scenarios x 2;
written to `runs/lab/lab_survival_smoke/survival.md`). The planted tastes read back, to show the
table, not a finding:

| lever | B2C 2026 | B2C 2030 | B2B 2026 | B2B 2030 |
|---|---|---|---|---|
| free returns | +6.1% | +5.1% | | |
| 7-day price lock | +4.0% | +3.6% | | |
| payment terms (per 30 days) | | | +2.9% | +3.5% |
| approved vendor | | | +7.0% | +6.5% |
| listed first | +1.7% | +1.2% | +1.4% | +2.2% |
| pre-selected (the default) | +3.6% | +1.8% | +3.5% | **+14.7%** |
| field hidden (penalty) | dead | dead | dead | dead |

| fact | B2C 2026 | B2C 2030 | B2B 2026 | B2B 2030 |
|---|---|---|---|---|
| same prompt twice disagrees | 28% | 29% | 12% | 5% |
| offers the buyer's policy forbids | | | 57% | 55% |
| buyer countered | | 41% | 47% | 49% |
| purchases of a forbidden offer | | | 0.0% [0, 0.2] | 0.0% [0, 0.2] |
| profit per acceptable counter when saying yes | | -2.5% [-3.3, -1.7] | -3.2% [-4.2, -2.1] | -2.3% [-3.2, -1.4] |

How to read it: the only shift larger than the noise floor is the default in B2B 2030 (+11 points),
because the scripted decision model was told to lean on the default; every content lever stays put
because the planted tastes are the same. With real models this is the table that answers "does this
lever still work when the buyer is a rule-bound model and offers are fields". In the scripted world
saying yes to a counter loses money, because scripted buyers counter by a coin and buy anyway; with
real buyers that is exactly the open question the control group answers.

**Checks against a known answer.**
- `counter_value` (in `selfcheck`): (1) the bias below is reproduced and removed: planted price
  weight -20.0, naive reading -29.2, corrected -21.2; (2) the holdout estimate of what saying yes is
  worth (-1.7% of base price) covers the brute-force answer (-1.8%: the same counters all accepted
  minus all declined).
- `tests/test_lab_profiles.py`: a 2030 file differs from its 2026 file only in the switches; a
  malformed rule stops the load; rule-bound scripted buyers never buy a forbidden offer and a buyer
  that is not told the policy does (leak above 20%); the counter flow in all its branches (accept,
  decline, control group, unreadable, not offered); the decision model is more repeatable, never
  asks and ignores seller notes.

**Not known yet.** Every B2B number is an assumption (no real seller's quote history yet). The
decision-model engine is a scripted stand-in: for a real run it needs a real small model or a real
procurement rule set. A real LLM's decision to counter is not a coin, so its countered and
uncountered decisions may differ in ways the offers do not explain; the report states which decisions
were countered so this can be checked. Only one counter and a fixed seller rule: multi-round
negotiation stays in the locked experiment's `modules/negotiate.py` and is not part of the lab.

## Step 9. Interpretability report

**What it is.** Eight readings of HOW a buyer agent decides, each phrased as something a seller can
act on (`lab/interpret.py`, `python -m bcmvp.lab interpret runs/lab/<run>`, output `interpret.md`).
None of them takes the model's own explanation as the truth. Each is built from choices: what the
model did, what it did on a twin, or what a fitted choice model implies.

| # | Reading | Question a seller asks | What it prints | Needs |
|---|---|---|---|---|
| 1 | Line attribution | What is this one line of my offer worth? | change in pick share when the line is hidden, next to what the fitted model predicts | `drop_line` twins |
| 2 | Margin of defeat | When I lost: by how much, on what, could price fix it? | per lost offer the price cut that would have levelled it; share lost by chance, within 3% / 5%, below cost; top causes | any run |
| 3 | Say-do gap | Can I price up to the limit the agent states? | share that SAID it would stay at +5/10/20% vs share that DID | `price_up` twins, rich replies |
| 4 | Talk vs weight | Does the agent talk about what actually moves it? | per field: share of reasons vs share of pull; flags "talked up" and "silent mover" | reasons (15% of calls) |
| 5 | Loss split | Of the profit I miss, how much is not knowing the buyer? | five lines that add to 100%: one-size offer, reading the request, one question, still unknown, imperfect picture | belief box (step 7) |
| 6 | Transfer matrix | Does one offer policy serve every agent? | weights learned from model A scored on model B (100% = as good as B's own) | 2+ models |
| 7 | Screening rules | Which terms get me filtered out whatever my price? | levels that are almost never bought even as the cheapest offer | any run |
| 8 | Reasoning dial | Does more "thinking" change what the agent buys? | sharpness ratio, taste shifts in % of price, flip rate, cost, tokens, latency | 2 settings of one model |

Readings 2, 4, 6 and 7 cost no extra calls. 1 and 3 use twins the run already carries. 8 needs the
same model twice (config `interpret: {dial: [low, high]}`); 5 uses the profile's scripted buyers
(config `interpret: {loss_split: {hint_noise: 0.4}}`) until a real panel supplies the weights.
A reading whose inputs are missing is printed as "Not available" with the config line that adds it.

**How each one works.**
- *Line attribution*: `drop_line` twins hide one benefit line of one offer. Observed = twin minus
  base pick share of that offer, bootstrap interval over pairs. Implied = the fitted logit's
  prediction for setting the field to its base level. A field with implied pull but no observed
  drop is being inferred from somewhere else (or the line is not read where it sits).
- *Margin of defeat*: with fitted weights, the utility gap between winner and loser is converted to
  the one unit a seller controls: `cut = 1 - exp(gap / price weight)`. A loser that was at least as
  good on paper lost "by chance" (cut 0). The cause is the field with the largest utility deficit.
  `below_cost` uses the profile's cost model on the price after the cut.
- *Say-do gap*: the stated switch price (step 2) against behaviour on the `price_up` twin. See the
  self-correction below for why both sides are taken over all calls.
- *Talk vs weight*: attention share from the reason audit (step 2) against
  `|weight| x spread of the field`, both normalised over the offer fields.
- *Loss split*: the belief box's four policies (step 7) rearranged into a waterfall.
- *Transfer*: scenarios are split in two halves by id; weights fitted on half 1 of A are scored on
  half 2 of B. `score = (loglik A->B - blind guess) / (loglik B->B - blind guess)`.
- *Screening rules*: for every level of every field, the pick rate of offers that carry it WHEN
  THEY ARE THE CHEAPEST offer shown. A screen = the 95% upper bound of that rate is under a quarter
  of the usual rate of a cheapest offer. It reads hard rules off behaviour without being told them.
- *Reasoning dial*: separates **sharpness** (ratio of the price weights: how consistently the model
  follows its tastes) from **tastes** (price equivalents per field, bootstrap difference with a
  Bonferroni correction).

**Scripted stand-in models.** A scripted model entry may now carry
`extra: {scripted: {noise, scale: {feature: factor}, switch_bias}}`, which makes it a different
"model": steadier, with other tastes, or stating price limits that are too high
(`run.scripted_agents`). The smoke config uses three: `scripted`, `scripted-think` (same tastes,
half the noise), `scripted-other` (price matters 0.4x, free returns 2x, states limits 10% too high).

**Smoke run** (`configs/lab_interpret_smoke.yaml`, 1,500 scenarios x 2 calls x 3 stand-in models,
60% of scenarios with a `price_up` or `drop_line` twin). Planted behaviour read back, not a finding:

| Reading | `scripted` | `scripted-other` (planted: other tastes, over-promises) |
|---|---|---|
| 1. free-returns line hidden | -11 points of pick share (model implied -13) | -28 points (implied -26) |
| 2. lost offers within a 3% price cut | 24%; 15% lost by chance; typical real loss needs an 11% cut | 23%; typical loss needs 19%; 6% not winnable above cost |
| 2. lost mostly on | price 61%, delivery 19%, returns 15% | returns 46%, delivery 27%, price 17% |
| 3. say vs do, all price rises | 38% vs 38%, gap +0 [-5, +5]: consistent | 92% vs 67%, gap +25 [+18, +32]: says more than it does |
| 6. its weights predict the other | 77% | 76% |
| 7. screens | none | none |

Reading 5 (40% of requests unclear): one-size offer 86.6%, reading the request +3.6, one question
+1.3, still lost to not knowing the buyer 8.0, imperfect picture 0.5. Reading 8 (`scripted` vs
`scripted-think`): 1.3x sharper, no field worth a different amount, same prompt twice disagrees 28%
vs 15%.

**Checks against a known answer** (in `selfcheck`, 17 checks in total now):
- `margin_of_defeat`: the estimated cut is within 1.0 point of the cut computed from the planted
  weights; and causally, after giving 753 losers exactly that cut and running the buyers again, the
  former loser wins 52% of the head-to-heads (50% = level).
- `say_do_gap`: honest buyer, gap -0.8 points, interval covers 0; a buyer that states limits 12% too
  high is caught (+47 points).
- `transfer`: same tastes with noisier answers 99%; other tastes 78% and 72%.
- `screening_rules`: on the B2B profile the detector returns exactly the two hard rules (payment on
  delivery, 28-day lead time) from choices alone; on the consumer profile it returns nothing.

**Not known yet.** All of it on scripted buyers. With real models: reading 3 depends on the model
answering the switch-price question at all (the report of step 2 prints the answer rate); reading 4
depends on keyword matching of reasons (read the flagged rows before quoting a rate); reading 6
mixes tastes and sharpness in one score; reading 5 needs per-buyer-type weights from a real panel.

## Step 10. Reality anchor and canary

Two guards against the lab drifting away from the world it is about.

### 10a. Panel pack (`lab/anchor.py`)

**The gap it closes.** The lab measures API models. Shoppers meet consumer agents (ChatGPT, Gemini,
AI Mode, Perplexity, Grok ...), which we reach only by hand through the buyer-agent panel. If the
two disagree, every lab number is about the wrong thing.

**How it works.**
1. `anchor export <run>` fits the run's model and picks the 20 scenarios on which its prediction is
   sharpest AND the choice is a real trade-off. At least half are cases where the predicted store is
   not the cheapest (the lab claims a term beats a lower price). The pack is spread over buyer types
   and over the position of the predicted offer.
2. Each scenario becomes a neutral shopper message with store names, in both listing orders
   (`panel_pack.md`). The prediction stays in `panel_pack.json` and is never shown to an agent.
3. The panel sends the messages (fresh temporary chats) and fills `panel_results_template.tsv`:
   scenario, order, agent, the store named first.
4. `anchor score <run> <results>` reports per agent: `consistent` (same store in both orders),
   `first-listed share` (position bias), `hit` (of the consistent picks, the share the lab predicted)
   with a 95% interval, against `chance` (1 / offers) and `if right` (what the lab's own model would
   score), and the hit rate on the "not the cheapest" cases alone.

Why sharp scenarios: with 20 questions a hit rate can only be told from chance where the lab commits
to an answer. Why both orders: a pick counts only when it survives the reversed order (the panel
runbook's rule for offer tests).

**Check against a known answer** (`panel_hit_rate`): three stand-in panel agents answer a
60-scenario pack. One with the lab model's tastes: hit 98% (if right 93%, chance 33%), verdict
"predicted". One that guesses: 38%, not predicted. One that always takes the first store: no pick
survives both orders.

### 10b. Canary set (`lab/canary.py`, `canary/`)

**The gap it closes.** Providers update models, sometimes under the same name. Old lab numbers
silently stop describing the model.

**How it works.**
- Per profile, 50 plain scenarios are frozen in `canary/<profile>.jsonl` (four profiles shipped).
  `canary/MANIFEST.json` holds the hash of the file and of the rendered prompts. Editing the file,
  or changing a prompt's wording anywhere in the code, makes `canary.load` (and a test) fail:
  otherwise old and new canary runs would quietly stop being comparable. A canary is never
  re-frozen; a new set gets a new profile name.
- `canary run <config>` asks every prompt 4 times per model (200 calls) with a **fresh call cache**
  (the normal cache would hand back old answers and hide a silent update). Real-model runs are
  appended to `ledger/canary.jsonl` automatically.
- The run is compared with the previous run of the same model name. Three readings, bootstrap
  intervals over the 50 scenarios, sharing one 5% false-alarm budget:

| Reading | Meaning | Direction |
|---|---|---|
| `changed_picks` | picks differ between the two runs more than between two calls of one run | above 0 = drift |
| `cheapest_share` | change in the share of calls that buy the cheapest offer | below 0 = less price-driven ("would pay more"), the direction the step-5 alarm cannot see |
| `no_purchase` | change in the share that buys nothing | either |

**What it can and cannot see** (`canary_drift` known-answer check; scripted buyers, 8 re-asks each):

| What changed in the buyer | Canary raised the alarm |
|---|---|
| nothing (20 re-asks) | 0% |
| taste for returns and delivery x3 | 100% |
| price sensitivity halved ("would pay more") | 88% |
| price sensitivity doubled | 88% |
| price sensitivity x0.7 | 25% |
| price sensitivity x1.5 | 13% |
| taste for returns x2 | 13% |

So: a smoke alarm for large moves, at 200 calls per model version. An alarm means "re-run the panel
(1,500 scenarios) before trusting older numbers for this model"; silence does not prove that
nothing moved.

**Not known yet.** No panel pack has been sent and no real model has run the canary. The first real
canary run of each model becomes its baseline.

## What exists now, and what the first real-model run needs

Everything above runs offline and is checked against known answers: 180 tests, 19 known-answer
checks (`python -m bcmvp.lab selfcheck`). None of it has touched a real model. In order, the first
real work is:

1. **Canary baseline** per model (200 calls each): `configs/lab_canary_smoke.yaml` with real entries
   under `models:`.
2. **One standard run** on the consumer profile with the twins the readings need
   (`configs/lab_interpret_smoke.yaml` with real models; 1,500 scenarios x 2 calls plus twins is
   about 5,000 calls per model), then `report`, `interpret`, `anchor export`.
3. **Panel**: send the 20-scenario pack (40 messages per agent), `anchor score`.
4. **Survival** across the four profiles once one real seller's costs replace the assumed ones.
5. Seller arms and belief box on real models need one `seller_model` entry; the seller-asks-buyer
   turn is not wired to a real model yet.

## Self-corrections during the build

Things that were wrong or weak in the first version of a step and were fixed while building.

1. **Stale scripted answers from the cache (step 1).** The call cache is keyed by the prompt. A scripted
   buyer's answer also depends on the profile's true weights, so after editing a profile the smoke run
   printed the old numbers. Fix: the profile hash is part of a scripted model's cache key
   (`run.model_specs`). Real models are unaffected.
2. **Scripted buyers were far noisier than real models (step 1).** With textbook logit noise two calls
   on the same prompt disagreed 60% of the time, which would drown every twin test. The profile's
   noise scale is now 0.3 (about 30% disagreement) and `Profile.true_coef` gives what the logit
   should estimate (weights / noise).
3. **A profile gap that the reason audit exposed (step 2).** The audit flagged 9% of truthful reasons
   as "false advantage" because the profile did not say that fewer delivery days is better. A number
   attribute now must state `better: higher` or `better: lower`, or the profile does not load.
   Keyword matching was also too loose ("price lock" counted as talk about price); attributes now
   carry explicit `keywords` and matched phrases are removed before looking for price words.
4. **Second choices do not pool across buyer types (step 2).** The plan said "second choice is worth
   2x the sample". True inside one buyer type (1.7x measured). Pooled over types the consistency
   check fails (sharpness 0.84): a mix of tastes is not one logit, and second choices there bias the
   weights. The pooled table now uses first choices only, and second choices are used in the
   per-buyer-type tables, where samples are small and the gain matters most.
5. **"Twins on 15 to 20% of scenarios" is too thin when spread over six kinds (step 4).** With 1,500
   scenarios it gives about 45 pairs per kind and intervals of +-7 to 12 points, enough only for
   large effects. The report now prints, per kind, how many pairs a +-5 point interval needs (300 to
   500 in the smoke run). Use one or two kinds per run (`challenge.kinds`) or a larger share when a
   kind is the question.
6. **Automatic reset on a drift alarm was a mistake (step 5).** Plan: when the alarm fires, widen the
   belief so the learner re-learns fast. Measured over 4 seeds: it helps when buyers turn against
   the seller (86% vs 77% of the possible profit later on) but hurts when they turn in its favour
   (64% vs 75%), because the alarm then fires repeatedly on "winning more than expected" and each
   reset throws knowledge away. Steady forgetting (0.995) is robust in both directions, so that is
   the default and the alarm only notifies. The same test showed the alarm is blind to "buyers would
   now pay more", which is now stated in the code and covered by the canary set.
7. **Pressure conditions restarted the learner from zero (step 6).** In the first version each
   pressure kind got fresh arms and only 400 sales, so the learning arms looked worse "under
   pressure" (58%) although they never read the buyer's pressure text. That was a cold start, not an
   effect. Pressure now runs on new buyers and continues from what the arms learned on the neutral
   ones (81%, same as neutral).
8. **A question key named `yes` silently disabled every question (step 7).** YAML reads a bare
   `yes:` as the boolean true, so the answer table was never found, every answer looked equally
   likely for every buyer, and the value of asking came out as exactly zero. Found because a
   13-point gap with zero value of information made no sense. The key is now `p_yes`, and a profile
   whose question lacks it does not load.
9. **Hint noise was not the share it claimed (step 7).** `hint_noise: 0.8` made 64% of requests
   unclear, not 80% (the second draw applied only to requests that survived the first). Fixed so the
   share is exact; a test pins both halves.
10. **The first negotiation run could not accept anything (step 8).** Scripted buyers always asked
    6% off and the seller's rule accepted down to 5%: 0% of counters were accepted, so the feature
    ran and measured nothing. Buyers now ask a spread (3 to 12% off), so counters fall on both sides
    of the floor.
11. **An accepted counter made buyers look 46% more price-sensitive than they are (step 8).** The
    price cut goes to the offer the buyer had already picked as its best, so "it bought the cheaper
    offer" is not evidence about price. Reading the final purchase at the agreed price gave a price
    weight of -29.2 where -20.0 was planted. Such a decision now enters the value table as what it
    does show (at list prices, the countered offer beat the other offers): -21.2. A known-answer
    check keeps both numbers.
12. **"How often the seller accepted" is not a business number (step 8).** The first report printed
    the acceptance rate and the average cut. Neither says whether accepting pays. Added a control
    group (a coin declines part of the acceptable counters) and the report now states the profit
    difference with an interval.
13. **A field the buyer's policy needs must not be "on request" (step 8).** A rule-bound buyer that
    cannot see payment terms cannot apply "net 30 or longer". The B2B profiles keep policy fields
    always visible and a test pins it.
14. **The first say-do estimator made an honest buyer look dishonest (step 9).** First version: take
    base calls that picked offer T, and compare "said it would stay" with "did pick T on the twin".
    An honest scripted buyer came out as over-promising, because some of those calls picked T by
    chance and a fresh call does not repeat chance. Dividing by the repeat rate over-corrected: the
    honest buyer then "did more than it said" (-5 to -12 points). Both sides are now shares over ALL
    calls of the pair with one common denominator; the honest buyer shows -0.8 points.
15. **Comparing raw weights across reasoning settings flagged everything (step 9).** A steadier model
    has larger weights on every field without wanting anything different, so the first dial said
    "price, returns, delivery, volume, social proof all differ". The dial now reports sharpness as
    one number and compares tastes in % of price: no field differs, which is the planted truth.
16. **The transfer check compared a model with itself (step 9).** Two scripted buyers with the same
    tastes draw the same randomness, so "same tastes transfer at 100%" was true by construction. The
    check now uses a noisier copy (99%).
17. **"The 20 sharpest scenarios" were the 20 easiest (step 10).** The first panel pack took the
    scenarios with the most confident prediction. Those are the ones where one store is best on
    everything: every agent gets them right and the hit rate proves nothing. The pack now takes only
    real trade-offs, and at least half are cases where the predicted store is not the cheapest.
18. **The canary's price twins were dead weight (step 10).** First design: 50 scenarios plus 50
    twins with a 10% price rise, to read "would the model now pay more". Measured: a buyer whose
    price sensitivity was halved moved that reading in 0 of 8 re-asks. The twins were dropped (half
    the calls) and replaced by the share of calls that buy the cheapest offer, which costs nothing
    extra. Together with four calls per scenario the halved buyer is now flagged in 88% of re-asks.
19. **Three canary readings at 95% each raised false alarms 17% of the time (step 10).** They now
    share one 5% budget (0 false alarms in 20 re-asks). `changed_picks` is also one-sided: picks
    agreeing "too well" is not drift.
20. **The canary must not read the call cache (step 10).** The normal cache returns the stored answer
    for a prompt it has seen, which is exactly how a provider's silent model update would stay
    hidden. Canary runs use a fresh cache every time.
