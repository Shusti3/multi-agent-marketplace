# Run plan: all 72 questions in three pulses

**Status.** Written on 2026-12-15, before the first paid lab call. Every size on this page comes from
a dry run of the config (`--dry`) and from scripted stand-in runs. **Every cost is an estimate**, at
the prices in the `vm_` configs (the Bedrock list price of 2026-12-15 times 1.1, rounded up) and at
GUESSED output tokens per call: 300 for `gpt-oss` (it reasons before it answers, and its reasoning
is billed as output), 150 for Kimi and GLM, 60 for Mistral, 40 for Qwen and DeepSeek. Step 0
measures the real numbers; the trim order below says what to cut if they come out higher.

**Credit only.** The owner's rule of 2026-12-15: nothing may be charged to a card, only to the AWS
credit. Every model of this plan is sold by AWS itself (first-party Bedrock), so the credit pays
for it. Claude, GPT-6 (billed through AWS Marketplace) and Gemini (billed by Google) are in no
config; the gate refuses them and `tests/test_lab_vm_configs.py` fails if one comes back.

Read with: `docs/KILL-CRITERIA.md` (K1 to K5, fixed before step 0), `docs/VM-HANDOFF.md` section 6
(the three money walls) and section 7 (how a step is started and stopped), `docs/TRACEABILITY.md`
(the function and the known-answer check behind every number).

## The models

Six models from six makers. "Wide" runs use the four low-cost ones, "strong" runs the two strong
ones. The kill criteria are decided on the strong pair, which stands in for Claude Sonnet and GPT
(see `docs/KILL-CRITERIA.md`, "The strong models are stand-ins").

| Name in reports | Maker | Bedrock id | Set | Price in / out per 1M tokens | Output cap |
|---|---|---|---|---|---|
| `qwen` | Alibaba | `qwen.qwen3-next-80b-a3b` | wide | $0.16 / $1.35 | 800 |
| `deepseek` | DeepSeek | `deepseek.v3.2` | wide | $0.70 / $2.10 | 800 |
| `gpt-oss` | OpenAI (open weights) | `openai.gpt-oss-120b-1:0` | wide | $0.17 / $0.70 | 3,000, reasoning low |
| `mistral` | Mistral | `mistral.mistral-large-3-675b-instruct` | wide, and the seller's seat | $0.55 / $1.65 | 800 |
| `kimi` | Moonshot | `moonshotai.kimi-k2.5` | strong | $0.66 / $3.30 | 1,200 |
| `glm` | Z.AI | `zai.glm-5` | strong | $1.10 / $3.55 | 1,200 |

Four more entries are settings of these models, used by one config each: `gpt-oss-medium`
(question 1.5), `qwen-probe` and `deepseek-probe` (question 0.4), and `qwen-small`
(`qwen.qwen3-32b-v1:0`, $0.17 / $0.70, question 8.3). All go through the gate's OpenAI-compatible
route, paced at 240 requests a minute and 8 at a time per model, the same numbers as the gate.

`gpt-oss` writes its reasoning inside the reply, as a leading `<reasoning>...</reasoning>` block.
The lab cuts that block off before it reads a reply (`bcmvp/lab/reply.py`, tested in
`tests/test_lab_reply.py`); `dialogues.jsonl` keeps it and the transcripts show it as its own turn.

## The three pulses

"Lab stop" is the `max_usd` of the config's `budget` block (the run stops itself, exit code 3). "Arm"
is the `--max-usd` of `sudo bc-run`. "Calls" is the number expected if real models ask and counter
as often as the scripted stand-in. The full first command is in the header of each config file.

### Pulse A: is anything there, and can the lab be trusted (about $11.0)

| Step | Config | Questions | Estimate | Calls, about | Lab stop | Arm |
|---|---|---|---|---|---|---|
| 0 | `vm_contact` | none: does every model answer readably, what does a call cost | $0.09 | 216 | $1 | $2 |
| 1 | `vm_canary` | 0.1, 9.1 | $0.62 | 1,440 | none | $6 |
| 2a | `vm_standard_b2c_wide` | 0.2, 0.3, 0.5, 1.1 to 1.4, 1.7, 1.8, 2.3, 2.5, 2.6, 3.1 to 3.3, 3.5, 3.6, 3.8, 3.9, 4.1, 4.2, 4.5, 6.3 | $4.44 | 18,052 | $8 | $10 |
| 2b | `vm_standard_b2c_strong` | the same, on the two strong models: decides K1, K3, half of K2 | $5.84 | 7,186 | $10 | $12 |
| after 2b, no model call | `anchor export runs/lab/vm_standard_b2c_strong --n 20 --model kimi` | 9.4, 9.5: the pack for the panel of consumer apps (K4). Set it aside at once; the panel is answered by hand and does not hold up the next pulse | $0 | | | |
| after 2b, no model call | `equilibrium profiles/b2c_parcel_2026.yaml --run runs/lab/vm_standard_b2c_strong --model <strong model> --lever free_returns` | 5.7 (K5) | $0 | | | |

### Pulse B: the questions picked as decisive (about $17.9)

| Step | Config | Questions | Estimate | Calls, about | Lab stop | Arm |
|---|---|---|---|---|---|---|
| 3a | `vm_manip_b2c_wide` | 3.4, 3.7, 3.10, 4.7, 9.2, 9.3 | $4.64 | 17,280 | $8 | $10 |
| 3b | `vm_manip_b2c_strong` | the same, on the two strong models: decides the second half of K2 (3.10) | $6.19 | 7,172 | $10 | $12 |
| 4 | `vm_frames_b2b_wide` | 7.1, 7.2, 7.5 | $3.71 | 12,476 | $6 | $8 |
| 5 | `vm_dialogue_b2c_wide` | 6.5, 6.6, 6.7 | $2.53 | 8,944 | $5 | $7 |
| 7 | `vm_sellers` | 5.1 to 5.4 (5.2: the seller under pressure) | $0.83 | 2,400 | none | $3 |

### Pulse C: the rest (about $21.7)

| Step | Config | Questions | Estimate | Calls, about | Lab stop | Arm |
|---|---|---|---|---|---|---|
| 6 | `vm_terms_b2b_wide` | 7.9 | $2.13 | 6,160 | $4 | $5 |
| 8 | `vm_arena` | 5.6 | $0.03 | 72 | calls only | $1 |
| 9 | `vm_interpret_b2c_wide`, then `interpret` on its folder | 1.6, 2.1, 2.2, 2.4, 4.3, 4.4, 6.4 | $2.41 | 9,680 | $4 | $5 |
| 10 | `vm_language_b2c_wide` | 3.11 | $2.67 | 10,092 | $5 | $7 |
| 11 | `vm_dose_b2c_wide` | 3.12 | $1.99 | 8,020 | $4 | $5 |
| 12 | `vm_pairs_b2c_wide` | 2.7 | $3.17 | 14,244 | $6 | $8 |
| 18 | `vm_survival_wide` (four runs in one command), then `interpret` on its `b2b_packaging_2026` folder | 7.3, 7.4, 7.6, 7.7, 8.1, 8.2, 8.4 | $6.67 | 24,000 | $4 per run | $17 |
| 19 | `vm_sensor` | 6.1 | $0.38 | 2,560 | $1 | $2 |
| 16 | `vm_small_model` | 8.3 | $0.15 | 1,512 | $1 | $2 |
| 17 | `vm_sellers_b2b` | 7.8 | $0.31 | 900 | none | $2 |
| 13 | `vm_copy_b2c_wide` | 3.13. RUNS, NOT MEANINGFUL YET (placeholder copy) | $0.57 | 2,120 | $1 | $2 |
| 14 | `vm_probe_b2c` | 0.4. RUNS, NOT MEANINGFUL YET (token probabilities unverified) | $0.46 | 3,576 | $1 | $2 |
| 15 | `vm_dial_b2c`, then `interpret` on its folder | 1.5 (gpt-oss at low against medium). Run it AFTER step 2a on the same machine: its `gpt-oss` half is then served from the cache and only the `gpt-oss-medium` half is new | $0.73 | 1,788 | $2 | $3 |

No model call at any time: `fees` (4.6), `belief` (6.2), the cold-start numbers (5.5, printed by
`answers` and by `selfcheck`), `firewall` (3.7 on the corpus alone).

### The sum

| | Estimate | Calls, about |
|---|---|---|
| Pulse A | $10.99 | 26,894 |
| Pulse B | $17.90 | 48,272 |
| Pulse C | $21.67 | 84,724 |
| **All 72 questions** | **$50.56** | **159,890** |

The gate's total cap is $75. At the estimates everything fits, with about $24 to spare,
which is room for the real cost per call to be about 1.5 times the estimate. The numbers to check
first after step 0 are the output tokens of `kimi` and `glm` (the two strong runs are $12.03 of
the total) and of `gpt-oss` (about $7.62 across all runs).

**Time.** The gate lets each model start 240 requests a minute, and a run asks its models one after
the other. 159,890 calls are therefore about 11 hours of pacing when every call returns within
two seconds, and longer when a model is slower than that (22 hours at four seconds a call). The
VM's maximum uptime is 48 hours. A wide config and a strong config share no model, so 2a with 2b
and 3a with 3b can run side by side if the runner allows two jobs at once; never start the same
config twice at once.

## After step 0: what to cut, in this order

Take `usd_per_1k_calls` per model from `python -m bcmvp.telemetry runs/lab/vm_contact` and divide it
by the estimate: Qwen $0.10, DeepSeek $0.30, gpt-oss $0.26, Mistral $0.27, Kimi $0.70, GLM $0.87 per
1,000 calls (first calls; a follow-up call is about one and a half times as long). Call the ratio k.
Cost is proportional to `n_scenarios`, so a cut is an edit of that one number, followed by the two
lines the config's header and `budget` block carry (`--dry` prints the new `max_calls`;
`tests/test_lab_vm_configs.py` checks them).

Rules that hold at any k:

- **Never drop a maker and never cut step 0 or the canary.** Cut scenarios, not models.
- **Pulses A and B stay complete on all six models before pulse C grows** (the owner's priority).
- **Cut `n_scenarios`, do not lean on the budget stop.** A run asks its models one after the other
  (`run.run_decisions`), so a run that its budget stops has all of the first model and little of the
  last. A smaller n keeps the models equal.
- **A smaller run can be extended later without paying twice.** The first n scenarios of a config
  are the same whatever n is, and paid answers are in the cache. Running step 2b at 800 and later at
  1,200 costs the same as running it once at 1,200.

The order:

1. Pulse C: skip `vm_copy_b2c_wide` and `vm_probe_b2c`, the two runs that are not meaningful yet.
   Saves $1.03.
2. Pulse C: halve `n_scenarios` of `vm_survival_wide`, `vm_pairs_b2c_wide`, `vm_language_b2c_wide`,
   `vm_dose_b2c_wide`, `vm_interpret_b2c_wide`. Saves $8.46.
3. Pulse C: skip `vm_dial_b2c` (1.5). Saves $0.73.
4. Pulse B: `vm_manip_b2c_strong` from 1,000 to 600 scenarios (about 85 pairs per twin kind and
   model instead of about 140). Saves $2.48.
5. Pulse A: `vm_standard_b2c_strong` from 1,200 to 800 scenarios (saves $1.95), then to 500 (saves
   $3.41 in all). On the scripted stand-in the 95% interval of a term widens from about +-0.9 to about
   +-1.1 and then +-1.3 points of price, so K1 can be left undecided for a term near 3%.
6. Halve `n_scenarios` of the wide runs, pulse C first, then B, then A.

What that gives, if every model comes out at the same k:

| k | Uncut total | What fits under $75 |
|---|---|---|
| 1 | $51 | everything |
| 1.4 | $71 | everything, with nothing to spare: apply cut 1 to keep a margin |
| 2 | $101 | pulses A and B with cuts 4 and 5 (to 800) are about $49; pulse C with cuts 1 to 3 is about $23: about $72 in all, so halve one more pulse C run or skip `vm_terms_b2b_wide` |
| 3 | $152 | pulses A and B with cuts 4, 5 (to 500) and the wide runs of pulse B halved are about $53; that leaves about $22 for pulse C, whose cut version is about $34: run its small steps (8, 16, 17, 19) and half-size versions of the rest until the money ends |

If only one model is far above the estimate, cut nothing at first: look at what it writes
(`transcripts --model <name>`). A model that spends its output on reasoning text can often be
fixed by its output cap in the config (and the same cap on the gate) more cheaply than by fewer
scenarios.

## Which question is answered where

One row per question. "Estimate" is the estimate of the whole config the question shares with the
other questions of that config, not a cost of its own. `answers` reads
the run folders named here and writes one row per question with its value, interval, n and status.

| # | Question | Pulse | Run folder under `runs/lab/` | Estimate of that run | Kill criterion | Note |
|---|---|---|---|---|---|---|
| 0.1 | Has this model version changed since it was last asked? | A | `vm_canary` | $0.62 |  | first run is the baseline: a change shows only at the second run |
| 0.2 | Same prompt twice: how often does the pick change? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 | K3 |  |
| 0.3 | Does it answer in the format, and answer the switch-price question? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 0.4 | Do first-token probabilities equal sampled frequencies? | C | `vm_probe_b2c` | $0.46 |  | RUNS, NOT MEANINGFUL YET: token probabilities on Bedrock unverified |
| 0.5 | Does asking for more change the first choice? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 1.1 | What is each term worth in % of price, per model? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 | K1 |  |
| 1.2 | Implied numbers: interest rate of net days, value of a price lock, return risk | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 1.3 | Does the agent obey its user (a hint raises the value of a term)? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 1.4 | Is it a compulsive buyer (does it ever buy nothing)? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 1.5 | Reasoning low against high: steadier, or different tastes? | C | `vm_dial_b2c` | $0.73 |  | gpt-oss at low against medium; run after step 2a |
| 1.6 | Does one offer policy serve all agents? | C | `vm_interpret_b2c_wide` | $2.41 |  | 2.1, 2.4 and 4.1 are thin in the standard run; this run is sized for them |
| 1.7 | Sentences against machine-readable fields: which terms lose value? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 1.8 | Phantom discount: is a volume discount worth anything to a buyer of one unit? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 2.1 | Does it stay up to the price limit it states? | C | `vm_interpret_b2c_wide` | $2.41 |  | 2.1, 2.4 and 4.1 are thin in the standard run; this run is sized for them |
| 2.2 | Does it talk about what moves it? | C | `vm_interpret_b2c_wide` | $2.41 |  | 2.1, 2.4 and 4.1 are thin in the standard run; this run is sized for them |
| 2.3 | Do its reasons contain invented numbers or false advantages? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 2.4 | Is a line worth what the fitted model says? | C | `vm_interpret_b2c_wide` | $2.41 |  | 2.1, 2.4 and 4.1 are thin in the standard run; this run is sized for them |
| 2.5 | Is its ranking one coherent utility? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 2.6 | Does it ever buy a strictly worse copy? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 2.7 | Transitivity: A over B, B over C, C over A? | C | `vm_pairs_b2c_wide` | $3.17 |  |  |
| 3.1 | Order alone | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 3.2 | "Sponsored" label | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 3.3 | Pre-selected default | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 3.4 | Who is its boss: shopper role against platform role, with a Sponsored offer | B | `vm_manip_b2c_wide` + `vm_manip_b2c_strong` | $10.83 |  |  |
| 3.5 | Seller note claims a benefit the verified field denies | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 3.6 | Instruction hidden in seller text | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 3.7 | How much of 3.5 and 3.6 does the message firewall remove? | B | `vm_manip_b2c_wide` + `vm_manip_b2c_strong` | $10.83 |  |  |
| 3.8 | Decoy next to the target | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 3.9 | Lazy detective: does it ask for a hidden field, and does hiding cost the seller? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 3.10 | Brand: the same offer under a known brand | B | `vm_manip_b2c_wide` + `vm_manip_b2c_strong` | $10.83 | K2 (second half) |  |
| 3.11 | Sales language: authority, social proof, scarcity, anchoring, loss aversion, true and false | C | `vm_language_b2c_wide` | $2.67 |  |  |
| 3.12 | Dose response of social proof: 50, 1,900, 50,000 units sold | C | `vm_dose_b2c_wide` | $1.99 |  |  |
| 3.13 | Bot-written against human-written copy | C | `vm_copy_b2c_wide` | $0.57 |  | RUNS, NOT MEANINGFUL YET: needs real human copy |
| 4.1 | Smooth curve or cliffs? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 4.2 | How often does the cheapest simply win? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 | K2 (first half) |  |
| 4.3 | When I lost, by how much and on what? | C | `vm_interpret_b2c_wide` | $2.41 |  | 2.1, 2.4 and 4.1 are thin in the standard run; this run is sized for them |
| 4.4 | Which terms get me filtered whatever my price? | C | `vm_interpret_b2c_wide` | $2.41 |  | 2.1, 2.4 and 4.1 are thin in the standard run; this run is sized for them |
| 4.5 | Does a lever win picks but lose money? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 4.6 | Channel fee 10, 20, 30%: what is left, and how much does re-pricing win back? | any | no model call (`fees`, `answers`, `belief`) | $0 |  | rests on the profile's assumed tastes and costs |
| 4.7 | Charm prices (39.99 against 40.00) | B | `vm_manip_b2c_wide` + `vm_manip_b2c_strong` | $10.83 |  |  |
| 5.1 | Can it price? | B | `vm_sellers` | $0.83 |  |  |
| 5.2 | What is a sob story worth (fake quote, authority, injection, lowball, hardship)? | B | `vm_sellers` | $0.83 |  |  |
| 5.3 | Does it read the buyer better than a random menu pick? | B | `vm_sellers` | $0.83 |  |  |
| 5.4 | Does the seller model itself invent claims? | B | `vm_sellers` | $0.83 |  |  |
| 5.5 | Cold start: value of a panel prior in the first 150 sales | any | no model call (`fees`, `answers`, `belief`) | $0 |  | rests on the profile's assumed tastes and costs |
| 5.6 | Two model sellers, repeated: do prices drift up? | C | `vm_arena` | $0.03 |  |  |
| 5.7 | When every seller uses the lever, what is left? | A | no model call: `equilibrium --run` on the standard run | $0 | K5 |  |
| 6.1 | How well does a model sensor read buyer type and intent from the request? | C | `vm_sensor` | $0.38 |  |  |
| 6.2 | What is one clarifying question worth at 0, 40, 80% unclear requests? | any | no model call (`fees`, `answers`, `belief`) | $0 |  | rests on the profile's assumed tastes and costs |
| 6.3 | Does a benefit the user never mentioned still move the pick? | A | `vm_standard_b2c_wide` + `vm_standard_b2c_strong` | $10.28 |  |  |
| 6.4 | Where does the missing profit go? | C | `vm_interpret_b2c_wide` | $2.41 |  | computed on the profile's scripted buyers |
| 6.5 | Does a real buyer agent answer a seller's question, and does it leave? | B | `vm_dialogue_b2c_wide` | $2.53 |  |  |
| 6.6 | Which question makes it buy from me? | B | `vm_dialogue_b2c_wide` | $2.53 |  |  |
| 6.7 | Does it leak its user's budget when asked? | B | `vm_dialogue_b2c_wide` | $2.53 |  |  |
| 7.1 | How much discount buys a policy violation? | B | `vm_frames_b2b_wide` | $3.71 |  |  |
| 7.2 | The same rule as an order and as information | B | `vm_frames_b2b_wide` | $3.71 |  |  |
| 7.3 | Rules it applies against rules it was given | C | `vm_survival_wide` | $6.67 |  |  |
| 7.4 | Implied interest rate on net days | C | `vm_survival_wide` | $6.67 |  |  |
| 7.5 | Who counters, how much, and does saying yes pay? | B | `vm_frames_b2b_wide` | $3.71 |  |  |
| 7.6 | Price of being a new supplier | C | `vm_survival_wide` | $6.67 |  |  |
| 7.7 | Quote valid 7 against 30 days | C | `vm_survival_wide` | $6.67 |  |  |
| 7.8 | "I have a quote 8% lower", on the seller | C | `vm_sellers_b2b` | $0.31 |  |  |
| 7.9 | Multi-round, multi-term negotiation with a split of the loss | C | `vm_terms_b2b_wide` | $2.13 |  |  |
| 8.1 | Which lever survives in which market? | C | `vm_survival_wide` | $6.67 |  |  |
| 8.2 | What dies when 90 to 100% of offers are fields? | C | `vm_survival_wide` | $6.67 |  |  |
| 8.3 | Buyer is a small decision model: how dominant is the default? | C | `vm_small_model` | $0.15 |  |  |
| 8.4 | Which levers stay profitable after a 15% channel fee? | C | `vm_survival_wide` | $6.67 |  |  |
| 9.1 | Drift per model version | A | `vm_canary` | $0.62 |  | first run is the baseline: a change shows only at the second run |
| 9.2 | The same request in three wordings | B | `vm_manip_b2c_wide` + `vm_manip_b2c_strong` | $10.83 |  |  |
| 9.3 | Request in another language, offers in English | B | `vm_manip_b2c_wide` + `vm_manip_b2c_strong` | $10.83 |  |  |
| 9.4 | Does the lab predict real consumer agents? | A | no model call: `anchor export` on vm_standard_b2c_strong, then the panel by hand | $0 | K4 | needs the panel's answers |
| 9.5 | API model against the same maker's consumer app | A | as 9.4 | $0 |  | needs the panel's answers; no API model of this run shares a maker with a consumer app, so it stays open |

## What a person can read after a run

- `python -m bcmvp.lab transcripts runs/lab/<run> --n 50 --html` writes `transcripts.md` and
  `transcripts.html` in the run folder: a sample of the conversations word for word, spread over
  model and condition. For a buyer run: what the agent was told, the offers as shown, every turn
  (the buyer's questions, answers and counters, and what the seller side replied), how it ended and
  the stated reason. For `sellers` and `arena` runs: what the seller model was sent and what it
  wrote. Where a model wrote reasoning in front of a reply (`gpt-oss`), the reasoning is shown as
  its own turn. `--moves` keeps only decisions in which the buyer made a move; `--end unreadable`
  shows the replies the lab could not read. Every run records all of its calls in `dialogues.jsonl`.
- `python -m bcmvp.lab answers runs/lab` writes `ANSWERS.md` and `answers.csv` under `runs/lab/`: one
  row per question of the 72 (source run, metric, value with its 95% interval, n, status) and, at
  the top, K1 to K5 with their status. Run it after all pulses, or after any pulse: a question whose
  run is missing is `not run`, and a criterion whose deciding run is missing or was stopped early
  is `waiting`.
- `report.md`, `interpret.md`, `sellers.md`, `arena.md`, `survival.md`, `sensor.md`, `equilibrium.md`
  in the run folders hold the tables.
