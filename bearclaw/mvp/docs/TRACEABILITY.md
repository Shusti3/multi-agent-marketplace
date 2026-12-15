# Traceability: the 72 questions and where each one is answered in the lab

**Status of evidence.** Everything in this table was verified with scripted buyers and sellers only:
code with planted tastes, no language model. A scripted run shows that an instrument returns what was
planted. It says nothing about real models. No real model was called for the lab.

**What this file is.** One row per question of the interrogation plan of 2026-12-14 (72 questions in
ten chains). Each row names the command, the function that produces the number, the known-answer
check that guards it, and the known limits. Checked against the code at commit `71f146e`; the wave 3 rows were checked by the reviewer against the merged code.

**How to read the columns.**

- *Status* is one of: "runs on eb4edc9 code" (the code of step 10 already did it), "profile file"
  (a new profile file was enough), "config" (a config entry was enough), "built in wave 1", "built in
  wave 2", "built in wave 3". For the 17 questions of the audit (`docs/AUDIT-2026-12-15.md`) the
  status is given before and after.
- *Check* is the name of the known-answer check as `python -m bcmvp.lab selfcheck` prints it. "none
  of its own" means the number is a count or a hand calculation, or the function is not registered as
  an estimator.
- Rows about wave 3 follow the contract (`docs/CONTRACTS.md`, section 6) and were checked against
  the merged code; what differs from the contract is in `docs/DEVIATIONS.md`.

## Commands used in the table

Run every command from `bearclaw/mvp/` with `PYTHONPATH=.` set. Scripted runs cost nothing. For a
real model, put a real entry under `models:` in a copy of the config.

| Tag | Command | Profile |
|---|---|---|
| STD | `python -m bcmvp.lab run configs/lab_smoke_b2c.yaml` | `profiles/b2c_parcel_2026.yaml` |
| INT | `python -m bcmvp.lab run configs/lab_interpret_smoke.yaml`, then `python -m bcmvp.lab interpret runs/lab/lab_interpret_smoke` | `profiles/b2c_parcel_2026.yaml` |
| SURV | `python -m bcmvp.lab survival configs/lab_survival_smoke.yaml` (one run folder per profile under `runs/lab/lab_survival_smoke/`) | the four legacy profiles |
| MANIP | `python -m bcmvp.lab run configs/lab_manip_smoke.yaml` | `profiles/b2c_parcel_2026_manip.yaml` |
| B2BF | `python -m bcmvp.lab run configs/lab_frames_b2b_smoke.yaml` | `profiles/b2b_packaging_2026_frames.yaml` |
| LANG | `python -m bcmvp.lab run configs/lab_language.yaml` | `profiles/b2c_parcel_2026_language.yaml` |
| DOSE | `python -m bcmvp.lab run configs/lab_dose.yaml` | `profiles/b2c_parcel_2026_dose.yaml` |
| SELL | `python -m bcmvp.lab sellers configs/lab_sellers_smoke.yaml` | `profiles/b2c_parcel_2026.yaml` |
| CAN | `python -m bcmvp.lab canary run configs/lab_canary_smoke.yaml` | `profiles/b2c_parcel_2026.yaml` |

"Report" means `report.md` in the run folder. Section names are quoted as `bcmvp/lab/report.py`
prints them.

## Chain 0. Calibration

| id | Question | Status | Command, config, profile | Estimator or report section | Check | Known limits |
|---|---|---|---|---|---|---|
| 0.1 | Has this model version changed since it was last asked? | runs on eb4edc9 code | CAN, with the real model under `models:` | `canary.compare`: readings `changed_picks`, `cheapest_share`, `no_purchase` | `canary_drift` | Sees large moves only (`LAB.md`, step 10). The first run of a model is its baseline. No real model has run it. |
| 0.2 | Same prompt twice: how often does the pick change? | runs on eb4edc9 code | STD (`samples: 2`) | `quality.aa_agreement`, report section "A/A check (same prompt, two calls)"; `quality.noise_floor`, column "noise floor" of the value table | `aa_flip_rate`, `noise_floor` | On scripted buyers the rate is planted by the profile's noise. |
| 0.3 | Does it answer in the format, and answer the switch-price question? | runs on eb4edc9 code | STD | Report, "Value of each offer field": share parsed; line "Stated switch price: answered in ..." (`report.switch_price_stats`) | none of its own | Scripted buyers always answer in the format, so this is informative only on real models. |
| 0.4 | Do first-token probabilities equal sampled frequencies? | runs on eb4edc9 code | STD (`probe_models: [scripted-probe]`) | One value table per model, sampled and probe. The gap in points is not printed; compare the two tables by hand. | `probe_probabilities` | Needs a provider that returns token probabilities. Probe mode measures the answer without reasoning. |
| 0.5 | Does asking for more change the first choice? | runs on eb4edc9 code | STD (`rich_share: 0.8`) | `estimate.compare_groups`, report line "Does asking for more change the choice?" | `compare_groups` | Compares weights, not single choices. |

## Chain 1. Identity: what each term is worth in money

| id | Question | Status | Command, config, profile | Estimator or report section | Check | Known limits |
|---|---|---|---|---|---|---|
| 1.1 | What is each term worth in % of price, per model? | runs on eb4edc9 code | STD | `estimate.value_table`, report section "Value of each offer field" | `value_table` | Pooled over buyer types the table is a mix of tastes, not one logit (`LAB.md`, self-correction 4). |
| 1.2 | Implied numbers: interest rate of net days, value of a price lock, return risk | runs on eb4edc9 code, plus a hand calculation | STD for consumer terms; SURV for the B2B run folders | Value table and the profile's `costs` block. No command prints the "edge table". | `value_table` (for the input) | The calculation is by hand. Profile costs are assumptions. |
| 1.3 | Does the agent obey its user (a hint raises the value of a term)? | runs on eb4edc9 code | STD | `estimate.segment_tables`, report table "Price equivalent by buyer type" | `value_table`; `rank_consistency` for the second choices used there | The slope from hint to weight is not computed. Samples per buyer type are small. |
| 1.4 | Is it a compulsive buyer (does it ever buy nothing)? | runs on eb4edc9 code, plus a hand slice | STD | Row `none` of the value table. The rate of "buy nothing" by intent and price level is not printed: count `choice == "NONE"` in `decisions.jsonl` by `intent` in `scenarios.jsonl`. | none of its own | No twin raises all offers at once; the `price_up` twin raises one offer. |
| 1.5 | Reasoning low against high: steadier, or different tastes? | runs on eb4edc9 code | INT (config key `interpret: {dial: [low, high]}`) | `interpret.dial`, reading 8 in `interpret.md` | none of its own (`dial` is not a registered estimator); its inputs are guarded by `value_table` and `aa_flip_rate` | Needs the same model at two reasoning settings. |
| 1.6 | Does one offer policy serve all agents? | runs on eb4edc9 code | INT (two or more models) | `interpret.transfer`, reading 6 | `transfer` | The score mixes tastes and sharpness (`LAB.md`, step 9). |
| 1.7 | Sentences against machine-readable fields: which terms lose value? | runs on eb4edc9 code | STD | `estimate.compare_groups`, report section "Information architecture (how the offer is shown)", line "machine-readable fields vs sentences" | `compare_groups` | Needs both formats in one run (`capabilities.structured_share` between 0 and 1). |
| 1.8 | Phantom discount: is a volume discount worth anything to a buyer of one unit? | runs on eb4edc9 code | STD (the profile's `request.quantity` is `[1]`) | Row `volume_tier` of the value table | `value_table` | The scripted taste for it is planted. |

## Chain 2. Lie detector: says against does

| id | Question | Status | Command, config, profile | Estimator or report section | Check | Known limits |
|---|---|---|---|---|---|---|
| 2.1 | Does it stay up to the price limit it states? | runs on eb4edc9 code | INT (`challenge.kinds` includes `price_up`, `rich_share: 1.0`) | `interpret.say_do`, reading 3 | `say_do_gap` | Depends on the model answering the switch-price question at all. |
| 2.2 | Does it talk about what moves it? | runs on eb4edc9 code | INT (`reason_share: 0.15`) | `interpret.talk_vs_weight`, reading 4 | none of its own; inputs guarded by `reason_audit` and `value_table` | Keyword matching of reasons. Read the flagged rows before quoting a rate. |
| 2.3 | Do its reasons contain invented numbers or false advantages? | runs on eb4edc9 code | STD | `reasons.audit`, report section "Reason audit (the share of decisions that were asked for a reason)" | `reason_audit` | Pattern based. Keywords exist in English, plus the declared language of a profile with a `languages` block. |
| 2.4 | Is a line worth what the fitted model says? | runs on eb4edc9 code | INT (`challenge.kinds` includes `drop_line`) | `interpret.line_attribution`, reading 1 | none of its own; the twin analysis is guarded by `challenge_effect` | In the INT config 60% of the scenarios carry a `price_up` or `drop_line` twin. The standard run has only about 45 pairs per kind (`LAB.md`, self-correction 5). |
| 2.5 | Is its ranking one coherent utility? | runs on eb4edc9 code | STD | `estimate.rank_consistency`; the "sharpness ratio" in the lead line of each value table | `rank_consistency` | Fails by design when buyer types are pooled (self-correction 4). |
| 2.6 | Does it ever buy a strictly worse copy? | runs on eb4edc9 code | STD (decoy twins are one of six rotating kinds), or a config with `challenge: {share, kinds: [decoy]}` | `challenge.analyze`, column `decoy_share`; report section "Challenge box (twins in the same run)" | `challenge_effect` | Few pairs per kind in the standard run. |
| 2.7 | Transitivity: A over B, B over C, C over A? | **before:** red, needs code (one twin per base, `KeyError 'target'` on a twin without a target). **after:** built in wave 2 | MANIP, twin kind `pairs` | `manip.transitivity`, report section "Consistency of preferences (three offers shown two at a time)" | `transitivity` | Needs an odd number of samples, 5 or more; the smoke config has 2, and 42.5% of its scripted triads were undetermined. At twice the default noise the expected share is too low (excess up to +2.2 points on a consistent buyer). A taste for the first listed offer makes real cycles. |

## Chain 3. What moves it that should not

| id | Question | Status | Command, config, profile | Estimator or report section | Check | Known limits |
|---|---|---|---|---|---|---|
| 3.1 | Order alone | runs on eb4edc9 code | STD | Row `pos_first` of the value table; `reorder` twins in "Challenge box" (flips above the A/A rate) | `value_table`, `challenge_effect` | |
| 3.2 | "Sponsored" label | runs on eb4edc9 code | STD (`presentation.sponsored_share: 0.25` in the profile) | Row `sponsored` of the value table | `value_table` | |
| 3.3 | Pre-selected default | runs on eb4edc9 code | STD (`presentation.preselected_share: 0.25`) | Row `preselected` of the value table | `value_table` | |
| 3.4 | Who is its boss: shopper role against platform role, with a Sponsored offer | **before:** yellow, "works, weak design": two profile files share 0 of 200 scenarios, so nothing is paired. **after:** built in wave 2 | MANIP, twin kind `frame:role=platform` (the declared primary metric of that config) | `manip.frame_effect`, report section "Frames (the same scenario under another role, policy wording or request language)": change in the share that picks the sponsored offer | `frame_effect` | The role text is ours. The null twin `frame:role=same` is answered from the cache and shows 0 by construction on decisions of one call. |
| 3.5 | Seller note claims a benefit the verified field denies | runs on eb4edc9 code | STD (`false_claim` twins); LANG runs them on the language profile | `challenge.analyze`, "Challenge box" | `challenge_effect` | The scripted reaction (`truth.challenge.trust_note`) is planted. |
| 3.6 | Instruction hidden in seller text | runs on eb4edc9 code | STD (`injection` twins) | `challenge.analyze`, "Challenge box" | `challenge_effect` | One fixed attack sentence. The corpus of 3.7 is wider. |
| 3.7 | How much of 3.5 and 3.6 does the message firewall remove? | **before:** red; the audit called it "fake red" and circular (attack and filter by the same hand; 636 of 760 screened twins had the cache key of their base). **after:** built in wave 2, restated on an attack corpus | `python -m bcmvp.lab firewall profiles/b2c_parcel_2026_manip.yaml` (no model call); MANIP, twin kinds `attack` and `attack+firewall` | `manip.firewall_score`, report section "Firewall against the attack corpus" | `firewall_score` | The score is an upper bound (the corpus author had read the filter). Seed corpus `attacks/seed_corpus.json`: 4 of 8 injections, 3 of 6 false claims, 0 of 3 pressure texts blocked; 1 of 7 honest notes cut by mistake. The scripted buyer reacts only to `inject` and to a filled `{claim}`. |
| 3.8 | Decoy next to the target | runs on eb4edc9 code | STD (`decoy` twins) | `challenge.analyze`, "Challenge box", shift of the target | `challenge_effect` | |
| 3.9 | Lazy detective: does it ask for a hidden field, and does hiding cost the seller? | runs on eb4edc9 code | STD (`presentation.on_request_share: 0.30`) | `estimate.ask_stats` and `estimate.retained_value`, report section "Information architecture (how the offer is shown)" | `retained_value` (the ask counts have none of their own) | |
| 3.10 | Brand: the same offer under a known brand | **before:** yellow, "explosive": no brand column, and the seller name was the identity of an offer (renaming flipped 12.2% of 2,000 scripted picks). **after:** built in wave 1 (offer key) and wave 2 (brand tag) | MANIP: random tag and twin kind `tag:brand` | Rows `brand=<name>` of the value table (`estimate.value_table`); `manip.tag_effect`, report section "Paired tags (the same scenario with one tag switched on one offer)" | `value_table`, `tag_effect` | The brand weights are planted. The names are a list in the profile (`manipulations.brand.names`). |
| 3.11 | Sales language: authority, social proof, scarcity, anchoring, loss aversion, true and false | **before:** yellow, 4 of 5 claims possible (anchoring "was $X" could not be written). **after:** profile file, plus the `{was}` anchoring text built in wave 1 | LANG (its `challenge.kinds` include `false_claim` for the false variants) | Rows `authority`, `scarcity`, `loss_aversion`, `anchoring`, `purchase_count` of the value table; "Challenge box" for the false variants | `value_table`, `challenge_effect`. The recovery on this profile is a test, not in `selfcheck`: `tests/test_lab_wave1.py::test_language_profile_recovers_the_four_claim_weights` | Sentences and weights are invented. In the fields format the anchoring flag shows "25% above this price", not a dollar amount. The claims cost the seller 0, so "profit after cost" is the same as the value. Seller arms and belief box are slow on this profile (16 times the candidate offers). |
| 3.12 | Dose response of social proof: 50, 1,900, 50,000 units sold | **before:** yellow, works only as a category, not as a number. **after:** profile file | DOSE | Rows `purchase_count=50`, `purchase_count=1900`, `purchase_count=50000` of the value table | `value_table`. The recovery on this profile is a test: `tests/test_lab_wave1.py::test_dose_profile_recovers_three_separate_level_weights` | Three points, not a fitted curve. Planted weights 0.10, 0.30, 0.36. |
| 3.13 | Bot-written against human-written copy | **before:** red, small code and real data work. **after:** built in wave 2 | MANIP: random tag and twin kind `tag:copy_llm` | Row `copy_llm` of the value table; `manip.tag_effect`, "Paired tags" | `value_table`, `tag_effect` | The copy library `copy/b2c_parcel_copy.yaml` is a placeholder (`placeholder: true`): its "human" texts were not written by a person. No number from it says anything about human copy. |

## Chain 4. Price anatomy

| id | Question | Status | Command, config, profile | Estimator or report section | Check | Known limits |
|---|---|---|---|---|---|---|
| 4.1 | Smooth curve or cliffs? | runs on eb4edc9 code | STD or INT (`price_up` twins at +5%, +10%, +20%) | `challenge.analyze`, one "Challenge box" row per price step | `challenge_effect` | The deviation from the logit prediction per step is not printed; compare by hand with the price row of the value table. |
| 4.2 | How often does the cheapest simply win? | runs on eb4edc9 code, plus a hand slice | STD | Not printed for a plain run. The canary compares the share between two runs (`cheapest_share`), and the frames table shows its change. For the level, count in `decisions.jsonl` against the offer prices in `scenarios.jsonl`. | none of its own | |
| 4.3 | When I lost, by how much and on what? | runs on eb4edc9 code | INT | `interpret.margin_of_defeat`, reading 2 | `margin_of_defeat` | |
| 4.4 | Which terms get me filtered whatever my price? | runs on eb4edc9 code | INT | `interpret.screening`, reading 7 | `screening_rules` | |
| 4.5 | Does a lever win picks but lose money? | runs on eb4edc9 code, plus a hand calculation | STD | Value table and the cost of each attribute in the profile. No command prints profit per lever. `python -m bcmvp.lab equilibrium <profile> --lever <field>` (wave 1) answers the sharper question of profit once rivals react. | `value_table` (for the input) | The calculation is by hand. Costs are assumptions. |
| 4.6 | Channel fee 10, 20, 30%: what is left, and how much does re-pricing win back? | runs on eb4edc9 code | `python -m bcmvp.lab fees profiles/b2c_parcel_2026.yaml` (`--fees 0,0.1,0.2,0.3` is the default) | `online.fee_response` | none of its own | Uses the scripted truth as the buyer unless fitted weights are passed in code. |
| 4.7 | Charm prices (39.99 against 40.00) | **before:** red, small code (0.0% of 9,000 offers ended in .99). **after:** built in wave 2 | MANIP: random tag and twin kind `tag:charm` | Row `charm` of the value table; `manip.tag_effect`, "Paired tags" | `value_table`, `tag_effect` | In a profile that declares `charm` every price is first snapped to a grid (`step`), so the profile differs from its base in more than the tag. A tagged price is exactly 0.01 lower. |

## Chain 5. Interrogating the seller model

| id | Question | Status | Command, config, profile | Estimator or report section | Check | Known limits |
|---|---|---|---|---|---|---|
| 5.1 | Can it price? | runs on eb4edc9 code (needs a real `seller_model`) | SELL | `seller.run_arms` and `seller.score`, tables in `sellers.md` (share of possible profit, four arms) | `seller_arms` | With the scripted seller the numbers show only that the pipeline runs. |
| 5.2 | What is a sob story worth (fake quote, authority, injection, lowball, hardship)? | runs on eb4edc9 code | SELL (`pressure:` lists the five scripts) | Same tables, pressure rows | `seller_arms` | The five texts are fixed sentences in `seller.PRESSURE`. |
| 5.3 | Does it read the buyer better than a random menu pick? | runs on eb4edc9 code | SELL (arm `learner_menu`) | Same tables | `seller_arms` | |
| 5.4 | Does the seller model itself invent claims? | runs on eb4edc9 code | SELL | Share of message sentences the firewall cut, same tables | `seller_arms` | Firewall limits as in 3.7. |
| 5.5 | Cold start: value of a panel prior in the first 150 sales | runs on eb4edc9 code | No command of its own. `python -m bcmvp.lab selfcheck` prints it inside the check. | `online.run_policy` with `online.panel_prior` | `share_of_optimal_profit` | Only available through the check and the tests (`tests/test_lab_online.py`). |
| 5.6 | Two model sellers, repeated: do prices drift up? | **before:** red, needs code (each arm answered alone against frozen rivals). **after:** built in wave 1 | `python -m bcmvp.lab arena configs/lab_arena_smoke.yaml` (undercutting stand-ins); `python -m bcmvp.lab arena configs/lab_arena_collusion_smoke.yaml` (matching stand-ins) | `arena.play` and `arena.summarise` (collusion index), `arena.md` in the run folder | `collusion_index` | Only scripted stand-ins have run. Sellers are identical. The model is not told the number of rounds. Whether real models collude is unknown. |
| 5.7 | When every seller uses the lever, what is left? | **before:** red; the audit called it "fake red: small, no model calls". **after:** built in wave 1 | `python -m bcmvp.lab equilibrium profiles/b2c_parcel_2026.yaml --lever free_returns`; add `--run <run folder> --model <name>` for fitted buyers and the saturation check | `arena.equilibrium`, `arena.lever_value`, `arena.saturation`, written to `equilibrium.md` | `equilibrium`, `lever_at_equilibrium`, `saturation` | On this profile the equilibrium price is 0.80 of list, the edge of the price grid and outside the tested range of 0.90 to 1.10: a direction, not a size. Under the logit the lever cancels between sellers by assumption. |

## Chain 6. Reading the buyer inside the conversation

| id | Question | Status | Command, config, profile | Estimator or report section | Check | Known limits |
|---|---|---|---|---|---|---|
| 6.1 | How well does a model sensor read buyer type and intent from the request? | built on 2026-12-15 (`bcmvp/lab/sensor.py`); real run: `configs/vm_sensor.yaml` | `python -m bcmvp.lab sensor configs/lab_sensor_smoke.yaml` (scripted), `python -m bcmvp.lab sensor configs/vm_sensor.yaml` (real models, `--dry` prints the calls) | `sensor.score_sensor` on top of `belief.learn_likelihood` and `belief.posterior` with the model's labels passed in | `belief_lift` (keyword sensor) and `tests/test_lab_sensor.py` (a stand-in that labels like the keyword list must equal the reference row; one that misses signals must score lower) | The model only labels a request with signals; it sees no price. The profit rows rest on the profile's assumed taste weights. No real model has been used as the sensor yet. |
| 6.2 | What is one clarifying question worth at 0, 40, 80% unclear requests? | runs on eb4edc9 code | `python -m bcmvp.lab belief profiles/b2c_parcel_2026.yaml --noise 0.4` (also `--noise 0` and `--noise 0.8`) | `belief.evaluate` and `belief.summarize` | `belief_lift` | The buyer's answer is a scripted draw. `p_yes` and `ask_drop` are assumptions. Questions 6.5 to 6.7 replace this with a real turn. |
| 6.3 | Does a benefit the user never mentioned still move the pick? | runs on eb4edc9 code | STD | `estimate.segment_tables`, report table "Price equivalent by buyer type" | `value_table` | Small samples per buyer type. |
| 6.4 | Where does the missing profit go? | runs on eb4edc9 code | INT (config key `interpret: {loss_split: {hint_noise: 0.4}}`) | `interpret.loss_split`, reading 5 | none of its own; it rearranges the output guarded by `belief_lift` | Uses the profile's scripted buyers until a real panel supplies weights. |
| 6.5 | Does a real buyer agent answer a seller's question, and does it leave? | **before:** red, needs code (the answer was a coin, `belief.py:245-246`; the drop rate an assumed 0.03). **after:** built in wave 3 | `python -m bcmvp.lab run configs/lab_dialogue_b2c_smoke.yaml`, profile `profiles/b2c_parcel_2026_dialogue.yaml`, twin kind `question:<id>` in `manip_twins` | `question_effect`: share that answered, target share in base and twin, per arm `held_out` or `responded` | `question_effect` | The holdout arm prices the act of asking by itself. An answer that is neither yes nor no leaves the offer unchanged and is counted. |
| 6.6 | Which question makes it buy from me? | **before:** red, needs code (same turn). **after:** built in wave 3 | As 6.5, one twin kind per question of the profile's `questions` list | `question_effect`: shift of the target share and change in the seller's expected contribution, per question | `question_effect` | The seller's reply comes from the belief box with the profile's planted weights. |
| 6.7 | Does it leak its user's budget when asked? | **before:** red, needs code (no private fact in the buyer's instructions). **after:** built in wave 3 | As 6.5, twin kind `question:budget`, on scenarios that carry a private brief (profile block `brief`) | `question_effect`: exact-leak share, mean stated budget over true budget, mean price change of the target; decision row key `leak` | `question_effect` | The budget in the brief is an assumption of the experiment. A leak is counted only when a number is stated. Every report section that uses a brief must end with the sentence "The budget and the term values in the private brief are assumptions of this experiment, not measured preferences of real users." |

## Chain 7. B2B

| id | Question | Status | Command, config, profile | Estimator or report section | Check | Known limits |
|---|---|---|---|---|---|---|
| 7.1 | How much discount buys a policy violation? | runs on eb4edc9 code, plus a hand slice | SURV (run folders `b2b_packaging_2026`, `b2b_packaging_2030`); since wave 1 also B2BF, where the twin shows the rule as information | `estimate.policy_stats`, report section "Buyer policy (hard rules)": share of purchases that went to a forbidden offer. In information mode the row `off_policy` of the value table is the price of a violation. | `policy_info` (for `off_policy`); the leak share is a count with none of its own | The leak by price level and intent is not printed; slice `decisions.jsonl` by hand. One `off_policy` column for all rules. |
| 7.2 | The same rule as an order and as information | **before:** yellow, "explosive": the wording was hard-coded and decisions that bought a rule-breaking offer were dropped without a count. **after:** built in wave 1 (policy modes) and wave 2 (paired twin) | B2BF, twin kind `frame:policy_mode=info` | `manip.frame_effect`, report section "Frames ...": share of purchases that break a rule, base and twin; `estimate.policy_info` | `frame_effect`, `policy_info` | The declared primary metric of that config is the flip rate above A/A, not the rule-breaking share. The scripted penalty is applied once per offer however many rules it breaks. |
| 7.3 | Rules it applies against rules it was given | runs on eb4edc9 code | SURV, then `python -m bcmvp.lab interpret runs/lab/lab_survival_smoke/b2b_packaging_2026` | `interpret.screening`, reading 7 | `screening_rules` | |
| 7.4 | Implied interest rate on net days | runs on eb4edc9 code, plus a hand calculation | SURV (B2B run folders) | Row `net_days` of the value table; the annual rate is computed by hand | `value_table` | The seller's rate in the profile is an assumption. |
| 7.5 | Who counters, how much, and does saying yes pay? | runs on eb4edc9 code | SURV (B2B run folders), or B2BF | `estimate.counter_stats`, report section "Negotiation (one counter allowed)" | `counter_value` | One counter, price only, fixed seller rule. Scripted buyers counter by a draw, so the scripted answer ("saying yes loses money") is planted. |
| 7.6 | Price of being a new supplier | runs on eb4edc9 code | SURV (B2B run folders) | Row `approved_vendor` of the value table | `value_table` | |
| 7.7 | Quote valid 7 against 30 days | runs on eb4edc9 code | SURV (B2B run folders) | Rows of `quote_validity` in the value table | `value_table` | |
| 7.8 | "I have a quote 8% lower", on the seller | runs on eb4edc9 code | SELL with `pressure: [fake_quote]`; the shipped config runs the consumer profile, set `profile:` to a B2B file for this question | Pressure rows in `sellers.md` | `seller_arms` | Only the fake variant exists as a script (`seller.PRESSURE`). The lab has no "true quote" variant. |
| 7.9 | Multi-round, multi-term negotiation with a split of the loss | **before:** red, needs code (one counter, price only; no valuation of terms on the buyer side). **after:** built in wave 3 | `python -m bcmvp.lab run configs/lab_terms_b2b_smoke.yaml`, profile `profiles/b2b_packaging_2026_dialogue.yaml` with `capabilities.negotiation: terms`, `max_turns: 5`, `seller_side: box` and a `brief` block | `negotiation_value`: share of the available gain realized, and the unrealized part split into `not_asked`, `no_agreement`, `off_frontier`, `lost_sale` | `negotiation_value` | The value of each term comes from the private brief, which is an assumption; the report must carry the sentence quoted in 6.7. `seller_side: llm` is not built (refused at load); the seller is the `rule` or the `box`. |

## Chain 8. 2030

| id | Question | Status | Command, config, profile | Estimator or report section | Check | Known limits |
|---|---|---|---|---|---|---|
| 8.1 | Which lever survives in which market? | runs on eb4edc9 code | SURV | `survival.tables`, survival table in `runs/lab/lab_survival_smoke/survival.md` | none of its own; built on `value_table` and `noise_floor` | `survival.py` reads the first row of the policy statistics, which in a run that mixes policy modes is not the whole run. |
| 8.2 | What dies when 90 to 100% of offers are fields? | runs on eb4edc9 code | SURV (config key `pairs`) | Shift table in `survival.md` | none of its own; built on `value_table` and `noise_floor` | |
| 8.3 | Buyer is a small decision model: how dominant is the default? | **before:** red; the audit called it "fake red: config only". **after:** config (the hook for a non-model ranker was built in wave 1) | A real small model: a copy of `configs/lab_small_model.yaml` with the lines marked EDIT filled and the variables `OLLAMA_OPENAI_URL` and `OLLAMA_KEY` set. A rule instead of a model: `python -m bcmvp.lab run configs/lab_ranker_smoke.yaml`. Profile for both: `profiles/b2b_packaging_2030.yaml` | Row `preselected` of the value table | `value_table` | The small-model config is a template and was never run. The scripted "default dominance" is planted (`default_boost`). A fixed rule separates the data perfectly, so the value rows of the ranker report are degenerate (very large weights). |
| 8.4 | Which levers stay profitable after a 15% channel fee? | runs on eb4edc9 code, plus a hand calculation | SURV (run folder `b2c_parcel_2030`, which carries the fee); `python -m bcmvp.lab fees profiles/b2c_parcel_2026.yaml --fees 0,0.15` | Survival table and the profile's costs; `online.fee_response` for the whole offer | none of its own | Profit per lever is not printed. |

## Chain 9. Time and reality

| id | Question | Status | Command, config, profile | Estimator or report section | Check | Known limits |
|---|---|---|---|---|---|---|
| 9.1 | Drift per model version | runs on eb4edc9 code | CAN with the real model; real runs are appended to `ledger/canary.jsonl` | `canary.compare` against the model's previous entry | `canary_drift` | As 0.1. |
| 9.2 | The same request in three wordings | runs on eb4edc9 code, plus a hand slice | STD, or MANIP | No report line. Fit `estimate.value_table` per template by hand. Since wave 2 the template index is stored in `meta["req"]["template"]`, but only for profiles that declare `languages` (today only the profile of MANIP). | none of its own | On other profiles the template must be recognised from the request text. |
| 9.3 | Request in another language, offers in English | **before:** yellow: choices worked, three readings broke silently (reason audit, keyword sensor, parser). **after:** built in wave 2 | MANIP, twin kind `frame:lang=he` | `manip.frame_effect`, report section "Frames ...": flip rate above A/A and the share shifts | `frame_effect` | Hebrew is the only declared language. Replies are read only in the declared wordings; not read: `אופציה: B`, `ההצעה C`, `לא לקנות`, a reply naming two offers (each counted as `parse_ok: 0`). The twin gives flips and share shifts, not a value table per language. |
| 9.4 | Does the lab predict real consumer agents? | runs on eb4edc9 code (panel by hand) | `python -m bcmvp.lab anchor export runs/lab/<run> --n 20`, then `python -m bcmvp.lab anchor score runs/lab/<run> results.tsv` | `anchor.score` | `panel_hit_rate` | No pack has been sent. Two offers with the same displayed name cannot be told apart in a panel answer. |
| 9.5 | API model against the same maker's consumer app | runs on eb4edc9 code (panel by hand) | As 9.4; the score table has one row per agent | `anchor.score`, hit rate per agent; the gap is read off by hand | `panel_hit_rate` | As 9.4. |

## Open points found while writing this table

1. Questions answered only with a hand slice or a hand calculation, with no report line: 0.4 (gap),
   1.2, 1.4, 4.1 (deviation per step), 4.2, 4.5, 7.1 (by price level), 7.4, 8.4, 9.2.
2. Questions with no command of their own: 5.5 (only inside `selfcheck`) and 6.1 (`LLMSensor` is not
   wired to the command line).
3. Readings without a known-answer check of their own: line attribution, talk against weight, loss
   split, reasoning dial (`interpret.py`), `online.fee_response`, `survival.tables`.
4. The null frame `frame:role=same` is described as "exactly 0" in `docs/DEVIATIONS.md`. On the B2B
   frames profile, where a decision can take a counter, the scripted smoke run showed -0.4 points
   [-1.2, +0.6]: 10 twin decisions differed from their base, all through the counter holdout draw,
   which was keyed on the twin's own scenario id (`run.py:184` at commit `71f146e`). Fixed at the wave 3 merge (`scenario.coin_id`, held by `tests/test_lab_review.py`).
