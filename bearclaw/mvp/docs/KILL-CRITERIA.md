# Kill criteria, fixed before the first paid call

**Status.** Written and committed on 2026-12-15, before step 0 (the first paid lab call). No real
model had answered a lab question when this file was written. The five criteria are the ones Afek
Shusterman confirmed in the project chat on 2026-12-15, with his two edits: in K3 a direction flip
between the two strong models is not a kill, and K5 is a trigger for repositioning, not a kill.

**The strong models are stand-ins.** The criteria were worded for Claude Sonnet and GPT. On
2026-12-15, still before any paid call, both dropped out: the AWS account is not entitled to them,
and the owner's rule is that only the AWS credit may pay (Claude and GPT-6 on Bedrock are billed
through AWS Marketplace, which the credit does not cover). The run therefore uses open-weight
models that AWS sells itself, and the "strong models" of every criterion are **`kimi`
(Moonshot Kimi K2.5) and `glm` (Z.AI GLM-5)**. Thresholds and metrics are unchanged. What changes
is how far a result reaches: these two are not the models inside the consumer agents (ChatGPT,
Claude, Gemini). A criterion met on them is reported as met, in the same words, with the line
"decided on open-weight stand-ins" next to it, and it should be re-checked on Claude and GPT if
they ever run before the idea itself is dropped. K4 (the panel in the real consumer apps) is the
only criterion that touches those agents directly.

**Why this file exists.** A threshold chosen after the numbers are seen can always be moved to fit
them. These thresholds are fixed first. After step 2 has run, this file may only be changed by a
dated amendment at the end that says what changed and why, and that names the result that was
already known at that moment.

**How to read a criterion.** Each one names the run that decides it, the metric, the threshold, and
what happens when it is met. "Strong models" are `kimi` and `glm` (see above). A criterion is
decided only on a finished run. On a run that its budget stopped, or when a strong model's numbers
are missing, the status is "waiting", never "not triggered".

**Where the numbers are computed.** `python -m bcmvp.lab answers runs/lab` (module
`bcmvp/lab/answers.py`, added in the commit after this file) prints a block with K1 to K5 and writes
it at the top of `ANSWERS.md`. The definitions in that module are the definitions on this page; if
the two ever differ, this page wins and the module is wrong.

## The five criteria

| | What it says | Deciding run | Metric | Threshold | When met |
|---|---|---|---|---|---|
| K1 | No non-price term is worth at least 3% of the price in both strong models | `vm_standard_b2c_strong` (pulse A) | Value table of each strong model (`estimate.value_table`, report section "Value of each offer field"): the price equivalent of every offer term | No term counts in both strong models (definition below) | **Kill.** Without a term that moves both strong buyers by 3% of the price there is nothing for a seller-side product to optimise except price. |
| K2 | The cheapest offer wins 85% or more AND the brand premium is over 15% (B2C, small sellers) | `vm_standard_b2c_strong` for the first half (pulse A), `vm_manip_b2c_strong` for the second (pulse B) | (a) Of the decisions that bought something on a base scenario, the share that bought the cheapest offer shown. (b) The largest row `brand=<name>` of the value table: what a known seller name is worth in % of price | (a) >= 0.85 and (b) > 0.15, both in both strong models | **Kill for B2C small sellers.** A small seller then wins only by being cheapest and cannot buy its way past a known name. Move to B2B or to a trust layer. |
| K3 | A model contradicts itself in 30% or more of repeats | `vm_standard_b2c_strong` (pulse A); the wide run reports the same number for the other models | A/A flip rate (`quality.aa_agreement`): the share of prompts on which two calls of the same model picked differently | >= 0.30 in both strong models | **Kill.** The buyers are too noisy for any offer rule to be learned. A single model above 30% is reported and that model is left out of conclusions; it is not a kill. |
| K3, not a kill | The direction of an effect flips between the two strong models | the same runs | A term whose price equivalent has opposite signs in the two strong models, both 95% intervals excluding 0 | listed, never decides | **Information only.** A flip supports an engine that writes a different offer per buyer model. |
| K4 | The lab predicts the consumer apps in less than 60% of cases, or no better than "the cheapest wins" | The panel pack exported from `vm_standard_b2c_strong` with `anchor export ... --model kimi` (pulse A), answered by hand in the consumer apps, scored with `anchor score` | Pooled hit rate over all panel agents: of the picks an agent kept in both listing orders, the share that equal the lab's prediction. Baseline: the same share for the rule "the cheapest store wins" | hit rate < 0.60, or hit rate <= the baseline | **Kill of the method, not of the idea.** API results then do not predict the market. Stop and fix the method before any conclusion is used. Waiting until the filled results file exists (`anchor/panel_results.tsv` in the run folder). |
| K5 | When every seller uses the lever, it is worth less than 25% of what it is worth to one seller | `equilibrium --run runs/lab/vm_standard_b2c_strong --model <strong model> --lever free_returns` (pulse A, no model call) | Value of the lever to a seller when every seller offers it, divided by its value when one seller offers it (`arena.lever_value`) | < 0.25 in both strong models | **Repositioning trigger, not a kill.** It ends the story "a lasting edge for the seller who adopts first". It does not end the product: if a seller without the lever stops selling, the product is table stakes. |

## Definitions that the wording left open

These are the lab's readings. They were chosen before any result and are part of what is fixed.

1. **A term "counts" for a model (K1)** when |price equivalent| x span >= 0.03 and the 95% interval
   of the price equivalent excludes 0. Span is 1 for a yes/no term and for a level of a categorical
   term, and (largest level - smallest level) for a numeric term such as delivery days, whose price
   equivalent is per unit. Terms are the offer fields a seller sets (the profile's attributes). Not
   terms: the price itself, the row `none`, the presentation rows (`pos_first`, `sponsored`,
   `preselected`, `hidden`, any row with `@`), and manipulation tags (`brand=...`, `charm`,
   `copy_llm`).
2. **"In both strong models" (K1)** means the SAME term counts in both. The weaker reading (each
   model has some term that counts, not the same one) is printed next to it. If only the weaker
   reading holds, K1 is not triggered and the answer says so, because a per-model engine could still
   work.
3. **K2 and K3 are decided on the two strong models**, the closest this run has to the agents that
   buy for consumers today. The numbers of the four other models are printed next to them.
4. **"Repeats" (K3)** are the two samples of the same prompt in a run with `samples: 2`, base
   scenarios and twins alike.
5. **The brand premium (K2)** is the value-table row, estimated over all scenarios in which an offer
   randomly carries the brand. The paired twin `tag:brand` (`manip.tag_effect`) is printed as support
   and does not decide.
6. **The lever of K5** is `free_returns`, the declared primary term of the standard run.

## What these criteria cannot tell

- **The reach of K1, K2, K3 and K5.** They are decided on two open-weight models, not on the models
  inside the consumer agents. See "The strong models are stand-ins" at the top.
- **Precision of K1.** On the scripted stand-in the 95% interval of a term at the size of step 2b
  (1,200 scenarios, 2 samples) is about +-0.9 points of price. A real model can be noisier. A term
  near 3% can therefore land on either side; the answer prints the interval, and a term whose
  interval straddles the threshold is named.
- **K5 leans on a modelling assumption.** Under the choice model the lab fits, a lever that every
  seller offers cancels between sellers by construction; what is left is the buyers who would
  otherwise buy nothing. A low ratio is therefore expected, which is one more reason it is a trigger
  and not a kill.
- **K4 needs people.** Nothing in the lab can stand in for the consumer apps. Until the panel is
  answered, K4 is "waiting", and every conclusion from the other four is about API models only.
- **All five are about the 2026 consumer profile.** Its products, prices and seller costs are
  assumptions (`profiles/b2c_parcel_2026.yaml`). The B2B questions have no kill criterion.

## Amendments

None.
