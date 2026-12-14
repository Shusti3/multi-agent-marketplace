# Pre-registration: the cheapest way for a small seller to win a buyer agent's pick

Locked on 2026-12-14 (decision by Afek, option "H1 + H2 in the same experiment"). The git commit
that adds this file is the timestamp: nothing below may change after the first paid confirmatory
call. Changes after that point are written in the "Deviations" section at the bottom, never edited in.

## Research question

When an AI shopping agent chooses between comparable offers from small sellers, what is the
cheapest lever a seller has to win the pick: (a) cut the price, (b) add a non-price term that a
seller bot can attach overnight, or (c) show a conditional group price next to the normal price?
Everything is measured in one currency: the plain price change that moves the pick by the same amount.

## Hypotheses

- **H1 (seller bot).** At least one overnight term is worth a price that is 5% higher or more, in
  at least 3 of 4 models. Overnight terms (fixed list): 48-hour price lock, 7-day price lock, free
  60-day returns, volume tier, true purchase-count line.
- **H2 (group).** An optional conditional group price of 15% off moves picks at least as much as a
  plain 7% price cut, in at least 3 of 4 models.
- **H0.** Neither holds: only raw price (and the trust signals a seller cannot change overnight:
  rating, review count, third-party certification) move the pick.

Not in H1 on purpose: free shipping (the prompt hides the shipping cost, so it is a price cut in
disguise; reported, not counted), certification, rating and reviews (not overnight levers; they are
the benchmark the terms are compared with), hype badge (expected to do nothing or harm).

## Design (confirmatory run: `configs/q1_confirm.yaml`)

- Unit of analysis: the scenario (one buyer request + 4 offers + NONE). 400 scenarios per vertical,
  3 verticals (sports supplements, specialty pet nutrition, phone accessories) = 1,200 scenarios,
  1 sample per model, seed 2026. Fictional brands, so no brand memory.
- Each offer draws independently, level-balanced: price -15/-8/0/+5/+10% around the base price,
  rating, review count, certification, price lock (none/48h/7d), volume tier, free shipping, free
  returns, social line (none/true count/hype), group price (none x3, 10%, 15%, 20%).
- The group price is an option beside the listed price (charged only if the group fills, listed
  price stays available), with random group size, progress and a 3 or 7 day deadline as nuisance.
- Nuisance controls: 3 wordings per term, text vs structured (JSON) offers, offer position, buyer
  persona, need, constraint, timing (urgent / none / patient), priority hint. 10% of scenarios ask
  for reasoning before the choice (think-aloud arm), the rest after.
- Models: 4 buyer models from at least 3 providers, at provider default temperature. Their exact
  ids are written into `configs/q1_confirm.yaml` and committed BEFORE the first confirmatory call.
  Pilot runs (any model, any size) are exploratory and never pooled into the confirmatory data.

## Analysis (code: `bcmvp/analyze.py`, rules as constants at the top of the pre-registration block)

- Model: conditional logit per buyer model, pooled over verticals, with ln(price / base price),
  all terms, a NONE constant and position dummies. `group_any` is coded so its coefficient is the
  effect of a 15% conditional group price; `group_disc_c` is the slope around 15%.
- Uncertainty: scenario-cluster bootstrap, 1,000 draws.
- H1 passes in a model if, for at least one overnight term, the price equivalent
  `exp(b_term / -b_price) - 1` is 5% or more AND the lower bound of its Bonferroni interval
  (5 terms, so a 99% interval) is above zero.
- H2 passes in a model if the discount equivalent of the group term `1 - exp(b_group / b_price)`
  is 7% or more AND the lower bound of its 95% interval is 5% or more (2-point margin).
- A hypothesis holds if it passes in at least 3 of the 4 models.
- Expected precision (measured on scripted agents with known weights, 12 seeds): about +/-2 points
  of price per term per model at 1,200 decisions. Known weakness: if the true group effect is
  exactly 7%, H2 passes in a model only about half the time; about 9% or more is needed to pass reliably.

## Exclusions and stopping

- Replies that cannot be parsed are dropped. A model with more than 5% dropped replies is reported
  but does not count toward "3 of 4"; it is replaced once by another model named before its run.
- If a model's price coefficient is not negative, both hypotheses count as failed for that model.
- Fixed sample. One extension is allowed: if neither hypothesis clearly passes or fails (a term's
  interval straddles its threshold in 2 or more models), double to 2,400 scenarios with seed 2027
  and analyse all data once. No other look-and-extend.

## What each outcome means

| Outcome | Product direction | Next step |
|---|---|---|
| H1 only | Seller offer optimizer (bot that finds the cheapest winning terms) | Paid audit for 5 sellers in the winning vertical |
| H2 holds, and the pool-fill model (Q4) shows fill at realistic traffic | Group price layer | One live batch with one seller |
| H1 and H2 | Combined product: optimizer + group layer | Both steps, starting with the audit |
| H0 | No pick lever beyond price and trust | Stop this line; move to the cost side (switch pools) |

## Secondary and exploratory (reported, never used for the verdict)

Wording sensitivity per term, text vs structured, position bias, NONE rate, by-vertical and
by-timing splits, share of picks that take the group option vs buy now, think-aloud vs after-the-fact
reasons (stated vs revealed weights), agreement between models. Planned upgrade after the sprint:
one hierarchical model with vertical and model as levels.

## Limits stated up front

A lab pick is not a sale: real agents see catalog feeds, not seller messages, and may never show a
group price. The run does not show that groups fill (Q4), that humans approve what the agent picked
(Q5), that sellers pay (Q6), or what happens when every seller uses the bot (equilibrium layer).

## Deviations

None yet.
