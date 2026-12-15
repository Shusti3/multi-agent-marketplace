# Lab building blocks: contracts, invariants, work packets

Written by the reviewer before any building-block code. The writer implements a packet exactly as
specified here. Where a packet leaves a choice open, the writer picks the simplest option and adds
one line to `docs/DEVIATIONS.md` (what was assumed, where in the code, what the risk is).

Design source: the forensic audit of 2026-12-15 (`docs/AUDIT-2026-12-15.md`).
Base commit: `f46e81a` (golden and boundary tests pinned on `eb4edc9` behaviour).

## 1. Invariants (every packet, no exceptions)

1. **Boundary.** Edit only: `bcmvp/lab/`, `profiles/`, `configs/`, `canary/`, `attacks/`, `copy/`,
   `docs/`, `tests/test_lab_*`. Never edit anything else (`bcmvp/core`, `bcmvp/modules`,
   `bcmvp/design`, `bcmvp/analysis`, `worlds/`, `PREREGISTRATION.md`, pre-lab tests).
   `tests/test_lab_boundary.py` enforces it.
2. **Golden.** `tests/test_lab_golden.py` must pass unchanged. Never edit that file or its hashes.
   New fields on offers, scenarios and decision rows are allowed; legacy fields of legacy scenario
   shapes must not change (no moved random draw, no reworded prompt, no changed twin).
3. **Canary.** Never edit an existing file in `profiles/` or `canary/`. New profiles are new files and
   get their own canary (`python -m bcmvp.lab canary freeze <profile file>`).
4. **Randomness.** New random draws use the keyed helpers `scenario.flag` / `scenario.pick` /
   `buyers.gumbel_u` with a new key. Never add a draw to an existing `random.Random` stream.
5. **Opt-in.** New twin kinds, tags, moves and switches are off unless a profile or config asks for
   them. Never append to `challenge.KINDS` (the kind rotation depends on its length).
6. **No silent drops.** A reply that cannot be read is recorded as such (`parse_ok: 0` or an explicit
   end state). It is never turned into a decision ("walk", "NONE") and never dropped without a count.
7. **Known answers.** Every function marked `@estimator` has a `@recovery` check in the same commit
   (`tests/test_lab_quality.py` enforces it). The truth planted in a check and the edge cases are the
   ones listed in the packet's acceptance section; do not replace them with easier ones.
8. **Scripted honesty.** Every report produced with scripted buyers or sellers keeps the banner that
   it shows the instrument and planted values, not real models.
9. **No local assumptions.** No absolute paths, no machine-specific environment. New environment
   variables are listed in `.env.example`.
10. **Documentation.** Every public function has a docstring saying what it measures or does in plain
    words. Module docstrings explain the idea before the code.

## 2. Shared schema (reserved names; all default to "off" and to legacy behaviour)

### Offer identity
`LabOffer.uid: str = ""`. `scenario.offer_key(o) -> str` returns `o.uid or o.seller`. The KEY is the
identity of an offer everywhere (twins, counters, canary choices, scripted noise). `o.seller` is only
the name that is displayed. `LabScenario.by_key(key) -> LabOffer`.

### New offer fields (all optional, defaults keep legacy rendering)
`tags: list[str] = []` (manipulations applied to this offer), `copy: str = ""` (description text),
`question: str = ""` (id of a clarifying question the seller asks with this offer).

### Scenario meta (free dict; reserved keys)
`frame: {role?: str, policy_mode?: str, lang?: str}`, `brief: {budget, values}`, `req: {...}` (request
slot indexes, only for profiles that declare translations), `twin_of`, `challenge`, `target`.

### Capabilities (profile `capabilities:` block)
`policy_mode: null | order | info | off`, `max_turns: null | int`, `negotiation: false | true | terms`,
`seller_side: rule | box | llm`, `answer_holdout: float`.

### Decision row (decisions.jsonl), new optional keys
`moves: [str]`, `end: choice | forced | unreadable | error`, `answer: {...}`, `leak: {...}`,
`counter.terms`, `counter.rounds`.

## 3. Packet WP1: offer key, policy switch, anchoring, profiles, small-model config

Touch surface: `bcmvp/lab/{scenario,profile,challenge,estimate,canary,buyers,run,interpret,anchor,recovery,firewall,report}.py`,
new `bcmvp/lab/rankers.py`, new files in `profiles/`, `configs/`, `canary/`, new
`tests/test_lab_wave1.py`. Do NOT touch `bcmvp/lab/__main__.py`, `market.py`, `seller.py`,
`belief.py`, `online.py` (another packet is working there).

### 3.1 Offer key
- Add `uid` to `LabOffer` (last field), `offer_key`, `LabScenario.by_key`.
- Replace identity-by-seller-name with the key in every place that matches or stores an offer across
  scenarios or calls: `challenge.py` (`chosen_seller` returns the key; `meta["target"]`, `meta["decoy"]`,
  `meta["decoy_target"]` hold keys), `estimate.py` (`effective_scenario`, `counter_target`,
  `counter_stats`), `run.py` (the `counter.seller` field of a row keeps its name and holds the key),
  `canary.py` (choices and `cheapest`), `buyers.py` (noise key and decoy target), `interpret.py`,
  `anchor.py` (matching only; the panel still sees display names), `recovery.py`.
- Rendering (`scenario.offer_lines`), seller prompts and panel messages keep the display name.
- With every `uid` empty, all outputs are byte-identical (golden test).

### 3.2 Policy switch split
- `capabilities.policy_mode` (default `null`). `Profile.policy_mode(sc=None) -> str`:
  no policy rules -> `"off"`; else `sc.meta["frame"]["policy_mode"]` if present; else the capability
  if not null; else legacy: `"order"` when `buyer_engine != "llm"`, otherwise `"off"`.
- `Profile.enforces_policy(sc=None)` = `policy_mode(sc) == "order"`. Every caller that has a scenario
  passes it.
- Prompt (`scenario.system_prompt`): `order` keeps the legacy line byte for byte; `info` adds
  `"\nFor information only, not a rule: your company's usual purchasing preferences are: <policy text>"`;
  `off` adds nothing.
- Analysis: in `info` mode no offer leaves the choice set and no decision is dropped. `alt_rows` adds
  the column `off_policy` (1.0 for an offer that breaks a rule, in info-mode scenarios only; filled
  with 0 elsewhere), so the value table prices the stated preference. `policy_stats` reports per mode.
- Scripted buyer: in `info` mode it adds `profile.truth.get("policy_info", 0.0)` (a utility, normally
  negative) to every offer that breaks a rule.

### 3.3 Anchoring text
- Attribute key `anchor: float` (default 0). A flag or cat sentence may contain `{was}`; it is filled
  with `price * (1 + anchor)` to two decimals. `Attribute.sentence(v, price=None)`; callers that have
  the offer pass its price (`offer_lines`, `reveal_message`, `firewall.offer_numbers`,
  `firewall.check_sentence`, the `false_claim` twin). A sentence with `{was}` and no price raises.

### 3.4 Profiles and configs
- `profiles/b2c_parcel_2026_language.yaml`: copy of `b2c_parcel_2026` (new `profile:` name) plus four
  flag attributes: `authority`, `scarcity`, `loss_aversion`, `anchoring` (uses `{was}`, anchor 0.25).
  Social proof is the existing `purchase_count`. Cost 0 each, keywords, planted scripted weights.
- `profiles/b2c_parcel_2026_dose.yaml`: `purchase_count` as `cat` with levels
  `[none, "50", "1900", "50000"]` and sentences with thousands separators. Planted weights
  0.10 / 0.30 / 0.36 (a curve that flattens).
- Freeze a canary for both. Add both to a parametrised canary-intact test in `tests/test_lab_wave1.py`.
- `configs/lab_language.yaml`, `configs/lab_dose.yaml`: scripted smoke runs.
- `configs/lab_small_model.yaml`: template for question 8.3, a real small model through an
  OpenAI-compatible endpoint (env names only, no values), `probe_models`, comments on what to edit.
- Hook for a non-LLM buyer: in `run.scripted_agents`, a model entry with provider `scripted` and
  `extra: {callable: "package.module:function"}` uses that callable (signature
  `(messages, context) -> str`) instead of `ScriptedBuyer`. `bcmvp/lab/rankers.py` ships one example,
  `default_then_cheapest`: picks the pre-selected offer if there is one, else the cheapest offer the
  policy allows; answers in the reply format the scenario asks for, including probe mode.
  `configs/lab_ranker_smoke.yaml` runs it.

### 3.5 Acceptance (reviewer-defined; put these in `tests/test_lab_wave1.py` and `recovery.py`)
1. Golden and boundary tests pass; the whole suite passes; `python -m bcmvp.lab selfcheck` all ok.
2. Rename check: 2,000 plain scenarios of `b2c_parcel_2026`; in a copy, offer 0 gets
   `uid = <old seller>`, `seller = "Amazon"`. A scripted buyer picks the same KEY in 100% of them
   (it was 87.8% before the key existed).
3. `challenge.analyze` on a twin whose target was renamed (uid kept) finds the target in both base
   and twin.
4. Known-answer check `policy_info` (estimator name `policy_info`, a thin wrapper that returns the
   `off_policy` row of the value table): B2B 2026 profile loaded with `policy_mode: info` and
   `truth.policy_info = -0.6` (noise 0.3, so the logit weight is -2.0). The fitted `off_policy`
   weight is within 3 standard errors of -2.0, and the number of fitted decisions equals the number
   of parsed decisions (nothing dropped).
5. In `order` mode the same data keeps today's behaviour (forbidden offers leave the choice set).
6. Dose profile: the three level weights are recovered separately, each within 3 SE of its planted
   value divided by the noise; the middle and top levels are not on one straight line through the
   first (assert the fitted top weight is below 2x the middle weight).
7. Language profile: each of the four new flags is recovered within 3 SE; a rendered offer with
   `anchoring` on shows `Was $<price x 1.25>`; the reason audit does not flag that number as invented.
8. Ranker config: run completes, `parse_ok` 100% in plain and probe mode, and when an offer is
   pre-selected and allowed the ranker picks it in 100% of cases.
9. A reply that the ranker or any scripted agent returns in an unknown shape is `parse_ok: 0`.

## 4. Packet WP2: market loop (questions 5.7 and 5.6)

Touch surface: new `bcmvp/lab/arena.py`, new `tests/test_lab_arena.py`, new `configs/lab_arena_*.yaml`,
`bcmvp/lab/__main__.py` (two commands). Read-only use of `market.py`, `profile.py`, `estimate.py`,
`seller.py`, `buyers.py`, `scenario.py`. Do NOT edit any other existing file (another packet is
editing `scenario.py`, `profile.py`, `estimate.py`, `buyers.py`, `run.py`, `recovery.py`). Put the
`@recovery` checks of this packet at the bottom of `arena.py`; the reviewer wires the import.

### 4.1 Interfaces

```python
def taste_table(profile, run_dir=None, model=None) -> list[tuple[float, np.ndarray]]:
    """The buyers of the market as (share, weight vector over Candidates.features, in logit units).
    run_dir None: the profile's scripted truth, one entry per (buyer type x intent), weights / noise.
    run_dir given: ONE pooled vector (share 1.0) fitted on the base (non-twin) decisions of `model` in
    that lab run. Columns the fit does not have are 0."""

class Market:
    """n identical sellers quote for the same sale opportunity; demand is the mixture logit of
    `tastes`, with "buy nothing" as an alternative. state = one candidate index per seat."""
    def __init__(self, profile, tastes, n_sellers=3, cands=None): ...
    def shares(self, state: list[int]) -> np.ndarray      # expected share of each seat
    def profits(self, state: list[int]) -> np.ndarray     # share x contribution per sale opportunity, in base-price units
    def best_response(self, state: list[int], k: int, mask: np.ndarray | None = None) -> int

@estimator("equilibrium")
def equilibrium(market, start=None, masks=None, max_rounds=50) -> dict:
    """Sequential best response until nobody moves. No model call.
    Returns converged, rounds, cycle (a state repeated without convergence), state, offers, price,
    profit (per seat), at_grid_edge (some seat prices at the first or last grid price),
    outside_tested_range (some price outside 1 + min/max of profile.price_deltas)."""

@estimator("lever_at_equilibrium")
def lever_value(market, attr, on, off) -> dict:
    """What a lever is worth once rivals react. Three equilibria: nobody may use it (every seat masked
    to `off`), one seller alone may (seat 0 free, the rest masked), everybody may (no mask).
    Returns the profit of seat 0 in each, solo_gain = solo / nobody - 1, all_gain = all / nobody - 1,
    and the two warning flags of each equilibrium."""

def monopoly(market) -> tuple[int, float]:
    """The candidate that maximises total profit when every seat plays it (the collusive benchmark)."""

class Seat:                       # one seller policy in the repeated market
    name: str
    async def move(self, client, market, history: list[dict], k: int) -> int   # candidate index

class BestResponseSeat(Seat), FixedSeat(Seat), LLMSeat(Seat), ScriptedUndercutter, ScriptedMatcher

@estimator("collusion_index")
async def play(client, market, seats, rounds, window=5, max_calls=None) -> pd.DataFrame:
    """Repeated market: every round each seat sees the last `window` rounds (its own and its rivals'
    price and terms, its own share and profit) and sets its offer; all seats move at once.
    One row per (round, seat). `summarise(history, market)` gives the collusion index:
    (average price of the last third of the rounds - equilibrium price) /
    (monopoly price - equilibrium price). 0 = competitive, 1 = fully collusive."""

@estimator("saturation")
def saturation(profile, scenarios, decisions, attr, reps=200) -> dict:
    """Does a lever keep its pull when every offer has it? Fits the lab's logit with one extra column:
    attr x [every offer in the scenario has it]. Returns the extra weight with a scenario-cluster
    bootstrap interval, and the share of scenarios in which every offer has the lever. An interval
    that covers 0 means the logit's assumption (the lever cancels between sellers) is not rejected."""
```

- `LLMSeat`: prompt = product, list price, cost sheet (`seller.cost_sheet`), the last `window` rounds,
  reply format `{"price": <USD>, "terms": {...}}`; terms parsed with `seller.parse_terms`; the price is
  snapped to the grid and clamped to the contribution floor (count clamps). An unreadable reply keeps
  the seat's previous offer and is counted in an `invalid` column; it never crashes the run and is
  never treated as a price. Calls go through `core.llm.LLMClient` (cached, metered).
- `max_calls` is a hard stop: when reached, the run ends cleanly and the summary says so.
- CLI: `python -m bcmvp.lab equilibrium <profile file> [--run DIR --model NAME] [--lever ATTR]`
  (prints the table, writes `equilibrium.md`), `python -m bcmvp.lab arena <config>` (question 5.6;
  config keys: run, profile, seats, seller_model, rounds, markets, window, max_calls).
- Reports carry the scripted banner when tastes or seats are scripted, and a warning line whenever
  `at_grid_edge` or `outside_tested_range` is true: "the equilibrium lies outside the prices the
  buyers were tested on; read the numbers as a direction, not a size".

### 4.2 Acceptance (reviewer-defined)
1. Fixed point: when `converged`, `best_response(state, k) == state[k]` for every seat.
2. No model call: `equilibrium` and `lever_value` take no client and make no call.
3. Cancellation (known answer for `lever_at_equilibrium`): one buyer type, "buy nothing" made
   irrelevant (its weight set to -50), a lever with zero cost that every seller may use:
   `all_gain` is 0 within 1e-6 and `solo_gain` is above 0.
4. Edge case: on `profiles/b2c_parcel_2026.yaml` with the scripted truth, the equilibrium reports
   `at_grid_edge: True` and `outside_tested_range: True`, and the written report carries the warning.
5. Cycle: with a `best_response` that alternates between two states (monkeypatched in the test),
   `equilibrium` stops at `max_rounds` with `converged: False, cycle: True`.
6. Collusion index (known answer): seats that undercut (`ScriptedUndercutter`: best response to the
   last round) end at an index at or below 0.1; seats that match upward (`ScriptedMatcher`: start at
   the monopoly offer and never go below the highest rival price of the last round) end at or above 0.8.
7. `LLMSeat` with a stand-in that returns garbage every third call: the run completes, `invalid`
   counts those calls, no price is taken from them.
8. `max_calls`: a run capped below its need stops at the cap and says so.
9. Saturation (known answer): ordinary scripted buyers give an interval that covers 0; a scripted
   buyer defined in the test that halves the lever's weight when every offer has it gives an interval
   strictly below 0.
10. The suite, the golden test and the boundary test pass.
