# Moving the lab to a fresh VM (draft)

Status: draft, written on 2026-12-15 against commit `9f8d9cd` of branch `bearclaw/mvp`. Every
`file:line` reference below is for that commit. Files under `bcmvp/lab/` were being edited while this
was written, so their line numbers will move; `bcmvp/core/llm.py` is pinned by
`tests/test_lab_boundary.py` and does not move.

This page is for a person who has a new, small Linux machine with nothing on it except Python and
git, and who has never seen the machine the lab was built on. It uses four files that sit next to
it: `requirements-lab.txt`, `requirements-lab.lock`, `.env.example` and `verify.sh`.

## 1. Requirements

- **Operating system.** Linux. The check was run on Ubuntu 24.04, x86_64. An ARM machine should work
  because every pinned package publishes Linux ARM builds, but that was not tested.
- **Python.** 3.12 or 3.13. The lock file was built with Python 3.13.18, and the full check also
  passes with Python 3.12.3, which is the `python3` that Ubuntu 24.04 ships. Older versions are
  refused by `verify.sh`. Newer versions get a warning and are not verified.
- **git.** Needed to clone. At run time the lab also asks git for the commit id and writes it into
  each run's `manifest.json`; without git the manifest says `unknown` (`bcmvp/lab/run.py:34-39`).
- **Disk.** Measured on a fresh clone: the clone is 49 MB (22 MB of that is git history of this one
  branch), the virtual environment is 237 MB, the check leaves a 6 MB cache, and running every
  smoke config once wrote 56 MB under `runs/` and 21 MB under `cache/`. Real runs add a few
  kilobytes per model call. 2 GB of free disk is a comfortable start.
- **Memory and CPU.** The largest process during the full check peaked at 369 MB of memory and used
  one CPU core (186 CPU seconds in 189 seconds of wall time). 1 GB of RAM is enough for the check;
  2 GB leaves room. Memory use of a large real run was not measured.
- **No GPU.** The lab never runs a model on the machine. Every model call is an HTTPS request to a
  provider's API, made with `httpx` (`bcmvp/core/llm.py:310-327`). The lab's own work is statistics
  on the CPU with numpy, scipy and pandas. No package in the lock file can use a GPU.
- **Network.** Outbound HTTPS to GitHub (clone), to pypi.org (install) and, for real runs only, to
  the model endpoints. The check itself needs no network: it was run in a network namespace that
  had only the loopback interface.

## 2. Install

```bash
# Ubuntu or Debian: the venv module is a separate system package.
sudo apt-get update && sudo apt-get install -y git python3 python3-venv

git clone --branch bearclaw/mvp --single-branch https://github.com/shusti3/multi-agent-marketplace.git
cd multi-agent-marketplace
git checkout bearclaw/mvp          # already checked out by the clone above; harmless to repeat
cd bearclaw/mvp

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lab.lock
```

Notes.

- Install from `requirements-lab.lock`, not from `requirements-lab.txt`. The lock file pins all 19
  packages (7 direct, 12 pulled in by them). `requirements-lab.txt` is only the input the lock file
  is made from; the top of the lock file says how to rebuild it.
- `.venv/` is git-ignored. `verify.sh` finds it by itself, so the environment does not have to be
  activated. To run lab commands by hand, activate it (`. .venv/bin/activate`) and start them from
  `bearclaw/mvp` with `PYTHONPATH=.`, because `bcmvp` is a plain folder, not an installed package.
- Do not use the `pyproject.toml` and `uv.lock` in the repository root. They belong to the upstream
  package, not to `bcmvp`.
- The `apt-get` line was not run on a bare VM. The rest of the block was run as written, with the
  clone taken from a local copy of the repository instead of GitHub.
- If the GitHub repository is private, the VM needs a read-only credential for it (a deploy key or
  a fine-grained token). Whether it is private was not checked.

## 3. Verify

One command, from any directory:

```bash
/path/to/multi-agent-marketplace/bearclaw/mvp/verify.sh
```

It checks the Python version and the packages, runs the whole test suite, runs the known-answer
checks (`python -m bcmvp.lab selfcheck`), and prints one summary line. A pass looks like this, and
the exit code is 0:

```
verify: python 3.13.18 (/path/to/bearclaw/mvp/.venv/bin/python)
verify: running the test suite (about 2 to 4 minutes on a small machine)
...
249 passed, 16 warnings in 137.87s (0:02:17)
verify: running the known-answer checks (about 1 to 2 minutes)
ok   aa_flip_rate: flip_rate=0.291, expected=0.287
... (24 lines that start with "ok")
VERIFY PASS: python 3.13.18; tests: 249 passed, 0 failed, 0 errors; known-answer checks: 24 ok, 0 failed; 205s
```

That is the real output of the last run on a fresh clone of commit `9f8d9cd`. The two counts (249
tests, 24 known-answer checks) belong to that commit and grow when tests are added. Any failure
gives a line that starts with `VERIFY FAIL` and a non-zero exit code (1 for a failed test or check,
2 when Python or the packages are wrong). The 16 warnings are not failures: all of them are the same
numerical warning (`bcmvp/analysis/clogit.py:59`, a standard error that cannot be computed for a fit
that is degenerate on purpose).

What the check needs and touches.

- It needs no network, no API key and no environment variable. It was run with an empty environment
  (`env -i`, only `PATH` and `HOME`) and with no network except loopback. One test starts its own
  small server on 127.0.0.1.
- It writes only inside `bearclaw/mvp`. This was checked by giving the run an empty private `/tmp`,
  `/var/tmp` and home folder: all three were still empty afterwards. By default the tests and the
  known-answer checks write to the system temporary folder (pytest's `tmp_path`, and
  `tempfile.TemporaryDirectory` in `bcmvp/lab/recovery.py`, `bcmvp/lab/arena.py:1036` and
  `tests/test_lab_seller.py:70`), so `verify.sh` points them at `runs/.verify-tmp/`, which it
  deletes after a pass and keeps after a failure. Some tests run a lab config through the normal
  runner, which keeps its call cache in `cache/lab/cache.sqlite` (about 6 MB after the check,
  scripted answers only). Python writes its `__pycache__` folders. All of these are git-ignored.
- It runs the same tests as `python -m pytest -q tests`. The only differences are options that make
  the run independent of the machine; they are explained at the top of `verify.sh` and in section 8,
  gap 4.

## 4. Secrets

- **How a key reaches the process.** Only through environment variables. A config names the
  variable (`base_url_env`, `api_key_env`); the client reads its value from the process environment
  at the moment of each call (`bcmvp/core/llm.py:330-331` and `353-354`). The code does not load a
  `.env` file by itself: there is no dotenv call anywhere in `bcmvp/`. So the shell that starts the
  run must export the variables:

  ```bash
  cp .env.example .env && chmod 600 .env     # fill in only the variables your config names
  set -a; . ./.env; set +a
  ```

  `.env.example` lists every variable name the code or any config can read, with what uses it. The
  file `.env` is git-ignored by the rule `.env` in the repository's root `.gitignore` (line 154).
  Delete the lines you do not use: an empty line exports an empty value, which is not the same as
  unset (see the comments in `.env.example`).
- **Keys never go into git or into chat.** Not into a config, not into a commit message, not into a
  message to a person or to an assistant. A config must hold the NAME of a variable only. This
  matters twice over, because the runner copies the whole config into `runs/lab/<run>/manifest.json`
  (`bcmvp/lab/run.py:313-317`). Do not put a secret into a base URL either (for example as a query
  parameter): on an HTTP error the URL is part of the error text, which is written to `calls.jsonl`
  and `decisions.jsonl` (`bcmvp/core/llm.py:297`).
- **Put the keys in the `.env` file, not on the command line.** A key typed after `export` stays in
  the shell history.
- **Every key should have a spend cap on the provider's side.** The lab has no budget stop of its
  own (section 6). The provider's cap is the only thing that stops a run that spends too much while
  nobody is watching. Use a key made for this VM only, so it can be revoked without touching
  anything else.
- **Always set both variables of a pair.** If the base URL variable is not set, the call goes to
  the public OpenAI or Anthropic endpoint with whatever key the config names
  (`bcmvp/core/llm.py:330` and `353`). See section 8, gap 8.

## 5. Where things are written

All paths are inside `bearclaw/mvp`. The root folder is found from the location of the code
(`bcmvp/lab/run.py:31`), not from the home directory or the current directory.

| Path | What | In git? | Back up? |
|---|---|---|---|
| `runs/lab/<run>/` | One folder per run: `manifest.json`, `scenarios.jsonl`, `decisions.jsonl`, `calls.jsonl`, `report.md`, and for some commands `interpret.md`, `anchor/`, `sellers.csv`, `sellers.md`, `arena.csv`, `arena.md`, `survival.md`, `equilibrium.md` | Ignored (`bearclaw/mvp/runs/`, root `.gitignore` line 235) | Yes. This is the data of a run. |
| `cache/lab/cache.sqlite` (plus `-wal` and `-shm` files) | Every successful model answer, keyed by model and prompt (`bcmvp/core/llm.py:99-161`). A rerun of the same call reads it and pays nothing. | Ignored (`bearclaw/mvp/cache/`, line 236) | Yes. Losing it means paying again for any rerun. |
| `cache/canary/<start time>/` | A fresh cache for each canary run, never reused (`bcmvp/lab/canary.py:109`) | Ignored | No |
| `ledger/runs.jsonl` | One line per run. Real-model runs are appended automatically (`bcmvp/lab/__main__.py:21`), scripted runs only with `--ledger`. | NOT ignored, and meant to be committed (`bcmvp/lab/ledger.py:1-17`). The file does not exist yet; only `ledger/README.md` is tracked. | Yes. Commit it from the VM or copy it back. |
| `ledger/canary.jsonl` | One line per real-model canary run (`bcmvp/lab/__main__.py:110`, `bcmvp/lab/canary.py:46`) | Same as above | Yes |
| `.env` | The keys | Ignored | Not with the data. Keep it in the secrets store. |
| `.venv/`, `__pycache__/`, `runs/.verify-tmp/` | Environment, bytecode, temporary files of `verify.sh` | Ignored | No |
| system temporary folder | Temporary caches of `selfcheck`, of scripted `arena` runs and of the tests when they are not started through `verify.sh` | Outside the repository | No, deleted automatically |

Three things to know.

- **A run folder is reused.** The folder name is the `run:` field of the config
  (`bcmvp/lab/run.py:310-312`). Running the same config again rewrites `manifest.json`,
  `scenarios.jsonl` and `decisions.jsonl` in place and appends to `calls.jsonl`. Change `run:` or
  copy the folder away before a second run you want to keep apart.
- **The ledger is the only record that leaves the VM through git**, and only if somebody commits
  it. If the VM is deleted before that, the ledger lines are gone.
- **Any `*.json` file in this repository is ignored by git** (root `.gitignore` line 227, an
  upstream rule), unless `bearclaw/mvp/.gitignore` names it. Today that file un-ignores
  `canary/MANIFEST.json`, `tests/test_lab_boundary_manifest.json` and `attacks/*.json`.

## 6. Cost and budget

### What exists today to limit or see spending

All of this was read from the code, nothing was changed.

1. **A cost meter per model.** `Meter` counts calls, cache hits, errors, tokens and USD
   (`bcmvp/core/llm.py:70-96`). The cost of a call is
   `tokens_in / 1e6 * price_in + tokens_out / 1e6 * price_out` (`llm.py:290`), with the token counts
   taken from the provider's reply (`llm.py:342-343` and `367-368`) and the prices taken from the
   config (`price_in`, `price_out`, USD per 1M tokens, `llm.py:46-47`).
2. **A call cache.** A successful answer is stored on disk and never paid for twice
   (`llm.py:256-260`, written at `llm.py:264-267`, flushed within one second). Failed calls are not
   cached, so a rerun tries them again. The lab's cache is `cache/lab` (`bcmvp/lab/run.py:321`,
   `bcmvp/lab/seller.py:447`, `bcmvp/lab/arena.py:1037`). A canary run always starts with an empty
   cache and therefore always pays in full (`bcmvp/lab/canary.py:109`).
3. **A rate limit and a concurrency limit per model.** `rpm` spaces the request starts
   (`llm.py:50`, `208-219`); `concurrency` (default 16) caps the calls in flight (`llm.py:48`,
   `221-224`, `261`). Both come from the model entry in the config. They slow spending; they do not
   stop it.
4. **Retries with limits.** At most 5 tries per call (`llm.py:182`, `275`), a 120 second timeout
   (`llm.py:183`), waits that double up to 60 seconds and respect `Retry-After` (`llm.py:302-307`).
   Status 400, 401, 403 and 404 are not retried (`llm.py:300`); an empty reply is not retried
   (`llm.py:293-295`). These two numbers cannot be set from a lab config: the runner builds the
   client with the defaults (`bcmvp/lab/run.py:321-322`).
5. **A cap on output tokens per call.** `max_tokens`, default 600 (`llm.py:45`, sent at
   `llm.py:333-334` and `357`).
6. **A per-call log.** Every call appends one line to `runs/lab/<run>/calls.jsonl` with tokens,
   USD, tries and errors (`llm.py:241-249`, `bcmvp/lab/run.py:322`).
   `python -m bcmvp.telemetry runs/lab/<run>` prints the totals. The log is buffered in 64 KiB
   blocks (`llm.py:192`), so during a run it lags a little.
7. **Totals after the run.** `manifest.json` gets the meters and a `usd` field
   (`bcmvp/lab/run.py:327` and `331-333`). They are not the same number: `meters` counts only calls
   that were really made (`llm.py:83-86`), while `usd` adds up the cost stored on every decision
   row, and a cache hit keeps the cost it had when it was first paid (`llm.py:258`). On a rerun
   `usd` therefore shows the full price again although nothing was spent.
8. **A hard stop on the number of calls, in one command only.** `python -m bcmvp.lab arena` reads
   `max_calls` from its config and does not start a round that would go over it
   (`bcmvp/lab/arena.py:583`, `608-610`, `1021`, `1045`). It counts calls, cached or not. It does not
   count money, and no other command has it.
9. **The size of the run is set in the config.** Calls = models x scenarios x samples, plus
   follow-up calls (`bcmvp/lab/run.py:190-191`). `n_scenarios` and `samples` are the only knobs.

### What does not exist

1. **No budget.** There is no maximum spend, maximum USD or maximum token option in
   `bcmvp/core/llm.py` or in `bcmvp/lab/run.py`. A search of both files and of
   `bcmvp/lab/__main__.py` for `budget`, `max_usd`, `max_spend`, `max_cost` and `spend` finds
   nothing. The meter is never compared with a limit; it is only summed up (`llm.py:88-96`) and
   written down when the run is over (`bcmvp/lab/run.py:327`).
2. **No stop on errors.** A run in which every call fails still runs to the end and exits with
   code 0. Tested: with the key variable not set, one call took 5 tries and 16 seconds and the run
   ended "successfully" with `errors: 1`.
3. **No estimate or confirmation before a real run**, and no `--limit` option in the lab's command
   line (`bcmvp/lab/__main__.py:137-143`). The older command `python -m bcmvp.run` has `--limit`
   (`bcmvp/run.py:108`); the lab does not.
4. **No partial result and no resume.** All calls are queued at the start (`bcmvp/lab/run.py:190-191`),
   run in blocks of 2,000 (`run.py:193-194`), and `decisions.jsonl` is written once, at the very end
   (`run.py:195-197`). A run that is killed leaves no `decisions.jsonl`. What survives is the cache,
   so starting the same config again reads every paid answer for free and only pays for the rest.
5. **The meter can read too low.** A call that ends in an error is recorded with 0 tokens and 0 USD
   (`llm.py:308`), also when the provider did the work and billed it: a timeout after 120 seconds,
   or a reply with no text because all tokens went into reasoning (`llm.py:293-295`, `371-373`).
   Tries that failed before a success are not counted either (`llm.py:289-291`).
6. **Prices default to zero.** A model entry without `price_in` and `price_out` reports 0 USD
   whatever it costs (`llm.py:46-47`). `configs/lab_small_model.yaml` ships with both at 0.0.

So today the only ways to stop a run that spends too much are: stop the process by hand, a spend
cap on the provider's side, or revoking the key. Until a budget stop exists, start small (a config
with 50 scenarios), read the real token counts in `calls.jsonl`, and only then start the full run.

### Tokens per decision (an estimate)

Method. Real prompts were rendered with the lab's own functions (`bcmvp.lab.profile.load_profile`,
`bcmvp.lab.scenario.generate` with seed 7, `reason_share` 0.15 and `rich_share` 0.8, and `render`),
1,500 scenarios for each of the six profiles in `profiles/` at commit `9f8d9cd`. **Tokens are
estimated as characters divided by 4. This is an estimate, not a tokenizer count.** Only the text of
the messages is counted, not the few tokens a provider adds per message. Text made of field names
and numbers often needs more tokens than this rule gives. Treat the numbers as the right size, not
as exact, and check them against `tokens_in` in `calls.jsonl` after a 50-scenario run.

Input tokens of the first call of a decision: mean (smallest to largest).

| Profile | Text format | Fields format | Probe mode |
|---|---|---|---|
| `b2c_parcel_2026` | 318 (188 to 433) | 276 (195 to 372) | 241 (188 to 332) |
| `b2c_parcel_2026_dose` | 331 (199 to 444) | 274 (192 to 369) | 251 (188 to 336) |
| `b2c_parcel_2026_language` | 359 (221 to 492) | 357 (268 to 437) | 295 (204 to 381) |
| `b2c_parcel_2030` | 359 (262 to 449) | 323 (235 to 413) | 217 (190 to 305) |
| `b2b_packaging_2026` | 421 (316 to 518) | 359 (278 to 441) | 290 (227 to 358) |
| `b2b_packaging_2030` | none (this profile shows fields only) | 361 (278 to 446) | 249 (231 to 277) |

Which format a scenario gets is drawn by the profile (`structured_share`: 0.3 in the 2026 profiles,
0.9 and 1.0 in the 2030 profiles). The probe column is over each profile's own mix of the two
formats; a probe prompt is shorter because its system message asks for one character and offers no
extra moves.

A decision can take up to three calls (`bcmvp/lab/run.py:113`): the buyer may first ask for a
hidden detail, or counter one offer. Each follow-up call sends the whole conversation again. A
follow-up call had 457 to 530 input tokens on average, 784 at most.

Typical output tokens, from the replies of the scripted stand-in buyer, which are compact JSON in
exactly the format the prompt asks for:

| Reply format | Example | Output tokens |
|---|---|---|
| Choice only | `{"choice": "C"}` | 4 |
| Rich (first choice, second choice, switch price) | `{"choice": "B", "second": "NONE", "switch_price": 242.08}` | 13 to 14 |
| Rich with a one-sentence reason (15% of decisions) | the same plus `"reason": "..."` | 26 to 27 (23 to 30) |
| Probe | one character | 1 |
| Extra move: ask, or counter | `{"ask": ["C.qty_break"]}`, `{"counter": {"offer": "B", "price": 218.88}}` | 10 to 11 |

A real model can write more than this (spaces, a code fence, a longer reason). A model that reasons
before it answers is billed for its reasoning tokens as output tokens, and that can be many times
the numbers above. The stand-in cannot show this. The hard ceiling per call is `max_tokens`
(default 600, 400 and 8 in `configs/lab_small_model.yaml`).

### Calls x tokens for a standard run of 5,000 decisions

A decision is one row of `decisions.jsonl`: one scenario, one model, one sample (for example 2,500
scenarios x 2 samples x 1 model). "Standard" means the settings every lab config uses: normal reply
mode, `rich_share` 0.8, `reason_share` 0.15. The follow-up calls are counted at the rate at which
the scripted stand-in buyer asks and counters; a real model can ask more or less often. The upper
limit is 3 calls per decision, which is 15,000 calls.

| Profile | Calls per decision | Calls | Input tokens | Output tokens | Price per 1M tokens: fill in from the provider's price page on the day of the run |
|---|---|---|---|---|---|
| `b2c_parcel_2026` | 1.26 | 6,280 | 2.11 million | 0.08 million | input: ____ output: ____ |
| `b2c_parcel_2026_dose` | 1.25 | 6,263 | 2.17 million | 0.08 million | input: ____ output: ____ |
| `b2c_parcel_2026_language` | 1.25 | 6,227 | 2.42 million | 0.08 million | input: ____ output: ____ |
| `b2c_parcel_2030` | 1.65 | 8,237 | 3.11 million | 0.10 million | input: ____ output: ____ |
| `b2b_packaging_2026` | 1.56 | 7,810 | 3.50 million | 0.10 million | input: ____ output: ____ |
| `b2b_packaging_2030` | 1.48 | 7,387 | 2.92 million | 0.09 million | input: ____ output: ____ |
| any profile, probe mode | 1.00 | 5,000 | 1.08 to 1.47 million | 0.005 million | input: ____ output: ____ |

Cost of a row = input tokens / 1,000,000 x input price + output tokens / 1,000,000 x output price.
For a model that reasons, replace the output column with the real `tokens_out` of a small pilot. The
worst case for output is calls x `max_tokens`.

No price is written here on purpose. Prices change; take them from the provider's price page on the
day of the run and write the same numbers into `price_in` and `price_out` of the config, so that the
lab's own meter is right.

## 7. Run commands

Run all of them from `bearclaw/mvp` with the virtual environment active and `PYTHONPATH=.`:

```bash
cd /path/to/multi-agent-marketplace/bearclaw/mvp && . .venv/bin/activate && export PYTHONPATH=.
```

These are the commands that exist at commit `9f8d9cd` (`bcmvp/lab/__main__.py:134-195`). Every one
marked "ran" was run on the fresh clone with the lock file's environment and ended with exit code 0.

Subcommands of `python -m bcmvp.lab`:

| Command | What it does | Checked |
|---|---|---|
| `python -m bcmvp.lab run <config> [--reps 200] [--ledger]` | Runs a lab config, writes `runs/lab/<run>/`, prints `report.md`. A real-model run is appended to the ledger. | ran |
| `python -m bcmvp.lab report <run_dir> [--reps 200] [--ledger]` | Rebuilds the report of an existing run folder without calling a model. | ran |
| `python -m bcmvp.lab ledger` | Prints the ledger, one line per run. On a fresh clone it prints "ledger is empty". | ran |
| `python -m bcmvp.lab selfcheck` | Runs every estimator on scripted data with a known answer (24 checks). Exit code 1 if one fails. | ran |
| `python -m bcmvp.lab fees <profile> [--fees 0,0.1,0.2,0.3] [--episodes 400]` | Shows what a channel commission does to the seller's best offer and profit. No model call. | ran |
| `python -m bcmvp.lab sellers <config>` | Runs the seller arms of a config and prints the score tables. | ran |
| `python -m bcmvp.lab belief <profile> [--noise 0.4] [--episodes 500] [--ask-drop 0.03]` | Compares a one-size offer with reading the buyer and with asking, on scripted buyers. | ran |
| `python -m bcmvp.lab survival <config> [--reps 100]` | Runs one experiment on several market profiles and lines the levers up. | ran |
| `python -m bcmvp.lab interpret <run_dir>` | Writes `interpret.md`: eight readings of how the buyers of a run decide. | ran |
| `python -m bcmvp.lab anchor export <run_dir> [--n 20] [--model NAME]` | Exports the sharpest scenarios for the panel of real buyer agents. | ran |
| `python -m bcmvp.lab anchor score <run_dir> <results.tsv>` | Scores the panel's filled-in answers against the lab's predictions. | not run (needs a filled results file) |
| `python -m bcmvp.lab canary run <config> [--ledger]` | Asks the frozen 50 scenarios and compares with the model's last canary run. Always pays in full. | ran |
| `python -m bcmvp.lab canary freeze <profile file>` | Freezes a new canary set for a profile. Do this once per new profile; never for an existing one. | not run (it writes into `canary/`) |
| `python -m bcmvp.lab equilibrium <profile> [--run DIR] [--model NAME] [--lever FIELD] [--sellers 3] [--reps 200] [--out DIR]` | Shows where offers end when rival sellers react and what a lever is then worth. No model call. | ran |
| `python -m bcmvp.lab arena <config> [--out DIR]` | Runs a repeated market in which seller seats set offers round after round, and reports the collusion index. | ran |

Configs `configs/lab_*.yaml`:

| Command | What it does | Model calls |
|---|---|---|
| `python -m bcmvp.lab run configs/lab_smoke_b2c.yaml` | Basic smoke run on the 2026 consumer profile, with a probe entry and "what if" twins. | none (scripted) |
| `python -m bcmvp.lab run configs/lab_dose.yaml` | Dose-response run: the purchase count at four levels, read back as a curve. | none (scripted) |
| `python -m bcmvp.lab run configs/lab_language.yaml` | Sales-language run: authority, scarcity, loss aversion and "Was $X" lines. | none (scripted) |
| `python -m bcmvp.lab run configs/lab_ranker_smoke.yaml` | A buyer that is not an LLM: a rule-based ranker in the buyer's seat, on the 2030 B2B profile. | none (scripted) |
| `python -m bcmvp.lab run configs/lab_interpret_smoke.yaml` then `python -m bcmvp.lab interpret runs/lab/lab_interpret_smoke` | Three stand-in "models" with the twins that the eight readings need. | none (scripted) |
| `python -m bcmvp.lab sellers configs/lab_sellers_smoke.yaml` | The four seller arms, neutral and under five kinds of buyer pressure. | none (scripted) |
| `python -m bcmvp.lab survival configs/lab_survival_smoke.yaml` | The same experiment on the four market profiles, with the lever survival table. | none (scripted) |
| `python -m bcmvp.lab canary run configs/lab_canary_smoke.yaml` | Canary run on the frozen set of the 2026 consumer profile. | none (scripted) |
| `python -m bcmvp.lab arena configs/lab_arena_smoke.yaml` | Repeated market with three competing seats; expected collusion index 0.00. | none (scripted) |
| `python -m bcmvp.lab arena configs/lab_arena_collusion_smoke.yaml` | The same market with seats that collude tacitly; expected collusion index 1.00. | none (scripted) |
| `python -m bcmvp.lab run configs/lab_small_model.yaml` | TEMPLATE for a real small model in the buyer's seat on the 2030 B2B profile. It needs three edits first (model id, the two variables, prices) and then makes about 5,000 real calls. | real, not run |

To be completed by the reviewer: waves 2 and 3 commands.

## 8. Known gaps found while preparing this

Things that would break, mislead or cost money on a fresh VM. Ordered by how much they matter.

1. **The branch on GitHub is behind.** `origin/bearclaw/mvp` is at commit `796e60b`. The local
   branch is one commit ahead (`9f8d9cd`: `attacks/seed_corpus.json` and `docs/CONTRACTS.md`), has
   no upstream configured, and the working tree holds uncommitted lab work. The four new files this
   page relies on, and this page itself, are not committed either. A clone on the VM gets none of
   that until it is committed and pushed.
2. **There is no budget stop.** See section 6. A provider-side spend cap on every key is required.
3. **One dependency was hidden: `tabulate`.** No file imports it, but pandas loads it inside
   `DataFrame.to_markdown()`, which `bcmvp/telemetry.py:70-73`, `bcmvp/analyze.py` and
   `bcmvp/modules/pool_mechanisms.py:108` call. The development machine has it installed globally,
   so nothing failed there. In the first clean environment, built from the imports alone, the suite
   failed: `1 failed, 248 passed`, `tests/test_e2e.py::test_q1b_end_to_end_cli`, "ImportError:
   `Import tabulate` failed". It is now pinned in `requirements-lab.txt` and the lock file.
4. **Plain `python -m pytest -q tests` reads the upstream package's pytest settings.** pytest walks
   up to the repository root and takes `[tool.pytest.ini_options]` from the root `pyproject.toml`
   (lines 69-82): `addopts = "-v --tb=short"`, `asyncio_mode`, and `env_files = ["dev.env"]`. With
   the lock file's environment the three plugin options are unknown and only produce warnings. On a
   machine that has a pytest env-file plugin installed, the tests would load the root `dev.env`.
   `verify.sh` switches this off (`-c /dev/null --rootdir <this folder>`,
   `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`). The test count is the same either way.
5. **A missing key does not stop a run.** The `KeyError` for an unset key variable is treated like
   a network error: 5 tries, about 16 seconds per call, then an error row; the run continues and
   exits with code 0 (`bcmvp/core/llm.py:296-308`, `331`). With the 4,500 first calls of
   `configs/lab_small_model.yaml` at `concurrency: 2` that is roughly eight hours of nothing. Check
   the variables before starting a real run.
6. **Paths and defaults that exist only on the founders' Mac.** `scripts/mac_pilot.sh:6` and
   `scripts/mac_azure.sh:5` load `$HOME/BearClaw/marketplace-battle-test/.env` unless `ENV_FILE` is
   set; `scripts/mac_pilot.sh:9` expects a local model server at `http://localhost:11435/v1`. The
   comments in `configs/q1_pilot_free.yaml:3-5` and `configs/q1_pilot_azure.yaml:4-9` say the same.
   These belong to the locked experiment, not to the lab, and `tests/test_lab_boundary.py` forbids
   editing them in a lab change. The lab code itself contains no home-directory path. Do not use
   the two scripts on the VM.
7. **No lab config can call a hosted model as it stands.** `configs/lab_small_model.yaml` is the
   only lab config with a real model, and it is a template: `model: "EDIT-model-id"` in two places,
   prices 0.0, variables `OLLAMA_OPENAI_URL` and `OLLAMA_KEY`. No file names
   `BEDROCK_OPENAI_BASE_URL`, `BEDROCK_ANTHROPIC_BASE_URL` or `BEDROCK_PROXY_KEY` yet. The client
   can only send a fixed key in a header (`Authorization: Bearer` and `api-key` for `openai`,
   `x-api-key` for `anthropic`); it cannot sign AWS requests. The AWS proxy must therefore accept a
   fixed key, serve `<base>/chat/completions` for the OpenAI shape and `<base>/v1/messages` for the
   Anthropic shape (`bcmvp/core/llm.py:338` and `363`).
8. **An unset base URL silently means the public endpoint.** For `provider: openai` the default is
   `https://api.openai.com/v1`, for `provider: anthropic` it is `https://api.anthropic.com`
   (`bcmvp/core/llm.py:330`, `353`). If only the key variable of a pair is set, that key is sent to
   the public endpoint. Related: both providers share the default names `OPENAI_BASE_URL` and
   `OPENAI_API_KEY` (`llm.py:42-43`), so an `anthropic` entry that names no variables reads the
   OpenAI ones.
9. **Two names for one variable.** The commented seller-model examples in
   `configs/lab_arena_smoke.yaml:6` and `configs/lab_sellers_smoke.yaml:4` use `GEMINI_BASE_URL`;
   every other config and `scripts/mac_pilot.sh` use `GEMINI_OPENAI_BASE_URL`. Copying the example
   without setting that exact name triggers gap 8.
10. **The tests write into the same cache as real runs.** Tests pass a temporary folder for the run
    output, but the lab runner's cache path is fixed to `cache/lab` (`bcmvp/lab/run.py:321`,
    `bcmvp/lab/seller.py:447`); unlike the older runner (`bcmvp/run.py:85`) it has no `cache_dir`
    option. The entries are scripted answers with their own keys, so they cannot be mistaken for a
    real model's answers, but the file grows with every test run.
11. **Probe mode has no probabilities on the Anthropic path.** Token probabilities are read only
    from OpenAI-shaped replies (`bcmvp/core/llm.py:344-350`); the Anthropic path returns none
    (`llm.py:352-368`), so a probe entry behind `provider: anthropic` falls back to the single
    letter. This matters for a probe run through the Anthropic side of the AWS proxy.
12. **Files the tests read that git could have ignored.** The root `.gitignore` ignores every
    `*.json`. `git check-ignore` confirms that `canary/MANIFEST.json`,
    `tests/test_lab_boundary_manifest.json` and `attacks/seed_corpus.json` are un-ignored by
    `bearclaw/mvp/.gitignore` (lines 3-5), and all three are present in the fresh clone. The gap is
    for the future: a new JSON data file in any other place (for example under `profiles/`,
    `copy/` or `canary/`) is silently left out of git, works on the machine where it was made and is
    missing on the VM.
13. **The ledger is not ignored and not yet created.** `ledger/runs.jsonl` and
    `ledger/canary.jsonl` will show up on the VM as new untracked files after the first real run.
    They are lost with the VM unless someone commits or copies them (section 5).
14. **A stray file breaks one test.** `tests/test_lab_boundary.py:21-39` fails when any file that is
    not in its manifest appears under `bcmvp/` (outside `bcmvp/lab/`), `worlds/` or `scripts/`: an
    editor backup, a `.DS_Store`. Keep those folders clean on the VM.
15. **The notebook is not covered.** `notebooks/make_explore.py` imports `nbformat`, `nbclient` and
    `matplotlib`, which are not in the lock file. The lab and the tests do not need them.
16. **Times have no time zone.** `started` and `finished` in the manifest and the ledger are local
    time without a zone (`bcmvp/lab/run.py:313`, `331`). A VM usually runs on UTC, the Mac does not,
    so ledger lines from the two machines do not sort in true order.
17. **Small differences between the development machine and the clean environment.** The
    development machine has `pyarrow` installed globally, the lock file does not, and pandas then
    stores text differently. The suite passes both ways and two smoke reports (`lab_ranker_smoke`,
    `lab_dose`) were identical in both. pytest reports a different number of warnings (109 on the
    development machine, 16 in the clean one) for the same code; it is the same warning each time.
18. **Small errors in existing texts.** `bcmvp/core/llm.py:313` tells the reader to "run inside the
    repo's uv environment", which is the upstream package's environment, not this lock file.
    `LAB.md:624` says 17 known-answer checks; `selfcheck` runs 24.
19. **What this page does not cover.** The uncommitted profiles that appeared in `profiles/` while
    this was written are not in the token tables. Nothing here was tested with a real model, a real
    key or a real endpoint.
