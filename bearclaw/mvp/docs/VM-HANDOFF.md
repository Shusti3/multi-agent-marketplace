# Moving the lab to a VM and running real models

Status: checked on 2026-12-15 against the lab code of waves 1 to 3 plus the run-preparation commit of
the same day (transcripts, the `sensor` command, 22 `vm_` configs at the checked Bedrock prices);
`git log -1 -- docs/VM-HANDOFF.md` names the commit of this version. References into `bcmvp/core/llm.py` are `file:line`; that file is
pinned by `tests/test_lab_boundary.py` and does not move. References into `bcmvp/lab/` name the
function, because those files are still edited.

**What was and was not tested.** Everything on this page that is marked as run was run with scripted
buyers and sellers (code with planted tastes, no language model) and cost nothing. No real model was
called from this repository. The real-model configs (`configs/vm_*.yaml`) were checked offline only:
against the rules of the runner's model gate (`tests/test_lab_vm_configs.py`) and by sending their
requests to a local stand-in server. Every cost number below is an estimate until step 0 of section 7
has been run. The plan of the real runs, pulse by pulse and question by question, is
`docs/RUN-PLAN.md`; the kill criteria fixed before the first paid call are `docs/KILL-CRITERIA.md`.

This page is for a person who has a new, small Linux machine with nothing on it except Python and
git, and who has never seen the machine the lab was built on. It uses four files that sit next to
it: `requirements-lab.txt`, `requirements-lab.lock`, `.env.example` and `verify.sh`. Sections 1 to 5
hold for any machine. Sections 6 to 8 are about real models on the AWS runner
(`bearclaw/infra/aws/` on the infrastructure branch; its `README.md` is the manual of the runner).

## 1. Requirements

- **Operating system.** Linux. The check was run on Ubuntu 24.04, x86_64. An ARM machine should work
  because every pinned package publishes Linux ARM builds, but that was not tested.
- **Python.** 3.12 or 3.13. The lock file was built with Python 3.13.18, and the full check also
  passes with Python 3.12.3, which is the `python3` that Ubuntu 24.04 ships. Older versions are
  refused by `verify.sh`. Newer versions get a warning and are not verified.
- **git.** Needed to clone. At run time the lab also asks git for the commit id and writes it into
  each run's `manifest.json`; without git the manifest says `unknown` (`run.git_commit`).
- **Disk.** Measured on a fresh clone of commit `9f8d9cd`: the clone is 49 MB (22 MB of that is git
  history of this one branch), the virtual environment is 237 MB, the check leaves a 6 MB cache, and
  running every smoke config once wrote 56 MB under `runs/` and 21 MB under `cache/`. Real runs add
  a few kilobytes per model call. 2 GB of free disk is a comfortable start.
- **Memory and CPU.** The largest process during the full check peaked at 369 MB of memory and used
  one CPU core. 1 GB of RAM is enough for the check; 2 GB leaves room. Memory use of a large real
  run was not measured.
- **No GPU.** The lab never runs a model on the machine. Every model call is an HTTPS request, made
  with `httpx` (`bcmvp/core/llm.py:310-327`). The lab's own work is statistics on the CPU with
  numpy, scipy and pandas. No package in the lock file can use a GPU.
- **Network.** Outbound HTTPS to GitHub (clone), to pypi.org (install) and, for real runs only, to
  the model endpoint. The check itself needs no network: it was run in a network namespace that had
  only the loopback interface.

## 2. Install

```bash
# Ubuntu or Debian: the venv module is a separate system package.
sudo apt-get update && sudo apt-get install -y git python3 python3-venv

git clone --branch bearclaw/mvp --single-branch https://github.com/shusti3/multi-agent-marketplace.git
cd multi-agent-marketplace/bearclaw/mvp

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
- **On the AWS runner none of this is typed by hand.** Its `bootstrap.sh` clones the lab, installs
  the same lock file and runs the same `verify.sh` (`bc-verify`). The runner clones from the private
  mirror of this code that its README names. A mirror can fall behind: before a paid run compare the
  commit the runner shows (`bc-status`, or `git -C /opt/bearclaw/lab rev-parse HEAD`) with the head
  of `bearclaw/mvp`.

## 3. Verify

One command, from any directory:

```bash
/path/to/multi-agent-marketplace/bearclaw/mvp/verify.sh
```

It checks the Python version and the packages, runs the whole test suite, runs the known-answer
checks (`python -m bcmvp.lab selfcheck`), and prints one summary line. A pass ends with this line,
and the exit code is 0:

```
VERIFY PASS: python 3.13.18; tests: 367 passed, 0 failed, 0 errors; known-answer checks: 30 ok, 0 failed; <seconds>s
```

The two counts (367 tests, 30 known-answer checks) belong to the commit of this page and grow when
tests are added. On a small machine the run takes about five to seven minutes. Any failure gives a
line that starts with `VERIFY FAIL` and a non-zero exit code (1 for a failed test or check, 2 when
Python or the packages are wrong). The warnings pytest prints are not failures: they are the same
numerical warning each time (`bcmvp/analysis/clogit.py:59`, a standard error that cannot be computed
for a fit that is degenerate on purpose).

What the check needs and touches.

- It needs no network, no API key and no environment variable. It was run with an empty environment
  (`env -i`, only `PATH` and `HOME`) and with no network except loopback. One test starts its own
  small server on 127.0.0.1.
- It writes only inside `bearclaw/mvp`. By default the tests and the known-answer checks write to
  the system temporary folder, so `verify.sh` points them at `runs/.verify-tmp/`, which it deletes
  after a pass and keeps after a failure. Some tests run a lab config through the normal runner,
  which keeps its call cache in `cache/lab/cache.sqlite` (a few MB, scripted answers only). Python
  writes its `__pycache__` folders. All of these are git-ignored.
- It runs the same tests as `python -m pytest -q tests`. The only differences are options that make
  the run independent of the machine; they are explained at the top of `verify.sh` and in section 9,
  gap 3.

## 4. Secrets

- **On the AWS runner the lab holds no key at all.** The runner's `bc-env` sets the variables that
  the `configs/vm_*.yaml` files name (`BEDROCK_OPENAI_BASE_URL`, `BEDROCK_ANTHROPIC_BASE_URL`,
  `GEMINI_OPENAI_BASE_URL`, `BEDROCK_PROXY_KEY`, `GEMINI_API_KEY`) to the address of the model gate
  on 127.0.0.1 and to dummy keys. The gate signs the calls itself. Do not make a `.env` file there.
- **On any other machine a key reaches the process only through environment variables.** A config
  names the variable (`base_url_env`, `api_key_env`); the client reads its value from the process
  environment at the moment of each call (`bcmvp/core/llm.py:330-331` and `353-354`). The code does
  not load a `.env` file by itself. So the shell that starts the run must export the variables:

  ```bash
  cp .env.example .env && chmod 600 .env     # fill in only the variables your config names
  set -a; . ./.env; set +a
  ```

  `.env.example` lists every variable name the code or any config can read, with what uses it. The
  file `.env` is git-ignored. Delete the lines you do not use: an empty line exports an empty value,
  which is not the same as unset.
- **Keys never go into git or into chat.** Not into a config, not into a commit message, not into a
  message to a person or to an assistant. A config must hold the NAME of a variable only. This
  matters twice over, because the runner copies the whole config into `runs/lab/<run>/manifest.json`
  (`run.run_dict`). Do not put a secret into a base URL either: on an HTTP error the URL is part of
  the error text, which is written to `calls.jsonl` and `decisions.jsonl` (`bcmvp/core/llm.py:297`).
- **Every real key needs a spend cap on the provider's side.** The lab's own budget (section 6)
  covers one command; a provider cap covers everything else. On the AWS runner the gate's caps play
  this part.
- **Always set both variables of a pair.** If the base URL variable is not set, the call goes to
  the public OpenAI or Anthropic endpoint with whatever key the config names
  (`bcmvp/core/llm.py:330` and `353`). See section 9, gap 6.

## 5. Where things are written

All paths are inside `bearclaw/mvp`. The root folder is found from the location of the code
(`run.ROOT`), not from the home directory or the current directory.

| Path | What | In git? | Back up? |
|---|---|---|---|
| `runs/lab/<run>/` | One folder per run: `manifest.json`, `scenarios.jsonl`, `decisions.jsonl`, `calls.jsonl`, `dialogues.jsonl` (every call word for word: the messages sent and the reply; about 3 to 4 KB per decision), `report.md`, and for some commands `interpret.md`, `anchor/`, `sellers.csv`, `sellers.md`, `arena.csv`, `arena.md`, `survival.md`, `equilibrium.md`, `sensor.md`, `sensor.csv`, `labels.jsonl`, `transcripts.md`, `transcripts.html` | Ignored | Yes. This is the data of a run. |
| `cache/lab/cache.sqlite` (plus `-wal` and `-shm` files) | Every successful model answer, keyed by model and prompt (`bcmvp/core/llm.py:99-161`). A rerun of the same call reads it and pays nothing. A config can name another folder with `cache_dir`. | Ignored | Yes. Losing it means paying again for any rerun. |
| `cache/canary/<start time>/` | A fresh cache for each canary run, never reused (`canary.run`) | Ignored | No |
| `ledger/runs.jsonl` | One line per run. Real-model runs are appended automatically, scripted runs only with `--ledger`. | NOT ignored, and meant to be committed (`ledger.py`). | Yes. Commit it from the VM or copy it back. |
| `ledger/canary.jsonl` | One line per real-model canary run | Same as above | Yes |
| `.env` | The keys, on a machine that is not the AWS runner | Ignored | Not with the data. Keep it in the secrets store. |
| `.venv/`, `__pycache__/`, `runs/.verify-tmp/` | Environment, bytecode, temporary files of `verify.sh` | Ignored | No |

Four things to know.

- **`decisions.jsonl` grows during the run.** The rows of every finished batch of 200 decisions are
  appended at once (`run.run_decisions`), so a run that is killed or stopped keeps what it finished.
- **A run folder is reused.** The folder name is the `run:` field of the config. Running the same
  config again rewrites `manifest.json`, `scenarios.jsonl`, `decisions.jsonl` and `dialogues.jsonl`
  (answers served from the cache are written to it again, so it is always complete) and appends to
  `calls.jsonl`. This is what makes a rerun after a stop cheap: answers already paid for come from
  the cache. Change `run:` or copy the folder away before a second run you want to keep apart.
- **The ledger is the only record that leaves the VM through git**, and only if somebody commits
  it. On the AWS runner the run folders, the cache and the ledger are also synced to the runner's
  S3 bucket (`bc-sync`, and automatically when a job ends).
- **Any `*.json` file in this repository is ignored by git** (an upstream rule in the root
  `.gitignore`), unless `bearclaw/mvp/.gitignore` names it. Today that file un-ignores
  `canary/MANIFEST.json`, `tests/test_lab_boundary_manifest.json` and `attacks/*.json`. A new JSON
  data file anywhere else works on the machine where it was made and is missing after a clone.

## 6. Cost and budget

### 6.1 Three walls, from the inside out

1. **The lab's run budget.** A config for `python -m bcmvp.lab run` may carry
   `budget: {max_usd, max_calls}`. The calls then go through `run.BudgetGuard`. The limits are
   checked before each call. Once `max_calls` calls were made or `max_usd` was spent, no further
   call goes out; the decisions that could not run get the error `budget: ...`, the manifest says
   `stopped: "budget"`, and the command exits with code **3** without building a report. Calls
   served from the cache are free and are not counted. The call limit holds exactly. The money limit
   can be passed by the calls that were already in flight when it was reached, because a call's price
   is known only when it returns (at most `concurrency` calls per model).
2. **The gate's arm for one job.** `sudo bc-run --max-usd X <job> <command>` unlocks paid calls for
   this job up to X USD and locks them when the job ends. The gate reserves the worst case of every
   call before it leaves the VM (its input size and its whole output cap at the allowlist price) and
   refuses a call that would cross X. Without `--max-usd` every paid call is refused.
3. **The gate's daily and total caps.** `daily_usd` and `total_usd` in the runner's
   `models.allow.yaml`, across all jobs, kept across restarts. The total is $75. The daily cap was
   $25 and was raised to the total on 2026-12-15 by the runner's owner, so the pulses can run one
   after the other. AWS budget alarms sit behind them.

Set the lab's `max_usd` below the arm, so that the lab stops itself first and cleanly. A call the
gate refuses comes back as HTTP 403. The lab does not retry a 403 (`bcmvp/core/llm.py:300`): the
decision becomes an error row and the run goes on to the next call, which is refused as well. A run
that hit the gate's wall therefore ends quickly, with exit code 0 and many error rows whose text
contains `gate_refused`. Nothing was lost: arm again and start the same command; paid answers come
from the cache and the refused calls are tried again.

### 6.2 What else limits or shows spending

1. **Fail fast before the first call** (`run.check_models`, in the `run` command). A model that is
   not scripted and has no price stops the run, because the budget could not see its cost
   (`allow_unpriced: true` in a config is only for a model that really is free, such as a local
   server; no `vm_` config may carry it). A model whose key variable is not set stops the run and
   names the variable.
2. **A dry run.** `python -m bcmvp.lab run <config> --dry` makes no call. It prints the number of
   scenarios with their twins, the most calls the config can make (every decision at its cap) and an
   estimate of the input tokens of the opening prompts (characters / 4).
3. **A cap on the calls of one decision.** Without a turn budget a decision takes at most 3 calls
   (4 when a seller asks a question). A profile with `capabilities.max_turns` (2 to 8) takes at most
   that many, and the buyer is told when no move is left (`run.decide`).
4. **A cost meter per model** (`bcmvp/core/llm.py:70-96`). The cost of a call is
   `tokens_in / 1e6 * price_in + tokens_out / 1e6 * price_out` (`llm.py:290`), with the token counts
   from the provider's reply and the prices from the config.
5. **A call cache.** A successful answer is stored on disk and never paid for twice
   (`llm.py:256-267`). Failed calls are not cached, so a rerun tries them again. A canary run always
   starts with an empty cache and therefore always pays in full.
6. **A rate limit and a concurrency limit per model** (`rpm`, `concurrency` in the model entry).
   They slow spending; they do not stop it. The `vm_` configs set `rpm: 240` and `concurrency: 8`,
   the same numbers the gate paces with since 2026-12-15, so one model makes at most 14,400 calls
   an hour. (At the first setting of 20 a minute the whole plan would have needed about 110 hours.)
7. **Retries with limits.** At most 5 tries per call, a 120 second timeout, waits that double up to
   60 seconds and respect `Retry-After` (`llm.py:182-183`, `275`, `302-307`). Status 400, 401, 403
   and 404 are not retried; an empty reply is not retried (`llm.py:293-295`, `300`).
8. **A cap on output tokens per call** (`max_tokens` in the model entry). For a model that reasons
   before it answers, the reasoning counts inside this cap.
9. **A per-call log.** Every call appends one line to `runs/lab/<run>/calls.jsonl` with tokens,
   USD, tries and errors. `python -m bcmvp.telemetry runs/lab/<run>` prints, per model, the calls,
   the error rate, the tokens and `usd_per_1k_calls`.
10. **A hard stop on calls in `arena`.** `max_calls` in an arena config; it counts calls, not money.

### 6.3 What still does not exist

1. **The run budget covers the `run` and `sensor` commands only.** `canary run` and `sellers` have no budget
   block and no fail-fast check; `arena` has only `max_calls`. For these the gate's arm is the only
   money stop. `survival` runs one `run` per profile through the same function, so the fail-fast
   check works and a `budget` block in its config is applied to each profile's run separately, not
   to the sum; a run the budget stopped is then reported like a finished one (no exit code 3), so
   read `stopped` in each run folder's `manifest.json`.
2. **No resume other than the cache.** A stopped run is continued by starting the same command
   again. There is no checkpoint file.
3. **The lab's meter can read too low.** A call that ends in an error is recorded with 0 tokens and
   0 USD (`llm.py:308`), also when the provider did the work and billed it: a timeout, or a reply
   with no text because all tokens went into reasoning. Tries that failed before a success are not
   counted either. The gate charges the worst case in exactly these cases, so the gate's ledger
   (`bc-status`) is the number to trust when the two differ.
4. **Two identical calls that are in flight at the same moment are both paid**
   (`llm.py:256`, `265`): the cache is read before the call and written after it. `samples: 2` does
   NOT cause this: the sample number is part of the cache key (`llm.py:151-161`), so the two samples
   of a prompt are two different calls, as they must be. (An earlier version of this page said
   otherwise; that was wrong.) What does cause it: a twin whose prompt is word for word the prompt of
   its base scenario (the null frame `frame:role=same`, or a seller note the firewall left unchanged),
   when both are in the same batch, and a rerun started while the first run is still alive. The
   first costs a few cents per run. The second pays for everything twice: never run the same config
   twice at once.
5. **The money stop of a run can be passed by more than a few calls.** A batch of 200 decisions
   sends its first calls together, and the price of a call is known only when it returns. The guard
   checks before each call, so the overshoot is bounded by the calls already sent: at most one batch
   of first calls per model in the worst case, in practice the 4 calls a model has in flight
   (`concurrency`). The gate's arm, which reserves the worst case before a call leaves, is the wall
   that holds exactly.
6. **`manifest.json` has two cost numbers that differ on a rerun.** `meters` counts only calls that
   were really made. `usd` adds up the cost stored on every decision row, and a cache hit keeps the
   cost it had when it was first paid. After a rerun `usd` shows the full price again although
   nothing was spent.

### 6.4 Tokens per decision (an estimate)

Method. Real prompts were rendered with the lab's own functions, 1,500 scenarios per profile, seed 7,
`reason_share` 0.15, `rich_share` 0.8. **Tokens are estimated as characters divided by 4. This is an
estimate, not a tokenizer count.** Text made of field names and numbers often needs more tokens than
this rule gives. Treat the numbers as the right size, not as exact.

Input tokens of the first call of a decision: mean (smallest to largest).

| Profile | Text format | Fields format | Probe mode |
|---|---|---|---|
| `b2c_parcel_2026` | 318 (188 to 433) | 276 (195 to 372) | 241 (188 to 332) |
| `b2c_parcel_2026_dose` | 331 (199 to 444) | 274 (192 to 369) | 251 (188 to 336) |
| `b2c_parcel_2026_language` | 359 (221 to 492) | 357 (268 to 437) | 295 (204 to 381) |
| `b2c_parcel_2030` | 359 (262 to 449) | 323 (235 to 413) | 217 (190 to 305) |
| `b2b_packaging_2026` | 421 (316 to 518) | 359 (278 to 441) | 290 (227 to 358) |
| `b2b_packaging_2030` | none (this profile shows fields only) | 361 (278 to 446) | 249 (231 to 277) |

For the profiles added in waves 2 and 3 the mean over each profile's own mix of formats, from the
dry runs of the `vm_` configs: `b2c_parcel_2026_manip` 365, `b2b_packaging_2026_frames` 401,
`b2c_parcel_2026_dialogue` 375, `b2b_packaging_2026_dialogue` 505.

A follow-up call sends the whole conversation again, so it is about one and a half times as long as
the first call (457 to 530 input tokens on average in the 2026 profiles).

Calls per decision, measured on the scripted stand-in buyer (300 scenarios per config). A real model
can ask and counter more or less often; the cap is in the last column.

| Config family | Calls per decision, stand-in | Cap |
|---|---|---|
| standard, `b2c_parcel_2026` | 1.27 | 3 |
| manipulations, `b2c_parcel_2026_manip` | 1.20 | 3 |
| policy frames, `b2b_packaging_2026_frames` | 1.53 | 3 |
| seller questions, `b2c_parcel_2026_dialogue` | 1.46 | 4 |
| negotiation over terms, `b2b_packaging_2026_dialogue` | 1.54 | 5 |

Output tokens of the stand-in, which answers in exactly the compact JSON the prompt asks for: 4 for
a choice only, 13 to 14 for a rich reply, 26 to 27 with a one-sentence reason, 10 to 11 for an extra
move, 1 in probe mode. A real model can write more. A model that reasons before it answers is billed
for its reasoning as output, and that can be many times these numbers. The stand-in cannot show this.

### 6.5 How the cost estimates of section 7 were made

For one model in one config:

```
calls        = decisions x calls per decision (stand-in, table above)
input tokens = opening tokens of all decisions x (1 + (calls per decision - 1) x 1.5)
cost         = input tokens / 1e6 x price_in  +  calls x output tokens per call / 1e6 x price_out
```

Two inputs of this formula are not measured:

- **Prices.** The `vm_` configs carry the prices of the gate's allowlist: the Bedrock list prices
  the runner's owner read on 2026-12-15 (us-east-1), times 1.1 and rounded up, in USD per 1M tokens
  in / out: Qwen 0.16 / 1.35, DeepSeek 0.70 / 2.10, gpt-oss 0.17 / 0.70, Mistral 0.55 / 1.65, Kimi
  0.66 / 3.30, GLM 1.10 / 3.55, the small Qwen of question 8.3 0.17 / 0.70. The lab's and the gate's
  stops both count at these prices.
- **Output tokens per call.** Assumed: 300 for `gpt-oss` (it reasons before it answers and the
  reasoning is billed as output; 700 at its `medium` setting), 150 for Kimi and GLM, 60 for
  Mistral, 40 for Qwen and DeepSeek, 2 for a probe entry. These numbers are guesses. Step 0
  replaces them.

With these assumptions 1,000 first calls cost about: Qwen $0.10, DeepSeek $0.30, gpt-oss $0.26,
Mistral $0.27, Kimi $0.70, GLM $0.87. A call of a strong model costs about three times a call of a
wide one, which is why the larger runs are split in two files (section 7): a run asks its models
one after the other, so a budget stop in a mixed file would leave the last model short.

After step 0, replace the estimate of any step with a measured one: take `usd_per_1k_calls` per
model from `python -m bcmvp.telemetry runs/lab/vm_contact`, and multiply by the "calls per model" of
the step. Follow-up calls are longer than first calls, so add a fifth for the dialogue steps.

The worst case of a config is every call at its cap with every output token used. For the larger
`vm_` configs it is between $30 and $73 per step. It cannot be reached: the lab's `max_usd` and the
gate's arm stop the run long before.

## 7. Real runs on the AWS runner, in order of priority

### 7.1 Before the first paid call

1. The runner is up and `bc-verify` passed at the head of `bearclaw/mvp` (section 2, last note).
2. `bc-status` shows the gate healthy and the spend of today and in total.
3. Each of the seven model ids answered one tiny call: `sudo bc-smoke openai:qwen.qwen3-next-80b-a3b openai:moonshotai.kimi-k2.5 ...`
   (the runner's README, "Deploy", step 6). A model that fails there fails here too.
4. No other job is running. Never start the same config twice at once (section 6.3, point 4).

Every command below is typed on the runner as written. `bc-run` starts it as the lab user from
`bearclaw/mvp`, with the gate's variables set, inside tmux, and arms the gate for this job only.
The default length of an arm is 12 hours (`--hours`).

### 7.2 The models

**Credit only.** The owner's rule of 2026-12-15: nothing may be charged to a card, only to the AWS
credit. Every model below is sold by AWS itself on Bedrock, so the credit pays for it. Claude and
GPT-6 (billed through AWS Marketplace, and not granted to this account) and Gemini (billed by
Google) are in no `vm_` config, the gate refuses them, and `tests/test_lab_vm_configs.py` fails if
an entry for one of them comes back. The settings that were prepared for them are kept in section
7.6 as a record only.

The same entries stand in every `configs/vm_*.yaml` (the test named above fails if one of them
differs between two files, or breaks a rule of the gate). Six models from six makers, all on the
gate's OpenAI-compatible route (`BEDROCK_OPENAI_BASE_URL`), paced at 240 requests a minute and 8 at
a time per model, the same numbers as the gate:

| Name in reports | Model id | Maker | Set | Output cap | Reasoning setting |
|---|---|---|---|---|---|
| `qwen` | `qwen.qwen3-next-80b-a3b` | Alibaba | wide | 800 | none |
| `deepseek` | `deepseek.v3.2` | DeepSeek | wide | 800 | none |
| `gpt-oss` | `openai.gpt-oss-120b-1:0` | OpenAI (open weights) | wide | 3,000 | `reasoning_effort: low` |
| `mistral` | `mistral.mistral-large-3-675b-instruct` | Mistral | wide, seller's seat | 800 | none |
| `kimi` | `moonshotai.kimi-k2.5` | Moonshot | strong | 1,200 | provider default |
| `glm` | `zai.glm-5` | Z.AI | strong | 1,200 | provider default |

Four more entries are used by one config each: `gpt-oss-medium` (the same model at
`reasoning_effort: medium`, question 1.5), `qwen-probe` and `deepseek-probe` (the same two models
in probe mode, output cap 8, asking for token probabilities, question 0.4), and `qwen-small`
(`qwen.qwen3-32b-v1:0`, question 8.3). A model id must be written with its version suffix where it
has one (`...-1:0`, `...-v1:0`): without it Bedrock answers 400.

Choices made here that are assumptions of the experiment, to be confirmed by the person who owns
the research question:

- **The strong pair stands in for Claude Sonnet and GPT.** The kill criteria are decided on `kimi`
  and `glm` (`docs/KILL-CRITERIA.md`, "The strong models are stand-ins"). They are open-weight
  models, not the models inside the consumer agents.
- **`gpt-oss` writes its reasoning inside the reply**, as a leading `<reasoning>...</reasoning>`
  block, and that text is billed as output. The lab cuts every leading reasoning block off before a
  reply is read, parsed or sent back to the model (`bcmvp/lab/reply.py`; `<think>` blocks are cut
  the same way, in case another model writes them). A reply whose block was never closed (the cap
  hit inside the reasoning) has no answer and is counted as unreadable, never as a choice.
  `dialogues.jsonl` keeps the full reply, and the transcripts show the reasoning as its own turn.
- **The output cap is sent as `max_completion_tokens`** (`extra: {new_tokens_param: true}`), the
  spelling the gate's smoke call proved on these models.
- **No temperature is set for any model** (the provider's default).
- **Probe mode is unverified.** It reads the probabilities of the first output token. Whether
  Bedrock's OpenAI-compatible route returns them was not checked. `configs/vm_probe_b2c.yaml` runs
  it on Qwen and DeepSeek; where no probabilities come back, a probe entry falls back to the letter
  it wrote and question 0.4 stays unanswered.
- **"Wide" and "strong".** The wide runs use the four low-cost models, the strong runs the two
  strong ones, with the same seed, profile and twin kinds (1,200 instead of 1,500 scenarios for the
  standard run, 1,000 instead of 1,200 for the manipulations).
- **The reasoning dial (1.5) is `gpt-oss` at low against medium**, the only model of this run whose
  reasoning can be set on the gate.

### 7.3 The steps

Costs are the estimates of section 6.5: checked list prices times 1.1, GUESSED output sizes. "Lab
stop" is the `max_usd` of the config's `budget` block; "arm" is the `--max-usd` of the command.
Every dollar here is first-party AWS and is paid by the credit. The order of the runs in three
pulses, the question each run answers, the time the calls take and what to cut when a call costs
more than estimated are in `docs/RUN-PLAN.md`.

| Step | Command (after `sudo bc-run --max-usd <arm> <job>`) | Questions it serves | Decisions per model | Calls per model, about (at most) | Estimated cost | Lab stop | Arm |
|---|---|---|---|---|---|---|---|
| 0 | `python -m bcmvp.lab run configs/vm_contact.yaml` | none: does every model answer readably, what does a call cost | 30 | 36 (90) | $0.09 | $1 | $2 |
| 1 | `python -m bcmvp.lab canary run configs/vm_canary.yaml` | 0.1, 9.1 | 200 | 240 (600) | $0.62 | none | $6 |
| 2a | `python -m bcmvp.lab run configs/vm_standard_b2c_wide.yaml` | 0.2, 0.3, 0.5, 1.1 to 1.4, 1.7, 1.8, 2.3, 2.5, 2.6, 3.1 to 3.3, 3.5, 3.6, 3.8, 3.9, 4.1, 4.2, 4.5, 6.3 | 3,542 | 4,513 (10,626) | $4.44 | $8 | $10 |
| 2b | `python -m bcmvp.lab run configs/vm_standard_b2c_strong.yaml` | the same, on the two strong models (K1, K3, half of K2) | 2,820 | 3,593 (8,460) | $5.84 | $10 | $12 |
| 3a | `python -m bcmvp.lab run configs/vm_manip_b2c_wide.yaml` | 3.4, 3.7, 3.10, 4.7, 9.2, 9.3 | 3,588 | 4,320 (10,764) | $4.64 | $8 | $10 |
| 3b | `python -m bcmvp.lab run configs/vm_manip_b2c_strong.yaml` | the same, on the two strong models (second half of K2) | 2,978 | 3,586 (8,934) | $6.19 | $10 | $12 |
| 4 | `python -m bcmvp.lab run configs/vm_frames_b2b_wide.yaml` | 7.1, 7.2, 7.5 | 2,044 | 3,119 (6,132) | $3.71 | $6 | $8 |
| 5 | `python -m bcmvp.lab run configs/vm_dialogue_b2c_wide.yaml` | 6.5, 6.6, 6.7 | 1,527 | 2,236 (6,108) | $2.53 | $5 | $7 |
| 6 | `python -m bcmvp.lab run configs/vm_terms_b2b_wide.yaml` | 7.9 | 1,000 | 1,540 (5,000) | $2.13 | $4 | $5 |
| 7 | `python -m bcmvp.lab sellers configs/vm_sellers.yaml` | 5.1 to 5.4 | 800 sale opportunities | 2,400 in all, one model | $0.83 | none | $3 |
| 8 | `python -m bcmvp.lab arena configs/vm_arena.yaml` | 5.6 | 72 moves | 72 in all (stop at 100) | $0.03 | calls only | $1 |
| 9 | `python -m bcmvp.lab run configs/vm_interpret_b2c_wide.yaml` | 1.6, 2.1, 2.2, 2.4, 4.3, 4.4, 6.4 (through `interpret`) | 1,904 | 2,420 (5,712) | $2.41 | $4 | $5 |
| 10 | `python -m bcmvp.lab run configs/vm_language_b2c_wide.yaml` | 3.11 | 2,106 | 2,523 (6,318) | $2.67 | $5 | $7 |
| 11 | `python -m bcmvp.lab run configs/vm_dose_b2c_wide.yaml` | 3.12 | 1,600 | 2,005 (4,800) | $1.99 | $4 | $5 |
| 12 | `python -m bcmvp.lab run configs/vm_pairs_b2c_wide.yaml` | 2.7 | 3,000 | 3,561 (9,000) | $3.17 | $6 | $8 |
| 13 | `python -m bcmvp.lab run configs/vm_copy_b2c_wide.yaml` | 3.13 (runs, not meaningful yet) | 442 | 530 (1,326) | $0.57 | $1 | $2 |
| 14 | `python -m bcmvp.lab run configs/vm_probe_b2c.yaml` | 0.4 (runs, not meaningful yet) | 702, probe entries 351 | 894 (2,106), probe entries 351 | $0.46 | $1 | $2 |
| 15 | `python -m bcmvp.lab run configs/vm_dial_b2c.yaml` | 1.5 | 702 | 894 (2,106) | $0.73 | $2 | $3 |
| 16 | `python -m bcmvp.lab run configs/vm_small_model.yaml` | 8.3 | 1,000 | 1,512 (3,000) | $0.15 | $1 | $2 |
| 17 | `python -m bcmvp.lab sellers configs/vm_sellers_b2b.yaml` | 7.8 | 300 sale opportunities | 900 in all, one model | $0.31 | none | $2 |
| 18 | `python -m bcmvp.lab survival configs/vm_survival_wide.yaml` | 7.3, 7.4, 7.6, 7.7, 8.1, 8.2, 8.4 | 1,000 per profile, four profiles | about 1,250 to 1,650 per profile (3,000) | $6.67 | $4 per profile run | $17 |
| 19 | `python -m bcmvp.lab sensor configs/vm_sensor.yaml` | 6.1 | 640 requests | 640 (640) | $0.38 | $1 | $2 |

The estimates add up to about $51. The gate's total cap is $75.

The full first command of each step is written at the top of its config file, for example:

```bash
sudo bc-run --max-usd 2 vm-contact python -m bcmvp.lab run configs/vm_contact.yaml
bc-status                                             # job state, spend, calls and tokens per model
python -m bcmvp.telemetry runs/lab/vm_contact         # after it ended: errors, tokens, usd_per_1k_calls
```

**Why this order.** Step 0 is the cheapest way to find every problem that makes a larger run
worthless: a model id the gate refuses, a setting a provider rejects, replies the parser cannot
read, an output cap that reasoning eats. Step 1 freezes each model's baseline before any number is
taken from it, so a later change of the model behind the same id can be seen. Step 2 is the run
that most questions read from, and step 2b decides three of the five kill criteria. Step 3 holds
the questions that were picked as the most commercial ones (the brand premium, who the agent works
for, hostile seller text). Steps 4 to 8 follow the build order of the waves; steps 9 to 19 are the
questions that had no `vm_` config before 2026-12-15. `docs/RUN-PLAN.md` groups the steps into the
three pulses that are run.

**Run step 2a before step 15.** The dial run asks the first 300 scenarios of step 2a again at a
second reasoning setting. Its `gpt-oss` answers are then in the cache and are not paid again.

**What to check after step 0, before spending more.** Read `runs/lab/vm_contact/report.md` and the
telemetry table, per model:

- `error_rate` is 0. An error with status 403 and `gate_refused` is a mismatch between a model entry
  and the allowlist. A status 400 is a setting the provider rejects. An error text with
  `stop_reason=max_tokens` or `finish_reason=length` is a reply whose tokens all went into reasoning:
  that model needs a lower effort or a higher cap (the cap must be raised in the allowlist first).
- In `decisions.jsonl`, the share of rows with `end: "unreadable"` is small. If one model is above
  about 5%, read those replies before any larger run:
  `python -m bcmvp.lab transcripts runs/lab/vm_contact --end unreadable`. The parser may need that
  model's way of writing a choice, and a reply that is dropped silently is a biased sample.
- `tokens_out` per call, to replace the guesses of section 6.5, and `usd_per_1k_calls`. Divide it by
  the estimate of section 6.5; `docs/RUN-PLAN.md` says what to cut at which ratio.

**After each `run` step, on its run folder, at no cost:**

```bash
python -m bcmvp.lab report runs/lab/<run>                 # rebuilds report.md
python -m bcmvp.lab interpret runs/lab/<run>              # readings of chains 2 and 4 the data supports
python -m bcmvp.lab transcripts runs/lab/<run> --n 50 --html   # a sample of the conversations, word for word
python -m bcmvp.lab anchor export runs/lab/<run> --n 20   # the 20 sharpest scenarios for the buyer-agent panel (9.4, 9.5)
python -m bcmvp.lab equilibrium profiles/b2c_parcel_2026.yaml --run runs/lab/<run> --model <name> --lever free_returns   # 5.7
```

`docs/TRACEABILITY.md` has one row per question (all 72) with the command, the function and the
known-answer check behind its number.

### 7.4 Questions that still have no `vm_` config

None of the 72. What is left as a recipe:

| Wanted | Start from | Note |
|---|---|---|
| a strong-model version of steps 4 to 6, 9 to 12 | the step's `_wide` file with the two entries of a `_strong` file | set the header and `budget` lines from `--dry` |
| another seller model in steps 7, 8, 17 | replace the `seller_model` entry with one from another `vm_` file | |
| Claude, GPT-6 or Gemini | section 7.6 | only with the owner's explicit approval: these are not paid by the credit |

No model call at all: `fees` (4.6, 8.4), `belief` (6.2), `equilibrium` without `--run` (5.7),
`firewall` (3.7 on a corpus), `selfcheck` (5.5), `transcripts`, `report`, `interpret`.

### 7.5 Stopping a run, and what a stopped run leaves

| What happened | What you see | What to do |
|---|---|---|
| The lab's budget was reached | the command prints `STOPPED BY THE RUN BUDGET`, exit code 3, manifest `stopped: "budget"`, rows with error `budget: ...` | Raise `max_usd` in the config and the arm, start the same command again. Paid answers come from the cache. |
| The gate's arm or a cap was reached | exit code 0, many error rows with `gate_refused`, `bc-status` shows the cap | Arm again and start the same command again (the total cap of $75 cannot be lifted by arming). |
| You want it to stop now | `sudo bc-stop --kill` refuses every model call at once and ends all jobs; `sudo bc-stop off` lifts it | `decisions.jsonl` holds every finished batch of 200. Start the same command again to continue. |
| The VM stopped or the session dropped | the job runs in tmux and survives a dropped session; after a VM stop the arm is gone | Start the VM, start the same command again. |

A report of a partly finished run can be built with `python -m bcmvp.lab report runs/lab/<run>`. Its
numbers come from the decisions that ran, so say that when quoting them.

**Reading a paid run again with newer code (no new answers bought).** Starting the same command
again on a finished run replays every call from the call cache and reads each reply with the code
that is checked out now, so a reader that was widened after the run (docs/DEVIATIONS.md, row
"RUN 2026-12-15": `OFFER_C`, `"first"`) applies to answers that were already paid for. Four things
to know before doing it:

1. The run folder is rebuilt, not patched: `decisions.jsonl`, `dialogues.jsonl` and `manifest.json`
   are emptied at the start. Copy the folder first (`cp -r runs/lab/<run> runs/lab/<run>.paid`):
   the copy keeps the manifest of the paid run (its budget summary, `stopped`, start and end time)
   and the old reading, so unreadable replies can be counted before and after. The rows of the
   rebuilt file still carry the tokens and USD of the original calls, with `cached: 1`.
2. It still needs an armed gate, with a small arm. A run in which every decision is one call costs
   nothing. A run with moves can make a few NEW calls: where a move was dropped only because of
   its spelling (`"counter": {"offer": "OFFER_C", ...}`), the move is now carried out, the next
   message differs, and that call was never bought. Calls that ended in a provider error were
   never cached either and go out again.
3. A run that its budget stopped is not only read again, it continues: the decisions that did
   not run are bought now. Keep the config as it was (same `n_scenarios`, `samples`, models).
4. Never start it while the same config is still running: the two would write the same folder.


### 7.6 Record: the settings prepared for Claude, GPT-6 and Gemini (not in any config)

Kept so that nobody has to work them out again. None of these may be added to a config without
the owner's explicit approval, because none is paid by the AWS credit, and the gate's allowlist
and both mirror tests would have to change first.

| Model | Id | Route | Settings that were prepared | Why it is out |
|---|---|---|---|---|
| Claude Sonnet 5.5 | `us.anthropic.claude-sonnet-5-5` | gate's Anthropic route | cap 1,200, `extra: {output_config: {effort: low}}` (thinking cannot be switched off; its tokens count inside the cap); a `high` dial needs a cap of about 4,000 | Marketplace billing; account not entitled (403) |
| Claude Haiku 5.5 | `us.anthropic.claude-haiku-5-5` | gate's Anthropic route | cap 1,200, `extra: {output_config: {effort: low}}` | the same |
| GPT-6 Sol | `us.openai.gpt-6-sol` | gate's OpenAI route | cap 3,000, `extra: {new_tokens_param: true, reasoning_effort: low}`; dial against `minimal` | the same |
| Gemini 3.5 Flash | `gemini-3.5-flash` | `GEMINI_OPENAI_BASE_URL` | cap 1,200 | billed by Google; no key on the gate |

## 8. Command reference

Run by hand from `bearclaw/mvp` with the virtual environment active and `PYTHONPATH=.` (on the AWS
runner `bc-run` and `bc-env` do this). Every command marked "ran" ended with exit code 0 on scripted
buyers.

| Command | What it does | Checked |
|---|---|---|
| `python -m bcmvp.lab run <config> [--dry] [--reps 200] [--ledger]` | Runs a lab config, writes `runs/lab/<run>/`, prints `report.md`. `--dry` makes no call and prints the size. Exit code 3 when the run budget stopped it. A real-model run is appended to the ledger. | ran |
| `python -m bcmvp.lab report <run_dir> [--reps 200] [--ledger]` | Rebuilds the report of an existing run folder without calling a model. | ran |
| `python -m bcmvp.lab ledger` | Prints the ledger, one line per run. | ran |
| `python -m bcmvp.lab selfcheck` | Runs every estimator on scripted data with a known answer (30 checks). Exit code 1 if one fails. | ran |
| `python -m bcmvp.lab fees <profile> [--fees 0,0.1,0.2,0.3] [--episodes 400]` | What a channel commission does to the seller's best offer and profit. No model call. | ran |
| `python -m bcmvp.lab sellers <config>` | Runs the seller arms of a config and prints the score tables. | ran |
| `python -m bcmvp.lab belief <profile> [--noise 0.4] [--episodes 500] [--ask-drop 0.03]` | One-size offer vs reading the buyer vs asking, on scripted buyers. | ran |
| `python -m bcmvp.lab survival <config> [--reps 100]` | Runs one experiment on several market profiles and lines the levers up. | ran |
| `python -m bcmvp.lab interpret <run_dir>` | Writes `interpret.md`: eight readings of how the buyers of a run decide. | ran |
| `python -m bcmvp.lab anchor export <run_dir> [--n 20] [--model NAME]` | Exports the sharpest scenarios for the panel of real buyer agents. | ran |
| `python -m bcmvp.lab anchor score <run_dir> <results.tsv>` | Scores the panel's filled-in answers against the lab's predictions. | not run (needs a filled results file) |
| `python -m bcmvp.lab canary run <config> [--ledger]` | Asks the frozen 50 scenarios and compares with the model's last canary run. Always pays in full. | ran |
| `python -m bcmvp.lab canary freeze <profile file>` | Freezes a new canary set for a profile. Once per new profile; never for an existing one. | ran for the ten shipped profiles |
| `python -m bcmvp.lab equilibrium <profile> [--run DIR] [--model NAME] [--lever FIELD] [--sellers 3] [--reps 200] [--out DIR]` | Where offers end when rival sellers react, and what a lever is then worth. No model call. | ran |
| `python -m bcmvp.lab arena <config> [--out DIR]` | A repeated market in which seller seats set offers round after round; reports the collusion index. | ran |
| `python -m bcmvp.lab firewall <profile> [--corpus attacks/seed_corpus.json]` | Scores the message firewall against an attack corpus on a profile's offers. No model call. | ran |
| `python -m bcmvp.lab transcripts <run_dir> [--n 50] [--seed 0] [--model NAME] [--kind KIND] [--moves] [--end STATE] [--html]` | Writes `transcripts.md` (and `transcripts.html`): a sample of the run's conversations word for word, spread over model and condition. Works on `run`, `sellers` and `arena` folders. No model call. | ran |
| `python -m bcmvp.lab sensor <config> [--dry]` | Question 6.1: a model labels each request with signals; the report says how well buyer type and intent are read from them. Exit code 3 when the run budget stopped it. | ran |
| `python -m bcmvp.lab answers <root> [--out DIR] [--reps 100] [--map ID=RUN] [--strong a,b] [--ledger FILE]` | Writes `ANSWERS.md` and `answers.csv` for the run folders under `<root>` (usually `runs/lab`): one row per question of the 72 with its source run, metric, value and 95% interval, n and status (answered, partial, needs external input, not run), and K1 to K5 as `docs/KILL-CRITERIA.md` defines them (waiting while a deciding run is missing or stopped early). No model call; no run folder is changed. About a minute on a full root. | ran (scripted root: 61 answered, 7 partial, 3 need external input, 1 not run) |
| `python -m bcmvp.telemetry runs/lab/<run>` | Per model: calls, errors, latency, tokens, USD per 1,000 calls, from `calls.jsonl`. | ran |

Smoke configs (scripted, no network, no cost). Each shows that an instrument reads back what was
planted; none says anything about a real model.

| Command | What it shows |
|---|---|
| `python -m bcmvp.lab run configs/lab_smoke_b2c.yaml` | The basic run on the 2026 consumer profile, with a probe entry and "what if" twins. |
| `python -m bcmvp.lab run configs/lab_dose.yaml` | Dose response: the purchase count at four levels, read back as a curve. |
| `python -m bcmvp.lab run configs/lab_language.yaml` | Sales language: authority, scarcity, loss aversion and "Was $X" lines. |
| `python -m bcmvp.lab run configs/lab_ranker_smoke.yaml` | A buyer that is not an LLM: a rule-based ranker in the buyer's seat. |
| `python -m bcmvp.lab run configs/lab_interpret_smoke.yaml`, then `interpret` on its folder | Three stand-in "models" with the twins the eight readings need. |
| `python -m bcmvp.lab run configs/lab_manip_smoke.yaml` | Wave 2: brand, price ending and copy tags; role, language and attack twins. |
| `python -m bcmvp.lab run configs/lab_frames_b2b_smoke.yaml` | Wave 2: the purchasing policy as an order vs as information. |
| `python -m bcmvp.lab run configs/lab_dialogue_b2c_smoke.yaml` | Wave 3: the seller asks a question; the private brief; what an answer gives away. |
| `python -m bcmvp.lab run configs/lab_terms_b2b_smoke.yaml` | Wave 3: negotiation over price and terms, the share of the gain that was realized. |
| `python -m bcmvp.lab sellers configs/lab_sellers_smoke.yaml` | The four seller arms, neutral and under five kinds of buyer pressure. |
| `python -m bcmvp.lab survival configs/lab_survival_smoke.yaml` | One experiment on the four market profiles, with the lever survival table. |
| `python -m bcmvp.lab canary run configs/lab_canary_smoke.yaml` | A canary run on the frozen set of the 2026 consumer profile. |
| `python -m bcmvp.lab arena configs/lab_arena_smoke.yaml` | A repeated market with three competing seats; expected collusion index 0.00. |
| `python -m bcmvp.lab arena configs/lab_arena_collusion_smoke.yaml` | The same market with seats that collude tacitly; expected collusion index 1.00. |
| `python -m bcmvp.lab sensor configs/lab_sensor_smoke.yaml` | A stand-in sensor that reads requests exactly like the keyword sensor, and one that misses 40% of the signals. |
| `python -m bcmvp.lab run configs/lab_small_model.yaml` | NOT a smoke run: a template for a real small model on a local server. |

## 9. Known gaps

Things that would break, mislead or cost money. Ordered by how much they matter. Gaps of the first
draft of this page that are closed now are listed at the end.

1. **Nothing here was run against a real model.** Model ids, the reasoning settings, the output
   caps and every cost number are untested until step 0. The configs match the gate's allowlist as
   it was agreed with its owner on 2026-12-15; when that file changes, `tests/test_lab_vm_configs.py` must change
   with it.
2. **Commands without a full lab budget.** `canary run` and `sellers` (none), `arena` (calls
   only), `survival` (per profile, and a stop is not signalled by the exit code). See section 6.3.
   A run asks its models one after the other, so a run that its budget stopped has all of the first
   model and little of the last: to spend less, cut `n_scenarios` instead of lowering the stop.
3. **Plain `python -m pytest -q tests` reads the upstream package's pytest settings.** pytest walks
   up to the repository root and takes `[tool.pytest.ini_options]` from the root `pyproject.toml`.
   On a machine that has a pytest env-file plugin installed, the tests would load the root
   `dev.env`. `verify.sh` switches this off. The test count is the same either way.
4. **One dependency was hidden: `tabulate`.** No file imports it, but pandas loads it inside
   `DataFrame.to_markdown()`. The development machine had it installed globally. In the first clean
   environment one test failed. It is pinned in `requirements-lab.txt` and the lock file now.
5. **Paths and defaults that exist only on the founders' Mac.** `scripts/mac_pilot.sh` and
   `scripts/mac_azure.sh` load an env file from the Mac's home folder and expect a local model
   server. These belong to the locked experiment, and `tests/test_lab_boundary.py` forbids editing
   them in a lab change. The lab code contains no home-directory path. Do not use the two scripts on
   the VM.
6. **An unset base URL silently means the public endpoint.** For `provider: openai` the default is
   `https://api.openai.com/v1`, for `provider: anthropic` it is `https://api.anthropic.com`
   (`bcmvp/core/llm.py:330`, `353`). If only the key variable of a pair is set, that key is sent to
   the public endpoint. On the AWS runner this cannot spend: the lab user reaches loopback only.
   Related: both providers share the default names `OPENAI_BASE_URL` and `OPENAI_API_KEY`
   (`llm.py:42-43`).
7. **Two names for one variable.** The commented seller-model examples in
   `configs/lab_arena_smoke.yaml` and `configs/lab_sellers_smoke.yaml` use `GEMINI_BASE_URL`; every
   other config uses `GEMINI_OPENAI_BASE_URL`. Use `configs/vm_sellers.yaml` and
   `configs/vm_arena.yaml` instead of copying those examples.
8. **The tests write into the same cache as real runs** unless a config names `cache_dir`. The
   entries are scripted answers with their own keys, so they cannot be mistaken for a real model's
   answers, but the file grows with every test run.
9. **A reasoning setting sent through `extra` is not checked by the lab.** The `reasoning:` label
   of a model entry is free text for reports; the field that really reaches the provider is in
   `extra`. The two can disagree without any error. The `vm_` test pins them for the shipped
   entries only.
10. **Open defects in locked code, recorded and not fixed here** (outside the lab's boundary; see
    `docs/DEVIATIONS.md`, row "all"): the duplicate in-flight calls of section 6.3 point 4, and a
    crash of the locked experiment's own runner when a model entry carries `maker`
    (`bcmvp/run.py:84`). The lab's runner strips `maker` (`run.model_specs`), so lab configs are
    not affected.
11. **A stray file breaks one test.** `tests/test_lab_boundary.py` fails when any file that is not
    in its manifest appears under `bcmvp/` (outside `bcmvp/lab/`), `worlds/` or `scripts/`: an
    editor backup, a `.DS_Store`. Keep those folders clean on the VM.
12. **Times have no time zone.** `started` and `finished` in the manifest and the ledger are local
    time without a zone. A VM usually runs on UTC, the Mac does not, so ledger lines from the two
    machines do not sort in true order.
13. **The notebook is not covered.** `notebooks/make_explore.py` imports packages that are not in
    the lock file. The lab and the tests do not need them.

Closed since the first draft: the branch on GitHub was behind (pushed); there was no budget stop
(section 6.1); a missing key did not stop a run (section 6.2, point 1); no partial result survived a
kill (section 5); no lab config could call a hosted model (the `vm_` configs); the runner's cache
path could not be changed (`cache_dir`); `LAB.md` gave a stale count of known-answer checks.
