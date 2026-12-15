# AWS runner for the bcmvp lab

One small VM that runs the lab (`bearclaw/mvp`) end to end against real models, with results in S3
and spend guarded. This folder is infrastructure only; it never edits the lab code.

**Fail-closed by design.** Every paid model call goes through one local process, the model gate
(`bedrock_proxy.py`). It is locked after every boot. It refuses any model not in `models.allow.yaml`,
any request without an output cap (or above the listed cap), any reasoning setting not listed, and any
call whose worst case would cross the armed budget, the daily cap or the total cap. The lab user
cannot reach any address except loopback, so it cannot bypass the gate, read the VM role or call a
provider directly. `sudo bc-stop` refuses every call at once.

## What the lab needs, and what this gives it

| Need (read from the code) | Answer here |
|---|---|
| Compute: async HTTP to model APIs, numpy/pandas analysis. No GPU, no local model | `t3.large` (2 vCPU, 8 GB), Amazon Linux 2023, Python 3.13 via uv |
| Models from 3+ makers (prereg check, `run.py:61`) | Amazon Bedrock: Claude, GPT on Bedrock, Qwen3, DeepSeek, Kimi, Mistral. Gemini direct. Azure optional |
| `core/llm.py` speaks OpenAI Chat Completions and Anthropic Messages with a static key | the gate on 127.0.0.1:8787 takes both formats unchanged and signs Bedrock calls with the VM's IAM role (no Bedrock key exists anywhere); for Gemini and Azure it adds the key it holds. The lab only ever sees dummy keys |
| Cost known only after a run (`lab/run.py` sums `usd` at the end; unknown price counts as $0, `core/llm.py:46-47,290`) | the gate prices every call itself from the allowlist (price > 0 required), reserves the worst case before the call and charges the worst case when a reply has no usage or the connection is lost |
| Persistent call cache (`cache/cache.sqlite`) and run folders (`runs/`) | `/data` on an encrypted gp3 disk (kept when the VM stops), synced to a versioned S3 bucket every 15 min and after each job (SQLite copied with `.backup`, so the copy is consistent) |
| Secrets for non-AWS providers | SSM Parameter Store `/bearclaw/gate/<ENV_NAME>` (SecureString), read by root into a file only the gate user can read |
| Spend caps | 1) the gate: armed budget per job, daily and total caps, live; 2) AWS Budgets on gross spend (credits not subtracted): emails at $5, $25, $75 actual and $25, $75 forecast, and at $75 actual a budget action attaches a Deny-Bedrock policy to the VM and the operators; 3) Cost Anomaly Detection emails on a day with $5+ unexpected spend. Gemini/Azure: also set a cap on their own consoles |
| Long jobs that survive disconnects | `bc-run` (tmux, per-job log and record, S3 sync at the end) |
| No idle cost | the VM stops itself after 90 min with no job and no login, and after 48 h up in any case (`bc-idle-check`); the disk stays |
| Remote control from Claude threads without the Mac | no SSH, no open port: SSM Run Command / Session Manager, through a narrow operator IAM group |

## Cost (us-east-1 list prices; check before relying on them)

| Item | Cost |
|---|---|
| VM t3.large, only while running | about $0.083/hour, about $2/day |
| Public IPv4, only while running | $0.005/hour |
| Disk 60 GB gp3, always | about $4.80/month |
| S3, Parameter Store (standard), SSM | cents |
| Bedrock tokens | the real cost; depends on models and calls (the lab's interrogation plan estimated about 200k calls, order of $500, on top models) |

Budget data in AWS lags several hours, so the budget action is a coarse backstop. The gate is the
real-time control: its ledger (`/var/lib/bearclaw-gate/spend.json`, `bc-status`) counts every call at
allowlist prices, which are deliberate upper bounds until checked on the Bedrock pricing page.

## Credits: check before the first paid call

- A new AWS account gets $100 to $200 in Free Tier credits. $1,000 is usually AWS Activate Founders
  (applied for; Paid plan required).
- Claude and other third-party models on Bedrock are billed through AWS Marketplace. Free Tier
  credit terms exclude Marketplace; Activate terms say eligible third-party Bedrock models are
  covered. The account's Billing > Credits page lists the services each credit applies to: read it.
- Free-plan accounts may be refused Anthropic models (AccessDenied). Upgrading to the Paid plan keeps
  the remaining credit.

## Bedrock quotas: ask on day one

New accounts get very low Bedrock quotas (reports of 2 to 3 requests per minute for Claude, sometimes
0). Open Service Quotas > Amazon Bedrock for the chosen region and request increases for the models
in use (requests per minute and tokens per minute, on-demand and cross-region). Increases can take
days; a support case helps. Open-weight models (Qwen, DeepSeek) usually start higher.

## Deploy

Console (no tools needed): CloudFormation > Create stack > Upload `template.yaml` > parameters
(AlertEmail, MonthlyBudgetUSD) > tick "AWS CloudFormation might create IAM resources with custom
names" > Create. About 10 minutes; the stack turns green only after the VM finished its bootstrap.

CLI:
```bash
aws cloudformation deploy --region us-east-1 --stack-name bearclaw-lab \
  --template-file bearclaw/infra/aws/template.yaml --capabilities CAPABILITY_NAMED_IAM \
  --parameter-overrides AlertEmail=<email> MonthlyBudgetUSD=75
```

While the stack is creating (the repo is private): the VM makes a read-only deploy key and puts
its public half in SSM Parameter Store `/bearclaw/deploy/vm-public-key`. Copy that value into GitHub >
`Shusti3/bearclaw-lab` > Settings > Deploy keys > Add (leave "Allow write access" off). The VM
retries the clone every 30 s for 45 minutes, then the stack turns green.

After the stack is up:
1. Bedrock model access: open each model once in the Bedrock playground as an admin (first use of a
   Marketplace model subscribes the account; Anthropic asks a one-time use-case form). The VM role is
   denied `aws-marketplace:Subscribe` on purpose: a model billed through Marketplace (which the Free
   Tier credit may not cover) is opened only by a person, never by a run.
2. Quota increases (above).
3. Keys for other providers, by their owner, in Parameter Store as SecureString:
   `/bearclaw/gate/GEMINI_API_KEY`, optionally `/bearclaw/gate/AZURE_OPENAI_BASE_URL` and
   `/bearclaw/gate/AZURE_OPENAI_API_KEY`, then `sudo systemctl restart bearclaw-proxy`. Only the gate
   reads them; lab configs keep `GEMINI_API_KEY` etc. and get dummies pointing at the gate.
4. Optional, to drive the VM from Claude cloud threads: create one access key for the stack output
   `OperatorUser` and save it as environment secrets `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`
   (and `AWS_REGION`) of the Claude environment. Never in git, chat or project files.
5. Put the exact ids and checked prices in `models.allow.yaml` (PR), `sudo bc-update`.
6. Smoke test on the VM: `bc-models claude`, then `sudo bc-smoke anthropic:<id> openai:<id> ...`
   (arms itself for $0.05 / 15 min).

## Operate

On the VM (Session Manager shell from the stack output `ShellInBrowser`, or SSM Run Command):

| Command | Does |
|---|---|
| `bc-status` | jobs, gate health, armed budget, spend today and total vs caps, calls/tokens/USD per model today, disk, last sync, verify result |
| `sudo bc-run --max-usd X [--hours H] <job> <command ...>` | start a lab job in tmux as user `lab`, from `bearclaw/mvp`; arms the gate for X USD for this job and disarms when it ends. Without `--max-usd` paid calls are refused (offline commands only) |
| `sudo bc-arm <usd> [hours] [label]` / `sudo bc-disarm [label]` | unlock / lock paid calls by hand (an arm dies with a reboot or stop) |
| `sudo bc-stop [--kill]` / `sudo bc-stop off` | refuse every model call now (and end all jobs) / lift it |
| `bc-verify` | offline checks: proxy tests, then the lab's tests + selfcheck (no model calls) |
| `bc-models [filter]` | exact Bedrock model ids for this account and region |
| `sudo bc-smoke <route:model> ...` | one tiny real call per model (routes: anthropic, openai, gemini, azure) |
| `bc-sync` | copy results to S3 now |
| `sudo bc-update [lab-ref]` | pull code and re-run the bootstrap (refused while a job runs) |
| `sudo touch /run/bearclaw/keep-awake` | suspend the idle stop until reboot |

Example:
```bash
sudo bc-run --max-usd 3 canary python -m bcmvp.lab canary run configs/<config with real models>.yaml
bc-status
```

From a Claude cloud session with the operator key:
```bash
aws ssm send-command --instance-ids <id> --document-name AWS-RunShellScript \
  --parameters 'commands=["bc-status"]' --query Command.CommandId --output text
aws ssm get-command-invocation --command-id <cmd> --instance-id <id> --query StandardOutputContent --output text
aws ec2 start-instances --instance-ids <id>      # after an idle stop
aws s3 sync s3://<bucket>/runs ./runs             # read results
```

## Files

| File | What |
|---|---|
| `template.yaml` | CloudFormation: VPC with one public subnet and no inbound rules, VM, role, bucket, budget + action, operator group/user |
| `bootstrap.sh` | idempotent VM setup: packages, uv, lab worktree at `BC_LAB_REF`, both venvs, tools, services, offline checks |
| `bedrock_proxy.py` | the model gate: allowlist, arming, worst-case reservation, caps, ledger, pacing, SigV4 for Bedrock, key injection for Gemini/Azure, usage log |
| `models.allow.yaml` | the gate's allowlist: region, caps, and per model route, price, output cap, reasoning, rpm, concurrency |
| `bin/bc-*` | operator tools above; `bc-egress-lock` (lab loopback-only), `bc-gate-keys` (SSM keys for the gate) |
| `systemd/` | gate service (user `gate`, hardened), egress lock, idle and sync timers, tmpfiles, logrotate |
| `models.example.yaml` | model entries for lab configs on the VM (ids, prices and `max_tokens` must match the allowlist) |
| `tests/` | offline gate tests, including the real lab client through the gate (`python -m pytest -q tests`) |

## Security notes

- No inbound port; IMDSv2 only; encrypted disk; bucket private and versioned.
- The VM role can invoke Bedrock foundation models and inference profiles (no streaming), read/write
  its own bucket and read `/bearclaw/gate/*` parameters; it is denied Marketplace subscriptions. No
  EC2, IAM, billing or other actions. Only root and the gate user can reach the role (the lab user is
  loopback-only; IMDSv2 with hop limit 1).
- The operators can run commands on this one instance, start/stop it, read the bucket, list models,
  and read budgets and quotas. They cannot invoke models directly: paid calls go through the gate.
  The operator access key (optional) lives only as a Claude environment secret, never on the VM.
- The repo is public: never commit keys, `.env` files or run data with secrets. Results go to S3.

## Teardown

Delete the stack. The S3 bucket is kept on purpose (`DeletionPolicy: Retain`) so results survive;
empty and delete it by hand only when the results are no longer needed.
