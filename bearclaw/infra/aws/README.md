# AWS runner for the bcmvp lab

One small VM that runs the lab (`bearclaw/mvp`) end to end against real models, with results in S3
and spend guarded. This folder is infrastructure only; it never edits the lab code.

## What the lab needs, and what this gives it

| Need (read from the code) | Answer here |
|---|---|
| Compute: async HTTP to model APIs, numpy/pandas analysis. No GPU, no local model | `t3.large` (2 vCPU, 8 GB), Amazon Linux 2023, Python 3.13 via uv |
| Models from 3+ makers (prereg check, `run.py:61`) | Amazon Bedrock: Claude, GPT on Bedrock, Qwen3, DeepSeek, Kimi, Mistral. Gemini direct. Azure optional |
| `core/llm.py` speaks OpenAI Chat Completions and Anthropic Messages with a static key | `bedrock_proxy.py` on 127.0.0.1:8787 takes both formats unchanged and signs them with the VM's IAM role. No Bedrock key exists anywhere |
| Persistent call cache (`cache/cache.sqlite`) and run folders (`runs/`) | `/data` on an encrypted gp3 disk (kept when the VM stops), synced to a versioned S3 bucket every 15 min and after each job (SQLite copied with `.backup`, so the copy is consistent) |
| Secrets for non-AWS providers | SSM Parameter Store `/bearclaw/lab/<ENV_NAME>` (SecureString), loaded by `bc-env` |
| Spend caps per provider | AWS Budgets on gross spend (credits not subtracted): emails at 50%, 80%, forecast 100%; at 100% a budget action attaches a Deny-Bedrock policy to the VM and the operators. Gemini/Azure caps stay on their own consoles |
| Long jobs that survive disconnects | `bc-run` (tmux, per-job log and record, S3 sync at the end) |
| No idle cost | the VM stops itself after 90 min with no job and no login (`bc-idle-check`); the disk stays |
| Remote control from Claude threads without the Mac | no SSH, no open port: SSM Run Command / Session Manager, through a narrow operator IAM group |

## Cost (us-east-1 list prices; check before relying on them)

| Item | Cost |
|---|---|
| VM t3.large, only while running | about $0.083/hour, about $2/day |
| Public IPv4, only while running | $0.005/hour |
| Disk 60 GB gp3, always | about $4.80/month |
| S3, Parameter Store (standard), SSM | cents |
| Bedrock tokens | the real cost; depends on models and calls (the lab's interrogation plan estimated about 200k calls, order of $500, on top models) |

Budget data in AWS lags several hours, so the budget action is a coarse backstop. The lab's own run
flags (calls, USD per run) are the fine control.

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
  --parameter-overrides AlertEmail=<email> MonthlyBudgetUSD=600
```

After the stack is up:
1. Bedrock model access: open each model once in the Bedrock playground as an admin (first use of a
   Marketplace model subscribes the account; Anthropic asks a one-time use-case form).
2. Quota increases (above).
3. Keys for other providers, by their owner, in Parameter Store as SecureString:
   `/bearclaw/lab/GEMINI_API_KEY`, optionally `/bearclaw/lab/AZURE_OPENAI_BASE_URL` and
   `/bearclaw/lab/AZURE_OPENAI_API_KEY`. The name after `/bearclaw/lab/` becomes the env var.
4. Optional, to drive the VM from Claude cloud threads: create one access key for the stack output
   `OperatorUser` and save it as environment secrets `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`
   (and `AWS_REGION`) of the Claude environment. Never in git, chat or project files.
5. Smoke test on the VM: `bc-models claude`, then `bc-smoke anthropic:<id> openai:<id> ...`.

## Operate

On the VM (Session Manager shell from the stack output `ShellInBrowser`, or SSM Run Command):

| Command | Does |
|---|---|
| `bc-status` | jobs, proxy health, calls and tokens per model today, disk, last sync, verify result |
| `bc-run <job> <command ...>` | start a lab job in tmux as user `lab`, from `bearclaw/mvp`, with `bc-env` loaded |
| `bc-verify` | offline checks: proxy tests, then the lab's tests + selfcheck (no model calls) |
| `bc-models [filter]` | exact Bedrock model ids for this account and region |
| `bc-smoke <route:model> ...` | one tiny real call per model |
| `bc-sync` | copy results to S3 now |
| `sudo bc-update [lab-ref]` | pull code and re-run the bootstrap (refused while a job runs) |
| `sudo touch /run/bearclaw/keep-awake` | suspend the idle stop until reboot |

Example:
```bash
bc-run canary python -m bcmvp.lab canary run configs/<config with real models>.yaml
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
| `bedrock_proxy.py` | local SigV4 proxy (OpenAI and Anthropic wire formats), usage log |
| `bin/bc-*` | operator tools above |
| `systemd/` | proxy service, idle and sync timers |
| `models.example.yaml` | model entries for lab configs on the VM (ids and prices to confirm on the account) |
| `tests/` | offline proxy tests, including the real lab client through the proxy (`python -m pytest -q tests`) |

## Security notes

- No inbound port; IMDSv2 only; encrypted disk; bucket private and versioned.
- The VM role can invoke Bedrock models, read/write its own bucket and read `/bearclaw/lab/*`
  parameters, nothing else. The operators can run commands on this one instance, start/stop it,
  read the bucket, list models, and read budgets and quotas.
- The repo is public: never commit keys, `.env` files or run data with secrets. Results go to S3.

## Teardown

Delete the stack. The S3 bucket is kept on purpose (`DeletionPolicy: Retain`) so results survive;
empty and delete it by hand only when the results are no longer needed.
