#!/usr/bin/env bash
# Exploratory Azure pilot on the Mac. Run from bearclaw/mvp:  bash scripts/mac_azure.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ENV_FILE="${ENV_FILE:-$HOME/BearClaw/marketplace-battle-test/.env}"
[ -f "$ENV_FILE" ] && set -a && . "$ENV_FILE" && set +a
: "${AZURE_OPENAI_BASE_URL:?AZURE_OPENAI_BASE_URL not set (looked in $ENV_FILE)}"
: "${AZURE_OPENAI_API_KEY:?AZURE_OPENAI_API_KEY not set (looked in $ENV_FILE)}"
python -m bcmvp.run configs/q1_pilot_azure.yaml --limit 3          # smoke: 3 scenarios per model
python -m bcmvp.run configs/q1_pilot_azure.yaml
python -m bcmvp.analyze runs/q1_pilot_azure --reps 300 > /dev/null
python -m bcmvp.audit runs/q1_pilot_azure > /dev/null
python -m bcmvp.telemetry runs/q1_pilot_azure
echo "Report: runs/q1_pilot_azure/report.md"
