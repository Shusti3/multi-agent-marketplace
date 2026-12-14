#!/usr/bin/env bash
# Exploratory pilot on the Mac (free Gemini key + local Qwen). Run from bearclaw/mvp:  bash scripts/mac_pilot.sh
# Stops before anything paid. Prints where each report is.
set -euo pipefail
cd "$(dirname "$0")/.."
ENV_FILE="${ENV_FILE:-$HOME/BearClaw/marketplace-battle-test/.env}"
[ -f "$ENV_FILE" ] && set -a && . "$ENV_FILE" && set +a
export GEMINI_OPENAI_BASE_URL="${GEMINI_OPENAI_BASE_URL:-https://generativelanguage.googleapis.com/v1beta/openai}"
export OLLAMA_OPENAI_URL="${OLLAMA_OPENAI_URL:-http://localhost:11435/v1}"
export OLLAMA_KEY="${OLLAMA_KEY:-ollama}"
: "${GEMINI_API_KEY:?GEMINI_API_KEY not set (looked in $ENV_FILE)}"
python -m pytest -q tests
python -m bcmvp.run configs/q1_pilot_free.yaml --limit 3          # smoke: 3 scenarios per model
python -m bcmvp.run configs/q1_pilot_free.yaml                    # cached smoke calls are reused
python -m bcmvp.analyze runs/q1_pilot_free --reps 300 > /dev/null
python -m bcmvp.audit runs/q1_pilot_free > /dev/null
python -m bcmvp.telemetry runs/q1_pilot_free
python -m bcmvp.modules.negotiate configs/q2_pilot_free.yaml
python -m bcmvp.analyze runs/q2_pilot_free > /dev/null
echo "Reports: runs/q1_pilot_free/report.md, runs/q2_pilot_free/report.md"
