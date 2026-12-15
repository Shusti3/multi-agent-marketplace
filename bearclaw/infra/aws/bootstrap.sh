#!/usr/bin/env bash
# Sets up (or refreshes) the lab runner VM. Idempotent: first boot runs it from user data, and
# `sudo bc-update` runs it again after a git pull. Needs /etc/bearclaw.env (written by the stack).
#
# Layout after it runs:
#   /opt/bearclaw/repo          git clone (infra checkout: bearclaw/infra/aws lives here)
#   /opt/bearclaw/lab           git worktree of the lab code at $BC_LAB_REF (detached)
#   /opt/bearclaw/lab-venv      Python for the lab (uv)
#   /opt/bearclaw/proxy-venv    Python for the model gate (aiohttp + botocore + pyyaml), kept apart
#   /opt/bearclaw/gate          the gate code, root-owned copy (runs as user gate, not lab)
#   /etc/bearclaw/models.allow.yaml   the gate's allowlist (from the repo: changes go through a PR)
#   /var/lib/bearclaw-gate      the gate's spend ledger (gate-only: the lab cannot reset it)
#   /data/{runs,cache,logs,jobs,status}   results; lab/bearclaw/mvp/{runs,cache} are symlinks here
#   lab/bearclaw/mvp/ledger/*.jsonl   run ledger (in the code tree; bc-sync copies it to s3://<bucket>/ledger/)
#   /usr/local/bin/bc-*         operator tools (see README.md)
set -euo pipefail
. /etc/bearclaw.env
: "${BC_REGION:?}" "${BC_BUCKET:?}" "${BC_LAB_REF:?}"
PY="${BC_PYTHON:-3.13}"
REPO=/opt/bearclaw/repo
LAB=/opt/bearclaw/lab
INFRA="$REPO/bearclaw/infra/aws"
log() { echo "[bootstrap $(date -u +%H:%M:%S)] $*"; }

log "packages"
dnf install -y -q git tmux jq sqlite python3-pip nftables logrotate >/dev/null
id lab >/dev/null 2>&1 || useradd --create-home --shell /bin/bash lab
id gate >/dev/null 2>&1 || useradd --system --no-create-home --shell /sbin/nologin gate
mkdir -p /data/{runs,cache,logs,jobs,status,snap} /var/log/bearclaw /var/lib/bearclaw-gate /etc/bearclaw /opt/bearclaw/gate
chown -R lab:lab /data
chown gate:gate /var/log/bearclaw /var/lib/bearclaw-gate
chmod 0700 /var/lib/bearclaw-gate
git config --system --add safe.directory '*'

log "uv"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install -q --upgrade uv || { curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh; }
fi
UV="$(command -v uv)"
export UV_PYTHON_INSTALL_DIR=/opt/bearclaw/python UV_CACHE_DIR=/opt/bearclaw/uv-cache
"$UV" python install -q "$PY"

log "lab worktree at $BC_LAB_REF"
git -C "$REPO" fetch -q origin
# A ref may be a branch (origin/<branch>), a tag or a full commit SHA (pinned run).
LAB_SHA="$(git -C "$REPO" rev-parse --verify -q "origin/$BC_LAB_REF^{commit}" \
  || git -C "$REPO" rev-parse --verify -q "$BC_LAB_REF^{commit}")" \
  || { echo "lab ref $BC_LAB_REF not found in $BC_REPO_URL" >&2; exit 1; }
if [ ! -e "$LAB/.git" ]; then
  git -C "$REPO" worktree add -q --detach "$LAB" "$LAB_SHA"
else
  git -C "$LAB" checkout -q --detach "$LAB_SHA"
fi
log "lab at $LAB_SHA"
MVP="$LAB/bearclaw/mvp"
for d in runs cache; do
  if [ -d "$MVP/$d" ] && [ ! -L "$MVP/$d" ]; then cp -an "$MVP/$d/." "/data/$d/" && rm -rf "${MVP:?}/$d"; fi
  ln -sfn "/data/$d" "$MVP/$d"
done
chown -R lab:lab "$LAB" /data

log "lab python"
[ -x /opt/bearclaw/lab-venv/bin/python ] || "$UV" venv -q --python "$PY" /opt/bearclaw/lab-venv
LOCK=""
for f in "${BC_LAB_REQUIREMENTS:-}" "$MVP/requirements-lab.lock" "$MVP/requirements.lock" "$MVP/requirements.txt" "$MVP/requirements-lock.txt"; do
  [ -n "$f" ] && [ -f "$f" ] && { LOCK="$f"; break; }
done
if [ -n "$LOCK" ]; then
  log "installing locked deps from $LOCK"
  VIRTUAL_ENV=/opt/bearclaw/lab-venv "$UV" pip sync -q "$LOCK"
else
  log "no lock file in the lab yet: installing the lab's imports (unpinned)"
  VIRTUAL_ENV=/opt/bearclaw/lab-venv "$UV" pip install -q numpy pandas scipy pyyaml httpx pytest \
    pytest-asyncio nbformat nbclient matplotlib tabulate
fi
echo "${LOCK:-unpinned}" > /data/status/lab-deps.txt

log "proxy python"
[ -x /opt/bearclaw/proxy-venv/bin/python ] || "$UV" venv -q --python "$PY" /opt/bearclaw/proxy-venv
VIRTUAL_ENV=/opt/bearclaw/proxy-venv "$UV" pip install -q -r "$INFRA/proxy-requirements.txt"

log "gate: code, allowlist (validated before install), tools and services"
install -o root -g root -m 0644 "$INFRA/bedrock_proxy.py" /opt/bearclaw/gate/bedrock_proxy.py
/opt/bearclaw/proxy-venv/bin/python -c "import sys; sys.path.insert(0, '/opt/bearclaw/gate'); \
import bedrock_proxy as b; a = b.Allowlist.load('$INFRA/models.allow.yaml'); print('allowlist ok:', len(a.models), 'models')"
install -o root -g root -m 0644 "$INFRA/models.allow.yaml" /etc/bearclaw/models.allow.yaml
install -m 0755 "$INFRA"/bin/bc-* /usr/local/bin/
install -m 0644 "$INFRA"/systemd/*.service "$INFRA"/systemd/*.timer /etc/systemd/system/
install -m 0644 "$INFRA/systemd/bearclaw.tmpfiles" /etc/tmpfiles.d/bearclaw.conf
install -m 0644 "$INFRA/systemd/bearclaw.logrotate" /etc/logrotate.d/bearclaw
systemd-tmpfiles --create /etc/tmpfiles.d/bearclaw.conf
systemctl daemon-reload
systemctl enable --now bearclaw-egress.service
systemctl restart bearclaw-egress.service
systemctl enable --now bearclaw-proxy.service bearclaw-idle.timer bearclaw-sync.timer
systemctl restart bearclaw-proxy.service

log "gate health (must answer, and must be locked: no arm after a boot)"
for _ in $(seq 1 30); do
  curl -fsS http://127.0.0.1:8787/health >/dev/null 2>&1 && break
  sleep 1
done
curl -fsS http://127.0.0.1:8787/health
[ "$(curl -fsS http://127.0.0.1:8787/health | jq -r .armed)" = false ] || log "WARNING: gate is armed after bootstrap"

log "egress lock check: the lab user must not reach the metadata service"
if runuser -u lab -- curl -s -m 3 -o /dev/null http://169.254.169.254/ 2>/dev/null; then
  log "WARNING: lab user reached the metadata service (BC_LAB_EGRESS=${BC_LAB_EGRESS:-locked})"
else
  log "ok: lab user is loopback-only"
fi

log "offline checks (proxy tests, lab tests + selfcheck) in the background"
nohup /usr/local/bin/bc-verify >/data/logs/verify-boot.log 2>&1 &

jq -n --arg lab "$(git -C "$LAB" rev-parse HEAD)" --arg infra "$(git -C "$REPO" rev-parse HEAD)" \
  --arg ref "$BC_LAB_REF" --arg deps "${LOCK:-unpinned}" --arg ts "$(date -u +%FT%TZ)" \
  '{ok: true, at: $ts, lab_ref: $ref, lab_commit: $lab, infra_commit: $infra, lab_deps: $deps}' \
  > /data/status/bootstrap.json
aws s3 cp --quiet /data/status/bootstrap.json "s3://$BC_BUCKET/status/bootstrap.json" --region "$BC_REGION" || true
log "done"
