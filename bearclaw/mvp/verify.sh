#!/usr/bin/env bash
# verify.sh: one command that says whether this checkout of the lab works on this machine.
#
#   ./verify.sh            (from any directory: /path/to/bearclaw/mvp/verify.sh)
#
# What it does, in order:
#   1. checks the Python version (3.12 or 3.13: the lock file was built on 3.13.18 and the whole check
#      also passes on 3.12.3, the python3 of Ubuntu 24.04) and that the pinned packages can be imported;
#   2. runs the full test suite (python -m pytest tests);
#   3. runs the known-answer checks (python -m bcmvp.lab selfcheck);
#   4. prints one line that starts with "VERIFY PASS" or "VERIFY FAIL", with the number of tests and
#      the number of known-answer checks, and exits 0 only when everything passed.
#
# It needs no network, no API key and no environment variable: every model in the tests and in the
# known-answer checks is a scripted stand-in (one test talks to a server it starts itself on 127.0.0.1).
#
# Where it writes: only inside this folder. The tests and the checks write to the system temporary
# folder (pytest's tmp_path and Python's tempfile), so this script points both at
# runs/.verify-tmp/<process id>/ (runs/ is git-ignored). That folder is removed after a pass and kept
# after a failure, with the two logs in it (kept folders older than a week are cleared at the start).
#
# Two runs at once in one checkout: each has its own folder, so one can no longer delete the other's
# logs (that printed a false VERIFY FAIL with empty counts on 2026-12-15). Where `flock` exists, the
# second run also waits for the first to finish, so two runs never compete for the machine.
#
# Some tests run a lab config through the normal runner, which
# keeps its call cache in cache/lab/cache.sqlite (git-ignored, scripted answers only, a few MB).
# Python also writes its usual __pycache__ folders (git-ignored).
#
# The test run is the same as `python -m pytest -q tests`, with three additions that only make it
# independent of the machine: `-c /dev/null --rootdir <this folder>` ignores the pytest settings of the
# upstream package in the repository root's pyproject.toml (they belong to another package and name
# plugins and an env file this lab does not use), PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 keeps pytest
# plugins that happen to be installed on the machine out of the run, and --basetemp keeps the
# temporary files in this folder.
#
# Which Python it uses: the active virtual environment if there is one, else .venv/ next to this
# script if it exists, else python3, else python.

set -u
set -o pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$HERE" || { echo "VERIFY FAIL: cannot enter $HERE"; exit 2; }

if [ -n "${VIRTUAL_ENV:-}" ] && command -v python >/dev/null 2>&1; then
    PY="python"
elif [ -x "$HERE/.venv/bin/python" ]; then
    PY="$HERE/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PY="python3"
elif command -v python >/dev/null 2>&1; then
    PY="python"
else
    echo "VERIFY FAIL: no python found (install Python 3.12 or 3.13, see docs/VM-HANDOFF.md)"
    exit 2
fi

# ---- 1. Python version and packages ---------------------------------------------------------------
PYV="$("$PY" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])' 2>/dev/null)" || PYV=""
if [ -z "$PYV" ]; then
    echo "VERIFY FAIL: '$PY' did not start"
    exit 2
fi
echo "verify: python $PYV ($("$PY" -c 'import sys; print(sys.executable)'))"
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info[:2] >= (3, 12) else 1)'; then
    echo "VERIFY FAIL: python $PYV is older than 3.12; requirements-lab.lock is verified with 3.12 and 3.13 only"
    exit 2
fi
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info[:2] <= (3, 13) else 1)'; then
    echo "verify: WARNING python $PYV is newer than 3.13; the lock file is verified with 3.12 and 3.13 only"
fi
if ! "$PY" -c 'import numpy, pandas, scipy, yaml, httpx, pytest' 2>/dev/null; then
    echo "VERIFY FAIL: packages are missing for $PY. Run: $PY -m pip install -r $HERE/requirements-lab.lock"
    exit 2
fi

# ---- keep every write inside this folder ----------------------------------------------------------
mkdir -p "$HERE/runs/.verify-tmp" || { echo "VERIFY FAIL: cannot write to $HERE/runs"; exit 2; }
if command -v flock >/dev/null 2>&1; then
    exec 9>"$HERE/runs/.verify.lock"
    if ! flock -n 9; then
        echo "verify: another verify.sh is running in this checkout; waiting for it to finish"
        flock 9
    fi
fi
find "$HERE/runs/.verify-tmp" -mindepth 1 -maxdepth 1 -mtime +7 -exec rm -rf {} + 2>/dev/null
TMP="$HERE/runs/.verify-tmp/$$"
rm -rf "$TMP"
mkdir -p "$TMP/tmp" || { echo "VERIFY FAIL: cannot write to $HERE/runs"; exit 2; }
export TMPDIR="$TMP/tmp"
export PYTHONPATH="$HERE"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
START=$(date +%s)

# ---- 2. test suite --------------------------------------------------------------------------------
echo "verify: running the test suite (about 2 to 4 minutes on a small machine)"
"$PY" -m pytest -q tests -c /dev/null --rootdir "$HERE" -p no:cacheprovider --disable-warnings \
    --basetemp="$TMP/pytest" 2>&1 | tee "$TMP/pytest.log"
TEST_RC=$?
count() { grep -Eo "[0-9]+ $1" "$TMP/pytest.log" | tail -n 1 | grep -Eo '^[0-9]+' || echo 0; }
T_PASS=$(count passed)
T_FAIL=$(count failed)
T_ERR=$(count "errors?")

# ---- 3. known-answer checks -----------------------------------------------------------------------
echo "verify: running the known-answer checks (about 1 to 2 minutes)"
"$PY" -m bcmvp.lab selfcheck 2>&1 | tee "$TMP/selfcheck.log"
CHECK_RC=$?
C_OK=$(grep -c '^ok  ' "$TMP/selfcheck.log" || true)
C_FAIL=$(grep -c '^FAIL ' "$TMP/selfcheck.log" || true)

# ---- 4. summary -----------------------------------------------------------------------------------
SECS=$(( $(date +%s) - START ))
DETAIL="python $PYV; tests: $T_PASS passed, $T_FAIL failed, $T_ERR errors; known-answer checks: $C_OK ok, $C_FAIL failed; ${SECS}s"
if [ "$TEST_RC" -eq 0 ] && [ "$CHECK_RC" -eq 0 ] && [ "$T_PASS" -gt 0 ] && [ "$C_OK" -gt 0 ] && [ "$C_FAIL" -eq 0 ]; then
    rm -rf "$TMP"
    rmdir "$HERE/runs/.verify-tmp" 2>/dev/null     # only when no other run's folder is left in it
    echo "VERIFY PASS: $DETAIL"
    exit 0
fi
echo "VERIFY FAIL: $DETAIL (pytest exit $TEST_RC, selfcheck exit $CHECK_RC; logs kept in $TMP)"
exit 1
