#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -n ${3:-} ]]; then export UCB_PROJ_ENV="$3"; fi
source scripts/ucb_env.sh --require
source cluster/offline.sh
unset GH_TOKEN GITHUB_TOKEN
"$UCB_PYTHON" scripts/storage.py
export P3_JOB_INDEX="${SLURM_ARRAY_TASK_ID:?}"
export P3_STAGE="$1"
export P3_EXPORT="$PWD/runs/$1/export/jobs/$P3_JOB_INDEX"
export P3_WORK="$PWD/runs/$1/work/$P3_JOB_INDEX"
mkdir -p "$P3_EXPORT" "$P3_WORK"
# Only the GPU agent's implemented worker is passed. Do not put commands in job JSON.
# Slurm signals the batch shell. Workers poll this marker at safe batch boundaries.
if [[ -f "$P3_WORK/STOP" ]]; then
    mv "$P3_WORK/STOP" "$P3_WORK/STOP.previous.$$"
fi
trap 'touch "$P3_WORK/STOP"' USR1 TERM
"$UCB_PYTHON" scripts/dispatch.py "$1" "$P3_JOB_INDEX" "$2" &
child=$!
while true; do
    code=0
    wait "$child" || code=$?
    if (( code > 128 )) && kill -0 "$child" 2>/dev/null; then continue; fi
    exit "$code"
done

