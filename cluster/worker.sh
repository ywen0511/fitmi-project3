#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source cluster/offline.sh
unset GH_TOKEN GITHUB_TOKEN
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export P3_JOB_INDEX="${SLURM_ARRAY_TASK_ID:?}"
export P3_STAGE="$1"
export P3_EXPORT="$PWD/runs/$1/export/jobs/$P3_JOB_INDEX"
export P3_WORK="$PWD/runs/$1/work/$P3_JOB_INDEX"
mkdir -p "$P3_EXPORT" "$P3_WORK"
# Only the GPU agent's implemented worker is passed. Do not put commands in job JSON.
python scripts/dispatch.py "$1" "$P3_JOB_INDEX" "$2"

