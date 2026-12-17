#!/usr/bin/env bash
# CPU-only single-host array for completion cells.
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=""
source scripts/ucb_env.sh --require
source cluster/offline.sh
stage=$1
worker=$2
folder=runs/$stage
common=$(git rev-parse --path-format=absolute --git-common-dir)
mkdir -p "$folder/logs" "$common/private"
exec 8>"$folder/lock"
flock -n 8 || exit 75
test "$(date -u +%s)" -lt "$(date -ud '2026-12-20 04:20' +%s)"
test -z "$(git status --porcelain --untracked-files=no)"
git rev-parse HEAD >"$folder/source.sha"
save_stage(){
  flock "$common/mirror.lock" rsync -a --exclude='.writing-*' "$folder" runs/recovery-store "$common/private/"
}
monitor(){
  until compgen -G 'runs/recovery-store/*/g*/snapshot.json' >/dev/null;do sleep 2;done
  while :; do
    save_stage
    bash cluster/queue-local.sh "$stage" active >>"$folder/logs/recovery.log" 2>&1 || true
    sleep 300
  done
}
monitor 8>&- &
watcher=$!
trap 'kill "$watcher" 2>/dev/null || true; save_stage' EXIT
pids=()
count=$("$UCB_PYTHON" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$folder/jobs.json")
for ((i=0;i<count;i++)); do
  if test -f "$folder/export/jobs/$i/outcome.json"; then continue; fi
  SLURM_ARRAY_TASK_ID=$i timeout --foreground --signal=USR1 --kill-after=15m 225m bash cluster/worker.sh "$stage" "$worker" >"$folder/logs/$i" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || true; done
kill "$watcher" 2>/dev/null || true
"$UCB_PYTHON" scripts/finish.py "$stage"
"$UCB_PYTHON" scripts/restore.py "$folder/upload" "$folder/restored"
save_stage
bash cluster/queue-local.sh "$stage" 8>&-
