#!/bin/bash
set -eu
umask 077
export CUDA_VISIBLE_DEVICES=""
source scripts/ucb_env.sh --require
source cluster/offline.sh
stage=$1
worker=$2
shift 2
exec 8>"runs/$stage/lock"
flock -n 8 || exit 75
mkdir -p "$(git rev-parse --git-common-dir)/private"
backup(){
  flock "$(git rev-parse --git-common-dir)/mirror.lock" rsync -a --exclude='.writing-*' runs/ "$(git rev-parse --git-common-dir)/private/"
}
trap backup EXIT
for i in "$@"; do
  test "$(date -u +%s)" -lt "$(date -ud '2026-12-20 04:20' +%s)"
  "$UCB_PYTHON" scripts/storage.py
  test ! -e "runs/$stage/export/jobs/$i/outcome.json" || continue
  SLURM_ARRAY_TASK_ID=$i timeout --signal=USR1 --kill-after=15m 225m bash cluster/worker.sh "$stage" "$worker" || break
  backup
done
"$UCB_PYTHON" scripts/finish.py "$stage"
"$UCB_PYTHON" scripts/restore.py "runs/$stage/upload" "runs/$stage/restored"
