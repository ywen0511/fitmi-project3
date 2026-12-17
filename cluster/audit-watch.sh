#!/bin/bash
# Run in the coordinator checkout. Restore every encrypted remote result.
set -eu
umask 077
source scripts/ucb_env.sh --require
limit=$(($(date +%s)+259200))
exec 7>.git/audit.lock
flock -n 7 || exit
while (( $(date +%s) < limit )); do
 if gh auth status -h github.com >/dev/null 2>&1 && bash scripts/private.sh; then
   if "$UCB_PYTHON" scripts/audit_release.py "$1" --remote --final; then exit 0;fi
 fi
 sleep 300
done
exit 75
