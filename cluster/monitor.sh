#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source scripts/ucb_env.sh --require
stage=${1:?}
[[ $stage =~ ^[a-z][a-z0-9-]{1,60}$ ]]
id=$(cat "runs/$stage/array.id")
[[ $id =~ ^[0-9]+$ ]]
# The submit host alone handles GitHub credentials. Keep monitoring through network outages.
while true; do
    if ! "$UCB_PYTHON" scripts/snapshot.py "$stage" --upload; then
        echo "Recovery upload failed for $stage. Retaining shared state and retrying." >&2
    fi
    if queue=$(squeue --noheader --jobs="$id" --format="%A"); then
        if [[ -z "$queue" ]]; then break; fi
    else
        states=$(sacct -nX -j "$id" -o State -P || true)
        if [[ -n "$states" ]] && ! grep -Eq 'RUNNING|PENDING|CONFIGURING|COMPLETING|SUSPENDED|REQUEUED' <<<"$states"; then break; fi
    fi
    sleep 60
done
snapshot_exit=0
"$UCB_PYTHON" scripts/snapshot.py "$stage" --flush --upload || snapshot_exit=$?
"$UCB_PYTHON" scripts/finish.py "$stage" --upload
exit "$snapshot_exit"

