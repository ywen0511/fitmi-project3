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
next_check=0
while true; do
    if (( SECONDS >= next_check )); then
        "$UCB_PYTHON" scripts/delivery.py "$stage" --active || echo "Retrying publication later." >&2
        next_check=$((SECONDS+300))
    fi
    if queue=$(squeue --noheader --jobs="$id" --format="%A"); then
        if [[ -z "$queue" ]]; then break; fi
    else
        states=$(sacct -nX -j "$id" -o State -P || true)
        if [[ -n "$states" ]] && ! grep -Eq 'RUNNING|PENDING|CONFIGURING|COMPLETING|SUSPENDED|REQUEUED' <<<"$states"; then break; fi
    fi
    sleep 60
done
finish_exit=0
"$UCB_PYTHON" scripts/finish.py "$stage" --index-only || finish_exit=$?
[[ -f "runs/$stage/export/status.json" ]] || exit 1
bash cluster/deliver.sh "$stage"
exit "$finish_exit"
