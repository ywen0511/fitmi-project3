#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
stage=${1:?}
[[ $stage =~ ^[a-z][a-z0-9-]{1,60}$ ]]
id=$(cat "runs/$stage/array.id")
[[ $id =~ ^[0-9]+$ ]]
while true; do
    if queue=$(squeue --noheader --jobs="$id" --format="%A"); then
        if [[ -z "$queue" ]]; then break; fi
    else
        states=$(sacct -nX -j "$id" -o State -P || true)
        if [[ -n "$states" ]] && ! grep -Eq 'RUNNING|PENDING|CONFIGURING|COMPLETING|SUSPENDED|REQUEUED' <<<"$states"; then break; fi
    fi
    sleep 60
done
python scripts/finish.py "$stage" --upload

