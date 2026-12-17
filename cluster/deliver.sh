#!/usr/bin/env bash
# Run only on a persistent submit host where background processes are permitted.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source scripts/ucb_env.sh --require
stage=${1:?stage required}
[[ $stage =~ ^[a-z][a-z0-9-]{1,60}$ ]]
code=0
"$UCB_PYTHON" scripts/delivery.py "$stage" --queue || code=$?
if [[ "$code" == 75 ]]; then
    mkdir -p "runs/$stage/logs"
    nohup "$UCB_PYTHON" scripts/delivery.py "$stage" --watch \
        >>"runs/$stage/logs/delivery.log" 2>&1 </dev/null &
    echo "$!" > "runs/$stage/delivery.pid"
    echo "Queued locally. Check runs/$stage/delivery.json for verified upload status."
else
    exit "$code"
fi
