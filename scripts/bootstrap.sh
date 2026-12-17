#!/usr/bin/env bash
# Run from a trusted checkout on a host allowed to do small CPU checks.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source scripts/ucb_env.sh --create
source scripts/read_access.sh
uv pip install --python "$UCB_PYTHON" --only-binary :all: -r requirements-reference.txt
uv pip check --python "$UCB_PYTHON"
"$UCB_PYTHON" scripts/seal.py
bash scripts/fetch.sh
(
    source cluster/offline.sh
    unset GH_TOKEN GITHUB_TOKEN
    "$UCB_PYTHON" -m unittest discover -s tests -v
    "$UCB_PYTHON" -m p3.splits
    "$UCB_PYTHON" -m p3.pilot
    "$UCB_PYTHON" -m p3.refit
    "$UCB_PYTHON" scripts/preflight.py
)
echo "Reference checks passed. Follow AGENTS.md for implementation, GPU execution and publication."
