#!/usr/bin/env bash
# Run from a trusted checkout on a host allowed to do small CPU checks.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
source scripts/private.sh
if [[ ! -f .venv-ref/bin/activate ]]; then
    python3.11 -I -m venv .venv-ref
fi
source .venv-ref/bin/activate
python -I -c 'import sys; assert sys.version_info[:2]==(3,11) and sys.prefix!=sys.base_prefix'
python -I -m pip install --only-binary=:all: -r requirements-reference.txt
python -I -m pip check
bash scripts/fetch.sh
(
    source cluster/offline.sh
    unset GH_TOKEN GITHUB_TOKEN
    python -m unittest discover -s tests -v
    python -m p3.splits
    python -m p3.pilot
    python -m p3.refit
    python scripts/preflight.py
)
echo "Reference checks passed. Follow AGENTS.md for implementation, GPU execution and publication."
