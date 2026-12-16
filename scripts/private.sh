#!/usr/bin/env bash
# Source only from the checkout. No user-supplied destination.
set -euo pipefail
export GH_HOST=github.com GH_PROMPT_DISABLED=1 GH_NO_UPDATE_NOTIFIER=1
export GH_REPO=github.com/ywen0511/fitmi-project3
target=ywen0511/fitmi-project3
guard() {
  [[ "$(gh api --hostname github.com "repos/$target" --jq '[.full_name, .id, .private, .visibility, .fork] | @tsv')" == $'ywen0511/fitmi-project3\t1499827552\ttrue\tprivate\tfalse' ]] || { echo "Private repository check failed" >&2; exit 1; }
}
guard

