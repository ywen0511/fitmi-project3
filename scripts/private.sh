#!/usr/bin/env bash
# Source only from the checkout. No user-supplied destination.
set -euo pipefail
export GH_HOST=github.com GH_PROMPT_DISABLED=1 GH_NO_UPDATE_NOTIFIER=1
export GH_REPO=github.com/ywen0511/fitmi-project3
target=ywen0511/fitmi-project3
guard() {
  local state
  state=$(gh api --hostname github.com "repos/$target" --jq '[.full_name, .id, .private, .visibility, .fork, .permissions.push] | @tsv') || return 1
  case "$state" in
    $'ywen0511/fitmi-project3\t1499827552\ttrue\tprivate\tfalse\ttrue') ;;
    $'ywen0511/fitmi-project3\t1499827552\tfalse\tpublic\tfalse\ttrue')
      echo "Public visibility. Use encrypted releases only. Legacy input files may be public." >&2 ;;
    *) echo "Repository identity or write permission check failed" >&2; return 1 ;;
  esac
}
guard
