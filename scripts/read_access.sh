#!/usr/bin/env bash
# Read access is sufficient for staging inputs and submitting computations.
# Call after activating ucb_proj. Publication has an independent write guard.
set -euo pipefail
export GH_HOST=github.com GH_PROMPT_DISABLED=1 GH_NO_UPDATE_NOTIFIER=1
export GH_REPO=github.com/ywen0511/fitmi-project3
target=ywen0511/fitmi-project3
if metadata=$(gh api --hostname github.com "repos/$target" 2>/dev/null); then
    export P3_READER=gh
else
    metadata=$(curl -q -fsS --max-time 30 "https://api.github.com/repos/$target")
    export P3_READER=anonymous
fi
"$UCB_PYTHON" -I -c '
import json, os, sys
repo = json.load(sys.stdin)
if (repo["id"],repo["full_name"],repo["fork"]) != (1499827552,"ywen0511/fitmi-project3",False):
    raise SystemExit("Repository identity mismatch")
if repo["visibility"] != "public" and not (repo["visibility"] == "private" and os.environ["P3_READER"] == "gh"):
    raise SystemExit("No read access")
print("Repository read access verified. Write permission is checked separately at upload.")
' <<< "$metadata"
unset metadata
