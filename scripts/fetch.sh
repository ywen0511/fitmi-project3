#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source scripts/ucb_env.sh --require
source scripts/read_access.sh
mkdir -p data
for file in episodes.npz visits.npz p4c_reference.npz assessment.npz; do
  if [[ ! -e data/$file ]]; then
    tmp=$(mktemp -d data/.incoming.XXXXXXXX)
    tag=inputs-v1
    if [[ $file == assessment.npz ]]; then tag=assessment-v1; fi
    if [[ "$P3_READER" == gh ]]; then
      gh release download "$tag" --repo "$GH_REPO" -p "$file" -D "$tmp"
    else
      curl -q -fsSL --proto '=https' --proto-redir '=https' --retry 3 \
        "https://github.com/$target/releases/download/$tag/$file" -o "$tmp/$file"
    fi
    "$UCB_PYTHON" -c 'from p3.cohort import config;import sys,hashlib,pathlib; p=pathlib.Path(sys.argv[1]); sys.exit(int(hashlib.sha256(p.read_bytes()).hexdigest()!={**config("data"),**config("assessment")}[p.name]["sha256"]))' "$tmp/$file"
    mv "$tmp/$file" "data/$file"
    rmdir "$tmp"
  fi
done
"$UCB_PYTHON" -m p3.cohort
