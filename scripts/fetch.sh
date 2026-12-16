#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source scripts/private.sh
mkdir -p data
for file in episodes.npz visits.npz p4c_reference.npz assessment.npz; do
  if [[ ! -e data/$file ]]; then
    tmp=$(mktemp -d data/.incoming.XXXXXXXX)
    tag=inputs-v1
    if [[ $file == assessment.npz ]]; then tag=assessment-v1; fi
    gh release download "$tag" --repo "$GH_REPO" -p "$file" -D "$tmp"
    python -c 'from p3.cohort import config;import sys,hashlib,pathlib; p=pathlib.Path(sys.argv[1]); sys.exit(int(hashlib.sha256(p.read_bytes()).hexdigest()!={**config("data"),**config("assessment")}[p.name]["sha256"]))' "$tmp/$file"
    mv "$tmp/$file" "data/$file"
    rmdir "$tmp"
  fi
done
python -m p3.cohort
