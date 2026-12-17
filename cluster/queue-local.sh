#!/bin/bash
# One immutable publishing checkout per completed source revision.
set -euo pipefail
umask 077
stage=$1
[[ $stage =~ ^[a-z][a-z0-9-]{1,60}$ ]]
root=$(git rev-parse --path-format=absolute --git-common-dir)
head=$(cat "runs/$stage/source.sha")
[[ $head =~ ^[a-f0-9]{40}$ ]]
dest=$root/delivery/$head
mkdir -p "$root/delivery"
exec 9>"$root/queue.lock"
flock 9
if [[ ! -d "$dest/.git" ]]; then
 git clone --no-hardlinks -q "$root" "$dest"
 git -C "$dest" remote set-url origin https://github.com/ywen0511/fitmi-project3.git
 git -C "$dest" switch -q --detach "$head"
 git -C "$dest" branch -f codex/project3-pilot "$head"
 git -C "$dest" switch -q codex/project3-pilot
 mkdir -p "$dest/runs"
fi
target=$dest/runs/$stage
echo "$(pwd -P)/runs/recovery-store" > "$dest/.git/worker-store"
mkdir -p "$target"
cp -p "runs/$stage/"{jobs.json,source.sha} "$target/"
"$UCB_PYTHON" scripts/mirror.py "$(pwd -P)/runs/recovery-store" "$dest"
if [[ ${2:-} == active ]]; then
 cd "$dest"
 "$UCB_PYTHON" scripts/delivery.py "$stage" --active || test $? = 75
 exit
fi
cp -a "runs/$stage/export" "$target/"
cd "$dest"
flock -u 9
exec 9>&-
bash cluster/deliver.sh "$stage"
