#!/usr/bin/env bash
# Run on a login host with access to Slurm and GitHub. Keep alive with tmux.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source scripts/ucb_env.sh --require
stage=${1:?supply a stage id}
worker=${2:?supply a repo-relative Python worker}
[[ $stage =~ ^[a-z][a-z0-9-]{1,60}$ && -f $worker ]] || exit 2
source scripts/read_access.sh
"$UCB_PYTHON" scripts/storage.py
[[ $(git remote get-url --push origin) =~ ^(https://github.com/|git@github.com:)ywen0511/fitmi-project3(\.git)?$ ]] || exit 3
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
git ls-files --error-unmatch "$worker" >/dev/null
root="runs/$stage"
mkdir -p "$root/logs"
n=$("$UCB_PYTHON" -c 'import json,sys; rows=json.load(open(sys.argv[1])); assert isinstance(rows,list) and len(rows)>0; print(len(rows))' "$root/jobs.json")
[[ ! -e "$root/array.id" ]] || { echo "Stage already submitted. Resume the monitor or use a new ID." >&2; exit 2; }
[[ ${P3_MAX_GPU:-8} =~ ^[1-8]$ ]] || exit 2
[[ "$(git branch --show-current)" == codex/project3-pilot ]] || { echo "Use the reviewed pilot branch." >&2; exit 2; }
git rev-parse HEAD > "$root/source.sha"
id=$(env -u P3_RELEASE_KEY_FILE -u GH_TOKEN -u GITHUB_TOKEN -u HF_TOKEN -u OPENAI_API_KEY -u WANDB_API_KEY -u ANTHROPIC_API_KEY sbatch --parsable --signal=B:USR1@300 --nodes=1 --ntasks=1 --gpus=1 --cpus-per-task="${P3_CPUS:-4}" --time="${P3_TIME:-04:00:00}" --array="0-$((n-1))%${P3_MAX_GPU:-8}" --output="$root/logs/%A-%a.out" --error="$root/logs/%A-%a.err" --job-name=ucb_proj cluster/worker.sh "$stage" "$worker" "$UCB_PROJ_ENV")
id=${id%%;*}
[[ $id =~ ^[0-9]+$ ]]
echo "$id" > "$root/array.id"
echo "Submitted $id for $stage"
bash cluster/monitor.sh "$stage"

