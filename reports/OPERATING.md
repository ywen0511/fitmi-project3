# Pilot operation on the authorized single host

The home checkout holds the coordinator and the local pilot branch. Each execution worktree contains its own runs directory. The private mirror in the common Git directory collects immutable generations, stage archives and local restores. Delivery clones under the common Git directory retain the source SHA and a dedicated runs folder for each revision. Each delivery.json records pending or uploaded. The final remote restore receipt is github/verified.json under the working volume.

To check and retry deliveries in the existing coordinator checkout, use the commands below. Keep the same release key and the same runtime. The audit command compares recomputed tables byte for byte after remote restoration.

```bash
umask 077
export PATH="$HOME/miniconda3/bin:$PATH"
source .git/activate
export P3_RELEASE_KEY_FILE="$HOME/projs/code/.fitmi-release-$(id -u)/ucb_proj.key"
for receipt in .git/delivery/*/runs/*/delivery.json; do
  folder=$(dirname "$receipt")
  (cd "$folder/../.." && source scripts/ucb_env.sh --require && "$UCB_PYTHON" scripts/delivery.py "$(basename "$folder")" --once) || true
done
"$UCB_PYTHON" scripts/audit_release.py "$d" --remote --final
```

The local launcher accepts stage, worker and ordered indices after jobs.json is staged. Use a fresh stage ID and the original source revision for any interrupted cells. It sets an empty CUDA_VISIBLE_DEVICES, times out after 225 minutes with a 15-minute grace interval, and serializes writers per stage. On this short pilot, the largest fit saves at optimizer boundaries. Controllers save at PPO update and completed patient boundaries. An interrupted patient replays from its keyed start. The coordinator preserves all originals pending remote verification.
