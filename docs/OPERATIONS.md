# Compute and encrypted release runbook

Read [the scientific assignment](../AGENTS.md) first. The cluster worker implementations for new models are part of that assignment. The commands below orchestrate them. The only outbound research destination is the existing repository ywen0511/fitmi-project3 on github.com. Do not create other repositories, external experiment trackers, datasets, gists, buckets or model-hub repositories. For uploads, use a repository-scoped credential from the cluster's approved secret mechanism. Never include it in an export. The reporter needs GitHub Contents write permission. Keep the credential on the publishing host only.

## Public and private repository support

Follow [storage, key and checkpoint instructions](../AGENTS.md#storage-release-keys-and-disk-limits). Use the same commands for either visibility. The coordinator encrypts assets before the GitHub CLI sees them. Read access suffices to start. The signed-in coordinator needs write permission only to publish. Follow the [delayed upload procedure](../AGENTS.md#1-start-or-resume-safely). Never use a raw release upload command. Restores require the original coordinator key. The script named `scripts/private.sh` now checks the fixed destination, repository identity, non-fork status and write permission for both visibility modes.

## Bootstrap and preflight

1. Follow the [single uv environment instructions](../AGENTS.md#one-mandatory-uv-environment-for-the-entire-pilot). Set UCB_PROJ_ENV to the same absolute shared path ending in /ucb_proj on the coordinator and all nodes. Run `source scripts/ucb_env.sh --require` in every new shell after initial setup. Use the Slurm job name `ucb_proj` for all CPU and GPU jobs. The second input release supplies an independent assessment cohort. The input loader verifies SHA-256 before use. On re-entry a modified local file fails the check. Quarantine it under restricted scratch, then fetch fresh data. Do not commit data.
2. Inspect scheduler resources with site-provided commands such as `sinfo`, `scontrol show partition` and, inside an allocation, `nvidia-smi`. Confirm whether the two nodes share a filesystem. Request the approved partition/account and wall time only. Limit concurrent allocations across **all** arrays to eight A100 GPUs total. Use one shared read-only code revision with private scratch for each run. If there is no shared filesystem, stage inputs via approved internal cluster storage and return outputs to the login host before publishing. No third-party transit or inference.
3. Pre-cache permitted model weights with pinned hashes in a restricted directory outside Git. Install a single compatible package set in `ucb_proj` with `uv pip install --python "$UCB_PYTHON"` before starting jobs. Save exact runtime locks, binary versions and environment hashes without secrets. Set `report_to=[]`, `push_to_hub=False`, disable remote logging and use local-only model loading. Source `cluster/offline.sh` for execution. The environment flags are additional precautions, not a network firewall. Use cluster controls to deny worker egress where available. Never use external LLM APIs or log patient histories.
4. Commit experiment plans, source and configuration before dispatch. Keep reviewed commits on codex/project3-pilot. The monitor can push them when write permission becomes available. Use a dedicated worktree or clone per active source revision. Do not switch commits or edit a working tree underneath running jobs. Use one coordinator per stage.

```bash
source scripts/read_access.sh
git remote get-url --push origin
# Expect https://github.com/ywen0511/fitmi-project3.git or the equivalent GitHub SSH URL.
# The monitor handles the push to codex/project3-pilot.
```

On the login host, set any required Slurm account and partition via the site's SBATCH_ACCOUNT and SBATCH_PARTITION variables. Override only operational options when needed. The launcher requests one GPU and one node per job and does not require multi-node DDP. If the site requires gres instead of gpus, adapt that option once and record the change. Use the scheduler for all computation. Keep the monitor on a permitted submit host.

## Interruptible pilot runs

Follow the [mandatory recovery procedure](../AGENTS.md#mandatory-interruption-and-restart-procedure) before submitting any pilot job. Plan at most four hours per allocation. The shared recovery store, worker save calls and persistent coordinator are all required. A fresh stage ID with the same locked job JSON and source revision finds existing checkpoints automatically. The encrypted recovery releases supplement final results.

## Worker interface

A worker is a trusted, committed Python script run as `"$UCB_PYTHON" workers/NAME.py /path/to/job.json` from the checkout. Set `PYTHONPATH` to the checkout for package imports. It reads one JSON data record, never shell text. It gets P3_STAGE, P3_JOB_INDEX, P3_WORK and P3_EXPORT. Keep raw logs, local resume files, model downloads and scratch in P3_WORK or other ignored private storage. Write ONLY approved release artifacts to P3_EXPORT. Do not link to arbitrary files. Use paths relative to the export tree in all manifests.

Every worker must produce metrics.json and provenance.json as JSON objects. For jobs with checkpoint=true include checkpoint.json identifying the relative artifact paths and hashes, a trained checkpoint or adapter, normalizers, optimizer/scheduler and RNG state if needed for resumption, and the exact command to load and evaluate. Use a nonempty `files` object mapping each export-relative path to its SHA-256 hex string and a `reload_command` string. Include pinned model metadata as a file for zero-shot experiments. The dispatcher and finalizer both check the listed hashes. The finalizer also checks the metrics, provenance and manifest hashes against the worker exit record. Use nonempty JSON objects. Verify loadability in the worker before returning zero. A zero-shot model can reference the immutable public base revision with local adapter or prompt state. Never bundle third-party base weights, private prompts or API credentials.

For each scored patient retain pseudonymous person index, fold, seed, comparison, method, horizon, outcome, prediction or interval, action, paired noise key, constraint diagnostics and costs as appropriate. Do not copy source input files or intermediate caches. Keep all measured scientific results, including negative results. Use a data dictionary for predictions. Register all attempted jobs and brief sanitized failure reasons. Write the common report, tables, plots, commands, seeds, environment hashes and checkpoint reload tests in the stage export root or a final analysis stage. Export filenames must use plain ASCII letters, numbers, plus, underscore, dot, hyphen or equals. No hidden files, symlinks or hard links. Prefer Parquet, JSON, NPZ and safetensors. Avoid unsafe deserialization.

## Launch, monitor and automatically publish

Always start with an infrastructure-only test. The smoke worker contains no patient records and does not exercise model training. This Slurm example submits two independent jobs and **publishes** their status and metrics on completion. Pick a new lowercase stage ID every time the contents change.

```bash
export PYTHONPATH="$PWD"
export P3_TIME=00:10:00 P3_CPUS=2 P3_MAX_GPU=2
"$UCB_PYTHON" scripts/grid.py cluster-smoke-v1 smoke
bash cluster/submit.sh cluster-smoke-v1 tests/smoke_worker.py
```

Run the monitor in a persistent session and verify `gh` authentication there. Slurm stdout/stderr stays under runs/STAGE/logs and is excluded from upload. The submitter waits for the array, aggregates every expected task including missing and failed ones, writes local status, then uses cluster/deliver.sh to publish or start a persistent five-minute retry loop. Inspect runs/STAGE/delivery.json separately. A partial stage is published with failed indices, then exits nonzero. Correct and resubmit the failed cells under a new stage ID. After a submit-host disconnect run `bash cluster/monitor.sh STAGE` using the same checkout. Inspect `sacct` first if queue visibility is restricted. For clusters without Slurm, implement an equivalent local scheduler adapter with exclusive device assignments. Run the same dispatcher and invoke the finalizer as an automatic after-any dependency on the publishing host.

The registry generates **templates**, not completed workers. For environment selection run `"$UCB_PYTHON" scripts/grid.py select-v1 environments`. The pilot’s four jobs use the development panel only. After selecting one environment, retain only the winner for the fold 0 refit. For the two comparisons use the same planner across eligible twins and the same P4C twin across policies. Add explicit evaluation, oracle, sensitivity and bootstrap stages. Freeze each jobs.json in the source branch under plans/STAGE.json and copy it into the ignored runs tree for execution. Keep only non-sensitive configuration in job JSON. For example, once workers/twin.py exists, has passed acceptance tests, and has been committed locally:

```bash
export PYTHONPATH="$PWD" P3_TIME=04:00:00 P3_CPUS=4 P3_MAX_GPU=8
"$UCB_PYTHON" scripts/grid.py twins-v1 twins
mkdir -p plans
cp runs/twins-v1/jobs.json plans/twins-v1.json
git add plans/twins-v1.json
git commit -m "Lock twin grid before execution"
bash cluster/submit.sh twins-v1 workers/twin.py
```

Split heterogeneous jobs into resource classes. Keep the sum of simultaneous GPU caps at eight or less. A long stage may be subdivided by fold, seed or method for incremental upload and recovery. Do not spend GPU allocations on CPU-only reference fits. For repeat outcomes use new IDs. To retry only an interrupted upload, retain the exact original export, checkout and stage ID.

## Artifact integrity

For a manually assembled analysis stage use runs/STAGE/export/status.json with fields state, commit (full pushed Git SHA), purpose and any failed cells. Valid states are pilot, complete, partial, blocked and failed. Clean the export at the producer, including provenance paths and error messages. Only allowlisted export formats are packaged. The publisher is not a clinical redaction tool. Run the following in a dedicated checkout:

```bash
"$UCB_PYTHON" scripts/publish.py STAGE
"$UCB_PYTHON" scripts/publish.py STAGE --upload
```

The default is a local dry run. For automatic retries run `bash cluster/deliver.sh STAGE` in the locked coordinator checkout. Direct --upload requires write access immediately. Publication is locked to the repository name, numeric ID, write permission and pushed source commit. It uses draft releases, encrypted parts with at most 256 MiB of plaintext each, a file-level and part-level SHA-256 manifest, retries and remote GitHub digest verification. It does not clobber conflicting assets. Budget at least three additional archive sizes on scratch during recovery verification. Split exports approaching 22 GiB into multiple uniquely named stages before submission. If a draft has a damaged or conflicting asset, preserve it for diagnosis and use a new ID. Do not delete old evidence or change visibility.

After each stage, check the new release, restore to a previously nonexistent restricted directory and verify representative model loading and inference. From the repo root set the actual stage ID and run:

```bash
stage=handoff-v1
source scripts/read_access.sh
umask 077
mkdir -p "runs/retrieved-$stage"
gh release download "results-$stage" --repo "$GH_REPO" -D "runs/retrieved-$stage"
"$UCB_PYTHON" scripts/restore.py "runs/retrieved-$stage" "runs/restored-$stage"
```

The restore script checks the tar and member hashes. Verify the release ID and pushed revision before loading any model. Only the verified recovery generation rotation is automatic. Keep all original inputs, final exports and remote releases. Update the main experiment ledger with exact release URLs, missing cells and retry lineage. Publish final manuscript-ready tables and the run index to this same repository.

