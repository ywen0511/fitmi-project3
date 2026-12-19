# Restricted execution

Use the approved coordinator checkout with the restricted configuration in .git/start. Its shared V2_ROOT contains a separate pinned clone per commit, records, restored exports and input links. Use the same absolute UCB_PROJ_ENV on the compute host. Never print credentials, patient rows or worker logs in reports.

```bash
umask 077
source .git/start
source scripts/ucb_env.sh --require
uv pip check --python "$UCB_PYTHON"
bash scripts/fetch.sh
"$UCB_PYTHON" -m p3.splits
"$UCB_PYTHON" scripts/v2.py plan
"$UCB_PYTHON" scripts/v2.py status
"$UCB_PYTHON" scripts/v2_report.py
```

For scientific jobs use the pinned revision on the compute host with the restricted compute configuration, offline environment and original device allowlist. Set CELL to a locked ID. For a new job use the reviewed deployed revision. Resume only the recorded revision and only when the worker has exited. The launcher checks dependencies, device occupancy and a per-cell lock.

```bash
source "$V2_ROOT/compute"
"$UCB_PYTHON" scripts/v2.py preflight
"$UCB_PYTHON" scripts/v2.py run "$CELL" --watch
"$UCB_PYTHON" scripts/v2.py resume "$CELL" --watch
```

Only the coordinator runs the single publication process. It encrypts recovery and results separately and checks downloads before cleanup. The coordinator uses the repository and V2 branch guards.

```bash
"$UCB_PYTHON" scripts/v2.py publish --watch
"$UCB_PYTHON" scripts/v2.py verify "$CELL"
```

The original commands for reference comparisons use scripts/v2_arch.py, scripts/v2_structured.py, scripts/v2_continuous.py and scripts/v2_selective.py with argument 9 or 15 for the latter. Run the latter on the approved compute host with the availability guard enabled. See [compute accounting](COMPUTE.md) for encrypted release links.

## Patient-partition transition

The original fixed-18 worker acknowledged the checkpoint request and exited at a day boundary. The coordinator verifies its encrypted recovery release first. In the committed compute snapshot, use the following once to retain the original attempt record, continue the partial patient, verify all partitions and reassemble the complete comparison. The command expects the six other partition workers to have been dispatched individually. The restricted compute configuration must be active. Use the device mask inherited from the scheduler and the original UUID allowlist.

```bash
"$UCB_PYTHON" scripts/v2_continue_panel.py
```

For each subsequent screen job the coordinator publishes and restores the encrypted export. Numerical replay runs in fresh compute processes with no keys or credentials. Run the guarded verification command for the exact cell after restoration. An existing restored directory permits offline replay.

```bash
"$UCB_PYTHON" scripts/v2.py verify "$CELL"
"$UCB_PYTHON" scripts/v2_report.py
```

The [verification report](VERIFICATION.md) lists the independent development drills. The additional diagnostic command is `"$UCB_PYTHON" scripts/v2_diagnostics.py` after all four independent chains have been restored and verified.

## Selection and fold boundaries

The offline queue checks numerical replay evidence before selection, uses the pinned compute snapshot and waits without acquiring CUDA resources. It exits on unresolved worker failures. An active invocation owns an exclusive queue lock. After the panel comparison and its seven partition checks, the coordinator must restore the resulting selection and the compute host must verify it before expansion.

```bash
"$UCB_PYTHON" scripts/v2_queue.py selection
```

Generate the manifest in the coordinator checkout from verified selection evidence, review it, commit the exact file and deploy the immutable snapshot.

```bash
"$UCB_PYTHON" scripts/v2_lock.py expand
```

Only the committed expansion can supply jobs for the development queue. Run it on the approved compute host. The coordinator's fold publisher monitors the registered fold IDs.

```bash
"$UCB_PYTHON" scripts/v2_queue.py development
```

The coordinator checks both folds' development receipts and checkpoints before generating the paired lock. Commit and deploy that file before invoking the holdout queue on the compute host.

```bash
"$UCB_PYTHON" scripts/v2_lock.py paired
```

```bash
"$UCB_PYTHON" scripts/v2_queue.py holdout
```

The fold commands describe the remaining workflow. Only evidence in the acceptance register counts toward completion.

The private aggregate cache stores repeated hash checks and sanitized summaries. Keys bind the immutable artifact path, device, inode, length, modification and change times, expected digest or aggregation code and run. Files less than a minute old bypass reuse. Changed metadata triggers a fresh read. The bilateral lock still requires fresh content hashes. Every loaded model and experiment input receives the full content check. Cached summaries cannot create verification receipts. The 19 December trial matched the existing development and computation reports byte for byte.
