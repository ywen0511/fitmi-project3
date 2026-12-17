# V1 operating procedure

Use restricted storage, umask 077 and the shared ucb_proj environment. The publishing shell has the approved key path and gh on PATH. Compute shells receive only the private storage path, pinned model cache and seven original device UUIDs. Keep the intake list fixed. Never override a scheduler mask. Use the designated compute host for scientific workers. Set UCB_PROJ_ENV before sourcing the activation script.

```bash
source scripts/ucb_env.sh --require
source cluster/offline.sh
"$UCB_PYTHON" scripts/v1.py plan
"$UCB_PYTHON" scripts/v1.py preflight
"$UCB_PYTHON" scripts/v1_drill.py reference posterior-check
"$UCB_PYTHON" scripts/v1_neural_drill.py
"$UCB_PYTHON" scripts/v1.py run reference posterior-check
"$UCB_PYTHON" scripts/v1.py run panel-p4c
"$UCB_PYTHON" scripts/v1.py run panel-gru panel-transformer panel-residual selection --watch
"$UCB_PYTHON" scripts/v1.py status
"$UCB_PYTHON" scripts/v1.py resume reference
```

The restricted root is the parent of UCB_PROJ_ENV. Use a clean branch clone in revisions/<full commit> with data linked to verified inputs. Resume a paused ID from its recorded revision. Confirm the process has exited and the compute lock is available. The work directory STOP file triggers a checkpoint and exit at the next safe boundary. Each segment has a four-hour limit. The launcher requests a checkpoint before timeout and enforces the run cutoff. The registry separates computation and encrypted delivery. A completed ID is skipped on resume.

On the publishing coordinator only, from the reviewed branch with the same environment and the existing protected key, run the following commands. Leave one watch process active. Use verify to inspect finished IDs after publication.

```bash
source scripts/ucb_env.sh --require
"$UCB_PYTHON" scripts/v1.py publish --watch
"$UCB_PYTHON" scripts/v1.py verify reference posterior-check panel-p4c
```

The watcher reads each pinned source tree. Recovery and result packages use distinct authenticated encrypted releases. Keep the original key and its restricted backup separate from all work products. Never reinitialize a missing key. Local completion alone does not establish delivery. Verify requires a restored package, payload checksums, a matching source revision and a recovery receipt.

The r1 amendment uses records-r1 in the restricted root and immutable stages beginning with v1-20261217a-r1. The original run has a separate ledger and superseded releases. After the corrected panel, start the dependency scheduler on the designated compute host from the newest reviewed deployment. It calls the same execution path as the run command, uses the original deadline and does not keep any device allocated between workers. The second and third training seeds depend on the first-seed analysis.

```bash
source scripts/ucb_env.sh --require
source cluster/offline.sh
"$UCB_PYTHON" scripts/v1_checks.py
"$UCB_PYTHON" scripts/v1_pipeline.py
```

## Independent verification and final reconciliation

On compute, use the current reviewed audit checkout and an empty CUDA visibility mask. The audit waits for coordinator receipts. It reads the separate restored directory for every dependency. A single cell can be replayed with the second command. Run it after the relevant receipts exist.

```bash
source scripts/ucb_env.sh --require
source cluster/offline.sh
CUDA_VISIBLE_DEVICES="" "$UCB_PYTHON" scripts/v1_audit.py
CUDA_VISIBLE_DEVICES="" "$UCB_PYTHON" scripts/v1_replay.py forecast-p4c-1701 cem-p4c-1701
```

Run the following in the reviewed coordinator checkout. Before all downloads are ready, omit the restored flag to build the provisional analysis from restricted computation outputs. To check the restored analysis, compare the regenerated figures and tables with the committed versions. Review changes and commit the aggregate reports before the final encrypted publication. The handoff command without the upload flag is a read-only reconciliation. The final upload requires all 250 receipts and rechecks.

```bash
source scripts/ucb_env.sh --require
"$UCB_PYTHON" scripts/v1_status.py
"$UCB_PYTHON" scripts/v1_report.py analysis --restored
"$UCB_PYTHON" scripts/v1_handoff.py
```

After review, from the same pinned source, run the encrypted publication once. Retrying requires the same source and data. Never replace a prior release.

```bash
"$UCB_PYTHON" scripts/v1_handoff.py --upload
```
