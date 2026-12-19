# Qwen panel recovery

Each completed patient batch contains 48 plans with 16 simulations each. This table covers only the most recent recovery generations that passed GitHub download, decryption and file verification. The live jobs may be farther along. These counts describe execution only.

| Partition | Verified UTC | Completed batches | Completed paths | Saved copies | Retired copies | Attempt |
|---|---|---:|---:|---:|---:|---:|
| [0](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v2-20261217a-panelpart-0-975a7beb46ad229c) | 2026-12-17 20:44 | 9 | 6912 | 2 | 5 | 2 |
| [1](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v2-20261217a-panelpart-1-6fa663cc611644d3) | 2026-12-17 20:02 | 7 | 5376 | 2 | 2 | 2 |
| [2](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v2-20261217a-panelpart-2-96a1dbcc01b164e0) | 2026-12-17 20:01 | 7 | 5376 | 2 | 2 | 2 |
| [3](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v2-20261217a-panelpart-3-8306b3e53a211e2d) | 2026-12-17 20:03 | 7 | 5376 | 2 | 2 | 2 |
| [4](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v2-20261217a-panelpart-4-fdbc893d6a0cd3d6) | 2026-12-17 20:03 | 7 | 5376 | 2 | 2 | 2 |
| [5](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v2-20261217a-panelpart-5-8d762a54a99565b7) | 2026-12-17 20:05 | 7 | 5376 | 2 | 2 | 2 |
| [6](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v2-20261217a-panelpart-6-628d45d160e3c78f) | 2026-12-17 20:08 | 7 | 5376 | 2 | 3 | 2 |

Across seven partitions these releases cover 51 of 51 complete patient batches and 39,168 of 39,168 paths. Partial days are excluded. The complete comparison additionally requires the ordered panel union, all locked probes and independent numerical replay.

## Fold feedback replay on 17 December

The first fold 1 Transformer replay at seed 1701 failed the state comparison. History construction had gradient tracking enabled in the verifier while production probes ran entirely with gradient tracking off. The diagnostic isolated the difference to the latent state. Both planning rounds chose matching actions. Running the same verification in production inference mode reproduced all 105 sampled histories and the locked checker accepted all 2,601 probes. This diagnostic wrote no acceptance receipt. The corrected verifier runs the entire feedback comparison with gradients off and requires fresh fold receipts. Training gradient checks, stored traces, scores and tolerances are unchanged.

## Parallel tree inference on 18 December

The tree planner evaluates many independent rows. Subsequent worker revisions distribute blocks of 128 rows over up to 12 CPU threads. Within each prediction, every split, threshold, float conversion and tree accumulation retains the serial order. Training and the original verifier reference remain available. The command `"$UCB_PYTHON" scripts/v2_tree_check.py` compared the serial and parallel predictions from the two restored boosting fits at seed 1701. All 17,920 predictions matched bit for bit on generated feature matrices. A 5,120-row batch took about 2.4 milliseconds in parallel and 24 to 25 milliseconds serially on this host. This measures tree inference alone. Existing workers retain their pinned revision.

## Mamba-2 repeatability, 18 December

Fold 0 seed 1701 and fold 1 seed 1702 each had an exact module fingerprint mismatch during independent feedback replay. Two subsequent full verification runs for fold 0 seed 1701 passed unchanged. A passing repeat does not resolve intermittent drift. Treat cross-process repeatability as unresolved and withhold adaptive acceptance for affected fits.

Fold 1 seed 1701 also stopped on attempt four of its day-182 continuation. One of 512 objective comparisons in a branch exceeded the preset tolerance. The maximum absolute error was 0.000027164 and maximum relative error was 0.0000010324. We retained the failure under the original revision and authenticated generation 52 with 151 groups complete. A fresh-process retry uses the original checkpoint, ordered probes, worker and thresholds. A planned retry carries no scientific or verification credit. No test outcomes were accessed.

## Deterministic Mamba-2 continuation, 18 December

The [original fold 1 seed 1702 feedback evidence](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-f1-s1702-t8-feedback) failed the module fingerprint test across processes. Independent repeated runs in a single process matched each other. We preserve that failure. The original fitted weights, locked probes and tolerances are fixed. The entire feedback evaluation is repeated under a new immutable release suffix `-det2`. Both execution and verification use the pinned upstream deterministic kernel selection with autotuning disabled for this repeat, its dependent continuation, seed 1703 Mamba-2 probes and continuations, and future Mamba-2 holdout jobs. Existing runs retain their original settings. The change addresses reproducibility and does not establish the source of the drift. The Mamba-2 queue gives priority to the long dependency chain without changing eligibility.

## Continuation replay, 18 December 2026

Fold 1 seed 1701 Mamba-2 completed its fifth attempt. Two independent replay processes failed the weekly allocation comparison. The [original continuation](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-f1-s1701-t8-fork) remains rejected. The [original feedback evidence](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-f1-s1701-t8-feedback) passed its standalone replay. To keep both stages on identical kernels, we repeat both using the original fit, the entire locked probe set and a separate deterministic release lineage. The original execution and replay records remain archived. No holdout scores were available for this decision.

## Fold 0 continuation replay, 19 December 2026

The [original seed 1702 continuation](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-f0-s1702-t8-fork) failed the weekly allocation replay. The [original feedback comparison](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-f0-s1702-t8-feedback) had passed its standalone replay. We archive both and repeat the paired stages in the deterministic lineage with the same fitted checkpoint and unchanged probes. The previous result remains rejected. The two fold 1 deterministic feedback repeats have passed replay. Their continuation results are still pending.
