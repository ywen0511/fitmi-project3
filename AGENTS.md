# FitMi Project 3 V1 | End-to-end digital twin and scheduling study

**Read this file and execute the study.** Implement the missing methods, test them, run the experiments, monitor interrupted jobs, analyze the results and deliver verified artifacts. This is the assignment for `codex/project3-v1` in [ywen0511/fitmi-project3](https://github.com/ywen0511/fitmi-project3). It supersedes the V0 pilot and its completion pass for this branch. No additional prompt, local Mac files or proposal slides are required.

**Research question.** When a digital twin forecasts a patient's performance more accurately, does it also guide a scheduler to a larger retained gain? Measure prediction, four separate twin capabilities and realized scheduling outcomes. Accept agreement, disagreement and inconclusive evidence. Keep P4C with practice and elapsed time, without a performance ceiling, as the scientific anchor.

## 1. Start a fresh, auditable run

Preserve `main`, `codex/project3-pilot`, existing tags, input Releases, V0 jobs and all prior artifacts. Use the inherited code as a reference. The old ledger, `plans/completion.json`, `config/experiment.json` grid, fitted weights, adapters, environment, predictions, cached features and policy trajectories cannot satisfy V1 cells. Refit every scientific model and regenerate every result from verified inputs. The only pretrained exceptions are pinned public foundation weights. Historical P4C draws are for the reference check only. Resume only an exact V1 job with matching inputs, code and configuration.

1. Inspect active jobs, delivery queues and any V1 ledger on the authorized coordinator. Use a separate checkout and restricted persistent storage. Never switch an active checkout or disturb another run. If starting with only this document, clone as shown. If an appropriate V1 checkout exists, resume there.
2. Record a unique lowercase run ID such as `v1-20261217a`, UTC start and deadlines in `reports/v1/RUN_LEDGER.md`. Prefix every stage with the run ID. Keep job results, manifests and recovery stores isolated from V0. Keep private paths and patient-level records out of Git.
3. Target a first substantive delivery within 48 hours and a verified handoff by 72 hours from first execution, including development and queueing. Save progress throughout. Use up to eight authorized A100s across two nodes, at most four hours per allocation. Fewer GPUs may run the same jobs sequentially. Respect site permissions and the aggregate cap across arrays. Do not assume access to another host. Stop new computation at the cutoff, save unfinished jobs and deliver an honest partial result if needed. Never shrink the design to meet the clock.

### Coordinator setup

Run the first block from a fresh restricted directory only. For a private checkout use the approved Git credential helper.

```bash
set -euo pipefail
umask 077
git clone --single-branch --branch codex/project3-v1 https://github.com/ywen0511/fitmi-project3.git fitmi-project3-v1
cd fitmi-project3-v1
```

Use exactly one shared uv-managed Python 3.11 environment named `ucb_proj` for every Python process, including CPU work, monitoring, testing, analysis, recovery and delivery. Set `UCB_PROJ_ENV` to the same absolute shared path ending in `/ucb_proj` on every host. Reuse the existing environment when available. Never change an environment under active jobs. If the existing environment is busy, continue code review and implementation until it can be updated safely.

```bash
set -euo pipefail
umask 077
test "$(git branch --show-current)" = codex/project3-v1
source scripts/ucb_env.sh --create
source scripts/read_access.sh
uv pip install --python "$UCB_PYTHON" -r requirements-reference.txt
uv pip check --python "$UCB_PYTHON"
bash scripts/fetch.sh
"$UCB_PYTHON" -m p3.splits
```

Persist the resolved absolute environment path in restricted coordinator configuration. Set that same path before activating any additional checkout or batch job. Before production, run the following CPU checks on a permitted host in a subshell. Keep authentication and publication on the coordinator.

```bash
(
  set -euo pipefail
  source scripts/ucb_env.sh --require
  source cluster/offline.sh
  unset GH_TOKEN GITHUB_TOKEN P3_RELEASE_KEY_FILE
  "$UCB_PYTHON" -m unittest discover -s tests -v
  "$UCB_PYTHON" -m p3.pilot
  "$UCB_PYTHON" -m p3.refit
)
```

Inspect `docs/DATA.md` and `docs/OPERATIONS.md` for file formats and existing helpers. Resolve and lock a compatible CUDA and model stack in the same environment before dispatch. Verify the reference tests after any dependency change. In every new shell source `scripts/ucb_env.sh --require`. Use `"$UCB_PYTHON"` and `sys.executable` for children. Cache permitted pinned weights once, verify every required file and hash, then source `cluster/offline.sh` in workers. Keep all training and inference local. Use the scheduler job name `ucb_proj` with accurate job, resource and process records.

**Repair the inherited launch path before production.** Implement a versioned launcher, grid, worker registry, analyzer and verifier. Inspect `cluster/local.sh`, `cluster/complete.sh`, `cluster/submit.sh`, `cluster/queue-local.sh`, `scripts/delivery.py` and related tests. V0 contains CPU-only settings, a fixed deadline, pilot branch checks and fixed stage lists. Pin V1 submission and publication to `codex/project3-v1`, retain repository and permission checks, use a fresh deadline and respect scheduler-provided GPU visibility. Never redirect an old queue. Prove with a dry run that an incorrect destination is rejected.

Run a CUDA forward pass and backward pass on each available node and a real miniature planning batch. Record device, memory, throughput and estimated time by stage. Use GPUs for neural fits, foundation inference and policy optimization. CPU references, posterior calculations and compiled simulations are appropriate where efficient. Without GPU access, continue independent CPU work and report GPU cells as pending. Never report a CPU substitute as completed GPU work.

## 2. Freeze the experiment before opening V1 test outcomes

Commit `plans/v1/protocol.json`, a generated cell manifest, eligibility rules, hyperparameter budgets, seeds, model versions, acceptance tests and analysis definitions. Give each cell a stable ID, dependencies, data and configuration hashes, expected outputs and status. Lock the plan before scoring. Preserve changes as dated amendments. V0 already examined fold 0, so describe this as a revised comparison on a previously examined split. Keep all tuning on training and validation data.

| Required block | Scope |
|---|---|
| Reference | Replay P0 and P2 on historical draws. Verify chronology, dose, learning order, assessment and washout. |
| Environment selection | P4C, GRU state-space, action-conditioned Transformer and P4C + GRU residual. Choose one family on the development panel. |
| Primary twins | P4C, P40, P4D, GRU, Transformer, Mamba-3, PatchTST, Chronos-2 + action adapter and Qwen3-8B + action adapter. |
| Additional controls | Unadapted Chronos-2 and Qwen3-8B forecasts, population-only P4C and the fixed eight-plan policy library. Keep these separate from the primary nine. |
| Twin comparison | All nine primary twins under the same CEM-MPC planner, with all four capability tests. |
| Policy comparison | Personalized P4C with equal allocation, greedy, CEM-MPC, masked PPO and recurrent PPO. Reuse the identical P4C-CEM cell once. |
| Robustness | Frozen versus updated P4C, S1 and S2 reward rescoring, matched eight-plan policy comparison and a same-family environment check. |

Use fold 0 for this 72-hour assignment. Use training seeds 1701, 1702 and 1703 for every stochastic primary twin and PPO fit. Run the entire first seed before prioritizing remaining replications. Fit deterministic methods once and pair their evaluations across the same scenarios. Use separate seed streams for generator selection, environment fitting, model training, planning and simulation. Freeze one patient environment across all primary comparisons. No other folds are required for this handoff. Never claim cross-fold generalization.

### Cohort and clock

- Verify the input hashes and counts for 1,207 people, 9,703 person-task episodes, 840,274 measured observations and 987,978 visit-task rows. Keep 20 tasks for dynamics and the ten v3 tasks in reward order for schedules. Treat `episode == -1` as exposure context only. Never join the separate 26-person assessment cohort to home users.
- Use `p3.splits.panel` for 160 training and 51 selection people. Then use `p3.splits.study_split(d, 0)` for 808 training, 199 validation and 200 test people. The primary paired cohort is the 30 held-out A patients. Report all 200 separately for broader prediction coverage.
- Fit all transforms and dose scales on the applicable training set only. Preserve relative days, weekdays, within-day ordering, gaps and missingness. Compute prior exposure from completed visits across all tasks. Keep completed seconds distinct from prescribed minutes. Never use a patient's future mean, outcomes or realized exposure in a prefix.
- Start from the first five completed visits. Measure forecast error at +1 and +5 visits and the first eligible visit in days [14,21] and [30,37] after the prefix. Score observed targets only. Publish eligibility, exclusions and counts per horizon. V0's 3,051 target rows are a diagnostic for the old full-test mask, never a target to force.
- For the primary ranking, use the same eligible A patients for forecast error and gain at each horizon. Recompute the gain ranking on that exact subset. Include a common-patient sensitivity across horizons. Use patient-balanced metrics. Distinguish a history-only forecast from a conditional forecast with a common supplied schedule. For history-only forecasts marginalize unknown actions using a training-only model or report unsupported cells. If observed future durations are used as proxies in the conditional analysis, give identical information to all compared methods and label it explicitly. Separate native forecast-only baselines when their inputs differ.

## 3. Build independent patients and personalized twins

### Select and freeze one patient environment

Train all four candidates from scratch on the panel. Check temporal ordering, finite 182-day rollouts, nontrivial response to admissible interventions and stability under repeated noise draws. Predeclare numeric thresholds using training data. Reject failures with reasons. Rank eligible families by the mean rank across visit RMSE, calendar RMSE, predictive distribution fidelity, calibration and response consistency across observed dose and gap strata. Break ties by lower 30-day RMSE then cost. Publish components and uncertainties. Keep policy rewards out of selection.

Refit the winner separately on a prespecified patient-level bootstrap of the fold training set with an independent seed and validation-only checkpoint selection. Freeze the fitted model, preprocessing, initialization, latent parameter sampling and hashes before testing. Generate a hidden patient from the allowed prefix, including patient heterogeneity and process noise. Draw hidden parameters once per patient and replicate. Pair the same hidden patient and keyed innovations across methods. The evaluator alone owns hidden state, realizations, future noise and noise-free rewards. A twin may use its own training fit, revealed history, past actions, measured outcomes, noisy assessments and calendar.

Never pass the environment checkpoint, fitted coefficients, hidden posterior samples or state to a twin. Assert distinct artifact lineage and test that privileged-state mutations cannot change a policy decision given identical observations. Even separate fits in one family share structural assumptions. Include rankings with the winning family excluded and a diagnostic on disjoint environment and twin training patients for P4C and the strongest validation-selected neural rival. Keep that sensitivity separate from the single primary environment.

### P4C, P40 and P4D

Preserve `reference/core.py`, `reference/r5_model.py` and `reference/r11_model.py` semantics. P4C has practice and time effects on learning, P4D practice only, and P40 neither. Preserve the observation model, hierarchical task and patient effects, personal slopes where applicable and between-person adjustment. Rate is `b + x + D*u**0.3`. After observing a set add `kappa*sqrt(u)` to memory and decay it by `exp(-dt/tau)` between events. The normalized dose cap 2.073 limits extrapolation in the duration solver. Performance remains uncapped.

Start with `p3.refit.neutral_state`. Fit hierarchical scales and uncertainty using verified variational inference or posterior sampling. Validate approximate inference against a small training-only reference and log convergence, stability across starts, posterior diagnostics and predictive checks. Fixed-scale MAP is an ablation. Infer each new patient's intercepts and applicable slopes from the revealed prefix with shrinkage, then update beliefs as observations arrive. Propagate parameter and state uncertainty. Save posterior summaries at multiple prefix lengths and test that different informative histories can change personal slopes, while an empty history recovers the population prior. Report weak identification and failed convergence.

### Neural and foundation models

- Train on the complete eligible training histories with masked, overlapping or sampled windows spanning early and late observations. Log coverage by episode and time, including rows after observation 48. Avoid a fixed first-48 cutoff. Include irregular timing, action, task identity, observation masks and uncertainty. Test on held-out multi-step forecasts and rollouts.
- GRU and Transformer must learn action-dependent transitions that run throughout simulated futures. Implement a documented Mamba-3 backbone and a masked, time-aware PatchTST with genuine patch encoding. Verify the implementation against the pinned architecture or a numerical reference. Label custom approximations separately. A common six-parameter mechanistic decoder alone cannot qualify these four entries.
- Start the neural search at widths 64 and 128 with at least two blocks where appropriate. Compare at least two validation configurations per family on the first seed, then lock the chosen configuration. Allow up to 100 epochs, validate every epoch and use patience 10 after at least 10 epochs. Report actual optimizer steps, parameters, validation curves, early-stop decisions and calibration. A run still improving at its cap is budget-limited. Check learning on a small overfit test and against a persistence baseline. Keep weak but valid results.
- Load pinned local Chronos-2 and Qwen3-8B weights and verify the complete file list. Retain frozen zero-shot forecasts separately. For primary twins, train a time-aware action adapter or LoRA plus a continuous probabilistic output head using training patients only. Condition on proposed task, duration, timing and rest. Use pretrained representations in the learned response. A single decile token or scalar forecast driving a shared decoder is insufficient. Precompute history representations only when future interventions remain explicit inputs to the learned transition.
- For both foundations show held-out action swaps, timing swaps, no-action and backbone-removal ablations. Confirm gradients reach trainable components and that checkpoint reload reproduces outputs. Log input schema, valid forecast counts, decoding failures, latency and memory. If an architecture or weight is unavailable, record a blocked cell. A proxy cannot inherit its name or satisfy its required cell.

## 4. Evaluate prediction and four distinct capabilities

For each primary twin, report RMSE, MAE, CRPS, sample counts, interval coverage and width by horizon and information regime. Use the same scoring keys within each comparison. Derive predictive scores from the supplied predictive distribution or empirical draws. Label approximations. Keep the following four tables separate. Do not construct an overall twin score.

| Capability | Required experiment | Outputs |
|---|---|---|
| Explainability | Clone matched histories. Change one task's dose over 0, 1, 3 and 6 minutes at fixed rest. Then vary rest over 1, 7, 14 and 30 days after 3 minutes. Keep all other inputs fixed. | Signed response curves, direction agreement with a declared near-zero tolerance, magnitude and recovery error by task. |
| Intervenability | Compare at least 32 predeclared equal-budget plans including the original eight. Include spacing, rest and task-mix contrasts. Fork identical hidden states, use paired noise, and estimate expected gains over at least 16 trajectories per plan. | Signed pairwise gain errors, patient-level rank agreement, top-plan accuracy and regret against the best plan in the set. |
| Learnability | Reveal 0, 5, 10 and 20 observations and separately 0, 2, 4 and 8 weeks. Match frozen and updated conditions at the same origin with the same action history. Predict the next complete visit and repeat the plan test. | Forecast and regret curves, available patients, prefix counts, parameter or belief change and update cost. Explain any partial-visit boundary. |
| Diversability | For identical prefixes and at least three fixed plans, generate at least 128 complete, temporally coherent futures per patient and twin through day 182. Sample patient uncertainty once per path, then propagate process and measurement noise separately. | 90% and 95% coverage, interval width, CRPS, variance decomposition, temporal correlation and endpoint spread. Separate observed-data calibration from simulator recovery. |

Test that changing unrevealed outcomes leaves earlier predictions and actions unchanged. Also perturb future times and durations in the history-only regime. For conditional forecasts vary the supplied plan independently of measured outcomes. Measure calibration on held-out observations wherever identifiable. Simulated counterfactual agreement cannot establish a clinical effect.

## 5. Compare scheduling fairly

Use `p3.protocol` and frozen v3 task order and score coefficients. Simulate days 0–167 of training, days 168–181 of washout and assessments before training every 14 days from day 0 through day 182. Apply learning from ten 15-second tests after measurement, outside the training budget. Use nonnegative integer minutes, one set per task per day, at most 60 minutes daily and 180 per protocol week. Allow rest. Validate every trajectory, including integrality. Keep all 24 weekly decisions on the same clock. The primary outcome is day-182 minus baseline **unclipped expected ArmCAM-scale index** under the evaluator. Report task gain separately. Use the hypothetical 52-week baseline, pair time offsets and label every scheduling outcome as simulated.

1. **Vary the twin.** Hold CEM-MPC fixed across all nine. Use a 14-day lookahead truncated at the training boundary, 64 candidates, eight elites and two iterations per decision. Score through washout with the same feasible equal continuation. Use the same predeclared point-estimate convention and planning seeds. Execute seven days, assimilate observations and replan. Batch candidate rollouts on GPU where useful. Report realized outcomes from the independent evaluator only.
2. **Vary the scheduler.** Hold personalized P4C fixed. Use equal P2, greedy, CEM-MPC, masked PPO and recurrent PPO. Give adaptive methods the same feasible minute allocations using a shared constrained action builder with rest and early stop. A sequential masked or autoregressive policy must preserve joint log probability. Check actual reachable schedules on small enumerated cases. No dummy invalid action or eight-template restriction in the primary comparison. As a secondary controlled comparison restrict every adaptive method to the same eight plans and train corresponding restricted policies separately.
3. **Train RL on training simulators only.** Use real on-policy rollouts and separate validation patients. Target at least 250,000 weekly decisions per primary PPO variant per seed, with at least five validation checkpoints. Extend toward one million if still improving and time allows. Report curves, validation gains, KL, entropy, clip fraction, value loss, constraint violations and comparison with random feasible and equal policies. Record restricted-policy budgets separately. Treat undertrained runs as partial. Keep true patient parameters, simulator rewards at inference and future data out of policy features.
4. Evaluate at least eight paired simulation replicates per patient, independent of training seeds. Save patient, seed, replicate, weekly actions, assessments, gain, cap hits, unused minutes, violations, latency and compute use. Rescore identical trajectories under S1 and S2. Repeat P4C-CEM with measurement updates frozen. Never compare differing planning budgets as matched.

## 6. Make interruption and delivery routine

The inherited `Recovery.due()` uses a 1,800-second interval. Implement and test a V1 interval of at most 900 seconds. Replace fixed V0 stage names, timeouts, device labels, zero GPU-hour constants and report prose in the V1 path. Keep the original V0 records intact.

Use a persistent authorized coordinator. Implement a single V1 entry point supporting plan, preflight, run, status, resume, verify and publish. Document the exact working commands in `reports/v1/RUNBOOK.md` and actually execute them. Commit reviewed code and plans before each dispatch. Keep immutable source revisions per live job. Use Slurm with a five-minute warning or an equivalent permitted scheduler. Track peak RAM, GPU memory, disk use, free bytes, quota, estimated next write and actual GPU-hours. Existing filesystem utilization over 80% alone must not block launch. Bound temporary files and recovery storage. On a real capacity or write failure preserve valid data and resume on approved storage.

- Wire `p3/recovery.py` into every scientific worker. Save cumulative partial results and loadable state at least every 15 minutes, at validation best, after each evaluation shard, on warning and before exit. Bound work units so deadlines can be honored. Record model, optimizer, scheduler, scaler, sampler, RNG, posterior or chain state, cursor and signatures. Include PPO buffers or complete update boundaries. Save planning week, belief, evaluator state, noise keys, remaining budget, partial actions and completed row IDs.
- Use atomic generations, one writer per job and restart from the newest valid compatible generation. Keep the latest two good generations plus validation best. Before production, deliberately interrupt and resume one small job per worker family, including posterior inference, neural fits, foundation adapters, PPO, planning and analysis. Compare the next update, row keys and outputs to an uninterrupted control at declared tolerances. Reject corrupted or mismatched state.
- Check scheduler state before resubmission. On preemption, timeout or checkpoint exit 75 requeue only unfinished work under the original job identity. Distinguish pending publication from failed computation. Do not rerun a completed cell to fix permissions. Preserve a restart command and remaining budget after every segment.
- At first recoverable state, every two hours with changes and at stage exit, publish encrypted snapshots with partial metrics and checkpoints. Publish separate final results and deployable checkpoints. Use `recovery-<run>-...` and `results-<run>-...` with immutable names. Verify remote download, authenticated decryption, checksums, restore and replay before rotating superseded local generations. Never delete prior releases or the only good copy.

### GitHub is the sole outbound destination

Use only `github.com/ywen0511/fitmi-project3`, repository ID `1499827552`. Verify identity, non-fork status, remote and write permission before transfers. Use existing approved coordinator credentials. Fast-forward reviewed V1 source, plans, tests and sanitized aggregate reports only to `codex/project3-v1`. Never force-push, change visibility, change access or modify the V0 branch. Start with read access. If publication is pending, retain private verified local results and retry every five minutes on the coordinator within the delivery window. Never mark queued assets as uploaded.

Use the existing `scripts/seal.py`, `scripts/publish.py`, restore and rotation protections for both public and private visibility. Keep the original coordinator key outside Git with owner-only access and an approved restricted backup. Verify the key before resuming old V1 state. Never silently replace a missing key. For a genuinely fresh run, initialize a protected key once if needed. Never expose secrets, raw patient data, individual outputs, prompts, logs or base weights in Git, release descriptions or chat. Encrypt every result and checkpoint asset, including manifests, before upload. No Hugging Face uploads, external inference, telemetry, model hubs, trackers, other repositories or third-party storage. Inbound downloads of permitted packages and pretrained weights are allowed. Never pass credentials or the release key to compute workers.

## 7. Prove what ran and report what the evidence supports

Produce each of the following without further prompting.

- **Reviewable summary.** Commit `reports/v1/STATUS.md` and `reports/v1/RESULTS.md` with disclosure-safe aggregate metrics, matched counts, training budgets reached, resource use, limitations, failed cells, release links and verification status. Omit identifiers, small identifying strata, raw traces and private paths. Keep detailed evidence encrypted. Report the exact status at 48 hours and at cutoff or earlier verified completion.
- **Evidence package.** Include one row per expected cell with source revision, data and configuration hashes, pretrained revisions, initialization lineage, seed, host class, start/end UTC, device, measured runtime and memory, examples seen, training steps, validation history, selected checkpoint, actual evaluation counts, exclusions and immutable artifact checksums. Include executable replay commands, dependency lock, data dictionary, paired row keys and raw numerical tables inside the encrypted package.
- **Analysis.** Report paired differences from P4C-CEM and 95% intervals using 2,000 patient-cluster bootstrap resamples. Keep all repeated outcomes together, average seeds and replicates within patient, and report between-seed variation separately. Recompute matched model rankings in each bootstrap. Show horizon-specific Spearman agreement, uncertainty and concrete rank reversals for prediction and each capability versus retained gain. Define orientation and ties in advance. Treat correlations across nine models as exploratory. A confidence interval crossing zero does not prove equivalence.
- **Independent verification.** Restore the uploaded packages into a clean restricted directory. Rebuild tables and figures from per-patient outputs. Check hashes, row uniqueness, common masks, paired innovations, constraints and all declared counts. Reload every selected model and policy and reproduce a prespecified sample of predictions and trajectories. Test the report generator with reversed rankings and intervals that exclude zero. Compute winners and interpretation from the tables. No fixed outcome sentences.
- **Final accounting.** Publish a manifest reconciliation with expected, completed, failed, blocked, pending and remotely verified counts by family. Use separate scientific and delivery statuses. Mark the study complete only when all mandatory cells and acceptance checks pass and remote restoration is verified. Otherwise state exactly what remains, why, the latest safe checkpoint and the executable resume command. Never treat a successful smoke test, an existing archive or elapsed time as proof of completion.
