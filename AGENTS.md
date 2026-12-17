# FitMi Project 3 V2 | Which patient models improve decisions?

**Execute this assignment from the repository alone.** Implement, run, monitor, resume, analyze and deliver the experiments below. This file supersedes the V0 and V1 instructions on `codex/project3-v2`. Preserve all previous branches, experiments, tags and assets. Use English for code, reports and logs. Begin with the audit and the broad screen. Do not stop after producing a plan.

**Primary question.** Across models given the same observations and planning budget, does better forecasting predict higher retained simulated gain? Separately test whether newly observed patient responses improve the next decision and the final outcome. Report prediction, four capabilities and scheduling separately. A null or unfavorable result is a valid result.

## 1. Start safely and isolate V2

The sole repository is [ywen0511/fitmi-project3](https://github.com/ywen0511/fitmi-project3), GitHub ID `1499827552`. Use a new restricted checkout on an authorized coordinator, or resume the existing V2 run from its pinned revision. Check running jobs and delivery queues before starting. Do not modify a live checkout. For a fresh run use Bash as follows on shared storage.

```bash
set -euo pipefail
umask 077
git clone --single-branch --branch codex/project3-v2 https://github.com/ywen0511/fitmi-project3.git fitmi-project3-v2
cd fitmi-project3-v2
test "$(git branch --show-current)" = codex/project3-v2
source scripts/ucb_env.sh --create
source scripts/read_access.sh
```

Set `UCB_PROJ_ENV` before activation if the shared environment already exists. Use one uv-managed Python 3.11 environment named `ucb_proj` across all hosts. Save its resolved absolute path in restricted coordinator configuration and export the same path before each new activation. Never change a busy environment. If already provisioned, verify dependencies before installing anything. Otherwise install the reference requirements and resolve one compatible CUDA/model stack with `uv pip install --python "$UCB_PYTHON"`. Pin dependencies, model revisions and file hashes. Run the following checks in the checkout.

```bash
source scripts/ucb_env.sh --require
uv pip check --python "$UCB_PYTHON"
bash scripts/fetch.sh
"$UCB_PYTHON" -m p3.splits
(
  source cluster/offline.sh
  unset GH_TOKEN GITHUB_TOKEN P3_RELEASE_KEY_FILE
  "$UCB_PYTHON" -m unittest discover -s tests -v
)
```

Use that interpreter for all Python processes, including monitoring, delivery and analysis. Use `sys.executable` for children. Use job name `ucb_proj` and accurate site accounting. Run only on authorized machines. Use up to eight approved GPUs total, in allocations up to four hours. Prefer batched GPU training and inference. Use CPU for appropriate references and simulation. Respect scheduler masks and other users. With fewer devices, retain the scientific design and queue unfinished cells.

Read `docs/DATA.md` for input semantics. Use the inherited V1 code as reference only. Implement a V2 entry point with plan, preflight, run, status, resume, verify and publish commands. Pin submission and delivery guards to the V2 branch while preserving repository checks. Audit hard-coded V1 paths, deadlines, device labels, fold 0, GRU winner assertions, fixed counts, and stale report text. Use a unique V2 ID, manifest, storage namespace, ledger, dependency hashes and deadline. No V1 completion flag, checkpoint, adapter, prediction or cached embedding can satisfy a V2 cell. Previous artifacts may be used only for labeled diagnosis. Document and execute every command.

## 2. Lock the design and diagnose V1 first

Before any V2 test scoring, commit `plans/v2/protocol.json`, the 21-row registry, a dependency manifest and an analysis plan. Record training budgets, eligibility, numeric tolerances, selection rules, masks, seeds, fallbacks and stopping criteria. Save dated amendments and distinguish previously examined data. Freeze identifiers for all planned cells. Never remove a cell because it failed.

If authorized V1 artifacts and their original key are available, restore them privately. Otherwise reproduce minimal V1 fixtures on development patients and label them as reconstructions. Continue V2 independently. Record the following in `reports/v2/AUDIT.md`.

- Reproduce the V1 additive decoder failure. Hold elapsed time, past actions, candidate plans and planner random numbers fixed. Change only a newly revealed outcome. Compare the vector of pairwise predicted gain differences before and after. Show when every plan score shifts equally. Include frozen and deliberately responsive controls.
- For the 32 plans, compute the distribution of optimal plan IDs, ties, the most frequent winner's share and regret. Fit a single universal plan on development cases and test it unchanged. Add a shuffled-history control. Report the incremental benefit of personalization over these controls.
- For free and restricted PPO, recover weekly minutes, unused budget, zero-training weeks, stop frequency, task mix, unique schedules and policy entropy. Compare sampled and deterministic decoding on validation cases. Check whether any single fixed library plan matches the learned policy. Never infer collapse from identical aggregate means alone.
- Reconcile job wall time, accelerator allocation time, sampled utilization, peak memory, examples and optimizer updates separately. Include failed attempts, restarts, feature extraction and CPU phases. Record unavailable telemetry explicitly. A GPU flag or a process timer cannot establish device utilization.

## 3. Screen 21 candidates before selecting finalists

The first eleven entries cover the owner's previous comparison. The names define V2 implementations below. Claim exact reproduction of a previous model only if its original specification is available. Each row requires a training or baseline implementation and validation evidence, or an explicit blocked status with the reason. No silent model substitutions.

| ID | Candidate | Minimum implementation and purpose |
|---|---|---|
| 01 | Last observation | Carry forward the last measured task rate. Use the training task mean for cold starts and count fallbacks. Forecast floor only. |
| 02 | Mixed AR | Mixed-effects autoregression with shrinkage, lagged outcome, elapsed gap, duration and exposure. Separate within-person and population terms. |
| 03 | Boosting | Gradient-boosted trees with causal lags, missingness, gaps and planned actions. Use recursive predictions for unknown future outcomes. |
| 04 | LSTM | Event-level recurrent update with action, time and measured innovation. |
| 05 | GRU | A recurrent state transition that processes new measurements and candidate actions at every event. |
| 06 | Transformer | Causal temporal attention with elapsed-time features, action tokens and incremental history updates. |
| 07 | [S4](https://arxiv.org/abs/2111.00396) | Structured state-space layer with an explicit irregular-time interface. |
| 08 | [S5](https://arxiv.org/abs/2208.04933) | Multi-input state-space layer with documented discretization and masking. |
| 09 | [Mamba-2](https://arxiv.org/abs/2405.21060) | Verified selective state-space backbone with action-conditioned sequence updates. |
| 10 | [ODE-RNN](https://arxiv.org/abs/1907.03907) | Integrate between visits, then update with the observed event. Log solver tolerance and failures. |
| 11 | OU | Continuous-time mean-reverting reference with measurement noise and patient/task shrinkage. Document any action effect explicitly. |
| 12 | P40 | Constant learning-rate control within patient and task. |
| 13 | P4D | Practice-only learning-rate control. |
| 14 | P4C | Hierarchical practice and elapsed-time model without a performance ceiling. Primary anchor. |
| 15 | Mamba-3 | Pin and validate the actual implementation against a trusted reference. Keep the V1 compact SISO module as a separately named diagnostic only. |
| 16 | [PatchTST](https://arxiv.org/abs/2211.14730) | Masked temporal patches with timing and known future actions. Verify missing entries are distinct from rest. |
| 17 | Chronos-2 | Local pretrained forecasting plus a trained action-conditioned temporal adapter. Report the frozen native control separately. |
| 18 | Qwen3-8B | Local pretrained model with a trainable action/time-conditioned adapter or LoRA and a continuous probabilistic head. Also retain the frozen digit control. |
| 19 | [GRU-D](https://arxiv.org/abs/1606.01865) | Model time since last measurement, missingness and learned decay explicitly. |
| 20 | [Neural CDE](https://arxiv.org/abs/2005.08926) | Causal event interpolation with observation masks, action and time channels. No interpolation through unknown future observations. |
| 21 | P4C + GRU residual | Use a P4C prior and a learned history-dependent residual on subsequent response. Evaluate each component separately. |

Use one screening seed (1701) on the development panel, with equal validation access and recorded family-specific budgets. Tune only on patient-disjoint inner splits of the 160 panel training people. Use the 51 panel selection patients once per locked configuration. Report uncertainty, calibration, stability, cold starts, coverage after observation 48 and compute cost. Separate native forecasts from action-conditioned comparisons. All models may enter their supported forecast tables. Only validated action models may enter adaptive planning.

### Promote up to ten twins

Freeze the exact rule before seeing panel outcomes. Retain P4C, P4D and P40 as mechanistic anchors and Qwen3-8B and Chronos-2 as the two foundation comparisons. For each of the following five groups, promote at most one eligible candidate.

1. Simple statistical or tree models, IDs 02, 03 and 11.
2. Recurrent or hybrid models, IDs 04, 05, 19 and 21.
3. Attention and patch models, IDs 06 and 16.
4. Structured or selective state-space models, IDs 07, 08, 09 and 15.
5. Continuous-time neural models, IDs 10 and 20.

Within each group first require numerically stable, feasible rollouts and the feedback safety checks in Section 4. Among eligible entries, retain the non-dominated set on patient-balanced short- and long-horizon error, distributional calibration and action-response error on development fixtures with known truth. Choose the lowest worst percentile rank across those axes, breaking ties by lower validation CRPS then lower cost. Publish every component and exclusion. Never select on test results, the sign of a forecast–gain correlation or realized test reward. Keep an ineligible anchor in its supported control tables and mark the adaptive cell failed or blocked. Leave an empty family slot visible. Run the common fixed-plan test on every stable action model as a selection sensitivity, even when it misses promotion. Keep this broader analysis separate from finalist CEM rankings.

## 4. Require a functioning patient feedback loop

Train each neural family to predict multi-step conditional outcomes and evolve its own state. Feed observations back into the model during real or simulated interaction. Candidate plans can use only observations available at their decision time. During imagination, propagate sampled or expected outcomes from the twin. Never feed actual future test outcomes to the planner. Train patient models separately from policies so the scheduler comparison remains interpretable. Joint reward-based training is outside the primary comparison.

- Compare two meaningful model configurations per trainable neural family. Use full early and late history coverage, both short and long contexts, masks, elapsed time and cross-task or hierarchical cold-start information. Test a small-batch overfit and compare with persistence. Record actual epochs, optimizer steps, validation curves, selected checkpoint, parameter counts and convergence. Extend improving fits within budget. Label unconverged results provisional.
- Verify architecture-specific transition behavior and gradients. A common decoder may be a control. Generating fixed parameters once and filtering a plan-independent offset cannot qualify a model for adaptive scheduling. For foundation models, cache only invariant computation. Refresh the history representation after new observations and pass proposed actions into a learned temporal path. Compare no-backbone, permuted-history, action swap, timing swap and no-action variants. Report how forecasts and decisions change, with uncertainty.
- For P4C use the reference heteroscedastic OU likelihood, task and patient effects, free hierarchical scales, practice/time slopes and training-only between-person priors. Keep `b + x + D*u**0.3`, the `kappa*sqrt(u)` increment and exponential decay. The 2.073 normalized-dose limit controls extrapolation only. Use neutral initialization and multiple inference starts. Check scale and slope uncertainty on a manageable training subset against a posterior reference. Enforce predeclared convergence checks before promotion. Update the joint patient belief after each week's observations, including identifiable slopes. Avoid double-counting prefixes. Compare with frozen and state-only updates.
- Build a blinded test suite on development data before selection. Inject high versus low observed responses at fixed history, clocks, prior actions, candidate set and random streams. Track posterior/hidden-state change, centered plan scores, ranking, chosen minutes and subsequent gain. Include synthetic cases where the preferred plan should reverse, an action-insensitive null case, and observed histories within training support. Verify unchanged earlier decisions when only unseen data or evaluator-private state changes. Reject structural cancellation and leakage. Real patients need not change allocation when the same plan remains optimal. Never optimize an arbitrary switch rate.
- Use the same predetermined planning candidates and a high-precision numerical reference to distinguish real responsiveness from floating-point ties. Publish effect-size distributions and exact failure counts. Withhold claims of adaptive value until updated versus frozen decisions improve paired outcomes. Record negative findings.

## 5. Lock patients, evaluation and controls

Verify 1,207 people, 9,703 episodes, 840,274 measurements, 987,978 visit-task rows and all data hashes. Preserve all 20 historical tasks and ten v3 action tasks in score order. Group visits by patient. Update historical exposure only after a complete visit. Use context-only rows for exposure, never outcome updates. Preserve fractional gaps, relative calendar dates, weekday, within-day order and missingness. Never merge the separate 26-person assessment cohort. Historical draws are for reproduction only.

Use `p3.splits.panel` for development and `study_split` for fold-specific refits. Freeze all choices before scoring either fold. Use fold 1 as the primary replication (809/199/199, 29 A test patients) and fold 0 as the previously examined comparison (808/199/200, 30 A test patients). Report each separately. Fold 1 patients may have appeared in prior training. Never call this external validation. Refit transforms, scales, models and environments per fold. Keep all patient records together. First run seed 1701, then 1702 and 1703 for stochastic finalists and policies. Pair across methods with independent training, simulation and planner streams.

**One primary patient environment.** Select one generator family on the panel from P4C, recurrent, attention and hybrid candidates that pass stability and response tests. Predeclare equal component ranks on visit RMSE, calendar RMSE, calibration, distributional fidelity and dose/gap response consistency. Break ties by 30-day RMSE then compute cost. Refit independently on a training-patient bootstrap using its own seed, frozen preprocessing and a private checkpoint for each fold. Never share fitted parameters, hidden patient states or future noise with a twin. Check disjoint training halves for P4C and the strongest validation rival. Repeat the principal contrast under a structurally different generator as a sensitivity only. Report rankings both including and excluding the primary generator family.

**Measure each outcome separately.**

| Outcome | Matched experiment |
|---|---|
| Prediction | First five completed visits, then +1/+5 visits and first complete visit in days [14,21] and [30,37]. Patient-balanced RMSE, MAE, CRPS, coverage and width. Compare history-only and conditional regimes separately. Give all compared methods identical future information. Label observed duration as a proxy. Report horizon-specific A masks, the common intersection and full-test estimates. |
| Explainability | Change one factor at a time. Use doses 0, 1, 3 and 6 minutes and rest gaps 1, 7, 14 and 30 days. Report direction, magnitude, curve and recovery errors. Exclude mechanically identical zero contrasts from direction accuracy. |
| Intervenability | Include 32 equal-budget plans and at least 16 additional plans with changing weekly priorities or response-contingent branches. Use 16 paired simulations per plan. Report gain-difference errors, rank, top-choice ties, winner concentration and regret against universal and shuffled controls. Check which stochastic effects cancel across plans. |
| Learnability | Use 0/5/10/20 observations and 0/2/4/8 weeks on separate axes. Match the next complete visit and available history. Compare frozen, state-only where applicable and fully updated beliefs. Report error, plan regret, later gain, cost and eligibility. Evaluate actual sequential updates as well as separate prefix fits. |
| Diversability | Generate 128 coherent 182-day paths per patient for at least three matched plans. Separate persistent parameter uncertainty, process noise and measurement noise. Report 90%/95% coverage, widths, CRPS, serial correlation and endpoint dispersion. Separate observed calibration from simulated recovery. |

**Scheduling.** Reproduce historical P0/P2 clock checks. Train on days 0–167, wash out on days 168–181 and assess before training every 14 days through day 182. Ten 15-second tests lie outside the budget. Apply test learning after assessment. Use nonnegative integer minutes, at most one set per task per day, 60 minutes daily and 180 per week, with voluntary rest. Validate every trajectory. Use day-182 minus baseline unclipped expected v3 ArmCAM-scale index at hypothetical week 52, plus task-only gain and S1/S2 rescoring. All policy outcomes are simulated.

1. Compare all eligible finalists under matched CEM-MPC with 24 weekly decisions, 14-day lookahead, 64 candidates, eight elites and two iterations. Use identical feasible continuation through retention. Replan after feedback. Include equal allocation as a candidate within the budget. Run frozen versus updated CEM for every finalist. Use eight paired patient replicates with common exogenous noise. Compare plan rankings under matched search effort.
2. Fix personalized P4C and compare equal allocation, random feasible, greedy, CEM-MPC, masked PPO and recurrent PPO. Use the same reachable minute allocations and stop rules. Separately train and evaluate the eight-plan restricted versions. Test training versus evaluation transition parity on identical fixed actions and noise, including rest, caps and assessment dates. Report any approximation gap before interpreting policy differences.
3. Use on-policy training with joint masked likelihood, trajectory-level credit assignment and train-only simulators. Test reward accounting against terminal gain. Compare sampled and deterministic policies, validation and test random baselines with identical definitions, and a matched-budget sensitivity. Track KL, entropy, clip fraction, value loss, return, minutes, stop tokens, zero weeks and policy diversity. Require at least 250,000 weekly decisions and 50 independent rollout batches per primary policy and seed. Size batches accordingly. Use a rolling validation criterion and patience of at least eight checks after the minimum. Continue improving runs up to one million decisions. Diagnose collapse on development data and keep failed runs in the ledger. Never enforce spending simply to hide a poor policy.

## 6. Schedule work, recover and publish

Keep the earlier 48–72 hour operating window as a budget. Start a new clock at the first V2 execution. Aim for V1 diagnostics, data validation and feedback fixtures in hours 0–8, broad screening in hours 8–30, finalist fold 1 fits and evaluations in hours 30–48, replications, fold 0, controls and restoration in hours 48–72. Overlap independent work. At 48 hours publish status. Reserve time before 72 hours to save and hand off. Deliver early if verified. If capacity is limited, prioritize the feedback check, broad screening, the mechanistic anchors, a feedback-sensitive neural rival, both foundation comparisons and one matched primary-fold evaluation. Mark unmet work as pending or blocked. Do not shrink tests or relabel unfinished methods.

- Use a persistent approved coordinator, one writer per job and immutable source snapshots. Keep cumulative loadable state at least every 15 minutes, at validation best, on warning and before exit. Save optimizer, scheduler, sampler, posterior, RNG, policy state and rollout boundaries, patient/replicate/week, hidden evaluator and twin state separately, remaining budget, keyed noise, row keys and partial results. Verify hashes and resume only compatible unfinished work. Exercise deliberate interruption and parity checks per family. Detect stale jobs before retrying. Keep at least two good generations and the validation best. Track storage, RAM and GPU peaks. Existing disk utilization above 80% alone does not block launch. Handle actual write failures without losing valid state.
- Use the existing guarded encryption and restore helpers adapted to V2. Only the authorized coordinator may fast-forward reviewed code, manifests and sanitized aggregates to `codex/project3-v2` and publish encrypted results and recovery Releases to the same repository. Never force-push or change access or visibility. Publish the first restorable snapshot, changed progress every two hours, every stage completion and final verification. Give each artifact an immutable unique name. Verify download, authenticated decryption, hashes and clean replay before retiring old local copies. Keep the key and restricted backup outside Git. Never replace a missing key for an existing run. Read access suffices to begin. Queue private deliveries and retry every five minutes if write access is pending.
- No raw patient records, credentials, individual histories, prompts, unfiltered logs or base weights in Git or public descriptions. Encrypt all result and checkpoint assets, including manifests. No external inference, telemetry, third-party uploads or other repositories. Only permitted inbound package and weight downloads are allowed. Use `cluster/offline.sh` for offline workers, strip credentials and keys before dispatch and preserve the approved GPU mask.
- Publish `reports/v2/STATUS.md`, `AUDIT.md`, `SCREENING.md`, `METHODS.md`, `RESULTS.md` and `RUNBOOK.md` under `reports/v2/`. Include all 21 entries, controls, elimination reasons, release links and task-level accounting. Keep detailed per-patient evidence encrypted. Report model sizes, examples, epochs, updates, selection decisions, convergence and real hardware records. Distinguish planned, computed, restored, replayed, scientifically accepted, unsupported and failed. Implement a named numerical verification for each family. An unhandled job type must fail verification. Restore and recompute forecasts, all four capability tables, policy metrics and paired statistics. Replay prespecified trajectories across patients, seeds and replicates. Loading weights or checking tensor shapes alone cannot earn scientific acceptance.
- Use 2,000 paired patient-cluster bootstrap samples within each fold. Average replicates and seeds within patient and report seed variation separately. Match gain to each exact prediction mask. Recompute ranks inside every bootstrap. Report uncertainty, ties, rank reversals, regret, personalization benefit and the number of models compared. Use no composite capability score. Label associations across selected models exploratory. Generate every conclusion from the restored tables. Test reversed winners, ties and intervals crossing zero. Never imply clinical efficacy.
- Finish with a concise owner update giving the screening count, finalists, evidence that feedback changes relative plan values, effect on retained gain, PPO diagnostics, missing cells, verification links and an exact resume command for any remaining work.
