# FitMi Project 3 | 48–72 hour pilot

When assigned this file for execution, **implement, test, run, monitor and deliver the pilot** on the authorized two-node cluster. Use up to eight A100s total in interruptible allocations of four hours or less. Read the [mandatory interruption and restart procedure](#mandatory-interruption-and-restart-procedure) before implementing workers. Use the single shared uv environment `ucb_proj` for all project execution. Start with the access checks below. No second prompt, local Mac files, proposal slides or previous chat are needed. Use English for code, records and reports.

**Question.** Does a twin that forecasts better also choose better schedules? Compare four distinct capabilities and realized scheduling outcomes under one frozen patient environment. Keep the single-state practice/time P4C without a performance ceiling as the anchor. Report disagreement between rankings, including negative findings.

This is the complete first-pass assignment. It supersedes the full-study counts, branches and examples in the other documents. Keep the original study design in Git history. Do not run the full sweep, additional folds, extra training seeds, daily replanning, a large hyperparameter search or a second stage of experiments without a new assignment.

## Budget and order of work

Start the elapsed-time clock at first execution. Record UTC start, deadlines and progress in `reports/RUN_LEDGER.md` on `codex/project3-pilot`. The 48–72 hour target includes implementation, queueing, training and publication. No cluster throughput has been measured yet. Deliver verified results as they become available.

| Elapsed time | Work and evidence |
|---|---|
| 0–4 h | Check access, bootstrap, inspect existing jobs, lock the pilot plan, profile one short batch and one planning step. Identify missing packages or weights early. |
| 4–24 h | Implement and test the shared interface, run reference checks, compare four generators on the panel and freeze one fold-specific environment. Start independent twin fits in parallel. |
| 24–48 h | Finish the nine twin baselines and four capability tables. Train PPO variants once the environment is frozen. Prepare a 48-hour status and the first verified tables. Queue them if write access is pending. |
| 48–66 h | Finish the two matched scheduling comparisons and targeted sensitivity checks. Retry recoverable failures within budget. |
| 66–72 h | Reserve time for restoring artifacts, recomputing tables and releasing the report. Stop new work that cannot finish within the window. |

If everything verifies earlier, deliver immediately. If the deadline is at risk, prioritize the frozen environment, P4C, a recurrent baseline, a time-series model, local Qwen, the four capabilities and both matched comparisons. Record every unfinished method explicitly. At 72 hours save resumable state, prevent new launches, publish a verified partial result if necessary and report remaining work. Do not extend the budget automatically or claim success for incomplete cells.

## 1. Start or resume safely

**The owner authorizes the assigned research agent to push source, plans and sanitized reports directly to `codex/project3-pilot` and to create and upload encrypted result and checkpoint Releases in this repository.** Do this automatically throughout the pilot. No separate approval is needed for each push or upload. Keep the existing identity, encryption, verification and data protections. This instruction grants task authorization. GitHub enforces the credentials on the remote host.

**Start with read access. Do not wait for a collaborator invitation, GitHub login or write permission to begin.** On a public checkout, clone and download the original inputs anonymously if necessary. Run the CPU checks, implement workers, commit reviewed source locally on `codex/project3-pilot` and execute the pilot. On a private checkout the coordinator must already have read access. Never ask for a token in chat. Use the approved coordinator login or secret for uploads only.

**Defer publication automatically when write access is pending.** Keep cumulative results and all unverified recovery generations on restricted persistent storage. The active coordinator checks every five minutes. Once the signed-in account has GitHub Contents write access, it can fast-forward the pilot branch to the exact reviewed local commit and publish the latest recoverable state and accumulated results. The owner may accept the invitation during the run. A browser login elsewhere does not authenticate the coordinator. If the coordinator is anonymous, establish a GitHub CLI session there before expecting uploads. If a token is replaced in the environment, restart the monitor or uploader with the updated environment. Never copy credentials into a job, message, log or repository.

Use a persistent submit host. Keep each pending checkout clean and pinned to its original revision. Use a separate checkout per active or pending revision with a single linear source history. Do not rewrite history, push unrelated changes or use force. A result can be complete locally while publication is pending. For completed stages check `runs/STAGE/delivery.json`. The automatic watcher retries every five minutes for up to 72 hours after queueing without consuming a GPU. If interrupted or expired, restart it in the original checkout with `"$UCB_PYTHON" scripts/delivery.py STAGE --watch`. Use `--once` for a single retry. If the site disallows background processes, use its persistent coordinator service for the same command. Never claim remote delivery until the receipt says `uploaded` and the required restore tests pass. Do not rerun completed experiments to resolve upload permissions.

Use only [ywen0511/fitmi-project3](https://github.com/ywen0511/fitmi-project3) on GitHub, repository ID `1499827552`. Both public and private visibility are supported. Never change visibility or access, fork the repository or bypass its identity and permission checks. If those checks fail, stop transfers and notify the owner. Keep the GitHub credential on the authorized coordinator. No patient data, prompts, logs, results or weights may go to third-party APIs, model hubs, trackers, file shares or other repositories. No GitHub-hosted compute. Inbound package and permitted pretrained-weight downloads are allowed. Use local-only inference and disable telemetry.

For a fresh start on the authorized submit host with Git, GitHub CLI, uv and Python 3.11, run the following in Bash. Skip cloning if already in the correct checkout. Use the same shell for the setup blocks.

```bash
set -euo pipefail
umask 077
repo=ywen0511/fitmi-project3
export GIT_TERMINAL_PROMPT=0
if [[ ! -d .git && ! -f .git ]]; then
  git -c credential.helper= -c 'credential.helper=!gh auth git-credential' clone "https://github.com/$repo.git"
  cd fitmi-project3
fi
source scripts/ucb_env.sh --create
source scripts/read_access.sh
git config user.name >/dev/null || git config --local user.name "Project 3 Research Agent"
git config user.email >/dev/null || git config --local user.email "project3-agent@example.invalid"
case "$(git remote get-url --push origin)" in
  "https://github.com/$repo.git"|"https://github.com/$repo")
    git config --local --replace-all credential.https://github.com.helper ""
    git config --local --add credential.https://github.com.helper '!gh auth git-credential' ;;
  "git@github.com:$repo.git"|"git@github.com:$repo") ;;
  *) echo "Unexpected push destination" >&2; exit 1 ;;
esac
git fetch origin
branch=codex/project3-pilot
if git show-ref --verify --quiet "refs/remotes/origin/$branch"; then
  git switch "$branch"
  git merge --ff-only "origin/$branch"
else
  if git show-ref --verify --quiet "refs/heads/$branch"; then
    git switch "$branch"
  else
    git switch -c "$branch" origin/main
  fi
fi
```

For an existing pilot checkout, inspect the ledger, branch, existing plans, running allocations, stage IDs and releases first. Integrate the latest main branch into an idle coordinator checkout before launching new work. Verify that `scripts/seal.py` and `scripts/rotation.py` exist and that the shared environment includes the dependencies in requirements-reference.txt. Never update a live worker checkout. Resume the original deadline. Never overwrite ongoing work or resubmit a running cell. Use a dedicated immutable checkout per active revision. Check the push URL against the approved repository before pushing.

## One mandatory uv environment for the entire pilot

Use exactly one shared, uv-managed Python 3.11 environment named **`ucb_proj`** for every project run. This includes data checks, CPU fits, GPU training, LLM inference, evaluation, tests, subprocesses, monitoring, checkpointing, uploads, restores and retries. Use it on both nodes and the coordinator. Never run research code in base Python, a second virtual environment, a per-model environment or a temporary `uv run` environment. System tools such as Bash, Git, GitHub CLI, Slurm, uv and the GPU driver remain host tools.

1. Reuse the project's existing `ucb_proj` if available. Set `UCB_PROJ_ENV` to its absolute shared path on every host and checkout. Otherwise create it once on the coordinator with the setup block below. The default is `$PWD/ucb_proj` in the initial shared checkout. Keep that path fixed across restarts and source revisions. Verify that the base interpreter, libraries and environment are accessible at the same paths on both nodes. Never recreate an environment under running jobs.
2. Use `source scripts/ucb_env.sh --require` at the repository root in every new Bash shell or custom launcher. Use `"$UCB_PYTHON"` for every Python command and `sys.executable` for Python children. Source the same environment for CPU-only jobs, interactive allocations and recovery commands. Launch any distributed tools as modules of that interpreter. The supplied batch scripts enforce the same environment and fail if the check fails.
3. Install all required packages into that one environment with `uv pip install --python "$UCB_PYTHON"`. Resolve a compatible CUDA/PyTorch and model dependency set before dispatch. Run `uv pip check --python "$UCB_PYTHON"`, record a sanitized version lock with `uv pip freeze --python "$UCB_PYTHON"` and check CUDA availability inside an allocation on each node. Freeze dependencies while jobs run. If a model cannot run in the shared environment, record the conflict and continue compatible cells. Never silently create an alternative environment.
4. Use the real Slurm job name `ucb_proj` for every CPU and GPU allocation, including manual `sbatch`, `salloc` and `srun` submissions. Preserve Slurm IDs, array indices, stage names, commands, interpreter paths and resource use in the restricted ledger. Verify `sys.prefix`, `sys.executable`, the Slurm job name and GPU allocation in a smoke test on each node. Check placement in Slurm because an array can place both tasks on the same node. Keep exact paths in restricted local logs only. The scheduler label identifies the project. System process and GPU monitors may still display Python, native libraries, threads, account names and command lines. Keep these accurate and respect cluster accounting.

## 2. Activate the pilot on the GPU branch

The repository's original `config/experiment.json` drives `scripts/grid.py`. Run this block **on the pilot branch before generating any jobs**. It creates the smaller configuration and checks all three grids. Keep the main branch unchanged. The stage IDs below refer to the first run. Reuse identical plans on resume and use a new ID for a changed run.

```bash
test "$(git branch --show-current)" = codex/project3-pilot
source scripts/ucb_env.sh --create
"$UCB_PYTHON" - <<'PY'
import json, subprocess, sys
from pathlib import Path

path = Path("config/experiment.json")
old = json.loads(path.read_text())
cfg = dict(old, status="Project 3 pilot, 48–72 hours", profile="pilot-v1",
           seed=[1701], outer_folds=[0],
           environments=["P4C", "GRU-SSM", "Transformer", "P4C-GRU-residual"],
           twins=["P4C", "P40", "P4D", "GRU", "Transformer", "Mamba-3",
                  "PatchTST", "Chronos-2", "Qwen3-8B"],
           policies=["equal", "greedy", "CEM-MPC", "masked-PPO", "recurrent-PPO"],
           cem=dict(horizon=14, candidates=64, elite=8, iterations=2,
                    posterior_draws=1, replan_days=7),
           history_observations=[0, 5, 10, 20], history_weeks=[0, 2, 4, 8],
           forecast_visits=[1, 5], forecast_days=[14, 30],
           bootstrap_patients=1000, train_days=168, final_day=182,
           minutes_per_day=60, minutes_per_week=180, step_minutes=1)
if old.get("profile") and old != cfg:
    raise SystemExit("Existing profile differs. Reconcile with the ledger before resuming.")
path.write_text(json.dumps(cfg, indent=2) + "\n")
Path("plans").mkdir(exist_ok=True)
for kind, count in [("environments", 4), ("twins", 9), ("policies", 5)]:
    stage = "pilot-" + kind + "-v1"
    jobs = Path("runs") / stage / "jobs.json"
    if not jobs.exists():
        subprocess.run([sys.executable, "scripts/grid.py", stage, kind], check=True)
    rows = json.loads(jobs.read_text())
    assert len(rows) == count and {j["model"] for j in rows} == set(cfg[kind])
    assert all(j["seed"] == 1701 and j["kind"] == kind for j in rows)
    if kind == "environments":
        assert all(j["split"] == "development_panel_only" and "fold" not in j for j in rows)
    else:
        assert all(j["fold"] == 0 for j in rows)
    plan = Path("plans") / (stage + ".json")
    if plan.exists():
        assert json.loads(plan.read_text()) == rows
    else:
        plan.write_bytes(jobs.read_bytes())
    print("Verified", stage, count)
PY
bash scripts/bootstrap.sh
source scripts/ucb_env.sh --require
```

Bootstrap retrieves the four arrays from this repository's `inputs-v1` and `assessment-v1` releases and checks integrity, replay, cold starts, checkpoint resume and packaging. It may print all five fold sizes as a data check. Only fold 0 is assigned. It does not train scientific models or launch the benchmark. If the site separates staging and computation, fetch on the approved coordinator and run the offline checks inside a permitted CPU allocation.

Read [DATA.md](docs/DATA.md), [OPERATIONS.md](docs/OPERATIONS.md), [reward v3](config/REWARD_SPEC_v3.json), [test noise](config/test_noise.json) and [the P4C bridge](config/TWIN_P2_BRIDGE.json) yourself. Use the runbook for worker interfaces, privacy, monitoring and restoration. Use the scope, branch and grids in this file for the pilot. Record the environment lock, GPU memory, CUDA and package versions. Pre-cache the exact approved model revisions. Use the same shared `ucb_proj` for GPU work and source `cluster/offline.sh` inside compute jobs.

## Storage, release keys and disk limits

**Upload on schedule whether this repository is public or private.** The owner controls visibility. Never toggle it. Publishing requires an authenticated GitHub CLI with Contents write access to this exact non-fork repository. Training and local saves can proceed before that permission arrives. Use the supplied publisher for all recovery and final artifacts. It encrypts every part and the manifest before upload in either visibility mode. Only non-sensitive code, configuration and a sanitized progress ledger belong in Git. Release names, commit messages, file sizes and tags are visible when public. Keep them free of patient information. Older input releases are unencrypted. Inform the owner if they are publicly accessible and continue encrypted result uploads. Never re-upload inputs.

- On the trusted coordinator, bootstrap initializes a private AES-SIV key file automatically. Prefer a durable absolute `P3_RELEASE_KEY_FILE` outside every checkout in a dedicated owner-only directory (0700, key 0600). By default it lives beside the checkout at `../.fitmi-release-<uid>/ucb_proj.key`. Reuse the same file for all monitors, retries, checkouts and restores. Back it up in the approved restricted cluster secret store before long runs. Never commit, upload, print or send the key to a compute job. If moving hosts, recover the original key first. A replacement cannot decrypt previous releases. The standard restore script recognizes encrypted releases automatically.
- Use one shared `P3_MODEL_CACHE` on both nodes, with the default next to the shared uv environment. Pre-cache each frozen base revision once. Point model loaders to those local files. For Qwen3-8B save only the adapter or prompt configuration, trainable optimizer state, calibration and base hashes. Never serialize the full frozen model. Keep checkpoints cumulative and compact. Avoid replicating predictions in many formats.
- Before submitting and again when each queued job starts, `scripts/storage.py` defers new work at **80%** usage of the run, environment or cache filesystem. If a smaller project quota applies, also export `P3_QUOTA_ROOT` and `P3_QUOTA_BYTES` for the directory charged to that quota. Confirm site-specific usage with scheduler tools. Use the same guard before custom CPU launches. Continue active saves, restores and uploads. Recheck every five minutes and retry deferred cells only below the threshold. Never delete data to bypass the limit. Allow temporary space for staging, encryption, download and restore. Split large stages before launch. The threshold is an admission check, not an absolute peak bound.
- After the first snapshot, every two hours and at stage exit, the coordinator uploads the two newest good generations and the most recent validation best per job, deduplicating overlaps. It downloads, decrypts, restores and checks every member against the original manifest. Only then may it retire superseded local recovery generations. A failed upload or validation preserves the originals. Newly arriving generations, legacy snapshots, damaged files and other jobs stay untouched. This rotation never deletes the input data, final exports, remote releases or model cache.
- During model selection save a new best immediately with `is_best=True` only on strict improvement of a predefined validation metric. Restore the best score on resume. Never select by test outcomes. Jobs without a validation metric keep two restart generations. The latest and best may coincide. Until a successful backup, extra generations can accumulate. Check actual disk usage and the `round_trip_verified` field in each recovery receipt.

## Mandatory interruption and restart procedure

Assume either node can disappear without warning. **Run in short, independent segments. Save partial results and resumable checkpoints throughout every stage.** The pilot budget spans many allocations. It never requires eight GPUs to remain continuously available. Use available devices from one to eight, with one job per GPU by default. Keep completed cells, reduce concurrency if a node disappears and resume on any compatible device. Do not restart the study or reset its deadline.

| When | Required action |
|---|---|
| Before launch | Verify the checkout's ignored `runs/` directory is on restricted persistent storage shared by the submit host and compute nodes. Test a write on one node and a read from the other. Node-local scratch alone is insufficient. If necessary, mount or stage to approved persistent cluster storage before training. |
| Each allocation | Request at most four hours, or less if required by the site. Plan useful work in segments of at most 3 h 45 min, reserving at least 15 minutes for a checkpoint and clean exit. Check the real allocation end time. Never assume a warning will arrive. |
| First safe step and every 30 minutes | Write an atomic recovery generation containing both cumulative partial results and a loadable state. Check the clock at least once a minute and break long batches into safe chunks. Save at milestones, before a voluntary pause and at the end of each job too. Flush completed evaluation rows after each patient or shard. |
| First available generation and every two hours | The persistent coordinator in `cluster/monitor.sh` publishes changed state to a separate encrypted `recovery-*` Release and verifies restoration. It checks for write access every five minutes and queues delivery at array exit. Until access arrives, keep saving locally. Each uploaded snapshot includes the latest valid state of each available job in that stage. Never wait until the whole study finishes. |
| Warning, outage or time limit | Stop scheduling new batches, checkpoint at the next safe boundary, then exit with code 75 if unfinished. A sudden kill can skip this step. Recover the last valid generation. Keep earlier verified copies until a replacement has been restored successfully. |
| After each segment | Check the receipt in `runs/STAGE/last-recovery.json`, stage status and scheduler accounting. Record the UTC time, job key, next step, processed counts, interim metrics, release link, remaining cells and next command. Flag stale or missing backups and retry immediately. |

### Connect every scientific worker before launching it

Use [p3/recovery.py](p3/recovery.py) inside **each** training, simulation, evaluation and reporting loop. The monitor cannot infer model state or progress from a running process. Implement the model-specific functions in this pattern. Share the exact dispatched job dictionary, including a stable shard identifier for sharded jobs. Save before exiting even when the segment ends before the first scheduled interval.

```python
from p3.recovery import Recovery

restart = Recovery(job)
previous = restart.latest()
if previous is not None:
    restore_state_and_results(previous)
while not finished():
    if not restart.stopping() and not near_allocation_end():
        run_one_bounded_unit()
    pause = restart.stopping() or near_allocation_end()
    new_best = validation_improved_since_last_save()
    if new_best or restart.due() or pause or milestone() or finished():
        restart.save(cumulative_metrics(), write_restart_files, is_best=bool(new_best))
    if pause and not finished():
        raise SystemExit(75)
write_final_export()
```

The writer receives an empty temporary directory. Write a nonempty `state.pt`, `state.npz`, `state.json` or `state.safetensors` plus cumulative `results.parquet`, `results.jsonl` or `results.npz` where applicable. See the allowlist in the helper. It writes `metrics.json`, hashes files and commits the generation by atomic rename. Keep at least the newest two verified generations on shared storage. Monitor quota, archive safely and shard large jobs before hitting storage or release limits. Save compact adapters or trainable state for frozen bases. No raw datasets, private prompts, credentials, third-party base weights or unfiltered logs.

- For fits save the current model state and the best validation metric and generation ID, optimizer, scheduler, scaler, epoch, batch cursor, early stopping, preprocessing, sampler and Python/NumPy/CPU/CUDA RNG states. For P4C include the optimizer or chain, adaptation, sample index and accumulated draws as appropriate.
- For PPO also save policy, critic, normalization, rollout buffer or a complete update boundary, episode state, masks and counters. For CEM and evaluation save patient, replicate, week, current belief and simulator state, remaining budget, partial plans, keyed noise position and completed row keys. Keep cumulative results sufficient to resume without duplicates.
- Include dataset, split, configuration, base revision and frozen environment hashes in the restart state. Verify them before loading. Only deserialize trusted project checkpoints. Resume at the next unfinished unit and compare against an uninterrupted short run.

### Recover without repeating completed work

The supplied launcher requests a Slurm warning five minutes before timeout. Its batch shell creates `P3_WORK/STOP` on USR1 or TERM. Implement an independent wall-clock cutoff too. Keep one persistent monitor per stage on a permitted coordinator separate from GPU nodes. Checkpoint timers and the two-hour backup must keep working if the interactive agent disconnects. If the monitor dies, restart `bash cluster/monitor.sh STAGE` in the original checkout. If GitHub is temporarily unavailable retain shared generations and let the monitor retry. A delayed delivery does not block computation. Keep the repository identity and write-access checks enabled.

Exit 75 from the delivery helper means publication is pending and never triggers a compute retry. On worker exit 75, preemption, node failure or timeout, inspect `sacct` and the partial index. Confirm the prior job is no longer running. **Automatically resubmit only unfinished cells** within the remaining budget using a new stage ID, copying the exact original job objects to its `jobs.json`. Keep the same source commit, shared `runs/recovery-store/` and job parameters. The lookup key uses the commit and canonical job JSON, independent of stage ID, array position, node and device. Do not change the active checkout to update the ledger. Keep ledger changes in a separate coordinator checkout. Prevent concurrent writers for a job. Diagnose repeated failures instead of looping indefinitely.

If write access is pending, check shared-storage headroom frequently because automatic retirement waits for a verified upload. If shared state is lost, restore the latest verified recovery release for each affected cell. Match the pushed source commit, reconstruct the stage job list from the locked plan and run the following on the authorized coordinator with `STAGE` and `TAG` set to the matching stage ID and recovery tag. Use an earlier verified release if the newest lacks the cell. Quarantine a damaged local generation before importing its replacement. Never load an incompatible checkpoint silently.

```bash
source scripts/ucb_env.sh --require
source scripts/read_access.sh
umask 077
: "${STAGE:?set the stage ID}" "${TAG:?set the verified recovery tag}"
[[ "$TAG" == recovery-* ]]
restore_dir=$(mktemp -d "runs/restore-XXXXXXXX")
gh release download "$TAG" --repo "$GH_REPO" -D "$restore_dir/parts"
"$UCB_PYTHON" scripts/restore.py "$restore_dir/parts" "$restore_dir/restored"
"$UCB_PYTHON" scripts/snapshot.py "$STAGE" --import-from "$restore_dir/restored"
```

Before large runs, exercise the synthetic Slurm smoke test below and test one deliberate interruption and restart per worker family on small development inputs. If write access is pending, verify the local recovery state and continue. Verify its release after delivery. Confirm no lost or duplicate scored rows and that the next update agrees within numerical tolerance. A recovery snapshot is always partial. Continue to publish final stage results and deployable checkpoints separately.

## 3. Lock the data and simulator contract

- Verify all **9,703 episodes**, 1,207 people, 840,274 observations and 987,978 visit-task rows. Keep all 20 tasks for dynamics and the ten v3 tasks in the specified order for actions and assessment. Retain stable patient keys, visit grouping, elapsed days, irregular gaps, within-day order, weekday and missingness. Never join the separate 26-person assessment cohort to the home cohort.
- Use `p3.splits.panel(d)` for generator selection only, with 160 non-A people for training and 51 for selection. After locking the winning family call `p3.splits.study_split(d, 0)` for 808 training, 199 validation and 200 test people. The primary scheduling sample is the **30 A patients in the test split**. Report eligibility and exclusions. Never fit on test patients. Never use all 146 A patients for this pilot's held-out scheduling results.
- Fit transforms and task dose scales on the appropriate training split. Use actual prefixes only. Recompute prior all-task exposure from completed visits, updating after each visit. Preserve observed duration separately from prescribed action. Missing observations do not imply rest. Perturb future observations and verify identical earlier predictions and actions. Keep the historical 4,000 P4C draws and full-history means confined to reproduction. Use `p3.refit.neutral_state(problem)` for cold starts. For prospective P4C estimate between-person terms from training priors and revealed history only.
- Implement environment reset, evaluator-only state cloning, assessment, action step, twin update, conditional rollout and weekly scheduling. The evaluator alone sees hidden state and noise-free scores. Agents receive prior actions, measured training outcomes, noisy assessments, calendar and budget. Match initial conditions and keyed exogenous noise across methods. Never score a plan using the proposing twin's own predicted reward.
- Train on days 0–167. Days 168–181 are washout. Assess before training every 14 days from day 0 through day 182, including baseline and retention. Ten 15-second tests are outside the training budget. Apply any test learning after measurement, identically across methods. Choose nonnegative integer training minutes, at most one set per task per day, at most 60 minutes/day and 180 minutes per seven-day protocol week. Rest is allowed. Check every trajectory using `p3.protocol.validate`.
- Preserve the P4C practice/time mechanism in [reference/core.py](reference/core.py) and [reference/r5_model.py](reference/r5_model.py). The rate is `b + x + D*u**0.3`. Update memory with `kappa*sqrt(u)` after observing the set and decay by `exp(-dt/tau)` between events. Use the original noise and hierarchical slope structure. The normalized dose cap 2.073 in the duration solver is an extrapolation limit. Keep performance uncapped. Use historical P95 values only for replay and parameterize the solver with training-only scales for new fits.
- Primary outcome is the change in the **unclipped expected v3 ArmCAM-scale index** from day 0 to day 182. Report the task component separately. The time term cancels within paired policy differences. For absolute scores use the explicitly hypothetical 52-week post-stroke baseline. Actual home stroke dates are unavailable. Clip and round only noisy observations and secondary measures. Use the frozen v3 coefficients and `p3.protocol` helpers. Label all scheduling effects as simulated.

## 4. Implement and execute the pilot

The repository contains CPU references, helpers and dispatch tools. Scientific workers still need implementation. Write missing code under `p3/` and `workers/`, test it, commit it on the pilot branch and execute it. Do not stop at a plan, a passed bootstrap or generated JSON. The 18 grid entries are model and policy templates. Add explicit jobs for the reference checks, winner refit, paired evaluations, targeted sensitivities and reporting. Freeze a machine-readable ledger of expected cells and analysis choices before testing.

### Day 1 | Select a single patient environment

1. Use `workers/fixed.py` to check tests-only P0 and equal-allocation P2 with the historical reference on a small historical replay sample. Confirm clock, dose, learning order, budgets and washout. Keep these checks separate from model selection. Defer the full historical P0–P7 sweep.
2. Implement `workers/environment.py` for P4C, a GRU state-space model, an action-conditioned Transformer and a P4C plus GRU residual model. Use identical data and prefix budgets. Reject generators that cannot use proposed actions, run a stable 182-day trajectory or preserve temporal order.
3. On panel selection patients choose the lowest average rank across patient-balanced 1/5-visit error, 14/30-day open-loop error, distributional fidelity, calibration and response consistency across observed dose/gap strata. Freeze availability rules and stability thresholds before selection. Break ties by lower 30-day error then lower cost. Report all component scores and rejected models. Never select for downstream policy advantage. If none qualify, report a blocker for scheduling and continue standalone forecasts.
4. Use `workers/refit.py` to refit the chosen family once on fold 0 training data, select checkpoints by validation and freeze the simulator, preprocessing, patient initialization rule and hashes. Share it across all comparisons. For held-out cases initialize from the allowed prefix and training population. Never condition on the hidden test suffix.

### Day 2 | Nine twins and four capabilities

Use `workers/twin.py` for P4C, P40, P4D, GRU, Transformer, Mamba-3, PatchTST, Chronos-2 and local Qwen3-8B. Start with compact neural fits and validation early stopping. Use pinned, frozen base weights for Chronos and Qwen with a training-only adapter or calibration where needed. Preserve masks and timing for regular-grid models. For Qwen constrain numeric output, validate the schema and record failures and inference cost. Never substitute a different model under a registered name.

Report patient-balanced RMSE and MAE at 1 and 5 visits and 14 and 30 days, plus CRPS where available. Use a common observation mask and report counts. Keep these forecasts separate from the following four capability tables. Do not combine them into a single score.

| Capability | Matched test | Minimum report |
|---|---|---|
| Explainability | Perturb dose or rest in controlled histories, one factor at a time | Direction agreement, response curves and recovery error where identifiable |
| Intervenability | Fork identical simulator states across feasible equal-minute plans | Gain-difference error, plan rank agreement and regret within the common set |
| Learnability | Reveal 0/5/10/20 observations and 0/2/4/8 weeks on separate axes | Frozen versus updated forecast and regret curves, available patients and update cost |
| Diversability | Sample repeated plausible futures given the same prefix and plan | 90% and 95% coverage, width and CRPS, separating measurement noise from latent uncertainty |

Benchmark a small matched plan set on development data first. Use the same eight predeclared feasible plans for every twin's ranking test. Supply planned durations explicitly. If a model cannot support action conditioning, retain its forecasts and label unsupported capability cells with reasons. If full CEM is too costly for a local foundation model, report the eight-plan comparison for all eligible twins separately and mark the missing CEM cell. Never pool unequal search budgets.

### Day 3 | Separate twin quality from scheduling quality

Use `workers/policy.py` and `workers/evaluate.py`. Run two paired comparisons with the same 30 held-out A cases, initial conditions, reward, constraints and exogenous noise. Reuse the shared P4C × CEM result once.

1. **Vary the twin, hold CEM-MPC fixed.** Run all eligible twins with identical planner settings. Compare forecast and capability rankings with realized retained gain and decision regret. Report rank reversals and uncertainty.
2. **Hold P4C fixed, vary the scheduler.** Run Fixed (`equal`, P2, 3 minutes per task on six days each week), Greedy, CEM-MPC, masked PPO and recurrent PPO. Train PPO on training simulators only, mask infeasible choices before sampling and preserve the joint action log probability. Select by validation. Keep privileged state out of policy inputs.

At days 0, 7, …, 161 plan a week at a time, for **24 decisions**. Apply any scheduled assessment before that decision. Use 64 CEM candidates per iteration, 8 elites, 2 iterations, a 14-day lookahead truncated at the training boundary and a point estimate for planning. Score the remaining horizon with the same fixed feasible continuation through washout and terminal assessment. Execute seven days, update the twin with actual observations and replan next week. Enforce the same weekly decision clock for all adaptive schedulers. Record cap hits, unused minutes, violations, latency and GPU hours.

Limit robustness work to two checks. Re-score the P4C bridge under S1 and S2 where applicable, and compare frozen versus updated P4C under the same CEM budget. Keep leakage and feasibility checks mandatory. Use 1,000 paired patient-level bootstrap resamples with seed 1701 for 95% intervals, keeping repeated outcomes nested within patient. Report one-fold, one-seed uncertainty honestly. Avoid claims of cross-fold stability, causal clinical effects or global optimality.

## 5. Launch, monitor and publish to the same repository

Use the [worker and release contract](docs/OPERATIONS.md). Confirm site-specific Slurm account, partition, runtime, shared storage and available GPU memory. Prefer independent one-GPU tasks across both nodes. Keep the total concurrent limit across arrays at eight. Schedule CPU-only fits separately. If Slurm is unavailable, implement the equivalent scheduler adapter with the same dispatcher and finalizer. Keep the coordinator alive on a permitted host. Run the synthetic cluster smoke test before scientific dispatch.

Commit only non-sensitive plans, code and documentation. The following example is for a fresh pilot branch. Commit the tested worker code and any additional stage plans explicitly before their corresponding launch. Never use a blanket add. The monitor pushes the reviewed pilot revision once write permission is available.

```bash
source scripts/ucb_env.sh --require
source scripts/read_access.sh
git add config/experiment.json plans/pilot-{environments,twins,policies}-v1.json
git commit -m "Lock one-fold Project 3 pilot grids"
export PYTHONPATH="$PWD" P3_TIME=00:10:00 P3_CPUS=2 P3_MAX_GPU=2
"$UCB_PYTHON" scripts/grid.py pilot-smoke-v1 smoke
bash cluster/submit.sh pilot-smoke-v1 tests/smoke_worker.py
```

For each ready stage, revalidate `ucb_proj` and set resources from measured needs. For example, after committing the reviewed environment worker locally, use `P3_TIME=04:00:00 P3_MAX_GPU=4 bash cluster/submit.sh pilot-environments-v1 workers/environment.py` if all four use GPUs. Otherwise split the locked plan by resource class, preserve all cell keys and use separate stage IDs. The analogous mappings are `pilot-twins-v1` to `workers/twin.py` and `pilot-policies-v1` to `workers/policy.py`. Add and run the evaluation and analysis jobs explicitly. After disconnection resume with `bash cluster/monitor.sh STAGE` and the original checkout.

The submitter finalizes the local index and runs `bash cluster/deliver.sh STAGE` automatically. A pending delivery is independent of the scientific job status. Every worker must write nonempty `metrics.json` and `provenance.json`. Where required, include `checkpoint.json` with relative file paths, SHA-256 digests and a tested reload command. Include model or adapter, preprocessing, calibration, RNG and resume state as needed. For frozen bases retain revision, hashes, tokenizer, adapter and sanitized template only. Do not redistribute base weights or private prompts.

Use `workers/robustness.py` and `workers/report.py` or equivalent tested modules. Save paired predictions, actions, intervals, failures, cost, tables, figures, data dictionary, environment selection record, exact source SHA and a machine-readable comparison index. Publish the final analysis export with `bash cluster/deliver.sh STAGE` after writing its status per the runbook. Keep raw logs, input files and credentials out of exports. Use only encrypted GitHub Releases in this repository.

Restore every release into a fresh directory, verify hashes, test checkpoint reloads and recompute the headline tables from archived outputs. Reconcile all planned keys against verified results. Record missing, failed or unsupported cells and retry lineage. Report **complete** only when all required cells and deliveries verify. Otherwise report **partial** or **blocked** with precise reasons, release links and the next resumable command. Deliver an English summary answering the research question, including limitations and any disagreement between prediction and schedule rankings.
