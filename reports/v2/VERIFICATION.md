# Independent verification

The first mutation run used a clean process with restored development GRU, development LSTM, panel Chronos adapter and invariant history evidence. All seven injected faults failed for their expected reason. There were zero unexpected acceptances and zero unexpected exceptions. No holdout was involved.

| Fault | Rejections / trials | Check |
|---|---:|---|
| Constant output model | 1 / 1 | Real forecast vector |
| Backbone bypass | 1 / 1 | Zeroed history projection changes forecasts |
| Dropped job | 1 / 1 | Locked set equality |
| Duplicated person | 1 / 1 | Matched trajectory membership |
| Altered seed | 1 / 1 | Exogenous key |
| Disabled assimilation | 1 / 1 | Replay of first-round values at all decision points |
| Fabricated score | 1 / 1 | Independent day-182 rescoring |

Run `"$UCB_PYTHON" scripts/v2_mutations.py` in the restricted environment. It requires authenticated [GRU](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-development-5), [LSTM](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-development-4), [Chronos-2](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-native-17) and [adapter](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-refit-17) files. These checks establish only that the tested faults can be detected. The implementation still requires separate restored milestone, capability and policy evidence.

## Primary posterior failure

The independent command `"$UCB_PYTHON" scripts/v2.py verify posterior` exited nonzero after authenticated restoration. The recomputed bulk ESS and R-hat vectors match the saved vectors. Eight of 22 tail ESS entries are undefined. Some split chains have no observations in a tail. The minimum finite bulk ESS is 7.30 and the largest R-hat is 1.607. The primary fit fails the convergence thresholds and has no numerical success receipt. Treat the primary variational uncertainty estimates as unsupported. The [original posterior evidence](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-posterior) remains intact. The four additional dense-mass chains are a separate diagnostic with a different sampler.

## Development integration checks

The following drills use development histories only. They do not contribute evaluation patients, optimizer steps or uncertainty estimates to the final comparison.

| Command after the shared interpreter | Passed | Scope |
|---|---:|---|
| `scripts/v2_fold_drill.py` | 1/1 | Interrupt the GRU at day 84, load the serialized state and compare every saved value through day 182 with uninterrupted execution |
| `scripts/v2_fork_drill.py` | 1/1 | Replay the same high or low input from a common week-2 history, verify identical repeated paths and withheld decisions, and execute both shuffled branches |
| `scripts/v2_policy_drill.py` | 6/6 | Reproduce transitions and rewards on fixed actions and update feed-forward and recurrent policies in three action spaces |
| `scripts/v2_baseline_drill.py` | 12/12 | Execute equal, random, greedy and CEM schedules on free, eight-plan and matched-spend spaces and replay each gain |
| `scripts/v2_capability_drill.py` | 8/8 | Run the four capability implementations on two development patients each for P4C and GRU, validate serialization and reload in restricted mode |

All these drills passed without unexpected exceptions. The policy drills test implementation paths only. No policy met its training minimum through these checks.

## Additional reconstructions before fold dispatch

The development capability drill also ran the numerical checks from `p3/v2/foldverify.py`. Eight of eight model and capability combinations passed on the two development patients. These checks recomputed individual errors, contrast scores, interval coverage, paired return or direction denominators as applicable. All six policy checks also passed the independent token, budget and reward reconstruction. The fold fitting verifier reproduced validation scores for the development LSTM, GRU and P4C. None of these tests authorizes holdout access.

The development gate is reported [separately](GATE.md). Its six fresh trajectory replays and 1,152 feedback probes passed. The full forecast screen has 21 of 21 numerical receipts on the corrected panel masks. Separate static plan checks are still in progress.
