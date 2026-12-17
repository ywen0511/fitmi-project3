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
