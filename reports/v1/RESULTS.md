# Corrected V1 development panel

This report covers the r1 run. The run ledger explains the withdrawn estimates from the earlier filter. The panel used 160 training and 51 selection participants. All four candidates passed the simulator gates. Lower is better for each criterion.

| Candidate | Visit RMSE | Calendar RMSE | SD discrepancy | Absolute 90% coverage error | Dose and gap bias | Mean rank | 30-day RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| P4C | .463 | .512 | .005 | .073 | .103 | 2.6 | .519 |
| GRU | .429 | .472 | .091 | .036 | .088 | 2.0 | .473 |
| Transformer | .398 | .528 | .002 | .018 | .138 | 2.0 | .527 |
| P4C plus GRU residual | .555 | .584 | .086 | .369 | .102 | 3.4 | .681 |

The 30-day RMSE tiebreaker selected GRU for independent refitting. The first five component ranks received equal weight. Each horizon RMSE weights patients equally. The SD, coverage and response checks pool observed targets. The encrypted selection evidence contains component intervals. No policy outcomes entered the decision.

Forecasts condition on supplied tasks, times and observed seconds as a duration proxy. Fold zero was previously examined. These panel results cannot establish the relationship between forecast quality and retained simulated gain.
