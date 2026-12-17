# V1 interim results

The development panel used 160 training and 51 selection participants. Each candidate passed 1,632 stability rollouts with a nonzero terminal response contrast. Lower values are preferred throughout. The first five columns of measurements contribute equally by midrank. The 30-day column resolves ties.

| Candidate | Visit RMSE | Calendar RMSE | SD discrepancy | Absolute coverage error | Dose and gap bias | Mean rank | 30-day RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| P4C | .462 | .512 | .005 | .073 | .103 | 2.6 | .520 |
| GRU | .429 | .472 | .091 | .036 | .088 | 2.0 | .473 |
| Transformer | .398 | .528 | .002 | .018 | .138 | 2.0 | .527 |
| P4C plus GRU residual | .554 | .586 | .086 | .370 | .102 | 3.4 | .683 |

The prespecified 30-day tiebreaker selected GRU for independent refitting. Selection used no policy rewards. The encrypted selection payload contains component intervals and resamples. Panel predictions condition on task, time and observed duration as a prescription proxy. SD discrepancy and calibration pool target rows. Visit and calendar RMSE use equal patient weights within horizon. The two-start training diagnostic found conditional Laplace location errors of .081 and .080 reference standard deviations against one-dimensional quadrature. This limited check cannot validate every posterior dimension.

This revised fold-zero comparison uses a split previously examined during the pilot. The panel cannot answer the primary question about paired retained simulated gain. No clinical or cross-fold inference follows from these measurements.
