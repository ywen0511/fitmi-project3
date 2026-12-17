# Posterior diagnostics

The original fixed-length HMC comparison failed. Eight tail ESS estimates were undefined. The verifier exited nonzero and issued no success receipt. No mechanistic anchor qualifies for an adaptive claim.

The follow-up uses four independent dense NUTS chains on the same training-only subset with 1,500 warmup and 1,500 saved draws per chain. It leaves the original eligibility decision intact.

Across 6,000 retained draws there were 24 divergences. Mean acceptance was 0.9297. Of 22 coordinates, 15 passed the reference mixing thresholds and 5 also met the VI location, scale and multiple-start bounds.

Coordinates cover hierarchical scales, population slopes and personal slopes. The table aggregates by parameter family to protect individual estimates.

| Coordinates | Count | Finite diagnostics | Worst R-hat | Minimum bulk ESS | Minimum tail ESS | Maximum location discrepancy in reference SDs | VI to reference SD range | Maximum start spread in reference SDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scales | 14 | 12 | 1.3283 | 11.73 | undefined | 27.774 | 0.052671 to 0.99756 | 11.938 |
| Population slopes | 2 | 2 | 1.0162 | 382.49 | 1426.3 | 0.16413 | 0.43195 to 0.52206 | 1.1364 |
| Personal slopes | 6 | 3 | 1.1382 | 133.63 | undefined | 0.66908 | 0.064701 to 0.15151 | 0.018809 |

The combined diagnostic failed. 5 of 22 coordinates have undefined mixing statistics. Individual replay receipts only establish correct draw counts, mean acceptance and divergence totals. The joint diagnostic exits nonzero and cannot qualify an adaptive model.

See [encrypted releases](COMPUTE.md) for posterior and nuts-27101 through nuts-27104.
