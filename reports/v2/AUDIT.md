# Diagnosis of the archived V1 r1 comparison

Across 16 validation cases, the largest paired change in a GRU plan contrast was 1.78e-15. The frozen maximum was 0. A deliberate plan-specific effect produced a span of at least 0.09. A common additive update left the ordering unchanged at numerical precision. V1 used this additive channel during simulated feedback. No V1 fit enters V2.

## Fixed plans

Plan 6 (zero-based) maximized mean gain on 199 validation patients. Its held-out evaluation uses the same 32 plans and 16 draws as the archived comparison. The shuffled control rotates predicted rankings across patients. Regrets average seeds.

| Model | Most frequent optimum | Share | Ties | Personalized regret | Universal regret | Shuffled regret |
|---|---:|---:|---:|---:|---:|---:|
| p4c | 6 | 1.000 | 0 | 0.00000 | 0.00000 | 0.00000 |
| p40 | 6 | 1.000 | 0 | 0.45815 | 0.00000 | 0.45815 |
| p4d | 6 | 1.000 | 0 | 0.00000 | 0.00000 | 0.00000 |
| gru | 6 | 1.000 | 0 | 0.56036 | 0.00000 | 0.61332 |
| transformer | 6 | 1.000 | 0 | 0.25297 | 0.00000 | 0.31637 |
| mamba3 | 6 | 1.000 | 0 | 0.12773 | 0.00000 | 0.12501 |
| patchtst | 6 | 1.000 | 0 | 0.45740 | 0.00000 | 0.46217 |
| chronos | 6 | 1.000 | 0 | 0.43216 | 0.00000 | 0.46860 |
| qwen | 6 | 1.000 | 0 | 0.51358 | 0.00000 | 0.52867 |

## Policy behavior

Validation uses the archived training simulator and matched exogenous draws. The two decoding modes use the same validation patients. Stop tokens were unavailable in the historical test export. A library action has no stop token. Modal share counts identical full weekly allocations. The task columns are aggregate percentages in v3 order.

| Policy | Split and mode | Minutes | Unused | Zero share | Stop share | Unique | Modal share | Best library match | Entropy at final update | Task percentages |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| policy-ppo-1701 | test deterministic | 0.07 | 179.93 | 0.9380 | — | 4 | 0.9380 | 0.0000 | 137.590 | 0.0 90.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 10.0 |
| policy-ppo-1701 | validation sample | 172.71 | 7.29 | 0.0004 | 0.0260 | 4775 | 0.0004 | 0.0000 | 137.590 | 10.4 10.5 10.4 10.1 9.9 10.3 9.8 9.7 9.7 9.3 |
| policy-ppo-1701 | validation mode | 0.01 | 179.99 | 0.9856 | 0.0000 | 2 | 0.9856 | 0.0000 | 137.590 | 0.0 100.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 |
| policy-ppo-1702 | test deterministic | 0.02 | 179.98 | 0.9823 | — | 2 | 0.9823 | 0.0000 | 137.289 | 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 100.0 |
| policy-ppo-1702 | validation sample | 172.72 | 7.28 | 0.0004 | 0.0276 | 4775 | 0.0004 | 0.0000 | 137.289 | 10.5 10.5 10.2 10.2 9.8 10.5 9.6 9.6 9.7 9.3 |
| policy-ppo-1702 | validation mode | 0.00 | 180.00 | 1.0000 | 0.0000 | 1 | 1.0000 | 0.0000 | 137.289 | 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 |
| policy-ppo-1703 | test deterministic | 0.11 | 179.89 | 0.8981 | — | 3 | 0.8981 | 0.0000 | 137.631 | 5.0 95.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 |
| policy-ppo-1703 | validation sample | 172.70 | 7.30 | 0.0004 | 0.0266 | 4775 | 0.0004 | 0.0000 | 137.631 | 10.3 10.6 10.0 10.2 9.8 10.7 9.6 9.8 9.6 9.3 |
| policy-ppo-1703 | validation mode | 0.02 | 179.98 | 0.9809 | 0.0000 | 2 | 0.9809 | 0.0000 | 137.631 | 0.0 100.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 |
| policy-rppo-1701 | test deterministic | 1.96 | 178.04 | 0.0142 | — | 3 | 0.9736 | 0.0000 | 137.268 | 0.0 0.0 0.0 0.0 0.0 49.7 0.0 0.0 0.0 50.3 |
| policy-rppo-1701 | validation sample | 173.87 | 6.13 | 0.0000 | 0.0176 | 4776 | 0.0002 | 0.0000 | 137.268 | 10.5 10.8 10.1 10.2 9.8 10.6 9.7 9.5 9.6 9.2 |
| policy-rppo-1701 | validation mode | 1.97 | 178.03 | 0.0090 | 0.0000 | 3 | 0.9740 | 0.0000 | 137.268 | 0.0 0.0 0.0 0.0 0.0 49.6 0.0 0.0 0.0 50.4 |
| policy-rppo-1702 | test deterministic | 0.01 | 179.99 | 0.9929 | — | 2 | 0.9929 | 0.0000 | 136.927 | 0.0 100.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 |
| policy-rppo-1702 | validation sample | 174.00 | 6.00 | 0.0002 | 0.0232 | 4776 | 0.0002 | 0.0000 | 136.927 | 10.5 10.5 10.2 10.3 9.6 10.5 9.7 9.7 9.7 9.2 |
| policy-rppo-1702 | validation mode | 0.00 | 180.00 | 0.9960 | 0.0000 | 2 | 0.9960 | 0.0000 | 136.927 | 0.0 100.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 |
| policy-rppo-1703 | test deterministic | 2.80 | 177.20 | 0.0194 | — | 4 | 0.8559 | 0.0000 | 137.147 | 0.0 35.0 30.5 0.0 0.0 0.0 34.5 0.0 0.0 0.0 |
| policy-rppo-1703 | validation sample | 174.25 | 5.75 | 0.0002 | 0.0197 | 4776 | 0.0002 | 0.0000 | 137.147 | 10.4 10.8 10.1 10.3 9.7 10.6 9.7 9.7 9.6 9.2 |
| policy-rppo-1703 | validation mode | 2.81 | 177.19 | 0.0138 | 0.0000 | 4 | 0.8585 | 0.0000 | 137.147 | 0.0 35.1 30.6 0.0 0.0 0.0 34.3 0.0 0.0 0.0 |
| library-ppo-1701 | test deterministic | 180.00 | 0.00 | 0.0000 | — | 1 | 1.0000 | 1.0000 | 1.293 | 3.3 10.0 10.0 10.0 10.0 43.3 3.3 3.3 3.3 3.3 |
| library-ppo-1701 | validation sample | 180.00 | 0.00 | 0.0000 | — | 8 | 0.1644 | 0.1644 | 1.293 | 11.6 12.7 12.7 10.8 10.8 11.6 10.1 5.8 6.6 7.3 |
| library-ppo-1701 | validation mode | 180.00 | 0.00 | 0.0000 | — | 1 | 1.0000 | 1.0000 | 1.293 | 3.3 10.0 10.0 10.0 10.0 43.3 3.3 3.3 3.3 3.3 |
| library-ppo-1702 | test deterministic | 180.00 | 0.00 | 0.0000 | — | 1 | 1.0000 | 1.0000 | 1.297 | 3.3 10.0 10.0 10.0 10.0 43.3 3.3 3.3 3.3 3.3 |
| library-ppo-1702 | validation sample | 180.00 | 0.00 | 0.0000 | — | 8 | 0.1403 | 0.1403 | 1.297 | 12.1 12.9 12.2 11.2 10.7 10.7 10.2 5.9 6.7 7.4 |
| library-ppo-1702 | validation mode | 180.00 | 0.00 | 0.0000 | — | 1 | 1.0000 | 1.0000 | 1.297 | 3.3 10.0 10.0 10.0 10.0 43.3 3.3 3.3 3.3 3.3 |
| library-ppo-1703 | test deterministic | 180.00 | 0.00 | 0.0000 | — | 1 | 1.0000 | 1.0000 | 1.293 | 3.3 10.0 10.0 10.0 10.0 43.3 3.3 3.3 3.3 3.3 |
| library-ppo-1703 | validation sample | 180.00 | 0.00 | 0.0000 | — | 8 | 0.1382 | 0.1382 | 1.293 | 12.5 12.9 12.3 11.2 10.7 10.5 9.8 5.9 6.7 7.5 |
| library-ppo-1703 | validation mode | 180.00 | 0.00 | 0.0000 | — | 1 | 1.0000 | 1.0000 | 1.293 | 3.3 10.0 10.0 10.0 10.0 43.3 3.3 3.3 3.3 3.3 |
| library-rppo-1701 | test deterministic | 180.00 | 0.00 | 0.0000 | — | 1 | 1.0000 | 1.0000 | 1.363 | 3.3 10.0 10.0 10.0 10.0 43.3 3.3 3.3 3.3 3.3 |
| library-rppo-1701 | validation sample | 180.00 | 0.00 | 0.0000 | — | 8 | 0.1415 | 0.1415 | 1.363 | 12.2 12.7 12.8 11.0 10.8 10.7 9.9 5.8 6.7 7.4 |
| library-rppo-1701 | validation mode | 180.00 | 0.00 | 0.0000 | — | 1 | 1.0000 | 1.0000 | 1.363 | 3.3 10.0 10.0 10.0 10.0 43.3 3.3 3.3 3.3 3.3 |
| library-rppo-1702 | test deterministic | 180.00 | 0.00 | 0.0000 | — | 1 | 1.0000 | 1.0000 | 1.307 | 3.3 10.0 10.0 10.0 10.0 43.3 3.3 3.3 3.3 3.3 |
| library-rppo-1702 | validation sample | 180.00 | 0.00 | 0.0000 | — | 8 | 0.1420 | 0.1420 | 1.307 | 12.1 12.9 12.2 11.2 10.7 10.8 10.2 5.9 6.7 7.4 |
| library-rppo-1702 | validation mode | 180.00 | 0.00 | 0.0000 | — | 1 | 1.0000 | 1.0000 | 1.307 | 3.3 10.0 10.0 10.0 10.0 43.3 3.3 3.3 3.3 3.3 |
| library-rppo-1703 | test deterministic | 180.00 | 0.00 | 0.0000 | — | 1 | 1.0000 | 1.0000 | 1.363 | 3.3 10.0 10.0 10.0 10.0 43.3 3.3 3.3 3.3 3.3 |
| library-rppo-1703 | validation sample | 180.00 | 0.00 | 0.0000 | — | 8 | 0.1374 | 0.1374 | 1.363 | 12.4 12.9 12.3 11.3 10.7 10.5 9.8 5.9 6.7 7.5 |
| library-rppo-1703 | validation mode | 180.00 | 0.00 | 0.0000 | — | 1 | 1.0000 | 1.0000 | 1.363 | 3.3 10.0 10.0 10.0 10.0 43.3 3.3 3.3 3.3 3.3 |

## Accounting

250 V1 r1 cells. Sum of last-attempt wall times 24709.8 seconds, including CPU work. Recorded worker timers sum to 23916.4 seconds. Summed CUDA context timers 0.1617 hours. Maximum reported device allocation 17066907136 bytes. Extra attempts 1. The archived counters mix simulation decisions, training examples and optimizer batches. The encrypted evidence keeps them by job. Prior failed-attempt wall time, allocation intervals and sampled device utilization are unavailable. Accelerator consumption is unverified.

[Plan and resource evidence](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-audit) and [decoding evidence](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-audit-decoding) are encrypted.
