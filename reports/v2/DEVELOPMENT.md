# Fold development checks

Each row is an authenticated restoration followed by numerical replay. Each fold uses its own training set and validation pool. Fold 1 is the primary replication. Neither fold is external validation. The membership of the patient groups and all individual decisions stay encrypted.

| Fit | Family | Training steps | Selected | Elapsed seconds | Fit checks |
|---|---|---:|---:|---:|---|
| f0-s1701-t0-fit | p4c | 3600 | 750 | 839.106 | ELBO passed, posterior unsupported |
| f0-s1701-t1-fit | p4d | 3600 | 650 | 768.329 | ELBO passed, posterior unsupported |
| f0-s1701-t2-fit | p40 | 3600 | 200 | 674.821 | ELBO passed, posterior unsupported |
| f0-s1701-t3-fit | qwen3-8b | 5402 | 27 | 1058.248 | small-batch check passed |
| f0-s1701-t4-fit | chronos2 | 5402 | 27 | 199.206 | small-batch check passed |
| f0-s1701-t5-fit | boosting | 300 | — | 677.507 | validation reconstructed |
| f0-world-alternate | transformer | 5244 | 28 | 315.217 | small-batch check passed |
| f0-world-disjoint | P4C and primary rival | 10398 | — | 1102.189 | two training halves |
| f0-world-primary | gru | 4830 | 25 | 132.528 | small-batch check passed |
| f1-s1701-t0-fit | p4c | 3600 | 100 | 864.696 | ELBO passed, posterior unsupported |
| f1-s1701-t1-fit | p4d | 3600 | 50 | 797.311 | ELBO passed, posterior unsupported |
| f1-s1701-t2-fit | p40 | 3600 | 50 | 705.920 | ELBO passed, posterior unsupported |
| f1-s1701-t3-fit | qwen3-8b | 2926 | 9 | 1058.682 | small-batch check passed |
| f1-s1701-t4-fit | chronos2 | 4774 | 21 | 180.101 | small-batch check passed |
| f1-s1701-t5-fit | boosting | 300 | — | 717.116 | validation reconstructed |
| f1-s1701-t6-fit | gru | 2926 | 9 | 82.008 | small-batch check passed |
| f1-s1701-t7-fit | transformer | 2310 | 5 | 135.495 | small-batch check passed |
| f1-s1701-t8-fit | mamba2 | 1645 | 25 | 546.115 | small-batch check passed |
| f1-s1701-t9-fit | ode-rnn | 1848 | 2 | 187.933 | small-batch check passed |
| f1-world-alternate | transformer | 2422 | 4 | 139.495 | small-batch check passed |
| f1-world-disjoint | P4C and primary rival | 11752 | — | 1181.755 | two training halves |
| f1-world-primary | gru | 3114 | 8 | 91.894 | small-batch check passed |

## Responses to one newly revealed measurement

The comparisons cover weeks 2, 12 and 22. They include warm and cold validation histories as well as within-training support probes. Each person can contribute multiple probes. Allocation change counts the actual selected week after the second CEM round. No downstream improvement is inferred from these counts.

| Fit | Probes | Above threshold | Median span | Rank changes | Allocation changes | Repeated probes | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| f1-s1701-t1-feedback | 2601 | 1113 | 0.000191533 | 1725 | 241 | 105 | True |
| f1-s1701-t2-feedback | 2601 | 1219 | 0.000187822 | 1556 | 156 | 105 | True |
| f1-s1701-t4-feedback | 2601 | 2601 | 0.0382487 | 2601 | 154 | 105 | True |
| f1-s1701-t6-feedback | 2601 | 2601 | 0.00802614 | 2601 | 7 | 105 | True |
| f1-s1701-t7-feedback | 2601 | 2601 | 0.0122287 | 2601 | 1721 | 105 | True |
| f1-s1701-t9-feedback | 2601 | 2601 | 0.0145295 | 2601 | 67 | 105 | True |

## Paired development continuations

These simulated interventions isolate response sensitivity. They do not estimate the held-out scheduling effect. Each row follows both responses through day 182. Intervals resample patient clusters 2,000 times within fold after averaging weeks and both response levels for the control comparisons. Each fit has one training seed. A switch means the delivered minutes differed in at least one week after the intervention.

| Fit | History | People | Probes | Switches | High minus low gain (95% interval) | Updated minus frozen | Updated minus shuffled |
|---|---|---:|---:|---:|---|---|---|

## Validation policies

Validation results are limited to training diagnostics. The primary posterior failure precludes a claim of calibrated P4C uncertainty.

| Fit | Batches | Decisions | Optimizer steps | Selected batch | Deterministic gain | Sampled gain | Random gain | Deterministic zero-week fraction | Modal template fraction | Provisional |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f1-s1701-free-ppo-fit | 160 | 491520 | 1920 | 144 | 1.09543 | 0.140011 | -1.32409 | 0 | 0.184 | False |
| f1-s1701-free-rppo-fit | 306 | 940032 | 3672 | 290 | 3.20124 | 0.830752 | -1.32409 | 0 | 0.02094 | False |
| f1-s1701-library-ppo-credit | 98 | 301056 | 1176 | 82 | 1.56769 | 1.33912 | 1.21721 | 0 | 1 | False |
| f1-s1701-library-ppo-fit | 100 | 307200 | 1200 | 84 | 1.56773 | 1.31312 | 1.21721 | 0 | 0.9998 | False |
| f1-s1701-library-ppo-prior | 100 | 307200 | 1200 | 84 | 1.56773 | 1.31312 | 1.21721 | 0 | 0.9998 | False |
| f1-s1701-library-rppo-fit | 98 | 301056 | 1176 | 82 | 1.56769 | 1.29025 | 1.21721 | 0 | 1 | False |
| f1-s1701-matched-ppo-fit | 214 | 657408 | 2568 | 198 | 1.6619 | 0.328941 | -1.19315 | 0 | 0.06847 | False |
| f1-s1701-matched-rppo-fit | 322 | 989184 | 3864 | 306 | 2.69368 | 0.754256 | -1.19315 | 0 | 0.01131 | False |

## Optimization diagnostics

The statistics average all minibatch updates. The final column flags a modal weekly allocation above 95% or deterministic validation gain no higher than random. Separate prior and credit runs retain the original comparison.

| Fit | Prior | Credit | Parameters | Approximate KL | Entropy | Clip fraction | Value loss | Diagnostic needed |
|---|---|---|---:|---:|---:|---:|---:|---|
| f1-s1701-free-ppo-fit | duration | terminal | 440245 | 0.0060568 | 134.95 | 0.08226 | 0.57818 | False |
| f1-s1701-free-rppo-fit | duration | terminal | 496117 | 0.010151 | 131.83 | 0.14127 | 0.34695 | False |
| f1-s1701-library-ppo-credit | duration | potential | 20041 | 0.00055974 | 1.8832 | 0.0022698 | 0.637 | True |
| f1-s1701-library-ppo-fit | duration | terminal | 20041 | 0.00035758 | 1.9768 | 2.2786e-05 | 0.66636 | True |
| f1-s1701-library-ppo-prior | uniform | terminal | 20041 | 0.00035758 | 1.9768 | 2.2786e-05 | 0.66636 | True |
| f1-s1701-library-rppo-fit | duration | terminal | 75913 | 0.00049425 | 1.9147 | 0.00033216 | 0.61173 | True |
| f1-s1701-matched-ppo-fit | duration | terminal | 440245 | 0.0066335 | 134.84 | 0.091522 | 0.57494 | False |
| f1-s1701-matched-rppo-fit | duration | terminal | 496117 | 0.0098678 | 132.05 | 0.13733 | 0.34729 | False |

## Validation spending

Minutes are per week. Quantiles give the 5th, 25th, 50th, 75th and 95th percentiles. The zero, stop and modal columns give fractions of weeks. The restricted library has no stop token. Task shares follow v3 score order.

| Fit | Decode | Mean | Quantiles | Unused | Zero | Stop | Modal | Templates | Task shares (%) |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| f1-s1701-free-ppo-fit | deterministic | 57.070 | 55 / 55 / 57 / 58 / 61 | 122.930 | 0 | 0 | 0.18405 | 277 | 10.3 / 14.5 / 15.3 / 8.4 / 13.1 / 1.8 / 6.0 / 3.5 / 14.3 / 12.9 |
| f1-s1701-free-ppo-fit | sampled | 174.484 | 151.8 / 176 / 180 / 180 / 180 | 5.516 | 0.00020938 | 0.022613 | 0.00020938 | 4776 | 10.5 / 10.4 / 10.6 / 9.6 / 10.9 / 10.1 / 9.6 / 9.2 / 9.8 / 9.2 |
| f1-s1701-free-ppo-fit | random | 58.511 | 41 / 58 / 60 / 60 / 60 | 121.489 | 0.017379 | 1 | 0.017379 | 3817 | 52.9 / 25.6 / 11.5 / 5.7 / 2.5 / 1.1 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1701-free-rppo-fit | deterministic | 89.670 | 80 / 88 / 91 / 94 / 98 | 90.330 | 0 | 0 | 0.020938 | 1273 | 9.7 / 13.4 / 8.7 / 8.4 / 13.9 / 14.6 / 6.9 / 2.8 / 11.1 / 10.5 |
| f1-s1701-free-rppo-fit | sampled | 173.212 | 149 / 170 / 180 / 180 / 180 | 6.788 | 0.00020938 | 0.014238 | 0.00020938 | 4776 | 10.2 / 10.7 / 10.3 / 9.5 / 11.8 / 11.2 / 8.8 / 8.6 / 9.5 / 9.4 |
| f1-s1701-free-rppo-fit | random | 58.511 | 41 / 58 / 60 / 60 / 60 | 121.489 | 0.017379 | 1 | 0.017379 | 3817 | 52.9 / 25.6 / 11.5 / 5.7 / 2.5 / 1.1 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1701-library-ppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f1-s1701-library-ppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.51131 | 8 | 11.5 / 12.6 / 10.8 / 10.6 / 25.1 / 6.4 / 7.2 / 4.9 / 5.3 / 5.8 |
| f1-s1701-library-ppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f1-s1701-library-ppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.99979 | 2 | 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f1-s1701-library-ppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.34066 | 8 | 10.7 / 14.1 / 10.7 / 12.3 / 18.8 / 7.5 / 7.8 / 5.5 / 5.9 / 6.7 |
| f1-s1701-library-ppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f1-s1701-library-ppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.99979 | 2 | 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f1-s1701-library-ppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.34066 | 8 | 10.7 / 14.1 / 10.7 / 12.3 / 18.8 / 7.5 / 7.8 / 5.5 / 5.9 / 6.7 |
| f1-s1701-library-ppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f1-s1701-library-rppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f1-s1701-library-rppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.33857 | 8 | 10.0 / 13.4 / 11.5 / 11.4 / 19.1 / 7.5 / 8.4 / 5.6 / 6.2 / 6.8 |
| f1-s1701-library-rppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f1-s1701-matched-ppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.068467 | 415 | 4.4 / 6.5 / 6.1 / 4.6 / 6.5 / 1.5 / 2.5 / 0.6 / 3.3 / 64.1 |
| f1-s1701-matched-ppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 10.8 / 10.9 / 10.3 / 9.3 / 10.5 / 10.2 / 9.1 / 8.4 / 9.1 / 11.3 |
| f1-s1701-matched-ppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 50.0 / 25.2 / 12.3 / 6.3 / 3.1 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1701-matched-rppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.011307 | 1622 | 5.6 / 6.6 / 5.8 / 4.0 / 6.3 / 7.2 / 4.5 / 1.8 / 5.1 / 53.1 |
| f1-s1701-matched-rppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 10.1 / 10.2 / 10.2 / 9.2 / 10.9 / 10.6 / 8.7 / 8.7 / 9.2 / 12.1 |
| f1-s1701-matched-rppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 50.0 / 25.2 / 12.3 / 6.3 / 3.1 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
