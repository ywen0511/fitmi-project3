# Fold development checks

Each row is an authenticated restoration followed by numerical replay. Each fold uses its own training set and validation pool. Fold 1 is the primary replication. Neither fold is external validation. The membership of the patient groups and all individual decisions stay encrypted.

| Fit | Family | Training steps | Selected | Elapsed seconds | Fit checks |
|---|---|---:|---:|---:|---|
| f0-world-alternate | transformer | 5244 | 28 | 315.217 | small-batch check passed |
| f0-world-primary | gru | 4830 | 25 | 132.528 | small-batch check passed |
| f1-s1701-t2-fit | p40 | 3600 | 50 | 705.920 | ELBO passed, posterior unsupported |
| f1-s1701-t3-fit | qwen3-8b | 2926 | 9 | 1058.682 | small-batch check passed |
| f1-s1701-t4-fit | chronos2 | 4774 | 21 | 180.101 | small-batch check passed |
| f1-s1701-t5-fit | boosting | 300 | — | 717.116 | validation reconstructed |
| f1-s1701-t6-fit | gru | 2926 | 9 | 82.008 | small-batch check passed |
| f1-s1701-t7-fit | transformer | 2310 | 5 | 135.495 | small-batch check passed |
| f1-s1701-t8-fit | mamba2 | 1645 | 25 | 546.115 | small-batch check passed |
| f1-s1701-t9-fit | ode-rnn | 1848 | 2 | 187.933 | small-batch check passed |
| f1-world-alternate | transformer | 2422 | 4 | 139.495 | small-batch check passed |
| f1-world-primary | gru | 3114 | 8 | 91.894 | small-batch check passed |

## Responses to one newly revealed measurement

The comparisons cover weeks 2, 12 and 22. They include warm and cold validation histories as well as within-training support probes. Each person can contribute multiple probes. Allocation change counts the actual selected week after the second CEM round. No downstream improvement is inferred from these counts.

| Fit | Probes | Above threshold | Median span | Rank changes | Allocation changes | Repeated probes | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| f1-s1701-t6-feedback | 2601 | 2601 | 0.00802614 | 2601 | 7 | 105 | True |

## Validation policies

Validation results are limited to training diagnostics. The primary posterior failure precludes a claim of calibrated P4C uncertainty.

| Fit | Batches | Decisions | Optimizer steps | Selected batch | Deterministic gain | Sampled gain | Random gain | Deterministic zero-week fraction | Modal template fraction | Provisional |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

No policy training result has completed numerical replay in this snapshot.
