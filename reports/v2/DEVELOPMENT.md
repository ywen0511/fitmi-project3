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
| f0-s1701-t6-fit | gru | 6424 | 34 | 178.710 | small-batch check passed |
| f0-s1701-t7-fit | transformer | 5986 | 31 | 337.549 | small-batch check passed |
| f0-s1701-t8-fit | mamba2 | 1886 | 31 | 563.439 | small-batch check passed |
| f0-s1701-t9-fit | ode-rnn | 7154 | 39 | 649.238 | small-batch check passed |
| f0-s1702-t0-fit | p4c | 3600 | 750 | 835.810 | ELBO passed, posterior unsupported |
| f0-s1702-t1-fit | p4d | 3600 | 650 | 769.099 | ELBO passed, posterior unsupported |
| f0-s1702-t2-fit | p40 | 3600 | 200 | 681.113 | ELBO passed, posterior unsupported |
| f0-s1702-t3-fit | qwen3-8b | 6278 | 33 | 1048.518 | small-batch check passed |
| f0-s1702-t4-fit | chronos2 | 3066 | 11 | 128.944 | small-batch check passed |
| f0-s1702-t5-fit | boosting | 300 | — | 683.080 | validation reconstructed |
| f0-s1702-t6-fit | gru | 7008 | 38 | 173.825 | small-batch check passed |
| f0-s1702-t7-fit | transformer | 4088 | 18 | 225.478 | small-batch check passed |
| f0-s1702-t8-fit | mamba2 | 2162 | 37 | 642.734 | small-batch check passed |
| f0-s1702-t9-fit | ode-rnn | 4088 | 18 | 376.123 | small-batch check passed |
| f0-s1703-t0-fit | p4c | 3600 | 750 | 833.169 | ELBO passed, posterior unsupported |
| f0-s1703-t1-fit | p4d | 3600 | 650 | 772.770 | ELBO passed, posterior unsupported |
| f0-s1703-t2-fit | p40 | 3600 | 200 | 672.246 | ELBO passed, posterior unsupported |
| f0-s1703-t3-fit | qwen3-8b | 6278 | 33 | 1044.519 | small-batch check passed |
| f0-s1703-t4-fit | chronos2 | 3066 | 11 | 132.947 | small-batch check passed |
| f0-s1703-t5-fit | boosting | 300 | — | 689.858 | validation reconstructed |
| f0-s1703-t6-fit | gru | 5548 | 28 | 134.406 | small-batch check passed |
| f0-s1703-t7-fit | transformer | 3796 | 16 | 195.000 | small-batch check passed |
| f0-s1703-t8-fit | mamba2 | 828 | 8 | 289.457 | small-batch check passed |
| f0-s1703-t9-fit | ode-rnn | 3796 | 16 | 379.794 | small-batch check passed |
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
| f1-s1702-t0-fit | p4c | 3600 | 100 | 872.669 | ELBO passed, posterior unsupported |
| f1-s1702-t1-fit | p4d | 3600 | 50 | 836.709 | ELBO passed, posterior unsupported |
| f1-s1702-t2-fit | p40 | 3600 | 50 | 703.729 | ELBO passed, posterior unsupported |
| f1-s1702-t3-fit | qwen3-8b | 3850 | 15 | 1033.070 | small-batch check passed |
| f1-s1702-t4-fit | chronos2 | 4928 | 22 | 183.068 | small-batch check passed |
| f1-s1702-t5-fit | boosting | 300 | — | 717.004 | validation reconstructed |
| f1-s1702-t6-fit | gru | 2618 | 7 | 69.006 | small-batch check passed |
| f1-s1702-t7-fit | transformer | 2772 | 8 | 148.507 | small-batch check passed |
| f1-s1702-t8-fit | mamba2 | 2162 | 36 | 648.285 | small-batch check passed |
| f1-s1702-t9-fit | ode-rnn | 1848 | 2 | 179.715 | small-batch check passed |
| f1-s1703-t0-fit | p4c | 3600 | 250 | 866.726 | ELBO passed, posterior unsupported |
| f1-s1703-t1-fit | p4d | 3600 | 50 | 781.328 | ELBO passed, posterior unsupported |
| f1-s1703-t2-fit | p40 | 3600 | 50 | 701.359 | ELBO passed, posterior unsupported |
| f1-s1703-t3-fit | qwen3-8b | 4466 | 19 | 1053.347 | small-batch check passed |
| f1-s1703-t4-fit | chronos2 | 4466 | 19 | 165.149 | small-batch check passed |
| f1-s1703-t5-fit | boosting | 300 | — | 716.707 | validation reconstructed |
| f1-s1703-t6-fit | gru | 4466 | 19 | 109.814 | small-batch check passed |
| f1-s1703-t7-fit | transformer | 2618 | 7 | 138.584 | small-batch check passed |
| f1-s1703-t8-fit | mamba2 | 2021 | 33 | 599.537 | small-batch check passed |
| f1-s1703-t9-fit | ode-rnn | 4466 | 19 | 392.095 | small-batch check passed |
| f1-world-alternate | transformer | 2422 | 4 | 139.495 | small-batch check passed |
| f1-world-disjoint | P4C and primary rival | 11752 | — | 1181.755 | two training halves |
| f1-world-primary | gru | 3114 | 8 | 91.894 | small-batch check passed |

## Responses to one newly revealed measurement

The comparisons cover weeks 2, 12 and 22. They include warm and cold validation histories as well as within-training support probes. Each person can contribute multiple probes. Allocation change counts the actual selected week after the second CEM round. No downstream improvement is inferred from these counts.

| Fit | Probes | Above threshold | Median span | Rank changes | Allocation changes | Repeated probes | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| f0-s1701-t0-feedback | 2598 | 1388 | 0.000371282 | 1677 | 436 | 126 | True |
| f0-s1701-t1-feedback | 2598 | 1048 | 0.000142545 | 1570 | 281 | 126 | True |
| f0-s1701-t2-feedback | 2598 | 1198 | 0.000160998 | 1571 | 157 | 126 | True |
| f0-s1701-t3-feedback | 2598 | 2598 | 0.00548482 | 2598 | 1362 | 126 | True |
| f0-s1701-t4-feedback | 2598 | 2598 | 0.0512716 | 2598 | 478 | 126 | True |
| f0-s1701-t5-feedback | 2598 | 2590 | 0.0129537 | 2585 | 1496 | 126 | True |
| f0-s1701-t6-feedback | 2598 | 2598 | 0.00688199 | 2598 | 1181 | 126 | True |
| f0-s1701-t7-feedback | 2598 | 2598 | 0.00342027 | 2598 | 1644 | 126 | True |
| f0-s1701-t8-feedback | 2598 | 2598 | 0.0230035 | 2598 | 987 | 126 | True |
| f0-s1701-t9-feedback | 2598 | 2598 | 0.0428675 | 2598 | 2044 | 126 | True |
| f0-s1702-t0-feedback | 2598 | 1394 | 0.000366896 | 1695 | 447 | 126 | True |
| f0-s1702-t1-feedback | 2598 | 1054 | 0.00014531 | 1583 | 260 | 126 | True |
| f0-s1702-t2-feedback | 2598 | 1196 | 0.000157472 | 1524 | 157 | 126 | True |
| f0-s1702-t3-feedback | 2598 | 2598 | 0.0112251 | 2598 | 904 | 126 | True |
| f0-s1702-t4-feedback | 2598 | 2598 | 0.0557502 | 2598 | 52 | 126 | True |
| f0-s1702-t5-feedback | 2598 | 2589 | 0.0129537 | 2588 | 1537 | 126 | True |
| f0-s1702-t6-feedback | 2598 | 2598 | 0.00942368 | 2598 | 351 | 126 | True |
| f0-s1702-t7-feedback | 2598 | 1946 | 0.000487137 | 2598 | 781 | 126 | True |
| f0-s1702-t9-feedback | 2598 | 2598 | 0.0117974 | 2598 | 1223 | 126 | True |
| f0-s1703-t0-feedback | 2598 | 1386 | 0.000376684 | 1696 | 453 | 126 | True |
| f0-s1703-t1-feedback | 2598 | 1076 | 0.000158655 | 1561 | 274 | 126 | True |
| f0-s1703-t2-feedback | 2598 | 1201 | 0.00015892 | 1535 | 152 | 126 | True |
| f0-s1703-t3-feedback | 2598 | 2598 | 0.024062 | 2598 | 339 | 126 | True |
| f0-s1703-t4-feedback | 2598 | 2598 | 0.0221037 | 2598 | 2103 | 126 | True |
| f0-s1703-t5-feedback | 2598 | 2593 | 0.0129537 | 2590 | 1524 | 126 | True |
| f0-s1703-t8-feedback | 2598 | 2598 | 0.00574471 | 2598 | 10 | 126 | True |
| f1-s1701-t0-feedback | 2601 | 1492 | 0.000514753 | 1797 | 447 | 105 | True |
| f1-s1701-t1-feedback | 2601 | 1113 | 0.000191533 | 1725 | 241 | 105 | True |
| f1-s1701-t2-feedback | 2601 | 1219 | 0.000187822 | 1556 | 156 | 105 | True |
| f1-s1701-t3-feedback | 2601 | 2601 | 0.00613792 | 2601 | 65 | 105 | True |
| f1-s1701-t4-feedback | 2601 | 2601 | 0.0382487 | 2601 | 154 | 105 | True |
| f1-s1701-t5-feedback | 2601 | 2584 | 0.00746927 | 2570 | 1255 | 105 | True |
| f1-s1701-t6-feedback | 2601 | 2601 | 0.00802614 | 2601 | 7 | 105 | True |
| f1-s1701-t7-feedback | 2601 | 2601 | 0.0122287 | 2601 | 1721 | 105 | True |
| f1-s1701-t8-feedback | 2601 | 2601 | 0.0118717 | 2601 | 577 | 105 | True |
| f1-s1701-t9-feedback | 2601 | 2601 | 0.0145295 | 2601 | 67 | 105 | True |
| f1-s1702-t0-feedback | 2601 | 1482 | 0.000525173 | 1767 | 473 | 105 | True |
| f1-s1702-t1-feedback | 2601 | 1123 | 0.000189039 | 1737 | 263 | 105 | True |
| f1-s1702-t2-feedback | 2601 | 1217 | 0.000179237 | 1532 | 173 | 105 | True |
| f1-s1702-t3-feedback | 2601 | 2601 | 0.0117847 | 2601 | 886 | 105 | True |
| f1-s1702-t4-feedback | 2601 | 2601 | 0.047828 | 2601 | 174 | 105 | True |
| f1-s1702-t5-feedback | 2601 | 2588 | 0.00746927 | 2564 | 1273 | 105 | True |
| f1-s1702-t6-feedback | 2601 | 2601 | 0.0178172 | 2601 | 4 | 105 | True |
| f1-s1702-t7-feedback | 2601 | 2601 | 0.00431919 | 2601 | 1012 | 105 | True |
| f1-s1702-t8-feedback | 2601 | 2601 | 0.0156537 | 2601 | 121 | 105 | True |
| f1-s1702-t9-feedback | 2601 | 2601 | 0.0267398 | 2601 | 110 | 105 | True |
| f1-s1703-t0-feedback | 2601 | 1412 | 0.000362411 | 1801 | 462 | 105 | True |
| f1-s1703-t1-feedback | 2601 | 1126 | 0.000193708 | 1725 | 270 | 105 | True |
| f1-s1703-t2-feedback | 2601 | 1221 | 0.000185553 | 1532 | 159 | 105 | True |
| f1-s1703-t3-feedback | 2601 | 2601 | 0.00842786 | 2601 | 1242 | 105 | True |
| f1-s1703-t4-feedback | 2601 | 2601 | 0.240963 | 2601 | 1781 | 105 | True |
| f1-s1703-t5-feedback | 2601 | 2589 | 0.00746927 | 2571 | 1259 | 105 | True |
| f1-s1703-t6-feedback | 2601 | 2601 | 0.021876 | 2601 | 1969 | 105 | True |
| f1-s1703-t7-feedback | 2601 | 2601 | 0.0177824 | 2601 | 1383 | 105 | True |
| f1-s1703-t8-feedback | 2601 | 2601 | 0.0212285 | 2601 | 521 | 105 | True |
| f1-s1703-t9-feedback | 2601 | 2601 | 0.0242749 | 2601 | 1803 | 105 | True |

## Paired development continuations

These simulated interventions isolate response sensitivity. They do not estimate the held-out scheduling effect. Each row follows both responses through day 182. Intervals resample patient clusters 2,000 times within fold after averaging weeks and both response levels for the control comparisons. Each fit has one training seed. A switch means the delivered minutes differed in at least one week after the intervention.

| Fit | History | People | Probes | Switches | High minus low gain (95% interval) | Updated minus frozen | Updated minus shuffled |
|---|---|---:|---:|---:|---|---|---|
| f0-s1701-t3-fork | validation warm | 29 | 87 | 57 | 0.056069 [-0.023274, 0.14452] | 0.22514 [0.06648, 0.38153] | -0.058792 [-0.20848, 0.074314] |
| f0-s1701-t3-fork | validation cold | 29 | 87 | 57 | -0.036776 [-0.11362, 0.033019] | 0.23828 [0.098905, 0.36917] | -0.081931 [-0.19756, 0.030487] |
| f0-s1701-t3-fork | training support | 808 | 2424 | 1550 | -0.013778 [-0.039986, 0.010685] | 0.28639 [0.25375, 0.32059] | -0.033741 [-0.071656, 0.0041257] |
| f0-s1701-t4-fork | validation warm | 29 | 87 | 47 | -0.010698 [-0.32522, 0.29919] | 1.169 [0.91305, 1.4223] | 0.038065 [-0.24244, 0.32315] |
| f0-s1701-t4-fork | validation cold | 29 | 87 | 54 | 0.097214 [-0.19108, 0.42115] | 0.87491 [0.69532, 1.0531] | 0.10185 [-0.13383, 0.35896] |
| f0-s1701-t4-fork | training support | 808 | 2424 | 1402 | -0.0073444 [-0.062915, 0.04462] | 1.0255 [0.97074, 1.079] | 0.17281 [0.12158, 0.22521] |
| f0-s1701-t5-fork | validation warm | 29 | 87 | 68 | 0.13681 [-0.095, 0.43048] | 0.36022 [0.14528, 0.59434] | -0.15039 [-0.35181, 0.045229] |
| f0-s1701-t5-fork | validation cold | 29 | 87 | 70 | 0.059777 [-0.23929, 0.37172] | 0.28886 [0.092167, 0.50337] | -0.1205 [-0.29968, 0.078713] |
| f0-s1701-t5-fork | training support | 808 | 2424 | 1892 | 0.091767 [0.041016, 0.14439] | 0.40948 [0.36387, 0.45626] | 0.0099325 [-0.031639, 0.051382] |
| f0-s1701-t6-fork | validation warm | 29 | 87 | 43 | 0.0028823 [-0.027359, 0.03178] | -0.17422 [-0.3031, -0.04308] | 0.050763 [-0.025188, 0.13385] |
| f0-s1701-t6-fork | validation cold | 29 | 87 | 47 | 0.017006 [-0.026696, 0.06729] | -0.14196 [-0.25673, -0.032679] | 0.0082746 [-0.05935, 0.067889] |
| f0-s1701-t6-fork | training support | 808 | 2424 | 1261 | -0.0098427 [-0.021973, 0.0019535] | -0.13605 [-0.16143, -0.11313] | 0.025989 [0.010751, 0.041591] |
| f0-s1701-t7-fork | validation warm | 29 | 87 | 62 | 0.044662 [-0.10545, 0.20432] | 0.31285 [0.19452, 0.43119] | -0.12009 [-0.36803, 0.098854] |
| f0-s1701-t7-fork | validation cold | 29 | 87 | 75 | 0.0029221 [-0.15248, 0.14464] | 0.29561 [0.16997, 0.40347] | -0.14337 [-0.3536, 0.048384] |
| f0-s1701-t7-fork | training support | 808 | 2424 | 1828 | -0.0073547 [-0.030351, 0.015939] | 0.31645 [0.29241, 0.34168] | -0.082024 [-0.11721, -0.04898] |
| f0-s1701-t8-fork | validation warm | 29 | 87 | 36 | 0.033027 [-0.0042498, 0.085693] | -0.03336 [-0.12823, 0.070707] | 0.030637 [-0.062086, 0.15078] |
| f0-s1701-t8-fork | validation cold | 29 | 87 | 42 | -0.0024753 [-0.027483, 0.021883] | 0.004453 [-0.060107, 0.064113] | 0.0198 [-0.043663, 0.077329] |
| f0-s1701-t8-fork | training support | 808 | 2424 | 1040 | -0.0033219 [-0.010154, 0.0032692] | -0.047879 [-0.066345, -0.03065] | -0.002348 [-0.019391, 0.014607] |
| f0-s1701-t9-fork | validation warm | 29 | 87 | 81 | -0.15661 [-0.36119, 0.037639] | -0.12985 [-0.4831, 0.18038] | 0.04366 [-0.17554, 0.27138] |
| f0-s1701-t9-fork | validation cold | 29 | 87 | 82 | -0.22477 [-0.48591, 0.049551] | -0.032669 [-0.2301, 0.18377] | 0.2151 [-0.012906, 0.46099] |
| f0-s1701-t9-fork | training support | 808 | 2424 | 2260 | 0.009111 [-0.038603, 0.057755] | -0.039511 [-0.09109, 0.011483] | 0.047122 [0.00048227, 0.091706] |
| f0-s1702-t3-fork | validation warm | 29 | 87 | 67 | 0.032666 [-0.073587, 0.16217] | 0.31929 [0.15285, 0.52397] | 0.056702 [-0.081542, 0.22049] |
| f0-s1702-t3-fork | validation cold | 29 | 87 | 57 | 0.042622 [-0.052105, 0.14145] | 0.31573 [0.14825, 0.52372] | 0.048948 [-0.1104, 0.25425] |
| f0-s1702-t3-fork | training support | 808 | 2424 | 1856 | 0.0025761 [-0.017891, 0.023867] | 0.30129 [0.27045, 0.33316] | 0.1095 [0.081026, 0.13818] |
| f0-s1702-t4-fork | validation warm | 29 | 87 | 12 | 0.0097373 [-0.0044766, 0.025191] | 0.1864 [0.13877, 0.23345] | 0.0078142 [-0.054005, 0.073244] |
| f0-s1702-t4-fork | validation cold | 29 | 87 | 22 | 0.0036231 [-0.028247, 0.032399] | 0.17412 [0.13374, 0.21471] | 0.061807 [-0.0041708, 0.12857] |
| f0-s1702-t4-fork | training support | 808 | 2424 | 300 | 0.0047243 [0.00097485, 0.0091386] | 0.20646 [0.19282, 0.22099] | 0.038677 [0.025113, 0.053329] |
| f0-s1702-t5-fork | validation warm | 29 | 87 | 74 | -0.038134 [-0.3778, 0.29647] | 0.38675 [0.17912, 0.6033] | 0.10069 [-0.070373, 0.26604] |
| f0-s1702-t5-fork | validation cold | 29 | 87 | 71 | 0.19073 [-0.10266, 0.54116] | 0.22166 [0.020971, 0.43619] | 0.049956 [-0.13113, 0.23089] |
| f0-s1702-t5-fork | training support | 808 | 2424 | 1885 | 0.033464 [-0.016539, 0.090128] | 0.43452 [0.38934, 0.4807] | 0.029771 [-0.010113, 0.0684] |
| f0-s1702-t6-fork | validation warm | 29 | 87 | 16 | 0.02071 [-0.0087252, 0.058861] | 0.13783 [0.015123, 0.28791] | 0.11806 [-0.00767, 0.26267] |
| f0-s1702-t6-fork | validation cold | 29 | 87 | 17 | -0.011568 [-0.038022, 0.0091332] | 0.058198 [-0.0053994, 0.12969] | 0.045528 [-0.021836, 0.10955] |
| f0-s1702-t6-fork | training support | 808 | 2424 | 448 | 0.0041294 [-0.0015076, 0.0098621] | 0.077711 [0.057991, 0.09809] | 0.06366 [0.041392, 0.086842] |
| f0-s1702-t7-fork | validation warm | 29 | 87 | 50 | 0.10872 [-0.016444, 0.24206] | -0.74937 [-1.0615, -0.46799] | -0.011861 [-0.17251, 0.15954] |
| f0-s1702-t7-fork | validation cold | 29 | 87 | 58 | 0.048707 [-0.069109, 0.1562] | -0.56941 [-0.82704, -0.34618] | -0.10601 [-0.22485, 0.007821] |
| f0-s1702-t7-fork | training support | 808 | 2424 | 1481 | 0.003283 [-0.028194, 0.035607] | -0.62524 [-0.67491, -0.57484] | -0.041838 [-0.072546, -0.009603] |
| f0-s1702-t9-fork | validation warm | 29 | 87 | 63 | 0.078446 [-0.026929, 0.18923] | -0.030662 [-0.20222, 0.11575] | 0.045236 [-0.1408, 0.22818] |
| f0-s1702-t9-fork | validation cold | 29 | 87 | 49 | 0.013968 [-0.034794, 0.059729] | -0.11282 [-0.28318, 0.033238] | 0.078863 [-0.022381, 0.17675] |
| f0-s1702-t9-fork | training support | 808 | 2424 | 1542 | -0.011935 [-0.033183, 0.010734] | -0.071013 [-0.10835, -0.03549] | 0.064339 [0.036141, 0.093426] |
| f1-s1701-t3-fork | validation warm | 29 | 87 | 15 | -0.00059326 [-0.0053448, 0.003878] | -0.073636 [-0.12095, -0.032368] | -0.034801 [-0.073381, -0.00035277] |
| f1-s1701-t3-fork | validation cold | 29 | 87 | 12 | 0.0061528 [-0.0049652, 0.018194] | -0.086247 [-0.12696, -0.048392] | -0.022288 [-0.068691, 0.021079] |
| f1-s1701-t3-fork | training support | 809 | 2427 | 432 | -0.0005066 [-0.0033566, 0.00229] | -0.084071 [-0.094934, -0.073857] | 0.013431 [0.00090234, 0.026193] |
| f1-s1701-t4-fork | validation warm | 29 | 87 | 57 | -0.0057272 [-0.061274, 0.049184] | -0.76819 [-0.91613, -0.63555] | 0.22983 [0.12812, 0.35911] |
| f1-s1701-t4-fork | validation cold | 29 | 87 | 54 | -0.02458 [-0.079659, 0.027359] | -0.87207 [-0.99367, -0.75617] | 0.25192 [0.15427, 0.3682] |
| f1-s1701-t4-fork | training support | 809 | 2427 | 1578 | 0.0081356 [-0.0028499, 0.019502] | -0.95007 [-0.9801, -0.92138] | 0.26354 [0.24382, 0.28554] |
| f1-s1701-t5-fork | validation warm | 29 | 87 | 68 | -0.028767 [-0.096017, 0.031651] | -0.055091 [-0.10568, -0.0066154] | -0.0015866 [-0.043852, 0.042667] |
| f1-s1701-t5-fork | validation cold | 29 | 87 | 66 | 0.034899 [-0.020604, 0.095751] | -0.034328 [-0.097188, 0.033285] | 0.014592 [-0.032183, 0.059894] |
| f1-s1701-t5-fork | training support | 809 | 2427 | 1886 | 0.0044489 [-0.008071, 0.01828] | -0.080833 [-0.095544, -0.067389] | -0.02445 [-0.036226, -0.013149] |
| f1-s1701-t6-fork | validation warm | 29 | 87 | 7 | 0.0047672 [0.00037487, 0.010743] | 0.084506 [0.053959, 0.11293] | 0.014987 [-0.0044687, 0.03428] |
| f1-s1701-t6-fork | validation cold | 29 | 87 | 5 | -0.0016442 [-0.0090058, 0.0044392] | 0.099886 [0.056683, 0.1455] | 0.022038 [-0.0037813, 0.044664] |
| f1-s1701-t6-fork | training support | 809 | 2427 | 164 | -0.00020267 [-0.0012417, 0.0008902] | 0.10589 [0.096833, 0.11546] | 0.015993 [0.0091672, 0.023125] |
| f1-s1701-t7-fork | validation warm | 29 | 87 | 78 | -0.032606 [-0.090821, 0.021791] | -0.069764 [-0.11601, -0.019769] | 0.11612 [0.058886, 0.17368] |
| f1-s1701-t7-fork | validation cold | 29 | 87 | 78 | -0.0058147 [-0.067666, 0.050165] | -0.13183 [-0.20643, -0.065367] | 0.091923 [0.027163, 0.1651] |
| f1-s1701-t7-fork | training support | 809 | 2427 | 2016 | -0.011247 [-0.023116, 0.00071234] | -0.073129 [-0.086156, -0.059724] | 0.10587 [0.09206, 0.12094] |
| f1-s1701-t9-fork | validation warm | 29 | 87 | 7 | 0.0024849 [-0.00024695, 0.0061306] | -0.0076113 [-0.029793, 0.016031] | 0.043037 [0.0065496, 0.084344] |
| f1-s1701-t9-fork | validation cold | 29 | 87 | 5 | 0.0016388 [-0.00025551, 0.0046202] | -0.016594 [-0.046309, 0.01311] | 0.04388 [0.012799, 0.076441] |
| f1-s1701-t9-fork | training support | 809 | 2427 | 209 | -0.00044585 [-0.0019598, 0.0010738] | 0.00032397 [-0.0061658, 0.0068308] | 0.02649 [0.019017, 0.034105] |
| f1-s1702-t3-fork | validation warm | 29 | 87 | 31 | 0.011344 [-0.0058637, 0.031378] | -0.032304 [-0.066529, 0.00066355] | -8.1072e-05 [-0.032404, 0.031471] |
| f1-s1702-t3-fork | validation cold | 29 | 87 | 37 | -0.011248 [-0.032579, 0.0079244] | -0.057021 [-0.090268, -0.026133] | -0.041693 [-0.076768, -0.0093788] |
| f1-s1702-t3-fork | training support | 809 | 2427 | 946 | 0.00094993 [-0.0028794, 0.0047164] | -0.049862 [-0.058037, -0.042251] | -0.0020062 [-0.010001, 0.0061164] |
| f1-s1702-t4-fork | validation warm | 29 | 87 | 18 | 0.0049721 [-0.016199, 0.025559] | -0.28728 [-0.35497, -0.21672] | -0.037243 [-0.079198, 0.0039108] |
| f1-s1702-t4-fork | validation cold | 29 | 87 | 16 | 0.014791 [-0.012864, 0.045716] | -0.33061 [-0.39864, -0.26296] | -0.044391 [-0.11511, 0.022298] |
| f1-s1702-t4-fork | training support | 809 | 2427 | 484 | -0.0015535 [-0.0058232, 0.003092] | -0.32536 [-0.34748, -0.30431] | -0.039341 [-0.056773, -0.022376] |
| f1-s1702-t5-fork | validation warm | 29 | 87 | 66 | 0.025185 [-0.037023, 0.090943] | -0.024681 [-0.073078, 0.021238] | 0.020453 [-0.020017, 0.06448] |
| f1-s1702-t5-fork | validation cold | 29 | 87 | 68 | -0.045173 [-0.115, 0.017804] | -0.043116 [-0.1038, 0.011485] | 0.035933 [-0.028704, 0.10203] |
| f1-s1702-t5-fork | training support | 809 | 2427 | 1867 | 0.0068194 [-0.0062255, 0.020332] | -0.074092 [-0.090174, -0.060081] | -0.018412 [-0.030488, -0.0067383] |
| f1-s1702-t6-fork | validation warm | 29 | 87 | 6 | 0.00062785 [-0.0004989, 0.0020484] | 0.037857 [0.013952, 0.062722] | 0.0016786 [-0.015554, 0.019923] |
| f1-s1702-t6-fork | validation cold | 29 | 87 | 3 | 0.00088346 [-0.0011853, 0.0040301] | 0.032772 [0.014004, 0.052496] | -0.0055693 [-0.021704, 0.012842] |
| f1-s1702-t6-fork | training support | 809 | 2427 | 93 | -0.00029082 [-0.00097346, 0.00034184] | 0.033253 [0.028316, 0.038428] | 0.0095004 [0.0044816, 0.014096] |
| f1-s1702-t7-fork | validation warm | 29 | 87 | 55 | -0.023318 [-0.055328, 0.0052746] | 0.42101 [0.33816, 0.50247] | -0.0098116 [-0.073581, 0.060892] |
| f1-s1702-t7-fork | validation cold | 29 | 87 | 49 | 0.013977 [-0.01104, 0.040908] | 0.48864 [0.42019, 0.56265] | -0.018342 [-0.058481, 0.025743] |
| f1-s1702-t7-fork | training support | 809 | 2427 | 1458 | -0.0066593 [-0.01441, 0.00061534] | 0.46474 [0.44611, 0.48405] | -0.018227 [-0.031493, -0.0043599] |
| f1-s1702-t9-fork | validation warm | 29 | 87 | 13 | -0.004127 [-0.013126, 0.0057361] | -0.0072275 [-0.027529, 0.011725] | 0.024434 [-0.0015888, 0.052745] |
| f1-s1702-t9-fork | validation cold | 29 | 87 | 6 | -0.00047677 [-0.0047092, 0.0026789] | 0.0072928 [-0.022307, 0.037561] | 0.038386 [0.0024331, 0.080138] |
| f1-s1702-t9-fork | training support | 809 | 2427 | 226 | 0.00028343 [-0.0016386, 0.0022071] | 0.011279 [0.0021343, 0.020425] | 0.024343 [0.014815, 0.034268] |
| f1-s1703-t3-fork | validation warm | 29 | 87 | 67 | 5.1965e-05 [-0.048414, 0.056002] | -0.56332 [-0.70387, -0.43111] | -0.10049 [-0.26234, 0.047559] |
| f1-s1703-t3-fork | validation cold | 29 | 87 | 70 | 0.0034419 [-0.068557, 0.0726] | -0.70491 [-0.86711, -0.5556] | -0.068605 [-0.25897, 0.11635] |
| f1-s1703-t3-fork | training support | 809 | 2427 | 1751 | -0.012014 [-0.020426, -0.0039691] | -0.49453 [-0.52893, -0.46449] | -0.097384 [-0.12469, -0.068886] |
| f1-s1703-t4-fork | validation warm | 29 | 87 | 73 | -0.021962 [-0.064439, 0.018795] | -0.34291 [-0.47854, -0.22046] | -0.12541 [-0.21814, -0.042727] |
| f1-s1703-t4-fork | validation cold | 29 | 87 | 69 | -0.057509 [-0.12312, -0.0015005] | -0.3692 [-0.46913, -0.27247] | -0.12288 [-0.22841, -0.028596] |
| f1-s1703-t4-fork | training support | 809 | 2427 | 2080 | -0.0032529 [-0.012839, 0.0055778] | -0.27806 [-0.31083, -0.24935] | -0.074068 [-0.096023, -0.052513] |
| f1-s1703-t5-fork | validation warm | 29 | 87 | 66 | -0.03317 [-0.082736, 0.016935] | -0.11701 [-0.18692, -0.050637] | -0.04191 [-0.09353, 0.012976] |
| f1-s1703-t5-fork | validation cold | 29 | 87 | 64 | -0.009147 [-0.098016, 0.064724] | -0.041563 [-0.10441, 0.019892] | 0.0039334 [-0.054096, 0.058343] |
| f1-s1703-t5-fork | training support | 809 | 2427 | 1864 | -0.0030385 [-0.01472, 0.0098922] | -0.079894 [-0.094289, -0.066275] | -0.024441 [-0.03589, -0.013635] |
| f1-s1703-t6-fork | validation warm | 29 | 87 | 70 | -0.040908 [-0.085633, 0.0023069] | -0.72351 [-0.84516, -0.60529] | -0.1472 [-0.20664, -0.08738] |
| f1-s1703-t6-fork | validation cold | 29 | 87 | 70 | -0.0099197 [-0.096378, 0.063736] | -0.83818 [-0.96902, -0.70934] | -0.14896 [-0.2268, -0.074352] |
| f1-s1703-t6-fork | training support | 809 | 2427 | 2072 | -0.0060588 [-0.016517, 0.004645] | -0.63682 [-0.66501, -0.60956] | -0.129 [-0.14696, -0.11122] |
| f1-s1703-t7-fork | validation warm | 29 | 87 | 59 | 0.015139 [-0.04786, 0.074843] | -0.27542 [-0.35657, -0.19329] | 0.0041873 [-0.079338, 0.086205] |
| f1-s1703-t7-fork | validation cold | 29 | 87 | 72 | 0.0031265 [-0.067939, 0.078825] | -0.35365 [-0.42365, -0.29241] | 0.030807 [-0.035878, 0.10328] |
| f1-s1703-t7-fork | training support | 809 | 2427 | 1762 | -0.0073887 [-0.016186, 0.0025678] | -0.2767 [-0.29138, -0.26228] | 0.047856 [0.031955, 0.064195] |
| f1-s1703-t9-fork | validation warm | 29 | 87 | 65 | -0.029608 [-0.095677, 0.02773] | -0.663 [-0.8038, -0.53316] | -0.039547 [-0.14245, 0.047753] |
| f1-s1703-t9-fork | validation cold | 29 | 87 | 64 | 0.0064053 [-0.045299, 0.060263] | -0.77143 [-0.91082, -0.63441] | -0.048693 [-0.14805, 0.039488] |
| f1-s1703-t9-fork | training support | 809 | 2427 | 1859 | -0.0023294 [-0.013685, 0.0095366] | -0.61016 [-0.64099, -0.58255] | -0.038246 [-0.055985, -0.020859] |

## Validation policies

Validation results are limited to training diagnostics. The primary posterior failure precludes a claim of calibrated P4C uncertainty.

| Fit | Batches | Decisions | Optimizer steps | Selected batch | Deterministic gain | Sampled gain | Random gain | Deterministic zero-week fraction | Modal template fraction | Provisional |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f0-s1701-free-ppo-credit | 120 | 368640 | 1440 | 104 | 2.32946 | 6.08755 | 2.2265 | 0 | 0.2577 | False |
| f0-s1701-free-ppo-fit | 108 | 331776 | 1296 | 92 | 1.3732 | 5.92819 | 2.2265 | 0 | 0.2446 | False |
| f0-s1701-free-ppo-prior | 172 | 528384 | 2064 | 156 | 6.39109 | 4.64151 | 2.2265 | 0 | 0.7963 | False |
| f0-s1701-free-rppo-credit | 178 | 546816 | 2136 | 162 | 4.53109 | 7.68373 | 2.2265 | 0 | 0.1018 | False |
| f0-s1701-free-rppo-fit | 134 | 411648 | 1608 | 118 | 2.18668 | 6.53105 | 2.2265 | 0 | 0.06198 | False |
| f0-s1701-free-rppo-prior | 142 | 436224 | 1704 | 126 | 6.96902 | 4.46081 | 2.2265 | 0 | 0.531 | False |
| f0-s1701-library-ppo-credit | 98 | 301056 | 1176 | 82 | 4.12656 | 4.26235 | 2.37374 | 0 | 1 | False |
| f0-s1701-library-ppo-fit | 98 | 301056 | 1176 | 82 | 4.12656 | 4.09994 | 2.37374 | 0 | 1 | False |
| f0-s1701-library-ppo-prior | 98 | 301056 | 1176 | 82 | 4.12656 | 4.09994 | 2.37374 | 0 | 1 | False |
| f0-s1701-library-rppo-credit | 176 | 540672 | 2112 | 160 | 4.72994 | 4.68423 | 2.37374 | 0 | 0.8658 | False |
| f0-s1701-library-rppo-fit | 98 | 301056 | 1176 | 82 | 4.12656 | 4.09018 | 2.37374 | 0 | 1 | False |
| f0-s1701-library-rppo-prior | 98 | 301056 | 1176 | 82 | 4.12656 | 4.09018 | 2.37374 | 0 | 1 | False |
| f0-s1701-matched-ppo-credit | 100 | 307200 | 1200 | 84 | 2.87852 | 5.98602 | 5.1169 | 0 | 0.2881 | False |
| f0-s1701-matched-ppo-fit | 276 | 847872 | 3312 | 260 | 9.0303 | 8.26272 | 5.1169 | 0 | 0.1552 | False |
| f0-s1701-matched-ppo-prior | 98 | 301056 | 1176 | 82 | 7.00962 | 5.9312 | 5.1169 | 0 | 0.3139 | False |
| f0-s1701-matched-rppo-credit | 106 | 325632 | 1272 | 90 | 2.95685 | 6.29224 | 5.1169 | 0 | 0.1887 | False |
| f0-s1701-matched-rppo-fit | 116 | 356352 | 1392 | 100 | 2.88099 | 6.32997 | 5.1169 | 0 | 0.1974 | False |
| f0-s1701-matched-rppo-prior | 106 | 325632 | 1272 | 90 | 6.88113 | 5.828 | 5.1169 | 0 | 0.5741 | False |
| f0-s1702-free-ppo-credit | 112 | 344064 | 1344 | 96 | 1.6501 | 5.99343 | 2.36713 | 0 | 0.2289 | False |
| f0-s1702-free-ppo-fit | 132 | 405504 | 1584 | 116 | 1.75994 | 6.54428 | 2.36713 | 0 | 0.1734 | False |
| f0-s1702-free-ppo-prior | 164 | 503808 | 1968 | 148 | 7.48626 | 4.27946 | 2.36713 | 0.0008375 | 0.6196 | False |
| f0-s1702-free-rppo-credit | 98 | 301056 | 1176 | 82 | 1.99037 | 6.25526 | 2.36713 | 0 | 0.1493 | False |
| f0-s1702-free-rppo-fit | 118 | 362496 | 1416 | 102 | 2.14531 | 6.43143 | 2.36713 | 0 | 0.09694 | False |
| f0-s1702-free-rppo-prior | 104 | 319488 | 1248 | 88 | 6.0049 | 3.37578 | 2.36713 | 0 | 0.3557 | False |
| f0-s1702-library-ppo-credit | 214 | 657408 | 2568 | 198 | 4.79795 | 4.6065 | 2.26039 | 0 | 0.8844 | False |
| f0-s1702-library-ppo-fit | 116 | 356352 | 1392 | 100 | 4.11474 | 4.08978 | 2.26039 | 0 | 0.9998 | False |
| f0-s1702-library-ppo-prior | 116 | 356352 | 1392 | 100 | 4.11474 | 4.08978 | 2.26039 | 0 | 0.9998 | False |
| f0-s1702-library-rppo-credit | 270 | 829440 | 3240 | 254 | 4.8079 | 4.70931 | 2.26039 | 0 | 0.6683 | False |
| f0-s1702-library-rppo-fit | 98 | 301056 | 1176 | 82 | 4.11469 | 4.09656 | 2.26039 | 0 | 1 | False |
| f0-s1702-library-rppo-prior | 98 | 301056 | 1176 | 82 | 4.11469 | 4.09656 | 2.26039 | 0 | 1 | False |
| f0-s1702-matched-ppo-credit | 164 | 503808 | 1968 | 148 | 2.87739 | 7.12332 | 5.54796 | 0 | 0.1405 | False |
| f0-s1702-matched-ppo-fit | 156 | 479232 | 1872 | 140 | 6.87126 | 7.25832 | 5.54796 | 0 | 0.1233 | False |
| f0-s1702-matched-ppo-prior | 100 | 307200 | 1200 | 84 | 6.11074 | 6.14381 | 5.54796 | 0 | 0.8562 | False |
| f0-s1702-matched-rppo-credit | 126 | 387072 | 1512 | 110 | 2.59568 | 6.69044 | 5.54796 | 0 | 0.1876 | False |
| f0-s1702-matched-rppo-fit | 138 | 423936 | 1656 | 122 | 4.28817 | 7.02005 | 5.54796 | 0 | 0.1725 | False |
| f0-s1702-matched-rppo-prior | 100 | 307200 | 1200 | 84 | 7.4963 | 6.47435 | 5.54796 | 0 | 0.3685 | False |
| f1-s1701-free-ppo-credit | 136 | 417792 | 1632 | 120 | 3.08079 | 0.229867 | -1.32409 | 0 | 0.121 | False |
| f1-s1701-free-ppo-fit | 160 | 491520 | 1920 | 144 | 1.09543 | 0.140011 | -1.32409 | 0 | 0.184 | False |
| f1-s1701-free-ppo-prior | 120 | 368640 | 1440 | 104 | -1.21207 | -1.31449 | -1.32409 | 0 | 0.4856 | False |
| f1-s1701-free-rppo-credit | 138 | 423936 | 1656 | 122 | 2.8356 | 0.230196 | -1.32409 | 0 | 0.03748 | False |
| f1-s1701-free-rppo-fit | 306 | 940032 | 3672 | 290 | 3.20124 | 0.830752 | -1.32409 | 0 | 0.02094 | False |
| f1-s1701-free-rppo-prior | 98 | 301056 | 1176 | 82 | -1.31221 | -1.31253 | -1.32409 | 0 | 0.7023 | False |
| f1-s1701-library-ppo-credit | 98 | 301056 | 1176 | 82 | 1.56769 | 1.33912 | 1.21721 | 0 | 1 | False |
| f1-s1701-library-ppo-fit | 100 | 307200 | 1200 | 84 | 1.56773 | 1.31312 | 1.21721 | 0 | 0.9998 | False |
| f1-s1701-library-ppo-prior | 100 | 307200 | 1200 | 84 | 1.56773 | 1.31312 | 1.21721 | 0 | 0.9998 | False |
| f1-s1701-library-rppo-credit | 98 | 301056 | 1176 | 82 | 1.56769 | 1.46356 | 1.21721 | 0 | 1 | False |
| f1-s1701-library-rppo-fit | 98 | 301056 | 1176 | 82 | 1.56769 | 1.29025 | 1.21721 | 0 | 1 | False |
| f1-s1701-library-rppo-prior | 98 | 301056 | 1176 | 82 | 1.56769 | 1.29025 | 1.21721 | 0 | 1 | False |
| f1-s1701-matched-ppo-credit | 152 | 466944 | 1824 | 136 | 2.10816 | 0.263316 | -1.19315 | 0 | 0.05842 | False |
| f1-s1701-matched-ppo-fit | 214 | 657408 | 2568 | 198 | 1.6619 | 0.328941 | -1.19315 | 0 | 0.06847 | False |
| f1-s1701-matched-ppo-prior | 112 | 344064 | 1344 | 96 | -1.03532 | -1.16667 | -1.19315 | 0 | 0.3231 | False |
| f1-s1701-matched-rppo-credit | 160 | 491520 | 1920 | 144 | 2.09434 | 0.291474 | -1.19315 | 0 | 0.02198 | False |
| f1-s1701-matched-rppo-fit | 322 | 989184 | 3864 | 306 | 2.69368 | 0.754256 | -1.19315 | 0 | 0.01131 | False |
| f1-s1701-matched-rppo-prior | 98 | 301056 | 1176 | 82 | -0.988787 | -1.15272 | -1.19315 | 0 | 0.532 | False |
| f1-s1702-free-ppo-credit | 156 | 479232 | 1872 | 140 | 2.70673 | 0.235826 | -1.31204 | 0 | 0.1723 | False |
| f1-s1702-free-ppo-fit | 162 | 497664 | 1944 | 146 | 2.32696 | 0.0606949 | -1.31204 | 0 | 0.1095 | False |
| f1-s1702-free-ppo-prior | 98 | 301056 | 1176 | 82 | -1.32072 | -1.30759 | -1.31204 | 0 | 0.943 | False |
| f1-s1702-free-rppo-credit | 162 | 497664 | 1944 | 146 | 2.61545 | 0.25391 | -1.31204 | 0 | 0.08941 | False |
| f1-s1702-free-rppo-fit | 208 | 638976 | 2496 | 192 | 3.02392 | 0.400003 | -1.31204 | 0 | 0.0335 | False |
| f1-s1702-free-rppo-prior | 98 | 301056 | 1176 | 82 | -1.22341 | -1.29501 | -1.31204 | 0 | 0.9014 | False |
| f1-s1702-library-ppo-credit | 98 | 301056 | 1176 | 82 | 1.62333 | 1.30197 | 1.11367 | 0 | 1 | False |
| f1-s1702-library-ppo-fit | 98 | 301056 | 1176 | 82 | 1.62319 | 1.1647 | 1.11367 | 0 | 0.9998 | False |
| f1-s1702-library-ppo-prior | 98 | 301056 | 1176 | 82 | 1.62319 | 1.1647 | 1.11367 | 0 | 0.9998 | False |
| f1-s1702-library-rppo-credit | 98 | 301056 | 1176 | 82 | 1.43659 | 1.39607 | 1.11367 | 0 | 1 | False |
| f1-s1702-library-rppo-fit | 120 | 368640 | 1440 | 104 | 1.62333 | 1.36768 | 1.11367 | 0 | 1 | False |
| f1-s1702-library-rppo-prior | 120 | 368640 | 1440 | 104 | 1.62333 | 1.36768 | 1.11367 | 0 | 1 | False |
| f1-s1702-matched-ppo-credit | 120 | 368640 | 1440 | 104 | 1.42448 | 0.0436033 | -1.17059 | 0 | 0.07559 | False |
| f1-s1702-matched-ppo-fit | 152 | 466944 | 1824 | 136 | 1.08114 | 0.0519275 | -1.17059 | 0 | 0.08689 | False |
| f1-s1702-matched-ppo-prior | 100 | 307200 | 1200 | 84 | -1.18565 | -1.17167 | -1.17059 | 0 | 0.1625 | False |
| f1-s1702-matched-rppo-credit | 166 | 509952 | 1992 | 150 | 1.98412 | 0.235804 | -1.17059 | 0 | 0.06679 | False |
| f1-s1702-matched-rppo-fit | 132 | 405504 | 1584 | 116 | 1.13483 | 0.0947473 | -1.17059 | 0 | 0.02973 | False |
| f1-s1702-matched-rppo-prior | 116 | 356352 | 1392 | 100 | -0.732029 | -1.14614 | -1.17059 | 0 | 0.376 | False |
| f1-s1703-free-ppo-credit | 190 | 583680 | 2280 | 174 | 3.07605 | 0.475578 | -1.32382 | 0 | 0.1332 | False |
| f1-s1703-free-ppo-fit | 170 | 522240 | 2040 | 154 | 2.89952 | 0.229765 | -1.32382 | 0 | 0.06595 | False |
| f1-s1703-free-ppo-prior | 98 | 301056 | 1176 | 82 | -1.32886 | -1.32033 | -1.32382 | 0 | 0.8201 | False |
| f1-s1703-free-rppo-credit | 162 | 497664 | 1944 | 146 | 2.78793 | 0.361143 | -1.32382 | 0 | 0.0335 | False |
| f1-s1703-free-rppo-fit | 216 | 663552 | 2592 | 200 | 3.23373 | 0.522164 | -1.32382 | 0 | 0.02052 | False |
| f1-s1703-free-rppo-prior | 162 | 497664 | 1944 | 146 | -1.18484 | -1.30913 | -1.32382 | 0 | 0.8281 | False |
| f1-s1703-library-ppo-credit | 98 | 301056 | 1176 | 82 | 1.31566 | 1.29297 | 1.18803 | 0 | 1 | False |
| f1-s1703-library-ppo-fit | 104 | 319488 | 1248 | 88 | 1.7224 | 1.25195 | 1.18803 | 0 | 1 | False |
| f1-s1703-library-ppo-prior | 104 | 319488 | 1248 | 88 | 1.7224 | 1.25195 | 1.18803 | 0 | 1 | False |
| f1-s1703-library-rppo-credit | 98 | 301056 | 1176 | 82 | 1.31566 | 1.31905 | 1.18803 | 0 | 1 | False |
| f1-s1703-library-rppo-fit | 110 | 337920 | 1320 | 94 | 1.32982 | 1.25221 | 1.18803 | 0 | 0.9294 | False |
| f1-s1703-library-rppo-prior | 110 | 337920 | 1320 | 94 | 1.32982 | 1.25221 | 1.18803 | 0 | 0.9294 | False |
| f1-s1703-matched-ppo-credit | 144 | 442368 | 1728 | 128 | 2.1022 | 0.306933 | -1.20322 | 0 | 0.07684 | False |
| f1-s1703-matched-ppo-fit | 208 | 638976 | 2496 | 192 | 2.61545 | 0.296777 | -1.20322 | 0 | 0.1443 | False |
| f1-s1703-matched-ppo-prior | 98 | 301056 | 1176 | 82 | -1.10649 | -1.17397 | -1.20322 | 0 | 0.8046 | False |
| f1-s1703-matched-rppo-credit | 150 | 460800 | 1800 | 134 | 2.08735 | 0.238771 | -1.20322 | 0 | 0.04188 | False |
| f1-s1703-matched-rppo-fit | 198 | 608256 | 2376 | 182 | 2.80087 | 0.445116 | -1.20322 | 0 | 0.04439 | False |
| f1-s1703-matched-rppo-prior | 98 | 301056 | 1176 | 82 | -0.854459 | -1.1674 | -1.20322 | 0 | 0.4278 | False |

## Optimization diagnostics

The statistics average all minibatch updates. The final column flags a modal weekly allocation above 95% or deterministic validation gain no higher than random. Separate prior and credit runs retain the original comparison.

| Fit | Prior | Credit | Parameters | Approximate KL | Entropy | Clip fraction | Value loss | Diagnostic needed |
|---|---|---|---:|---:|---:|---:|---:|---|
| f0-s1701-free-ppo-credit | duration | potential | 440245 | 0.018056 | 126.73 | 0.21887 | 5.1843 | False |
| f0-s1701-free-ppo-fit | duration | terminal | 440245 | 0.018215 | 128.52 | 0.21574 | 5.7427 | True |
| f0-s1701-free-ppo-prior | uniform | terminal | 440245 | 0.0052248 | 19.449 | 0.060648 | 3.3929 | False |
| f0-s1701-free-rppo-credit | duration | potential | 496117 | 0.023639 | 118.4 | 0.27084 | 5.5983 | False |
| f0-s1701-free-rppo-fit | duration | terminal | 496117 | 0.021813 | 123.87 | 0.25273 | 5.704 | True |
| f0-s1701-free-rppo-prior | uniform | terminal | 496117 | 0.0064854 | 20.161 | 0.073951 | 2.7714 | False |
| f0-s1701-library-ppo-credit | duration | potential | 20041 | 0.0012252 | 0.80435 | 0.01202 | 2.045 | True |
| f0-s1701-library-ppo-fit | duration | terminal | 20041 | 0.0009247 | 0.66696 | 0.0087337 | 2.1232 | True |
| f0-s1701-library-ppo-prior | uniform | terminal | 20041 | 0.0009247 | 0.66696 | 0.0087337 | 2.1232 | True |
| f0-s1701-library-rppo-credit | duration | potential | 75913 | 0.001925 | 0.75871 | 0.023668 | 2.0583 | False |
| f0-s1701-library-rppo-fit | duration | terminal | 75913 | 0.0011499 | 0.82908 | 0.01136 | 2.0717 | True |
| f0-s1701-library-rppo-prior | uniform | terminal | 75913 | 0.0011499 | 0.82908 | 0.01136 | 2.0717 | True |
| f0-s1701-matched-ppo-credit | duration | potential | 440245 | 0.017843 | 131.43 | 0.21767 | 4.9176 | True |
| f0-s1701-matched-ppo-fit | duration | terminal | 440245 | 0.019067 | 119.72 | 0.22551 | 6.9691 | False |
| f0-s1701-matched-ppo-prior | uniform | terminal | 440245 | 0.0083471 | 41.468 | 0.11001 | 6.2503 | False |
| f0-s1701-matched-rppo-credit | duration | potential | 496117 | 0.023554 | 128.58 | 0.27468 | 5.0641 | True |
| f0-s1701-matched-rppo-fit | duration | terminal | 496117 | 0.022808 | 129.54 | 0.26174 | 5.5908 | True |
| f0-s1701-matched-rppo-prior | uniform | terminal | 496117 | 0.010784 | 41.682 | 0.14413 | 6.2823 | False |
| f0-s1702-free-ppo-credit | duration | potential | 440245 | 0.018128 | 128.57 | 0.21944 | 5.237 | True |
| f0-s1702-free-ppo-fit | duration | terminal | 440245 | 0.020088 | 125.1 | 0.23205 | 6.2924 | True |
| f0-s1702-free-ppo-prior | uniform | terminal | 440245 | 0.0046635 | 18.529 | 0.053943 | 3.1998 | False |
| f0-s1702-free-rppo-credit | duration | potential | 496117 | 0.027078 | 126.83 | 0.28685 | 5.3323 | True |
| f0-s1702-free-rppo-fit | duration | terminal | 496117 | 0.022677 | 126.71 | 0.26046 | 6.0868 | True |
| f0-s1702-free-rppo-prior | uniform | terminal | 496117 | 0.0048881 | 17.061 | 0.051846 | 2.2683 | False |
| f0-s1702-library-ppo-credit | duration | potential | 20041 | 0.002931 | 0.73112 | 0.036527 | 2.3052 | False |
| f0-s1702-library-ppo-fit | duration | terminal | 20041 | 0.00086625 | 0.64429 | 0.0081941 | 2.1471 | True |
| f0-s1702-library-ppo-prior | uniform | terminal | 20041 | 0.00086625 | 0.64429 | 0.0081941 | 2.1471 | True |
| f0-s1702-library-rppo-credit | duration | potential | 75913 | 0.0027783 | 0.69136 | 0.030608 | 2.0673 | False |
| f0-s1702-library-rppo-fit | duration | terminal | 75913 | 0.0010702 | 0.73177 | 0.0092242 | 2.0585 | True |
| f0-s1702-library-rppo-prior | uniform | terminal | 75913 | 0.0010702 | 0.73177 | 0.0092242 | 2.0585 | True |
| f0-s1702-matched-ppo-credit | duration | potential | 440245 | 0.018507 | 127.86 | 0.22259 | 5.6616 | True |
| f0-s1702-matched-ppo-fit | duration | terminal | 440245 | 0.01953 | 125.37 | 0.22632 | 6.5756 | False |
| f0-s1702-matched-ppo-prior | uniform | terminal | 440245 | 0.008758 | 41.253 | 0.11716 | 5.8762 | False |
| f0-s1702-matched-rppo-credit | duration | potential | 496117 | 0.025335 | 128.15 | 0.28193 | 5.5159 | True |
| f0-s1702-matched-rppo-fit | duration | terminal | 496117 | 0.023774 | 128.01 | 0.26955 | 6.3036 | True |
| f0-s1702-matched-rppo-prior | uniform | terminal | 496117 | 0.011253 | 41.503 | 0.14934 | 6.2199 | False |
| f1-s1701-free-ppo-credit | duration | potential | 440245 | 0.0067648 | 135.29 | 0.092406 | 0.37489 | False |
| f1-s1701-free-ppo-fit | duration | terminal | 440245 | 0.0060568 | 134.95 | 0.08226 | 0.57818 | False |
| f1-s1701-free-ppo-prior | uniform | terminal | 440245 | 0.0015327 | 14.91 | 0.0096173 | 0.82052 | False |
| f1-s1701-free-rppo-credit | duration | potential | 496117 | 0.0075121 | 135.91 | 0.10197 | 0.31917 | False |
| f1-s1701-free-rppo-fit | duration | terminal | 496117 | 0.010151 | 131.83 | 0.14127 | 0.34695 | False |
| f1-s1701-free-rppo-prior | uniform | terminal | 496117 | 0.0027654 | 14.683 | 0.020036 | 0.27992 | False |
| f1-s1701-library-ppo-credit | duration | potential | 20041 | 0.00055974 | 1.8832 | 0.0022698 | 0.637 | True |
| f1-s1701-library-ppo-fit | duration | terminal | 20041 | 0.00035758 | 1.9768 | 2.2786e-05 | 0.66636 | True |
| f1-s1701-library-ppo-prior | uniform | terminal | 20041 | 0.00035758 | 1.9768 | 2.2786e-05 | 0.66636 | True |
| f1-s1701-library-rppo-credit | duration | potential | 75913 | 0.0005639 | 1.6418 | 0.0012567 | 0.55323 | True |
| f1-s1701-library-rppo-fit | duration | terminal | 75913 | 0.00049425 | 1.9147 | 0.00033216 | 0.61173 | True |
| f1-s1701-library-rppo-prior | uniform | terminal | 75913 | 0.00049425 | 1.9147 | 0.00033216 | 0.61173 | True |
| f1-s1701-matched-ppo-credit | duration | potential | 440245 | 0.0067986 | 135.79 | 0.092237 | 0.38752 | False |
| f1-s1701-matched-ppo-fit | duration | terminal | 440245 | 0.0066335 | 134.84 | 0.091522 | 0.57494 | False |
| f1-s1701-matched-ppo-prior | uniform | terminal | 440245 | 0.0033444 | 40.934 | 0.034225 | 0.70975 | False |
| f1-s1701-matched-rppo-credit | duration | potential | 496117 | 0.0078403 | 136.14 | 0.10623 | 0.32382 | False |
| f1-s1701-matched-rppo-fit | duration | terminal | 496117 | 0.0098678 | 132.05 | 0.13733 | 0.34729 | False |
| f1-s1701-matched-rppo-prior | uniform | terminal | 496117 | 0.0046676 | 40.579 | 0.054867 | 0.28559 | False |
| f1-s1702-free-ppo-credit | duration | potential | 440245 | 0.006694 | 135.45 | 0.091773 | 0.389 | False |
| f1-s1702-free-ppo-fit | duration | terminal | 440245 | 0.0068133 | 134.82 | 0.095971 | 0.57163 | False |
| f1-s1702-free-ppo-prior | uniform | terminal | 440245 | 0.0016508 | 14.895 | 0.0125 | 0.80823 | True |
| f1-s1702-free-rppo-credit | duration | potential | 496117 | 0.0079906 | 135.37 | 0.10991 | 0.33049 | False |
| f1-s1702-free-rppo-fit | duration | terminal | 496117 | 0.010184 | 133.76 | 0.14277 | 0.35405 | False |
| f1-s1702-free-rppo-prior | uniform | terminal | 496117 | 0.0026401 | 15.421 | 0.020631 | 0.25387 | False |
| f1-s1702-library-ppo-credit | duration | potential | 20041 | 0.00049601 | 1.815 | 0.00055029 | 0.62072 | True |
| f1-s1702-library-ppo-fit | duration | terminal | 20041 | 0.00022109 | 2.0364 | 7.7505e-05 | 0.63095 | True |
| f1-s1702-library-ppo-prior | uniform | terminal | 20041 | 0.00022109 | 2.0364 | 7.7505e-05 | 0.63095 | True |
| f1-s1702-library-rppo-credit | duration | potential | 75913 | 0.00056132 | 1.4402 | 0.0010397 | 0.53825 | True |
| f1-s1702-library-rppo-fit | duration | terminal | 75913 | 0.00054222 | 1.8051 | 0.0010136 | 0.57071 | True |
| f1-s1702-library-rppo-prior | uniform | terminal | 75913 | 0.00054222 | 1.8051 | 0.0010136 | 0.57071 | True |
| f1-s1702-matched-ppo-credit | duration | potential | 440245 | 0.006147 | 136.71 | 0.083473 | 0.37492 | False |
| f1-s1702-matched-ppo-fit | duration | terminal | 440245 | 0.0066577 | 135.89 | 0.09312 | 0.56744 | False |
| f1-s1702-matched-ppo-prior | uniform | terminal | 440245 | 0.0032975 | 40.72 | 0.033875 | 0.69755 | True |
| f1-s1702-matched-rppo-credit | duration | potential | 496117 | 0.007862 | 135.84 | 0.10842 | 0.33296 | False |
| f1-s1702-matched-rppo-fit | duration | terminal | 496117 | 0.0089629 | 135.33 | 0.12539 | 0.36606 | False |
| f1-s1702-matched-rppo-prior | uniform | terminal | 496117 | 0.0044921 | 39.776 | 0.051592 | 0.23996 | False |
| f1-s1703-free-ppo-credit | duration | potential | 440245 | 0.0073776 | 135.64 | 0.099862 | 0.41049 | False |
| f1-s1703-free-ppo-fit | duration | terminal | 440245 | 0.0065853 | 135.27 | 0.090957 | 0.56105 | False |
| f1-s1703-free-ppo-prior | uniform | terminal | 440245 | 0.001465 | 14.722 | 0.009986 | 0.81704 | True |
| f1-s1703-free-rppo-credit | duration | potential | 496117 | 0.0081164 | 135.98 | 0.11126 | 0.33157 | False |
| f1-s1703-free-rppo-fit | duration | terminal | 496117 | 0.010086 | 134.29 | 0.14075 | 0.34678 | False |
| f1-s1703-free-rppo-prior | uniform | terminal | 496117 | 0.0024956 | 14.192 | 0.01797 | 0.22219 | False |
| f1-s1703-library-ppo-credit | duration | potential | 20041 | 0.00053205 | 1.371 | 0.002633 | 0.61411 | True |
| f1-s1703-library-ppo-fit | duration | terminal | 20041 | 0.00028584 | 2.0065 | 6.7817e-05 | 0.63852 | True |
| f1-s1703-library-ppo-prior | uniform | terminal | 20041 | 0.00028584 | 2.0065 | 6.7817e-05 | 0.63852 | True |
| f1-s1703-library-rppo-credit | duration | potential | 75913 | 0.00057124 | 1.0147 | 0.0020018 | 0.52842 | True |
| f1-s1703-library-rppo-fit | duration | terminal | 75913 | 0.0013628 | 1.7981 | 0.0077553 | 0.57415 | False |
| f1-s1703-library-rppo-prior | uniform | terminal | 75913 | 0.0013628 | 1.7981 | 0.0077553 | 0.57415 | False |
| f1-s1703-matched-ppo-credit | duration | potential | 440245 | 0.0068158 | 136.81 | 0.091239 | 0.40193 | False |
| f1-s1703-matched-ppo-fit | duration | terminal | 440245 | 0.0069074 | 135.27 | 0.096643 | 0.55601 | False |
| f1-s1703-matched-ppo-prior | uniform | terminal | 440245 | 0.0033991 | 40.502 | 0.035187 | 0.69694 | False |
| f1-s1703-matched-rppo-credit | duration | potential | 496117 | 0.0076332 | 136.89 | 0.10407 | 0.32672 | False |
| f1-s1703-matched-rppo-fit | duration | terminal | 496117 | 0.0091854 | 135.1 | 0.12796 | 0.34157 | False |
| f1-s1703-matched-rppo-prior | uniform | terminal | 496117 | 0.0047513 | 39.616 | 0.056792 | 0.27999 | False |

## Validation spending

Minutes are per week. Quantiles give the 5th, 25th, 50th, 75th and 95th percentiles. The zero, stop and modal columns give fractions of weeks. The restricted library has no stop token. Task shares follow v3 score order.

| Fit | Decode | Mean | Quantiles | Unused | Zero | Stop | Modal | Templates | Task shares (%) |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| f0-s1701-free-ppo-credit | deterministic | 33.706 | 15 / 23 / 36 / 45 / 45 | 146.294 | 0 | 0 | 0.25775 | 57 | 3.0 / 18.0 / 6.9 / 7.5 / 13.1 / 0.0 / 19.0 / 14.4 / 6.3 / 11.8 |
| f0-s1701-free-ppo-credit | sampled | 171.654 | 112 / 180 / 180 / 180 / 180 | 8.346 | 0.0020938 | 0.086683 | 0.0020938 | 4766 | 10.3 / 10.7 / 10.2 / 10.6 / 10.4 / 10.6 / 9.6 / 9.3 / 9.2 / 9.3 |
| f0-s1701-free-ppo-credit | random | 58.511 | 41 / 58 / 60 / 60 / 60 | 121.489 | 0.017379 | 1 | 0.017379 | 3817 | 52.9 / 25.6 / 11.5 / 5.7 / 2.5 / 1.1 / 0.5 / 0.2 / 0.1 / 0.0 |
| f0-s1701-free-ppo-fit | deterministic | 19.035 | 9 / 14 / 17 / 24 / 30 | 160.965 | 0 | 0 | 0.24456 | 63 | 6.0 / 0.0 / 4.1 / 10.0 / 2.4 / 0.0 / 17.9 / 16.5 / 15.0 / 28.2 |
| f0-s1701-free-ppo-fit | sampled | 172.173 | 118 / 180 / 180 / 180 / 180 | 7.827 | 0.001675 | 0.081449 | 0.001675 | 4769 | 10.5 / 10.1 / 10.2 / 10.8 / 9.9 / 10.3 / 10.1 / 8.9 / 9.5 / 9.7 |
| f0-s1701-free-ppo-fit | random | 58.511 | 41 / 58 / 60 / 60 / 60 | 121.489 | 0.017379 | 1 | 0.017379 | 3817 | 52.9 / 25.6 / 11.5 / 5.7 / 2.5 / 1.1 / 0.5 / 0.2 / 0.1 / 0.0 |
| f0-s1701-free-ppo-prior | deterministic | 119.693 | 119 / 120 / 120 / 120 / 120 | 60.307 | 0 | 1 | 0.79627 | 10 | 46.6 / 30.1 / 11.0 / 0.1 / 0.8 / 9.9 / 1.4 / 0.0 / 0.2 / 0.0 |
| f0-s1701-free-ppo-prior | sampled | 103.553 | 58 / 92 / 118 / 120 / 120 | 76.447 | 0.00041876 | 0.99895 | 0.0020938 | 4683 | 37.7 / 27.2 / 16.9 / 7.1 / 4.2 / 4.4 / 1.4 / 0.5 / 0.4 / 0.1 |
| f0-s1701-free-ppo-prior | random | 58.511 | 41 / 58 / 60 / 60 / 60 | 121.489 | 0.017379 | 1 | 0.017379 | 3817 | 52.9 / 25.6 / 11.5 / 5.7 / 2.5 / 1.1 / 0.5 / 0.2 / 0.1 / 0.0 |
| f0-s1701-free-rppo-credit | deterministic | 52.964 | 34 / 44 / 56 / 62 / 65 | 127.036 | 0 | 0 | 0.10176 | 201 | 5.1 / 14.9 / 9.6 / 11.3 / 19.1 / 5.7 / 4.7 / 10.9 / 13.8 / 4.9 |
| f0-s1701-free-rppo-credit | sampled | 172.953 | 115 / 180 / 180 / 180 / 180 | 7.047 | 0.0010469 | 0.08794 | 0.0010469 | 4772 | 9.5 / 12.3 / 10.4 / 10.2 / 10.5 / 12.4 / 8.7 / 9.0 / 9.5 / 7.5 |
| f0-s1701-free-rppo-credit | random | 58.511 | 41 / 58 / 60 / 60 / 60 | 121.489 | 0.017379 | 1 | 0.017379 | 3817 | 52.9 / 25.6 / 11.5 / 5.7 / 2.5 / 1.1 / 0.5 / 0.2 / 0.1 / 0.0 |
| f0-s1701-free-rppo-fit | deterministic | 31.791 | 21 / 23 / 33 / 38 / 44 | 148.209 | 0 | 0 | 0.061977 | 324 | 3.1 / 8.3 / 9.0 / 7.9 / 6.9 / 0.0 / 22.0 / 14.5 / 4.8 / 23.5 |
| f0-s1701-free-rppo-fit | sampled | 173.080 | 129.8 / 180 / 180 / 180 / 180 | 6.920 | 0.0025126 | 0.078727 | 0.0025126 | 4763 | 9.7 / 11.7 / 9.9 / 10.0 / 10.3 / 11.1 / 10.5 / 9.3 / 8.8 / 8.7 |
| f0-s1701-free-rppo-fit | random | 58.511 | 41 / 58 / 60 / 60 / 60 | 121.489 | 0.017379 | 1 | 0.017379 | 3817 | 52.9 / 25.6 / 11.5 / 5.7 / 2.5 / 1.1 / 0.5 / 0.2 / 0.1 / 0.0 |
| f0-s1701-free-rppo-prior | deterministic | 117.710 | 116 / 116 / 116 / 120 / 120 | 62.290 | 0 | 1 | 0.53099 | 70 | 17.1 / 43.7 / 18.0 / 1.9 / 5.5 / 5.5 / 0.3 / 6.3 / 1.7 / 0.0 |
| f0-s1701-free-rppo-prior | sampled | 103.758 | 58 / 60 / 119 / 120 / 150.2 | 76.242 | 0.0012563 | 0.99016 | 0.0012563 | 4698 | 37.4 / 27.0 / 17.7 / 7.5 / 4.8 / 3.4 / 1.0 / 0.7 / 0.3 / 0.1 |
| f0-s1701-free-rppo-prior | random | 58.511 | 41 / 58 / 60 / 60 / 60 | 121.489 | 0.017379 | 1 | 0.017379 | 3817 | 52.9 / 25.6 / 11.5 / 5.7 / 2.5 / 1.1 / 0.5 / 0.2 / 0.1 / 0.0 |
| f0-s1701-library-ppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 3.3 / 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f0-s1701-library-ppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.8907 | 8 | 4.8 / 10.4 / 10.0 / 10.0 / 10.8 / 39.0 / 3.8 / 3.6 / 3.7 / 3.8 |
| f0-s1701-library-ppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f0-s1701-library-ppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 3.3 / 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f0-s1701-library-ppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.95896 | 8 | 3.9 / 10.1 / 10.0 / 10.1 / 10.3 / 41.7 / 3.5 / 3.4 / 3.5 / 3.5 |
| f0-s1701-library-ppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f0-s1701-library-ppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 3.3 / 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f0-s1701-library-ppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.95896 | 8 | 3.9 / 10.1 / 10.0 / 10.1 / 10.3 / 41.7 / 3.5 / 3.4 / 3.5 / 3.5 |
| f0-s1701-library-ppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f0-s1701-library-rppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.86579 | 2 | 4.2 / 10.0 / 10.0 / 10.0 / 14.5 / 38.0 / 3.3 / 3.3 / 3.3 / 3.3 |
| f0-s1701-library-rppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.77094 | 8 | 7.4 / 9.9 / 9.8 / 9.5 / 13.4 / 34.2 / 3.9 / 3.9 / 4.0 / 4.0 |
| f0-s1701-library-rppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f0-s1701-library-rppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 3.3 / 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f0-s1701-library-rppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.91059 | 8 | 5.0 / 10.1 / 10.0 / 9.9 / 10.5 / 39.8 / 3.7 / 3.6 / 3.7 / 3.7 |
| f0-s1701-library-rppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f0-s1701-library-rppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 3.3 / 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f0-s1701-library-rppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.91059 | 8 | 5.0 / 10.1 / 10.0 / 9.9 / 10.5 / 39.8 / 3.7 / 3.6 / 3.7 / 3.7 |
| f0-s1701-library-rppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f0-s1701-matched-ppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.28811 | 39 | 1.1 / 0.0 / 1.4 / 1.8 / 2.2 / 0.0 / 5.6 / 0.7 / 0.8 / 86.3 |
| f0-s1701-matched-ppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 10.3 / 9.9 / 10.2 / 10.0 / 10.3 / 10.9 / 9.7 / 9.8 / 9.5 / 9.4 |
| f0-s1701-matched-ppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 50.0 / 25.2 / 12.3 / 6.3 / 3.1 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f0-s1701-matched-ppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.15515 | 335 | 3.7 / 7.4 / 5.2 / 4.9 / 2.2 / 9.0 / 5.5 / 4.1 / 3.1 / 54.8 |
| f0-s1701-matched-ppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 9.8 / 12.6 / 11.5 / 10.3 / 10.2 / 13.3 / 8.4 / 9.1 / 8.0 / 7.0 |
| f0-s1701-matched-ppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 50.0 / 25.2 / 12.3 / 6.3 / 3.1 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f0-s1701-matched-ppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.31386 | 10 | 10.1 / 15.0 / 51.3 / 5.7 / 7.3 / 8.0 / 0.6 / 0.9 / 0.6 / 0.6 |
| f0-s1701-matched-ppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 44.4 / 25.8 / 14.4 / 7.2 / 4.1 / 2.4 / 0.8 / 0.5 / 0.2 / 0.1 |
| f0-s1701-matched-ppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 50.0 / 25.2 / 12.3 / 6.3 / 3.1 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f0-s1701-matched-rppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.18865 | 38 | 1.7 / 1.8 / 1.1 / 2.2 / 3.0 / 0.0 / 2.7 / 1.7 / 2.8 / 83.0 |
| f0-s1701-matched-rppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 10.4 / 10.7 / 10.3 / 10.3 / 10.5 / 10.4 / 9.3 / 9.2 / 9.3 / 9.5 |
| f0-s1701-matched-rppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 50.0 / 25.2 / 12.3 / 6.3 / 3.1 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f0-s1701-matched-rppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.19745 | 134 | 1.1 / 0.9 / 1.1 / 1.9 / 1.0 / 0.2 / 2.2 / 2.0 / 0.6 / 88.9 |
| f0-s1701-matched-rppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 10.2 / 11.1 / 10.1 / 10.6 / 10.3 / 10.8 / 9.5 / 9.3 / 8.7 / 9.4 |
| f0-s1701-matched-rppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 50.0 / 25.2 / 12.3 / 6.3 / 3.1 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f0-s1701-matched-rppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.57412 | 7 | 17.2 / 30.4 / 36.8 / 7.7 / 4.0 / 3.0 / 0.9 / 0.0 / 0.0 / 0.0 |
| f0-s1701-matched-rppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 42.2 / 27.1 / 14.5 / 7.8 / 3.9 / 2.7 / 0.9 / 0.5 / 0.2 / 0.1 |
| f0-s1701-matched-rppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 50.0 / 25.2 / 12.3 / 6.3 / 3.1 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f0-s1702-free-ppo-credit | deterministic | 26.552 | 19 / 22 / 27 / 30 / 34 | 153.448 | 0 | 0 | 0.22885 | 38 | 6.6 / 4.3 / 6.9 / 9.3 / 16.9 / 0.0 / 18.8 / 21.1 / 1.2 / 15.0 |
| f0-s1702-free-ppo-credit | sampled | 171.614 | 108 / 180 / 180 / 180 / 180 | 8.386 | 0.0031407 | 0.080402 | 0.0031407 | 4762 | 9.9 / 10.9 / 10.6 / 10.5 / 10.2 / 10.3 / 9.3 / 9.9 / 9.0 / 9.4 |
| f0-s1702-free-ppo-credit | random | 58.982 | 41 / 57 / 60 / 60 / 60 | 121.018 | 0.012772 | 0.99979 | 0.016332 | 3872 | 52.3 / 25.7 / 11.8 / 5.6 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f0-s1702-free-ppo-fit | deterministic | 20.648 | 9 / 18 / 21 / 24 / 30 | 159.352 | 0 | 0 | 0.17337 | 31 | 0.0 / 20.8 / 7.7 / 9.4 / 12.0 / 0.0 / 22.8 / 8.5 / 2.2 / 16.5 |
| f0-s1702-free-ppo-fit | sampled | 173.545 | 145 / 180 / 180 / 180 / 180 | 6.455 | 0.0010469 | 0.073702 | 0.0010469 | 4771 | 9.8 / 12.1 / 9.8 / 10.6 / 11.1 / 9.9 / 8.8 / 9.0 / 8.9 / 9.9 |
| f0-s1702-free-ppo-fit | random | 58.982 | 41 / 57 / 60 / 60 / 60 | 121.018 | 0.012772 | 0.99979 | 0.016332 | 3872 | 52.3 / 25.7 / 11.8 / 5.6 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f0-s1702-free-ppo-prior | deterministic | 124.891 | 111 / 119 / 119 / 119 / 174 | 55.109 | 0.00083752 | 1 | 0.61956 | 48 | 15.6 / 14.4 / 35.4 / 1.5 / 11.6 / 11.1 / 3.2 / 4.7 / 2.2 / 0.2 |
| f0-s1702-free-ppo-prior | sampled | 92.794 | 57 / 60 / 113 / 119 / 120 | 87.206 | 0.00041876 | 0.99707 | 0.0020938 | 4657 | 33.3 / 28.4 / 19.2 / 6.3 / 6.1 / 4.1 / 1.3 / 0.8 / 0.4 / 0.2 |
| f0-s1702-free-ppo-prior | random | 58.982 | 41 / 57 / 60 / 60 / 60 | 121.018 | 0.012772 | 0.99979 | 0.016332 | 3872 | 52.3 / 25.7 / 11.8 / 5.6 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f0-s1702-free-rppo-credit | deterministic | 24.145 | 19 / 21 / 25 / 28 / 29 | 155.855 | 0 | 0 | 0.14929 | 40 | 8.3 / 17.5 / 0.0 / 6.3 / 12.1 / 0.0 / 23.9 / 11.0 / 0.0 / 21.0 |
| f0-s1702-free-rppo-credit | sampled | 173.045 | 136 / 180 / 180 / 180 / 180 | 6.955 | 0.001675 | 0.074749 | 0.001675 | 4769 | 10.0 / 10.8 / 11.6 / 10.6 / 9.6 / 10.1 / 9.7 / 9.5 / 9.3 / 8.9 |
| f0-s1702-free-rppo-credit | random | 58.982 | 41 / 57 / 60 / 60 / 60 | 121.018 | 0.012772 | 0.99979 | 0.016332 | 3872 | 52.3 / 25.7 / 11.8 / 5.6 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f0-s1702-free-rppo-fit | deterministic | 23.763 | 14 / 19 / 25 / 27 / 32 | 156.237 | 0 | 0 | 0.096943 | 109 | 8.9 / 17.5 / 7.6 / 12.3 / 4.8 / 0.0 / 16.3 / 13.7 / 6.4 / 12.6 |
| f0-s1702-free-rppo-fit | sampled | 173.372 | 134 / 180 / 180 / 180 / 180 | 6.628 | 0.00083752 | 0.073074 | 0.00083752 | 4772 | 10.3 / 11.2 / 10.8 / 10.5 / 10.2 / 9.9 / 9.4 / 10.0 / 8.3 / 9.3 |
| f0-s1702-free-rppo-fit | random | 58.982 | 41 / 57 / 60 / 60 / 60 | 121.018 | 0.012772 | 0.99979 | 0.016332 | 3872 | 52.3 / 25.7 / 11.8 / 5.6 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f0-s1702-free-rppo-prior | deterministic | 142.953 | 119 / 120 / 120 / 178 / 180 | 37.047 | 0 | 0.75712 | 0.35574 | 55 | 40.3 / 22.0 / 14.2 / 10.5 / 5.6 / 5.6 / 0.8 / 1.0 / 0.0 / 0.0 |
| f0-s1702-free-rppo-prior | sampled | 72.943 | 52 / 59 / 60 / 60 / 120 | 107.057 | 0.0027219 | 0.99372 | 0.0050251 | 4459 | 36.9 / 29.9 / 15.8 / 7.9 / 5.1 / 2.5 / 1.0 / 0.5 / 0.2 / 0.1 |
| f0-s1702-free-rppo-prior | random | 58.982 | 41 / 57 / 60 / 60 / 60 | 121.018 | 0.012772 | 0.99979 | 0.016332 | 3872 | 52.3 / 25.7 / 11.8 / 5.6 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f0-s1702-library-ppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.88442 | 2 | 8.0 / 9.2 / 9.2 / 9.2 / 9.2 / 38.7 / 4.1 / 4.1 / 4.1 / 4.1 |
| f0-s1702-library-ppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.76214 | 8 | 8.6 / 9.9 / 9.3 / 9.3 / 12.1 / 33.9 / 4.2 / 4.2 / 4.2 / 4.3 |
| f0-s1702-library-ppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12898 | 8 | 12.6 / 12.6 / 12.2 / 11.5 / 10.9 / 10.0 / 9.9 / 5.9 / 6.7 / 7.5 |
| f0-s1702-library-ppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.99979 | 2 | 3.3 / 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f0-s1702-library-ppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.97822 | 8 | 3.7 / 10.1 / 10.0 / 10.0 / 10.0 / 42.5 / 3.4 / 3.4 / 3.4 / 3.4 |
| f0-s1702-library-ppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12898 | 8 | 12.6 / 12.6 / 12.2 / 11.5 / 10.9 / 10.0 / 9.9 / 5.9 / 6.7 / 7.5 |
| f0-s1702-library-ppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.99979 | 2 | 3.3 / 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f0-s1702-library-ppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.97822 | 8 | 3.7 / 10.1 / 10.0 / 10.0 / 10.0 / 42.5 / 3.4 / 3.4 / 3.4 / 3.4 |
| f0-s1702-library-ppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12898 | 8 | 12.6 / 12.6 / 12.2 / 11.5 / 10.9 / 10.0 / 9.9 / 5.9 / 6.7 / 7.5 |
| f0-s1702-library-rppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.66834 | 2 | 16.6 / 7.8 / 7.8 / 7.8 / 7.8 / 30.1 / 5.5 / 5.5 / 5.5 / 5.5 |
| f0-s1702-library-rppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.62751 | 8 | 12.3 / 12.2 / 8.2 / 8.1 / 9.9 / 28.5 / 4.7 / 5.4 / 5.4 / 5.4 |
| f0-s1702-library-rppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12898 | 8 | 12.6 / 12.6 / 12.2 / 11.5 / 10.9 / 10.0 / 9.9 / 5.9 / 6.7 / 7.5 |
| f0-s1702-library-rppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 3.3 / 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f0-s1702-library-rppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.95331 | 8 | 4.3 / 10.1 / 9.9 / 9.9 / 10.0 / 41.5 / 3.6 / 3.5 / 3.6 / 3.6 |
| f0-s1702-library-rppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12898 | 8 | 12.6 / 12.6 / 12.2 / 11.5 / 10.9 / 10.0 / 9.9 / 5.9 / 6.7 / 7.5 |
| f0-s1702-library-rppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 3.3 / 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f0-s1702-library-rppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.95331 | 8 | 4.3 / 10.1 / 9.9 / 9.9 / 10.0 / 41.5 / 3.6 / 3.5 / 3.6 / 3.6 |
| f0-s1702-library-rppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12898 | 8 | 12.6 / 12.6 / 12.2 / 11.5 / 10.9 / 10.0 / 9.9 / 5.9 / 6.7 / 7.5 |
| f0-s1702-matched-ppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.14049 | 164 | 2.1 / 0.4 / 1.9 / 4.6 / 2.8 / 0.0 / 1.7 / 1.2 / 1.1 / 84.1 |
| f0-s1702-matched-ppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 10.5 / 11.1 / 10.9 / 10.9 / 10.2 / 10.8 / 8.0 / 9.6 / 8.9 / 9.0 |
| f0-s1702-matched-ppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.9 / 25.0 / 12.5 / 6.3 / 3.2 / 1.7 / 0.8 / 0.4 / 0.2 / 0.1 |
| f0-s1702-matched-ppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12332 | 80 | 2.1 / 3.5 / 2.7 / 4.8 / 4.7 / 4.7 / 2.7 / 4.2 / 2.4 / 68.2 |
| f0-s1702-matched-ppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 10.6 / 12.1 / 9.8 / 10.6 / 11.1 / 9.3 / 8.6 / 9.0 / 9.1 / 9.7 |
| f0-s1702-matched-ppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.9 / 25.0 / 12.5 / 6.3 / 3.2 / 1.7 / 0.8 / 0.4 / 0.2 / 0.1 |
| f0-s1702-matched-ppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.85616 | 7 | 37.8 / 25.3 / 23.8 / 5.5 / 6.7 / 0.8 / 0.1 / 0.0 / 0.0 / 0.0 |
| f0-s1702-matched-ppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 44.0 / 25.7 / 14.6 / 7.5 / 3.8 / 2.6 / 0.9 / 0.5 / 0.3 / 0.1 |
| f0-s1702-matched-ppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.9 / 25.0 / 12.5 / 6.3 / 3.2 / 1.7 / 0.8 / 0.4 / 0.2 / 0.1 |
| f0-s1702-matched-rppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.1876 | 48 | 0.6 / 0.0 / 2.6 / 0.9 / 1.8 / 0.5 / 2.5 / 1.5 / 0.0 / 89.4 |
| f0-s1702-matched-rppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 10.0 / 10.6 / 11.1 / 11.5 / 10.4 / 10.2 / 9.6 / 8.5 / 9.0 / 9.0 |
| f0-s1702-matched-rppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.9 / 25.0 / 12.5 / 6.3 / 3.2 / 1.7 / 0.8 / 0.4 / 0.2 / 0.1 |
| f0-s1702-matched-rppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.17253 | 137 | 1.5 / 2.6 / 1.0 / 1.9 / 2.7 / 0.7 / 2.5 / 1.1 / 1.1 / 85.0 |
| f0-s1702-matched-rppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 10.0 / 11.1 / 10.6 / 10.6 / 10.5 / 10.0 / 9.1 / 9.6 / 8.9 / 9.8 |
| f0-s1702-matched-rppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.9 / 25.0 / 12.5 / 6.3 / 3.2 / 1.7 / 0.8 / 0.4 / 0.2 / 0.1 |
| f0-s1702-matched-rppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.36851 | 10 | 28.4 / 12.6 / 6.1 / 36.2 / 12.7 / 3.8 / 0.1 / 0.0 / 0.1 / 0.0 |
| f0-s1702-matched-rppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 41.3 / 25.6 / 15.1 / 8.9 / 4.4 / 2.8 / 1.0 / 0.5 / 0.3 / 0.1 |
| f0-s1702-matched-rppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.9 / 25.0 / 12.5 / 6.3 / 3.2 / 1.7 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1701-free-ppo-credit | deterministic | 66.986 | 49 / 62 / 70 / 72 / 79 | 113.014 | 0 | 0 | 0.12102 | 358 | 10.5 / 17.9 / 13.9 / 6.3 / 18.4 / 7.8 / 9.9 / 4.4 / 4.4 / 6.4 |
| f1-s1701-free-ppo-credit | sampled | 174.529 | 151 / 176 / 180 / 180 / 180 | 5.471 | 0.00020938 | 0.023032 | 0.00020938 | 4776 | 10.5 / 11.5 / 10.5 / 10.1 / 10.7 / 10.0 / 9.3 / 8.9 / 9.1 / 9.3 |
| f1-s1701-free-ppo-credit | random | 58.511 | 41 / 58 / 60 / 60 / 60 | 121.489 | 0.017379 | 1 | 0.017379 | 3817 | 52.9 / 25.6 / 11.5 / 5.7 / 2.5 / 1.1 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1701-free-ppo-fit | deterministic | 57.070 | 55 / 55 / 57 / 58 / 61 | 122.930 | 0 | 0 | 0.18405 | 277 | 10.3 / 14.5 / 15.3 / 8.4 / 13.1 / 1.8 / 6.0 / 3.5 / 14.3 / 12.9 |
| f1-s1701-free-ppo-fit | sampled | 174.484 | 151.8 / 176 / 180 / 180 / 180 | 5.516 | 0.00020938 | 0.022613 | 0.00020938 | 4776 | 10.5 / 10.4 / 10.6 / 9.6 / 10.9 / 10.1 / 9.6 / 9.2 / 9.8 / 9.2 |
| f1-s1701-free-ppo-fit | random | 58.511 | 41 / 58 / 60 / 60 / 60 | 121.489 | 0.017379 | 1 | 0.017379 | 3817 | 52.9 / 25.6 / 11.5 / 5.7 / 2.5 / 1.1 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1701-free-ppo-prior | deterministic | 84.597 | 60 / 60 / 60 / 120 / 120 | 95.403 | 0 | 1 | 0.48555 | 9 | 51.5 / 16.6 / 15.6 / 8.0 / 5.8 / 1.9 / 0.0 / 0.0 / 0.5 / 0.0 |
| f1-s1701-free-ppo-prior | sampled | 62.139 | 39 / 58 / 60 / 60 / 119 | 117.861 | 0.01675 | 0.99874 | 0.01675 | 3856 | 53.2 / 24.3 / 12.0 / 5.7 / 2.5 / 1.3 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1701-free-ppo-prior | random | 58.511 | 41 / 58 / 60 / 60 / 60 | 121.489 | 0.017379 | 1 | 0.017379 | 3817 | 52.9 / 25.6 / 11.5 / 5.7 / 2.5 / 1.1 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1701-free-rppo-credit | deterministic | 65.224 | 46 / 61 / 67 / 71 / 77 | 114.776 | 0 | 0 | 0.037479 | 1166 | 9.3 / 18.2 / 13.6 / 8.5 / 17.0 / 5.4 / 11.9 / 3.1 / 6.5 / 6.5 |
| f1-s1701-free-rppo-credit | sampled | 173.296 | 148 / 173 / 180 / 180 / 180 | 6.704 | 0.00020938 | 0.021985 | 0.00020938 | 4776 | 10.4 / 11.1 / 10.5 / 10.2 / 10.7 / 10.4 / 9.5 / 8.7 / 9.1 / 9.2 |
| f1-s1701-free-rppo-credit | random | 58.511 | 41 / 58 / 60 / 60 / 60 | 121.489 | 0.017379 | 1 | 0.017379 | 3817 | 52.9 / 25.6 / 11.5 / 5.7 / 2.5 / 1.1 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1701-free-rppo-fit | deterministic | 89.670 | 80 / 88 / 91 / 94 / 98 | 90.330 | 0 | 0 | 0.020938 | 1273 | 9.7 / 13.4 / 8.7 / 8.4 / 13.9 / 14.6 / 6.9 / 2.8 / 11.1 / 10.5 |
| f1-s1701-free-rppo-fit | sampled | 173.212 | 149 / 170 / 180 / 180 / 180 | 6.788 | 0.00020938 | 0.014238 | 0.00020938 | 4776 | 10.2 / 10.7 / 10.3 / 9.5 / 11.8 / 11.2 / 8.8 / 8.6 / 9.5 / 9.4 |
| f1-s1701-free-rppo-fit | random | 58.511 | 41 / 58 / 60 / 60 / 60 | 121.489 | 0.017379 | 1 | 0.017379 | 3817 | 52.9 / 25.6 / 11.5 / 5.7 / 2.5 / 1.1 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1701-free-rppo-prior | deterministic | 56.261 | 55 / 55 / 55 / 57 / 59 | 123.739 | 0 | 1 | 0.70226 | 13 | 23.6 / 30.3 / 8.5 / 35.3 / 1.8 / 0.4 / 0.0 / 0.0 / 0.0 / 0.0 |
| f1-s1701-free-rppo-prior | sampled | 60.364 | 40 / 58 / 60 / 60 / 116 | 119.636 | 0.0090033 | 0.99916 | 0.01005 | 3824 | 48.6 / 27.7 / 12.5 / 5.8 / 2.8 / 1.6 / 0.5 / 0.2 / 0.1 / 0.1 |
| f1-s1701-free-rppo-prior | random | 58.511 | 41 / 58 / 60 / 60 / 60 | 121.489 | 0.017379 | 1 | 0.017379 | 3817 | 52.9 / 25.6 / 11.5 / 5.7 / 2.5 / 1.1 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1701-library-ppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f1-s1701-library-ppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.51131 | 8 | 11.5 / 12.6 / 10.8 / 10.6 / 25.1 / 6.4 / 7.2 / 4.9 / 5.3 / 5.8 |
| f1-s1701-library-ppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f1-s1701-library-ppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.99979 | 2 | 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f1-s1701-library-ppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.34066 | 8 | 10.7 / 14.1 / 10.7 / 12.3 / 18.8 / 7.5 / 7.8 / 5.5 / 5.9 / 6.7 |
| f1-s1701-library-ppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f1-s1701-library-ppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.99979 | 2 | 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f1-s1701-library-ppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.34066 | 8 | 10.7 / 14.1 / 10.7 / 12.3 / 18.8 / 7.5 / 7.8 / 5.5 / 5.9 / 6.7 |
| f1-s1701-library-ppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f1-s1701-library-rppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f1-s1701-library-rppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.81889 | 8 | 10.3 / 10.8 / 10.6 / 9.9 / 36.7 / 4.5 / 5.0 / 3.9 / 4.1 / 4.2 |
| f1-s1701-library-rppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f1-s1701-library-rppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f1-s1701-library-rppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.33857 | 8 | 10.0 / 13.4 / 11.5 / 11.4 / 19.1 / 7.5 / 8.4 / 5.6 / 6.2 / 6.8 |
| f1-s1701-library-rppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f1-s1701-library-rppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f1-s1701-library-rppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.33857 | 8 | 10.0 / 13.4 / 11.5 / 11.4 / 19.1 / 7.5 / 8.4 / 5.6 / 6.2 / 6.8 |
| f1-s1701-library-rppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12856 | 8 | 12.6 / 12.5 / 12.6 / 11.8 / 10.6 / 9.9 / 10.0 / 5.9 / 6.7 / 7.6 |
| f1-s1701-matched-ppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.058417 | 542 | 4.0 / 5.8 / 5.4 / 3.0 / 7.1 / 2.4 / 4.1 / 1.9 / 3.5 / 62.9 |
| f1-s1701-matched-ppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 9.9 / 11.1 / 10.0 / 10.3 / 11.1 / 10.0 / 9.0 / 8.4 / 9.0 / 11.3 |
| f1-s1701-matched-ppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 50.0 / 25.2 / 12.3 / 6.3 / 3.1 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1701-matched-ppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.068467 | 415 | 4.4 / 6.5 / 6.1 / 4.6 / 6.5 / 1.5 / 2.5 / 0.6 / 3.3 / 64.1 |
| f1-s1701-matched-ppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 10.8 / 10.9 / 10.3 / 9.3 / 10.5 / 10.2 / 9.1 / 8.4 / 9.1 / 11.3 |
| f1-s1701-matched-ppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 50.0 / 25.2 / 12.3 / 6.3 / 3.1 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1701-matched-ppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.32307 | 22 | 33.7 / 17.6 / 24.5 / 7.8 / 8.1 / 3.7 / 1.5 / 2.2 / 0.3 / 0.5 |
| f1-s1701-matched-ppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 48.8 / 25.1 / 13.0 / 6.5 / 3.3 / 1.8 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1701-matched-ppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 50.0 / 25.2 / 12.3 / 6.3 / 3.1 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1701-matched-rppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.021985 | 1920 | 3.9 / 6.7 / 5.6 / 4.2 / 6.4 / 2.8 / 3.0 / 1.7 / 4.3 / 61.4 |
| f1-s1701-matched-rppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 10.0 / 11.1 / 10.3 / 10.1 / 10.6 / 9.9 / 9.2 / 8.5 / 8.9 / 11.4 |
| f1-s1701-matched-rppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 50.0 / 25.2 / 12.3 / 6.3 / 3.1 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1701-matched-rppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.011307 | 1622 | 5.6 / 6.6 / 5.8 / 4.0 / 6.3 / 7.2 / 4.5 / 1.8 / 5.1 / 53.1 |
| f1-s1701-matched-rppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 10.1 / 10.2 / 10.2 / 9.2 / 10.9 / 10.6 / 8.7 / 8.7 / 9.2 / 12.1 |
| f1-s1701-matched-rppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 50.0 / 25.2 / 12.3 / 6.3 / 3.1 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1701-matched-rppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.53204 | 30 | 66.0 / 17.3 / 12.1 / 1.9 / 1.4 / 0.9 / 0.0 / 0.0 / 0.0 / 0.3 |
| f1-s1701-matched-rppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.4 / 25.3 / 12.8 / 6.2 / 3.3 / 1.7 / 0.7 / 0.4 / 0.2 / 0.1 |
| f1-s1701-matched-rppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 50.0 / 25.2 / 12.3 / 6.3 / 3.1 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1702-free-ppo-credit | deterministic | 54.920 | 49 / 53 / 55 / 57 / 59 | 125.080 | 0 | 0 | 0.17232 | 232 | 5.5 / 12.7 / 18.2 / 12.4 / 12.7 / 15.4 / 1.9 / 6.3 / 7.3 / 7.4 |
| f1-s1702-free-ppo-credit | sampled | 172.921 | 148 / 172 / 180 / 180 / 180 | 7.079 | 0.00020938 | 0.019054 | 0.00020938 | 4776 | 10.0 / 11.2 / 9.9 / 10.5 / 10.4 / 10.9 / 8.9 / 9.4 / 9.2 / 9.5 |
| f1-s1702-free-ppo-credit | random | 58.982 | 41 / 57 / 60 / 60 / 60 | 121.018 | 0.012772 | 0.99979 | 0.016332 | 3872 | 52.3 / 25.7 / 11.8 / 5.6 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1702-free-ppo-fit | deterministic | 51.746 | 42 / 47 / 52 / 56 / 61 | 128.254 | 0 | 0 | 0.10951 | 244 | 6.5 / 19.8 / 17.8 / 12.5 / 11.8 / 7.9 / 3.2 / 3.4 / 5.4 / 11.6 |
| f1-s1702-free-ppo-fit | sampled | 173.617 | 149 / 174 / 180 / 180 / 180 | 6.383 | 0.00041876 | 0.024916 | 0.00041876 | 4775 | 10.2 / 11.2 / 10.9 / 10.6 / 10.4 / 10.5 / 9.2 / 9.0 / 9.3 / 8.8 |
| f1-s1702-free-ppo-fit | random | 58.982 | 41 / 57 / 60 / 60 / 60 | 121.018 | 0.012772 | 0.99979 | 0.016332 | 3872 | 52.3 / 25.7 / 11.8 / 5.6 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1702-free-ppo-prior | deterministic | 60.181 | 59 / 60 / 60 / 60 / 60 | 119.819 | 0 | 1 | 0.94305 | 13 | 40.1 / 56.5 / 3.3 / 0.1 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| f1-s1702-free-ppo-prior | sampled | 63.392 | 39.75 / 58 / 60 / 60 / 120 | 116.608 | 0.012772 | 0.99728 | 0.012772 | 3825 | 51.7 / 26.7 / 11.5 / 5.5 / 2.6 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1702-free-ppo-prior | random | 58.982 | 41 / 57 / 60 / 60 / 60 | 121.018 | 0.012772 | 0.99979 | 0.016332 | 3872 | 52.3 / 25.7 / 11.8 / 5.6 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1702-free-rppo-credit | deterministic | 55.161 | 47 / 53 / 55 / 57 / 62 | 124.839 | 0 | 0 | 0.089405 | 523 | 2.7 / 13.0 / 15.1 / 13.5 / 12.2 / 18.0 / 0.4 / 7.8 / 8.5 / 8.7 |
| f1-s1702-free-rppo-credit | sampled | 173.088 | 148 / 172 / 180 / 180 / 180 | 6.912 | 0.00020938 | 0.018007 | 0.00020938 | 4776 | 9.9 / 11.0 / 9.9 / 10.7 / 10.4 / 11.0 / 9.1 / 8.9 / 9.8 / 9.4 |
| f1-s1702-free-rppo-credit | random | 58.982 | 41 / 57 / 60 / 60 / 60 | 121.018 | 0.012772 | 0.99979 | 0.016332 | 3872 | 52.3 / 25.7 / 11.8 / 5.6 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1702-free-rppo-fit | deterministic | 69.014 | 52 / 65 / 71 / 75 / 79 | 110.986 | 0 | 0 | 0.033501 | 1047 | 10.5 / 15.6 / 13.2 / 12.3 / 14.6 / 12.3 / 2.7 / 6.2 / 4.6 / 8.0 |
| f1-s1702-free-rppo-fit | sampled | 173.587 | 150 / 172 / 180 / 180 / 180 | 6.413 | 0 | 0.011725 | 0.00020938 | 4776 | 10.7 / 11.7 / 10.9 / 9.7 / 10.4 / 10.6 / 8.8 / 9.0 / 9.3 / 8.8 |
| f1-s1702-free-rppo-fit | random | 58.982 | 41 / 57 / 60 / 60 / 60 | 121.018 | 0.012772 | 0.99979 | 0.016332 | 3872 | 52.3 / 25.7 / 11.8 / 5.6 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1702-free-rppo-prior | deterministic | 65.860 | 60 / 60 / 60 / 60 / 120 | 114.140 | 0 | 1 | 0.90138 | 12 | 54.0 / 26.0 / 7.6 / 8.6 / 2.1 / 1.5 / 0.1 / 0.0 / 0.0 / 0.1 |
| f1-s1702-free-rppo-prior | sampled | 65.423 | 47 / 59 / 60 / 60 / 120 | 114.577 | 0.0069095 | 0.9956 | 0.0073283 | 3990 | 48.6 / 27.7 / 12.3 / 6.0 / 2.8 / 1.5 / 0.7 / 0.3 / 0.1 / 0.0 |
| f1-s1702-free-rppo-prior | random | 58.982 | 41 / 57 / 60 / 60 / 60 | 121.018 | 0.012772 | 0.99979 | 0.016332 | 3872 | 52.3 / 25.7 / 11.8 / 5.6 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1702-library-ppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 / 10.0 / 10.0 / 10.0 |
| f1-s1702-library-ppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.53476 | 8 | 10.6 / 27.5 / 6.8 / 7.2 / 14.8 / 5.9 / 4.6 / 7.4 / 7.5 / 7.7 |
| f1-s1702-library-ppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12898 | 8 | 12.6 / 12.6 / 12.2 / 11.5 / 10.9 / 10.0 / 9.9 / 5.9 / 6.7 / 7.5 |
| f1-s1702-library-ppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.99979 | 2 | 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 / 10.0 / 10.0 / 10.0 |
| f1-s1702-library-ppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.25105 | 8 | 13.2 / 17.1 / 11.3 / 10.4 / 10.6 / 8.7 / 7.0 / 6.5 / 7.2 / 8.0 |
| f1-s1702-library-ppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12898 | 8 | 12.6 / 12.6 / 12.2 / 11.5 / 10.9 / 10.0 / 9.9 / 5.9 / 6.7 / 7.5 |
| f1-s1702-library-ppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.99979 | 2 | 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 / 10.0 / 10.0 / 10.0 |
| f1-s1702-library-ppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.25105 | 8 | 13.2 / 17.1 / 11.3 / 10.4 / 10.6 / 8.7 / 7.0 / 6.5 / 7.2 / 8.0 |
| f1-s1702-library-ppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12898 | 8 | 12.6 / 12.6 / 12.2 / 11.5 / 10.9 / 10.0 / 9.9 / 5.9 / 6.7 / 7.5 |
| f1-s1702-library-rppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 10.0 / 10.0 / 10.0 / 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 |
| f1-s1702-library-rppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.88233 | 8 | 10.3 / 10.5 / 10.0 / 10.5 / 38.9 / 4.4 / 4.0 / 3.7 / 3.7 / 3.9 |
| f1-s1702-library-rppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12898 | 8 | 12.6 / 12.6 / 12.2 / 11.5 / 10.9 / 10.0 / 9.9 / 5.9 / 6.7 / 7.5 |
| f1-s1702-library-rppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 / 10.0 / 10.0 / 10.0 |
| f1-s1702-library-rppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.70415 | 8 | 10.9 / 33.1 / 6.1 / 6.6 / 7.6 / 5.3 / 4.2 / 8.4 / 8.6 / 9.0 |
| f1-s1702-library-rppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12898 | 8 | 12.6 / 12.6 / 12.2 / 11.5 / 10.9 / 10.0 / 9.9 / 5.9 / 6.7 / 7.5 |
| f1-s1702-library-rppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 / 10.0 / 10.0 / 10.0 |
| f1-s1702-library-rppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.70415 | 8 | 10.9 / 33.1 / 6.1 / 6.6 / 7.6 / 5.3 / 4.2 / 8.4 / 8.6 / 9.0 |
| f1-s1702-library-rppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.12898 | 8 | 12.6 / 12.6 / 12.2 / 11.5 / 10.9 / 10.0 / 9.9 / 5.9 / 6.7 / 7.5 |
| f1-s1702-matched-ppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.075586 | 330 | 1.0 / 4.0 / 4.6 / 1.9 / 3.3 / 2.0 / 0.5 / 1.8 / 3.1 / 77.7 |
| f1-s1702-matched-ppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 9.4 / 11.0 / 9.9 / 10.4 / 10.0 / 10.0 / 9.3 / 9.1 / 9.0 / 11.9 |
| f1-s1702-matched-ppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.9 / 25.0 / 12.5 / 6.3 / 3.2 / 1.7 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1702-matched-ppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.086893 | 307 | 2.7 / 5.4 / 5.0 / 3.6 / 2.3 / 2.2 / 1.1 / 1.4 / 0.6 / 75.7 |
| f1-s1702-matched-ppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 10.0 / 11.0 / 10.6 / 10.2 / 9.8 / 10.2 / 9.1 / 8.9 / 9.0 / 11.3 |
| f1-s1702-matched-ppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.9 / 25.0 / 12.5 / 6.3 / 3.2 / 1.7 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1702-matched-ppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.16248 | 39 | 24.7 / 54.4 / 10.2 / 7.8 / 1.8 / 0.8 / 0.3 / 0.0 / 0.0 / 0.0 |
| f1-s1702-matched-ppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 48.4 / 26.1 / 12.8 / 6.4 / 3.1 / 1.8 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1702-matched-ppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.9 / 25.0 / 12.5 / 6.3 / 3.2 / 1.7 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1702-matched-rppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.066792 | 740 | 1.7 / 4.0 / 5.0 / 4.6 / 3.5 / 4.8 / 0.3 / 2.8 / 2.2 / 71.2 |
| f1-s1702-matched-rppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 9.6 / 10.6 / 10.1 / 10.3 / 9.8 / 10.7 / 8.8 / 8.8 / 9.2 / 12.2 |
| f1-s1702-matched-rppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.9 / 25.0 / 12.5 / 6.3 / 3.2 / 1.7 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1702-matched-rppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.029732 | 811 | 1.8 / 4.5 / 6.3 / 4.3 / 3.4 / 2.8 / 2.2 / 1.2 / 3.4 / 70.1 |
| f1-s1702-matched-rppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 10.5 / 11.1 / 10.6 / 10.5 / 9.8 / 9.6 / 9.3 / 8.7 / 8.7 / 11.3 |
| f1-s1702-matched-rppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.9 / 25.0 / 12.5 / 6.3 / 3.2 / 1.7 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1702-matched-rppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.37605 | 57 | 80.9 / 7.7 / 4.4 / 3.1 / 1.6 / 1.7 / 0.2 / 0.4 / 0.1 / 0.0 |
| f1-s1702-matched-rppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 52.5 / 23.5 / 11.9 / 5.9 / 2.9 / 1.7 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1702-matched-rppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.9 / 25.0 / 12.5 / 6.3 / 3.2 / 1.7 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1703-free-ppo-credit | deterministic | 67.841 | 53 / 64 / 71 / 72 / 75 | 112.159 | 0 | 0 | 0.13317 | 251 | 8.0 / 17.1 / 11.2 / 12.2 / 11.4 / 12.6 / 3.8 / 2.9 / 11.2 / 9.7 |
| f1-s1703-free-ppo-credit | sampled | 173.031 | 149 / 171 / 180 / 180 / 180 | 6.969 | 0 | 0.017797 | 0.00020938 | 4776 | 10.0 / 11.9 / 10.2 / 9.7 / 10.6 / 10.5 / 9.2 / 8.7 / 9.6 / 9.6 |
| f1-s1703-free-ppo-credit | random | 58.979 | 41 / 57 / 60 / 60 / 60 | 121.021 | 0.018007 | 0.99937 | 0.018007 | 3851 | 52.1 / 25.7 / 12.3 / 5.5 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1703-free-ppo-fit | deterministic | 62.409 | 55 / 59 / 63 / 66 / 68 | 117.591 | 0 | 0 | 0.065955 | 490 | 9.5 / 12.2 / 13.0 / 10.0 / 12.3 / 12.2 / 4.5 / 4.7 / 6.1 / 15.4 |
| f1-s1703-free-ppo-fit | sampled | 174.507 | 152 / 176 / 180 / 180 / 180 | 5.493 | 0 | 0.02366 | 0.00020938 | 4776 | 9.9 / 11.3 / 10.0 / 9.7 / 10.8 / 11.3 / 8.9 / 9.4 / 9.5 / 9.2 |
| f1-s1703-free-ppo-fit | random | 58.979 | 41 / 57 / 60 / 60 / 60 | 121.021 | 0.018007 | 0.99937 | 0.018007 | 3851 | 52.1 / 25.7 / 12.3 / 5.5 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1703-free-ppo-prior | deterministic | 53.952 | 29 / 59 / 59 / 59 / 59 | 126.048 | 0 | 1 | 0.82014 | 9 | 14.2 / 9.3 / 76.5 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0 |
| f1-s1703-free-ppo-prior | sampled | 61.205 | 44 / 58 / 60 / 60 / 118 | 118.795 | 0.012563 | 0.99916 | 0.017797 | 3912 | 50.5 / 26.0 / 13.3 / 5.7 / 2.5 / 1.3 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1703-free-ppo-prior | random | 58.979 | 41 / 57 / 60 / 60 / 60 | 121.021 | 0.018007 | 0.99937 | 0.018007 | 3851 | 52.1 / 25.7 / 12.3 / 5.5 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1703-free-rppo-credit | deterministic | 56.365 | 50 / 54 / 57 / 59 / 62 | 123.635 | 0 | 0 | 0.033501 | 1018 | 8.9 / 14.0 / 13.3 / 11.1 / 17.0 / 10.8 / 4.7 / 5.6 / 8.0 / 6.4 |
| f1-s1703-free-rppo-credit | sampled | 172.645 | 146 / 171 / 180 / 180 / 180 | 7.355 | 0 | 0.022613 | 0.00020938 | 4776 | 9.9 / 11.5 / 10.2 / 9.5 / 10.3 / 11.0 / 9.3 / 9.3 / 9.4 / 9.5 |
| f1-s1703-free-rppo-credit | random | 58.979 | 41 / 57 / 60 / 60 / 60 | 121.021 | 0.018007 | 0.99937 | 0.018007 | 3851 | 52.1 / 25.7 / 12.3 / 5.5 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1703-free-rppo-fit | deterministic | 71.146 | 63 / 69 / 72 / 75 / 80 | 108.854 | 0 | 0 | 0.020519 | 1002 | 11.0 / 15.3 / 13.1 / 9.3 / 12.7 / 13.0 / 6.4 / 1.3 / 5.0 / 12.9 |
| f1-s1703-free-rppo-fit | sampled | 174.161 | 151 / 174 / 180 / 180 / 180 | 5.839 | 0 | 0.017379 | 0.00020938 | 4776 | 9.7 / 12.3 / 10.5 / 9.6 / 10.3 / 11.1 / 8.9 / 9.1 / 9.2 / 9.3 |
| f1-s1703-free-rppo-fit | random | 58.979 | 41 / 57 / 60 / 60 / 60 | 121.021 | 0.018007 | 0.99937 | 0.018007 | 3851 | 52.1 / 25.7 / 12.3 / 5.5 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1703-free-rppo-prior | deterministic | 64.829 | 55 / 55 / 55 / 55 / 119 | 115.171 | 0 | 1 | 0.8281 | 8 | 52.7 / 9.5 / 29.6 / 1.9 / 3.6 / 1.8 / 0.0 / 0.8 / 0.1 / 0.0 |
| f1-s1703-free-rppo-prior | sampled | 63.213 | 43 / 57 / 60 / 60 / 120 | 116.787 | 0.019891 | 0.99979 | 0.019891 | 3783 | 50.6 / 24.5 / 14.3 / 5.5 / 2.7 / 1.4 / 0.6 / 0.3 / 0.1 / 0.0 |
| f1-s1703-free-rppo-prior | random | 58.979 | 41 / 57 / 60 / 60 / 60 | 121.021 | 0.018007 | 0.99937 | 0.018007 | 3851 | 52.1 / 25.7 / 12.3 / 5.5 / 2.5 / 1.2 / 0.5 / 0.2 / 0.1 / 0.0 |
| f1-s1703-library-ppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 10.0 / 10.0 / 10.0 / 10.0 / 10.0 / 10.0 / 10.0 / 10.0 / 10.0 / 10.0 |
| f1-s1703-library-ppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.92797 | 8 | 10.1 / 10.2 / 10.0 / 11.0 / 9.9 / 9.9 / 9.9 / 9.6 / 9.6 / 9.9 |
| f1-s1703-library-ppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.13086 | 8 | 12.6 / 12.6 / 12.7 / 11.6 / 10.7 / 10.0 / 9.8 / 5.9 / 6.7 / 7.6 |
| f1-s1703-library-ppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 / 10.0 / 10.0 / 10.0 |
| f1-s1703-library-ppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.24079 | 8 | 15.2 / 16.5 / 10.4 / 8.5 / 9.4 / 8.6 / 7.6 / 7.3 / 8.0 / 8.4 |
| f1-s1703-library-ppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.13086 | 8 | 12.6 / 12.6 / 12.7 / 11.6 / 10.7 / 10.0 / 9.8 / 5.9 / 6.7 / 7.6 |
| f1-s1703-library-ppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 10.0 / 43.3 / 3.3 / 3.3 / 3.3 / 3.3 / 3.3 / 10.0 / 10.0 / 10.0 |
| f1-s1703-library-ppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.24079 | 8 | 15.2 / 16.5 / 10.4 / 8.5 / 9.4 / 8.6 / 7.6 / 7.3 / 8.0 / 8.4 |
| f1-s1703-library-ppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.13086 | 8 | 12.6 / 12.6 / 12.7 / 11.6 / 10.7 / 10.0 / 9.8 / 5.9 / 6.7 / 7.6 |
| f1-s1703-library-rppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 1 | 1 | 10.0 / 10.0 / 10.0 / 10.0 / 10.0 / 10.0 / 10.0 / 10.0 / 10.0 / 10.0 |
| f1-s1703-library-rppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.96587 | 8 | 10.1 / 10.2 / 10.0 / 10.2 / 9.9 / 10.0 / 10.0 / 9.9 / 9.9 / 9.9 |
| f1-s1703-library-rppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.13086 | 8 | 12.6 / 12.6 / 12.7 / 11.6 / 10.7 / 10.0 / 9.8 / 5.9 / 6.7 / 7.6 |
| f1-s1703-library-rppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.92944 | 2 | 10.0 / 12.4 / 9.5 / 9.5 / 9.5 / 9.5 / 9.5 / 10.0 / 10.0 / 10.0 |
| f1-s1703-library-rppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.3861 | 8 | 12.7 / 15.7 / 10.4 / 8.9 / 9.1 / 9.7 / 8.5 / 8.0 / 8.4 / 8.7 |
| f1-s1703-library-rppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.13086 | 8 | 12.6 / 12.6 / 12.7 / 11.6 / 10.7 / 10.0 / 9.8 / 5.9 / 6.7 / 7.6 |
| f1-s1703-library-rppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.92944 | 2 | 10.0 / 12.4 / 9.5 / 9.5 / 9.5 / 9.5 / 9.5 / 10.0 / 10.0 / 10.0 |
| f1-s1703-library-rppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.3861 | 8 | 12.7 / 15.7 / 10.4 / 8.9 / 9.1 / 9.7 / 8.5 / 8.0 / 8.4 / 8.7 |
| f1-s1703-library-rppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.13086 | 8 | 12.6 / 12.6 / 12.7 / 11.6 / 10.7 / 10.0 / 9.8 / 5.9 / 6.7 / 7.6 |
| f1-s1703-matched-ppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.076843 | 295 | 2.4 / 5.3 / 3.9 / 3.0 / 4.5 / 3.3 / 2.0 / 2.1 / 2.4 / 71.1 |
| f1-s1703-matched-ppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 9.6 / 11.4 / 9.8 / 9.7 / 10.1 / 10.2 / 9.3 / 9.0 / 9.0 / 12.0 |
| f1-s1703-matched-ppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.7 / 25.2 / 12.6 / 6.2 / 3.2 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1703-matched-ppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.14426 | 317 | 4.4 / 6.4 / 5.2 / 1.5 / 4.9 / 3.8 / 1.6 / 0.7 / 1.4 / 70.1 |
| f1-s1703-matched-ppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 9.9 / 11.4 / 9.7 / 9.1 / 10.7 / 10.8 / 8.8 / 9.0 / 9.4 / 11.1 |
| f1-s1703-matched-ppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.7 / 25.2 / 12.6 / 6.2 / 3.2 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1703-matched-ppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.80465 | 17 | 55.4 / 25.5 / 13.9 / 2.1 / 2.0 / 1.1 / 0.0 / 0.0 / 0.0 / 0.0 |
| f1-s1703-matched-ppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.6 / 24.9 / 12.6 / 6.5 / 3.1 / 1.7 / 0.7 / 0.4 / 0.2 / 0.1 |
| f1-s1703-matched-ppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.7 / 25.2 / 12.6 / 6.2 / 3.2 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1703-matched-rppo-credit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.041876 | 1005 | 2.9 / 5.4 / 4.3 / 2.9 / 4.3 / 3.8 / 2.5 / 2.2 / 1.8 / 69.9 |
| f1-s1703-matched-rppo-credit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 9.6 / 11.2 / 9.8 / 9.2 / 9.9 / 10.7 / 9.1 / 9.5 / 9.1 / 11.8 |
| f1-s1703-matched-rppo-credit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.7 / 25.2 / 12.6 / 6.2 / 3.2 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1703-matched-rppo-fit | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.044389 | 650 | 4.4 / 4.4 / 5.1 / 4.4 / 4.6 / 4.0 / 3.2 / 1.2 / 2.5 / 66.2 |
| f1-s1703-matched-rppo-fit | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 9.5 / 11.5 / 10.0 / 9.5 / 10.2 / 10.5 / 8.9 / 8.8 / 9.1 / 11.9 |
| f1-s1703-matched-rppo-fit | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.7 / 25.2 / 12.6 / 6.2 / 3.2 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
| f1-s1703-matched-rppo-prior | deterministic | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.42776 | 19 | 85.4 / 4.3 / 4.9 / 2.6 / 1.5 / 0.9 / 0.2 / 0.1 / 0.0 / 0.0 |
| f1-s1703-matched-rppo-prior | sampled | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 52.7 / 22.7 / 12.6 / 6.0 / 3.0 / 1.7 / 0.8 / 0.3 / 0.2 / 0.1 |
| f1-s1703-matched-rppo-prior | random | 180.000 | 180 / 180 / 180 / 180 / 180 | 0.000 | 0 | 0 | 0.00020938 | 4776 | 49.7 / 25.2 / 12.6 / 6.2 / 3.2 / 1.6 / 0.8 / 0.4 / 0.2 / 0.1 |
