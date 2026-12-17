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

## Scheduling evidence

Across nine twins, the matched comparisons do not establish that better forecasting leads to greater retained simulated gain. All four patient-bootstrap intervals for forecast and gain rank agreement include zero.

The largest average CEM gain was 5.8932 for mamba3. Its difference from P4C was +0.0646 with a 95% patient-bootstrap interval of [0.0429, 0.0804]. This interval conditions on the fitted seeds. It does not cover model-selection uncertainty.

With P4C held fixed, policy-equal had the largest mean in the primary scheduler comparison at 6.1658. Interpret restricted-library policies separately.

See [methods and limitations](METHODS.md) and [delivery status](STATUS.md).

Run v1-20261217a-r1 covers fold zero and 3 training seeds. The independent evaluator reports the change from baseline to day 182 in the unclipped expected ArmCAM-scale index. Each patient contributes eight paired simulation replicates. Each interval resamples the 30 patients as clusters 2,000 times after averaging replicates and available training seeds. The largest mean among the nine primary scheduling comparisons belongs to mamba3. Selection by sample mean does not establish superiority.

![Paired simulated gain intervals](paired.svg)

| Method | Gain | Difference from P4C-CEM | 95% interval | Interval vs zero | Seed SD | S1 difference | S2 difference |
|---|---|---|---|---|---|---|---|
| p4c | 5.8286 | 0.0000 | [0.0000, 0.0000] | includes zero | 0.0014 | 0.0000 | 0.0000 |
| p40 | 5.8558 | 0.0272 | [0.0179, 0.0366] | above | 0.0013 | 0.0140 | 0.0317 |
| p4d | 5.8277 | -0.0009 | [-0.0045, 0.0026] | includes zero | 0.0005 | -0.0020 | -0.0006 |
| gru | 5.4503 | -0.3783 | [-0.3945, -0.3604] | below | 0.4085 | -0.3925 | -0.2015 |
| transformer | 5.8537 | 0.0251 | [0.0134, 0.0367] | above | 0.0310 | 0.0544 | 0.1053 |
| mamba3 | 5.8932 | 0.0646 | [0.0429, 0.0804] | above | 0.0300 | 0.0634 | 0.1247 |
| patchtst | 5.8331 | 0.0045 | [-0.0116, 0.0204] | includes zero | 0.0264 | -0.0041 | 0.0849 |
| chronos | 5.7479 | -0.0807 | [-0.1025, -0.0607] | below | 0.0553 | -0.1123 | 0.0176 |
| qwen | 5.8685 | 0.0398 | [0.0290, 0.0500] | above | 0.0075 | -0.0013 | 0.1008 |
| policy-equal | 6.1658 | 0.3371 | [0.3199, 0.3553] | above | — | 0.2638 | 0.3581 |
| policy-greedy | 5.8742 | 0.0456 | [0.0361, 0.0546] | above | — | 0.0426 | 0.0575 |
| policy-ppo | 2.5056 | -3.3230 | [-3.4519, -3.2357] | below | 0.0045 | -2.7238 | -2.2477 |
| policy-rppo | 2.6240 | -3.2046 | [-3.3354, -3.1168] | below | 0.0906 | -2.6306 | -2.1612 |
| policy-random | 5.2060 | -0.6226 | [-0.6614, -0.5903] | below | — | -0.5367 | -0.3551 |
| library-equal | 6.1658 | 0.3371 | [0.3199, 0.3553] | above | — | 0.2638 | 0.3581 |
| library-greedy | 6.2583 | 0.4297 | [0.4003, 0.4574] | above | — | 0.3563 | 0.4110 |
| library-cem | 6.4041 | 0.5755 | [0.5495, 0.5998] | above | — | 0.5021 | 0.4935 |
| library-ppo | 6.6239 | 0.7953 | [0.7588, 0.8308] | above | 0.0000 | 0.7219 | 0.6150 |
| library-rppo | 6.6239 | 0.7953 | [0.7588, 0.8308] | above | 0.0000 | 0.7219 | 0.6150 |
| library-random | 5.9556 | 0.1270 | [0.1002, 0.1495] | above | — | 0.0794 | 0.2396 |
| population | 5.8163 | -0.0123 | [-0.0225, -0.0035] | below | — | -0.0030 | -0.0099 |
| frozen | 5.7963 | -0.0323 | [-0.0522, -0.0161] | below | — | -0.0336 | -0.0177 |

A value of zero inside the interval leaves the direction uncertain. The eight-plan library is a separate constrained comparison. The disjoint training check compares the validation-selected neural rival with P4C on a separate generator fit. Its paired difference is -0.1236 with interval [-0.1578, -0.0936].

## Conditional forecast performance

The groups contain 30 paired A participants and 200 total test participants. The horizon mask determines which participants contribute. Values average seed-specific patient-balanced estimates. Predictive scores use a Gaussian approximation. Unknown schedules are unsupported by the conditional twins. Native controls are evaluated separately on the next eligible within-task target.

| Group | Model | Horizon | Eligible | Excluded | Targets | RMSE | MAE | CRPS | 90% coverage | 90% width | 95% coverage | 95% width |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| paired | p4c | 1 | 28 | 2 | 176 | 0.3133 | 0.2185 | 0.1611 | 0.8645 | 0.8349 | 0.8976 | 0.9949 |
| paired | p4c | 5 | 28 | 2 | 197 | 0.4054 | 0.2864 | 0.2150 | 0.7415 | 0.9813 | 0.8050 | 1.1693 |
| paired | p4c | 14 | 26 | 4 | 184 | 0.3742 | 0.2570 | 0.1870 | 0.8019 | 0.9460 | 0.8606 | 1.1272 |
| paired | p4c | 30 | 25 | 5 | 203 | 0.5027 | 0.3532 | 0.2659 | 0.7635 | 1.1213 | 0.8000 | 1.3361 |
| conditional | p4c | 1 | 166 | 34 | 667 | 0.3632 | 0.2504 | 0.1834 | 0.8210 | 0.9148 | 0.8698 | 1.0900 |
| conditional | p4c | 5 | 172 | 28 | 795 | 0.4446 | 0.2941 | 0.2201 | 0.7826 | 1.0316 | 0.8438 | 1.2292 |
| conditional | p4c | 14 | 153 | 47 | 749 | 0.4950 | 0.3213 | 0.2341 | 0.8044 | 1.1074 | 0.8655 | 1.3195 |
| conditional | p4c | 30 | 164 | 36 | 838 | 0.4881 | 0.3303 | 0.2435 | 0.8159 | 1.1914 | 0.8616 | 1.4196 |
| paired | p40 | 1 | 28 | 2 | 176 | 0.3124 | 0.2177 | 0.1629 | 0.8451 | 0.8169 | 0.8988 | 0.9734 |
| paired | p40 | 5 | 28 | 2 | 197 | 0.4236 | 0.3009 | 0.2234 | 0.7174 | 0.9860 | 0.7980 | 1.1749 |
| paired | p40 | 14 | 26 | 4 | 184 | 0.5290 | 0.3263 | 0.2346 | 0.7927 | 1.0232 | 0.8521 | 1.2193 |
| paired | p40 | 30 | 25 | 5 | 203 | 0.8821 | 0.4871 | 0.3544 | 0.7483 | 1.4797 | 0.8132 | 1.7631 |
| conditional | p40 | 1 | 166 | 34 | 667 | 0.3631 | 0.2525 | 0.1848 | 0.8141 | 0.9038 | 0.8707 | 1.0769 |
| conditional | p40 | 5 | 172 | 28 | 795 | 0.4628 | 0.3036 | 0.2269 | 0.7617 | 1.0386 | 0.8368 | 1.2376 |
| conditional | p40 | 14 | 153 | 47 | 749 | 0.6407 | 0.3784 | 0.2756 | 0.8098 | 1.2958 | 0.8552 | 1.5441 |
| conditional | p40 | 30 | 164 | 36 | 838 | 0.9366 | 0.4576 | 0.3337 | 0.8337 | 1.6987 | 0.8772 | 2.0241 |
| paired | p4d | 1 | 28 | 2 | 176 | 0.3140 | 0.2218 | 0.1614 | 0.8810 | 0.8389 | 0.9138 | 0.9996 |
| paired | p4d | 5 | 28 | 2 | 197 | 0.4093 | 0.2899 | 0.2158 | 0.7542 | 0.9768 | 0.8347 | 1.1640 |
| paired | p4d | 14 | 26 | 4 | 184 | 0.3681 | 0.2499 | 0.1824 | 0.8151 | 0.9392 | 0.8681 | 1.1191 |
| paired | p4d | 30 | 25 | 5 | 203 | 0.4910 | 0.3462 | 0.2622 | 0.7338 | 1.0713 | 0.8191 | 1.2766 |
| conditional | p4d | 1 | 166 | 34 | 667 | 0.3561 | 0.2480 | 0.1801 | 0.8306 | 0.9377 | 0.8835 | 1.1174 |
| conditional | p4d | 5 | 172 | 28 | 795 | 0.4458 | 0.2950 | 0.2210 | 0.7907 | 1.0540 | 0.8552 | 1.2559 |
| conditional | p4d | 14 | 153 | 47 | 749 | 0.4969 | 0.3248 | 0.2360 | 0.8112 | 1.1424 | 0.8662 | 1.3613 |
| conditional | p4d | 30 | 164 | 36 | 838 | 0.4937 | 0.3371 | 0.2468 | 0.8099 | 1.2156 | 0.8718 | 1.4485 |
| paired | gru | 1 | 28 | 2 | 176 | 0.4780 | 0.3512 | 0.2574 | 0.8494 | 1.3985 | 0.8911 | 1.6664 |
| paired | gru | 5 | 28 | 2 | 197 | 0.4473 | 0.3171 | 0.2292 | 0.9102 | 1.4558 | 0.9537 | 1.7346 |
| paired | gru | 14 | 26 | 4 | 184 | 0.4069 | 0.2883 | 0.2042 | 0.9298 | 1.3100 | 0.9693 | 1.5610 |
| paired | gru | 30 | 25 | 5 | 203 | 0.5510 | 0.3641 | 0.2648 | 0.8959 | 1.3979 | 0.9318 | 1.6656 |
| conditional | gru | 1 | 166 | 34 | 667 | 0.4396 | 0.3326 | 0.2408 | 0.8468 | 1.3648 | 0.8891 | 1.6263 |
| conditional | gru | 5 | 172 | 28 | 795 | 0.4640 | 0.3235 | 0.2347 | 0.8833 | 1.3748 | 0.9309 | 1.6382 |
| conditional | gru | 14 | 153 | 47 | 749 | 0.5007 | 0.3330 | 0.2412 | 0.8896 | 1.3335 | 0.9319 | 1.5889 |
| conditional | gru | 30 | 164 | 36 | 838 | 0.4770 | 0.3296 | 0.2373 | 0.8975 | 1.3541 | 0.9415 | 1.6135 |
| paired | transformer | 1 | 28 | 2 | 176 | 0.7746 | 0.6715 | 0.5258 | 0.3912 | 1.1244 | 0.4935 | 1.3398 |
| paired | transformer | 5 | 28 | 2 | 197 | 0.5976 | 0.4998 | 0.3679 | 0.6010 | 1.2406 | 0.7115 | 1.4783 |
| paired | transformer | 14 | 26 | 4 | 184 | 0.4656 | 0.3467 | 0.2514 | 0.7882 | 1.1404 | 0.8644 | 1.3589 |
| paired | transformer | 30 | 25 | 5 | 203 | 0.5881 | 0.4017 | 0.3021 | 0.7652 | 1.2845 | 0.8179 | 1.5306 |
| conditional | transformer | 1 | 166 | 34 | 667 | 0.7352 | 0.6469 | 0.5081 | 0.3930 | 1.1121 | 0.4809 | 1.3252 |
| conditional | transformer | 5 | 172 | 28 | 795 | 0.6190 | 0.5001 | 0.3773 | 0.5684 | 1.1576 | 0.6672 | 1.3793 |
| conditional | transformer | 14 | 153 | 47 | 749 | 0.5642 | 0.4067 | 0.2995 | 0.7157 | 1.1576 | 0.7936 | 1.3793 |
| conditional | transformer | 30 | 164 | 36 | 838 | 0.4978 | 0.3575 | 0.2609 | 0.7822 | 1.1837 | 0.8585 | 1.4105 |
| paired | mamba3 | 1 | 28 | 2 | 176 | 0.5372 | 0.4068 | 0.2958 | 0.7848 | 1.4181 | 0.8346 | 1.6897 |
| paired | mamba3 | 5 | 28 | 2 | 197 | 0.5086 | 0.3499 | 0.2536 | 0.8911 | 1.4725 | 0.9472 | 1.7546 |
| paired | mamba3 | 14 | 26 | 4 | 184 | 0.4463 | 0.3089 | 0.2204 | 0.9146 | 1.3107 | 0.9560 | 1.5618 |
| paired | mamba3 | 30 | 25 | 5 | 203 | 0.5724 | 0.3854 | 0.2783 | 0.8691 | 1.3872 | 0.9149 | 1.6529 |
| conditional | mamba3 | 1 | 166 | 34 | 667 | 0.4971 | 0.3763 | 0.2708 | 0.8222 | 1.4182 | 0.8837 | 1.6899 |
| conditional | mamba3 | 5 | 172 | 28 | 795 | 0.4909 | 0.3483 | 0.2514 | 0.8735 | 1.4247 | 0.9313 | 1.6977 |
| conditional | mamba3 | 14 | 153 | 47 | 749 | 0.5222 | 0.3485 | 0.2546 | 0.8821 | 1.3746 | 0.9205 | 1.6379 |
| conditional | mamba3 | 30 | 164 | 36 | 838 | 0.4980 | 0.3520 | 0.2534 | 0.8766 | 1.3907 | 0.9308 | 1.6571 |
| paired | patchtst | 1 | 28 | 2 | 176 | 0.6953 | 0.5503 | 0.4260 | 0.5866 | 1.2167 | 0.6466 | 1.4498 |
| paired | patchtst | 5 | 28 | 2 | 197 | 0.6017 | 0.4658 | 0.3467 | 0.6584 | 1.2806 | 0.7739 | 1.5260 |
| paired | patchtst | 14 | 26 | 4 | 184 | 0.4757 | 0.3394 | 0.2508 | 0.8083 | 1.1614 | 0.8568 | 1.3840 |
| paired | patchtst | 30 | 25 | 5 | 203 | 0.6100 | 0.4099 | 0.3079 | 0.7708 | 1.2837 | 0.8473 | 1.5296 |
| conditional | patchtst | 1 | 166 | 34 | 667 | 0.6688 | 0.5478 | 0.4259 | 0.5531 | 1.1816 | 0.6300 | 1.4080 |
| conditional | patchtst | 5 | 172 | 28 | 795 | 0.6080 | 0.4656 | 0.3532 | 0.6564 | 1.2119 | 0.7336 | 1.4440 |
| conditional | patchtst | 14 | 153 | 47 | 749 | 0.5737 | 0.4003 | 0.2987 | 0.7545 | 1.1927 | 0.8154 | 1.4212 |
| conditional | patchtst | 30 | 164 | 36 | 838 | 0.5079 | 0.3568 | 0.2638 | 0.7977 | 1.2116 | 0.8629 | 1.4437 |
| paired | chronos | 1 | 28 | 2 | 176 | 0.6291 | 0.5090 | 0.4045 | 0.5628 | 1.1025 | 0.6074 | 1.3138 |
| paired | chronos | 5 | 28 | 2 | 197 | 0.5526 | 0.4430 | 0.3312 | 0.6212 | 1.1571 | 0.7075 | 1.3787 |
| paired | chronos | 14 | 26 | 4 | 184 | 0.4723 | 0.3497 | 0.2607 | 0.7134 | 1.0423 | 0.7739 | 1.2420 |
| paired | chronos | 30 | 25 | 5 | 203 | 0.5999 | 0.4297 | 0.3249 | 0.6831 | 1.1514 | 0.7280 | 1.3720 |
| conditional | chronos | 1 | 166 | 34 | 667 | 0.6004 | 0.4960 | 0.3928 | 0.5177 | 1.0348 | 0.5941 | 1.2331 |
| conditional | chronos | 5 | 172 | 28 | 795 | 0.5729 | 0.4440 | 0.3414 | 0.5915 | 1.0548 | 0.6623 | 1.2569 |
| conditional | chronos | 14 | 153 | 47 | 749 | 0.5650 | 0.4078 | 0.3075 | 0.6655 | 1.0476 | 0.7356 | 1.2483 |
| conditional | chronos | 30 | 164 | 36 | 838 | 0.5199 | 0.3755 | 0.2820 | 0.7094 | 1.0689 | 0.7805 | 1.2737 |
| paired | qwen | 1 | 28 | 2 | 176 | 0.5596 | 0.4467 | 0.3284 | 0.7084 | 1.4100 | 0.7677 | 1.6801 |
| paired | qwen | 5 | 28 | 2 | 197 | 0.4369 | 0.3126 | 0.2306 | 0.9065 | 1.4785 | 0.9385 | 1.7618 |
| paired | qwen | 14 | 26 | 4 | 184 | 0.3998 | 0.2789 | 0.1997 | 0.9468 | 1.3339 | 0.9724 | 1.5895 |
| paired | qwen | 30 | 25 | 5 | 203 | 0.5556 | 0.3757 | 0.2715 | 0.8992 | 1.4351 | 0.9375 | 1.7101 |
| conditional | qwen | 1 | 166 | 34 | 667 | 0.5155 | 0.4146 | 0.3048 | 0.7062 | 1.3603 | 0.7800 | 1.6209 |
| conditional | qwen | 5 | 172 | 28 | 795 | 0.4916 | 0.3474 | 0.2537 | 0.8567 | 1.3778 | 0.9060 | 1.6418 |
| conditional | qwen | 14 | 153 | 47 | 749 | 0.5128 | 0.3363 | 0.2438 | 0.8966 | 1.3483 | 0.9374 | 1.6066 |
| conditional | qwen | 30 | 164 | 36 | 838 | 0.4840 | 0.3311 | 0.2388 | 0.9037 | 1.3718 | 0.9378 | 1.6346 |

| Native control | Targets | RMSE | MAE | CRPS |
|---|---|---|---|---|
| chronos | 599 | 27.3365 | 3.6435 | 4.6967 |
| qwen | 599 | 0.4702 | 0.2683 | 0.2060 |

## Explainability


| Model | mae | agreement | recovery |
|---|---|---|---|
| p4c | 0.0173 | 0.9650 | 0.0191 |
| p40 | 0.0159 | 0.9621 | 0.0171 |
| p4d | 0.0175 | 0.9679 | 0.0193 |
| gru | 0.0080 | 0.9313 | 0.0075 |
| transformer | 0.0079 | 0.9617 | 0.0069 |
| mamba3 | 0.0084 | 0.8840 | 0.0069 |
| patchtst | 0.0079 | 0.9046 | 0.0070 |
| chronos | 0.0095 | 0.9306 | 0.0088 |
| qwen | 0.0079 | 0.9636 | 0.0070 |

## Intervenability


| Model | mae | rank | top | regret |
|---|---|---|---|---|
| p4c | 0.6100 | 0.7923 | 1.0000 | 0.0000 |
| p40 | 3.8891 | 0.9745 | 0.0000 | 0.4582 |
| p4d | 0.6068 | 0.8181 | 1.0000 | 0.0000 |
| gru | 0.6360 | 0.6358 | 0.3556 | 0.5604 |
| transformer | 0.2510 | 0.9223 | 0.4444 | 0.2530 |
| mamba3 | 0.2284 | 0.9447 | 0.7667 | 0.1277 |
| patchtst | 0.3959 | 0.8974 | 0.3000 | 0.4574 |
| chronos | 0.3770 | 0.9332 | 0.2000 | 0.4322 |
| qwen | 0.3154 | 0.9146 | 0.0333 | 0.5136 |

## Learnability


| Model | Axis | Prefix | Eligible | Condition | Forecast RMSE | Regret | Update seconds | Belief change |
|---|---|---|---|---|---|---|---|---|
| p4c | observations | 0 | 28 | frozen | 0.6166 | 0.0000 | 0.0004 | 0.0000 |
| p4c | observations | 0 | 28 | updated | 0.6166 | 0.0000 | 0.0001 | 0.0000 |
| p4c | observations | 5 | 30 | frozen | 0.5502 | 0.0000 | 0.0002 | 0.0000 |
| p4c | observations | 5 | 30 | updated | 0.6792 | 0.0000 | 0.0129 | 708.0417 |
| p4c | observations | 10 | 28 | frozen | 0.5215 | 0.0000 | 0.0001 | 0.0000 |
| p4c | observations | 10 | 28 | updated | 0.5311 | 0.0000 | 0.0145 | 889.7409 |
| p4c | observations | 20 | 28 | frozen | 0.6173 | 0.0000 | 0.0002 | 0.0000 |
| p4c | observations | 20 | 28 | updated | 0.3748 | 0.0000 | 0.0150 | 911.0644 |
| p4c | weeks | 0 | 28 | frozen | 0.6166 | 0.0000 | 0.0001 | 0.0000 |
| p4c | weeks | 0 | 28 | updated | 0.6166 | 0.0000 | 0.0001 | 0.0000 |
| p4c | weeks | 2 | 30 | frozen | 0.4831 | 0.0052 | 0.0002 | 0.0000 |
| p4c | weeks | 2 | 30 | updated | 0.3294 | 0.0052 | 0.0157 | 833.7850 |
| p4c | weeks | 4 | 29 | frozen | 0.5222 | 0.0018 | 0.0002 | 0.0000 |
| p4c | weeks | 4 | 29 | updated | 0.2827 | 0.0018 | 0.0187 | 1027.2176 |
| p4c | weeks | 8 | 29 | frozen | 0.5468 | 0.0077 | 0.0002 | 0.0000 |
| p4c | weeks | 8 | 29 | updated | 0.3049 | 0.0077 | 0.0220 | 1290.1932 |
| p40 | observations | 0 | 28 | frozen | 0.6173 | 0.4667 | 0.0067 | 0.0000 |
| p40 | observations | 0 | 28 | updated | 0.6173 | 0.4667 | 0.0001 | 0.0000 |
| p40 | observations | 5 | 30 | frozen | 0.5554 | 0.4947 | 0.0003 | 0.0000 |
| p40 | observations | 5 | 30 | updated | 0.6768 | 0.4864 | 0.0056 | 611.8908 |
| p40 | observations | 10 | 28 | frozen | 0.5117 | 0.4185 | 0.0001 | 0.0000 |
| p40 | observations | 10 | 28 | updated | 0.5321 | 0.5025 | 0.0062 | 772.8631 |
| p40 | observations | 20 | 28 | frozen | 0.6195 | 0.4069 | 0.0001 | 0.0000 |
| p40 | observations | 20 | 28 | updated | 0.3942 | 0.4776 | 0.0073 | 789.1253 |
| p40 | weeks | 0 | 28 | frozen | 0.6173 | 0.4667 | 0.0001 | 0.0000 |
| p40 | weeks | 0 | 28 | updated | 0.6173 | 0.4667 | 0.0001 | 0.0000 |
| p40 | weeks | 2 | 30 | frozen | 0.4846 | 0.3436 | 0.0002 | 0.0000 |
| p40 | weeks | 2 | 30 | updated | 0.3186 | 0.3924 | 0.0086 | 737.5879 |
| p40 | weeks | 4 | 29 | frozen | 0.5194 | 0.3143 | 0.0002 | 0.0000 |
| p40 | weeks | 4 | 29 | updated | 0.2809 | 0.2913 | 0.0102 | 960.7275 |
| p40 | weeks | 8 | 29 | frozen | 0.5380 | 0.3065 | 0.0002 | 0.0000 |
| p40 | weeks | 8 | 29 | updated | 0.3025 | 0.2162 | 0.0136 | 1163.9038 |
| p4d | observations | 0 | 28 | frozen | 0.6144 | 0.0000 | 0.0004 | 0.0000 |
| p4d | observations | 0 | 28 | updated | 0.6144 | 0.0000 | 0.0001 | 0.0000 |
| p4d | observations | 5 | 30 | frozen | 0.5517 | 0.0000 | 0.0003 | 0.0000 |
| p4d | observations | 5 | 30 | updated | 0.6822 | 0.0000 | 0.0064 | 681.3954 |
| p4d | observations | 10 | 28 | frozen | 0.5166 | 0.0000 | 0.0001 | 0.0000 |
| p4d | observations | 10 | 28 | updated | 0.5352 | 0.0000 | 0.0075 | 866.3595 |
| p4d | observations | 20 | 28 | frozen | 0.6179 | 0.0000 | 0.0001 | 0.0000 |
| p4d | observations | 20 | 28 | updated | 0.3768 | 0.0000 | 0.0082 | 889.5362 |
| p4d | weeks | 0 | 28 | frozen | 0.6144 | 0.0000 | 0.0001 | 0.0000 |
| p4d | weeks | 0 | 28 | updated | 0.6144 | 0.0000 | 0.0001 | 0.0000 |
| p4d | weeks | 2 | 30 | frozen | 0.4821 | 0.0052 | 0.0002 | 0.0000 |
| p4d | weeks | 2 | 30 | updated | 0.3249 | 0.0052 | 0.0101 | 808.4387 |
| p4d | weeks | 4 | 29 | frozen | 0.5221 | 0.0018 | 0.0002 | 0.0000 |
| p4d | weeks | 4 | 29 | updated | 0.2832 | 0.0018 | 0.0132 | 1005.8334 |
| p4d | weeks | 8 | 29 | frozen | 0.5474 | 0.0077 | 0.0002 | 0.0000 |
| p4d | weeks | 8 | 29 | updated | 0.3045 | 0.0159 | 0.0172 | 1254.2364 |
| gru | observations | 0 | 28 | frozen | 0.5719 | 0.6393 | 0.0028 | 0.0000 |
| gru | observations | 0 | 28 | updated | 0.5719 | 0.6393 | 0.0024 | 0.0000 |
| gru | observations | 5 | 30 | frozen | 0.5388 | 0.6440 | 0.0023 | 0.0000 |
| gru | observations | 5 | 30 | updated | 0.5120 | 0.6163 | 0.0024 | 2.0276 |
| gru | observations | 10 | 28 | frozen | 0.5204 | 0.6480 | 0.0023 | 0.0000 |
| gru | observations | 10 | 28 | updated | 0.4725 | 0.5903 | 0.0025 | 4.0294 |
| gru | observations | 20 | 28 | frozen | 0.6239 | 0.6407 | 0.0023 | 0.0000 |
| gru | observations | 20 | 28 | updated | 0.4971 | 0.5164 | 0.0025 | 7.7236 |
| gru | weeks | 0 | 28 | frozen | 0.5719 | 0.6393 | 0.0023 | 0.0000 |
| gru | weeks | 0 | 28 | updated | 0.5719 | 0.6393 | 0.0023 | 0.0000 |
| gru | weeks | 2 | 30 | frozen | 0.4698 | 0.6269 | 0.0023 | 0.0000 |
| gru | weeks | 2 | 30 | updated | 0.3972 | 0.5262 | 0.0026 | 18.4650 |
| gru | weeks | 4 | 29 | frozen | 0.5883 | 0.6311 | 0.0023 | 0.0000 |
| gru | weeks | 4 | 29 | updated | 0.4238 | 0.5049 | 0.0026 | 26.4387 |
| gru | weeks | 8 | 29 | frozen | 0.6159 | 0.6095 | 0.0023 | 0.0000 |
| gru | weeks | 8 | 29 | updated | 0.3928 | 0.4456 | 0.0026 | 35.9443 |
| transformer | observations | 0 | 28 | frozen | 0.7057 | 0.1766 | 0.0049 | 0.0000 |
| transformer | observations | 0 | 28 | updated | 0.7057 | 0.1766 | 0.0045 | 0.0000 |
| transformer | observations | 5 | 30 | frozen | 0.6695 | 0.1762 | 0.0045 | 0.0000 |
| transformer | observations | 5 | 30 | updated | 0.7314 | 0.2379 | 0.0046 | 17.0341 |
| transformer | observations | 10 | 28 | frozen | 0.6537 | 0.1738 | 0.0045 | 0.0000 |
| transformer | observations | 10 | 28 | updated | 0.7517 | 0.2857 | 0.0046 | 23.3994 |
| transformer | observations | 20 | 28 | frozen | 0.7342 | 0.1592 | 0.0045 | 0.0000 |
| transformer | observations | 20 | 28 | updated | 0.7397 | 0.2661 | 0.0047 | 28.0206 |
| transformer | weeks | 0 | 28 | frozen | 0.7057 | 0.1766 | 0.0045 | 0.0000 |
| transformer | weeks | 0 | 28 | updated | 0.7057 | 0.1766 | 0.0045 | 0.0000 |
| transformer | weeks | 2 | 30 | frozen | 0.6021 | 0.1385 | 0.0045 | 0.0000 |
| transformer | weeks | 2 | 30 | updated | 0.7191 | 0.1682 | 0.0047 | 35.9328 |
| transformer | weeks | 4 | 29 | frozen | 0.6944 | 0.1332 | 0.0045 | 0.0000 |
| transformer | weeks | 4 | 29 | updated | 0.6989 | 0.1548 | 0.0048 | 42.6915 |
| transformer | weeks | 8 | 29 | frozen | 0.7387 | 0.1211 | 0.0046 | 0.0000 |
| transformer | weeks | 8 | 29 | updated | 0.6720 | 0.1499 | 0.0049 | 47.5197 |
| mamba3 | observations | 0 | 28 | frozen | 0.6124 | 0.1766 | 0.0031 | 0.0000 |
| mamba3 | observations | 0 | 28 | updated | 0.6124 | 0.1766 | 0.0028 | 0.0000 |
| mamba3 | observations | 5 | 30 | frozen | 0.5700 | 0.1762 | 0.0028 | 0.0000 |
| mamba3 | observations | 5 | 30 | updated | 0.5434 | 0.2159 | 0.0029 | 11.9467 |
| mamba3 | observations | 10 | 28 | frozen | 0.5431 | 0.1738 | 0.0028 | 0.0000 |
| mamba3 | observations | 10 | 28 | updated | 0.4950 | 0.1712 | 0.0029 | 20.7866 |
| mamba3 | observations | 20 | 28 | frozen | 0.6536 | 0.1592 | 0.0028 | 0.0000 |
| mamba3 | observations | 20 | 28 | updated | 0.5569 | 0.2103 | 0.0030 | 32.9149 |
| mamba3 | weeks | 0 | 28 | frozen | 0.6124 | 0.1766 | 0.0028 | 0.0000 |
| mamba3 | weeks | 0 | 28 | updated | 0.6124 | 0.1766 | 0.0028 | 0.0000 |
| mamba3 | weeks | 2 | 30 | frozen | 0.5053 | 0.1385 | 0.0028 | 0.0000 |
| mamba3 | weeks | 2 | 30 | updated | 0.4327 | 0.1866 | 0.0030 | 73.3994 |
| mamba3 | weeks | 4 | 29 | frozen | 0.6025 | 0.1332 | 0.0028 | 0.0000 |
| mamba3 | weeks | 4 | 29 | updated | 0.4597 | 0.1802 | 0.0031 | 112.0822 |
| mamba3 | weeks | 8 | 29 | frozen | 0.6432 | 0.1211 | 0.0028 | 0.0000 |
| mamba3 | weeks | 8 | 29 | updated | 0.4456 | 0.2476 | 0.0031 | 159.4236 |
| patchtst | observations | 0 | 28 | frozen | 0.6913 | 0.4937 | 0.0017 | 0.0000 |
| patchtst | observations | 0 | 28 | updated | 0.6913 | 0.4937 | 0.0014 | 0.0000 |
| patchtst | observations | 5 | 30 | frozen | 0.6576 | 0.4944 | 0.0014 | 0.0000 |
| patchtst | observations | 5 | 30 | updated | 0.6088 | 0.5135 | 0.0015 | 13.6453 |
| patchtst | observations | 10 | 28 | frozen | 0.6507 | 0.4882 | 0.0014 | 0.0000 |
| patchtst | observations | 10 | 28 | updated | 0.5900 | 0.4820 | 0.0015 | 18.9786 |
| patchtst | observations | 20 | 28 | frozen | 0.7605 | 0.4546 | 0.0014 | 0.0000 |
| patchtst | observations | 20 | 28 | updated | 0.6543 | 0.5009 | 0.0015 | 25.9317 |
| patchtst | weeks | 0 | 28 | frozen | 0.6913 | 0.4937 | 0.0014 | 0.0000 |
| patchtst | weeks | 0 | 28 | updated | 0.6913 | 0.4937 | 0.0014 | 0.0000 |
| patchtst | weeks | 2 | 30 | frozen | 0.6380 | 0.3965 | 0.0014 | 0.0000 |
| patchtst | weeks | 2 | 30 | updated | 0.6897 | 0.4333 | 0.0016 | 38.7548 |
| patchtst | weeks | 4 | 29 | frozen | 0.7278 | 0.3855 | 0.0014 | 0.0000 |
| patchtst | weeks | 4 | 29 | updated | 0.6747 | 0.4582 | 0.0016 | 47.4345 |
| patchtst | weeks | 8 | 29 | frozen | 0.7723 | 0.3462 | 0.0014 | 0.0000 |
| patchtst | weeks | 8 | 29 | updated | 0.6554 | 0.4222 | 0.0017 | 56.5172 |
| chronos | observations | 0 | 28 | frozen | 0.6106 | 0.4098 | 0.0072 | 0.0000 |
| chronos | observations | 0 | 28 | updated | 0.6106 | 0.4098 | 0.0025 | 0.0000 |
| chronos | observations | 5 | 30 | frozen | 0.6226 | 0.4118 | 0.0025 | 0.0000 |
| chronos | observations | 5 | 30 | updated | 0.6080 | 0.4135 | 0.0027 | 6.8874 |
| chronos | observations | 10 | 28 | frozen | 0.6019 | 0.4134 | 0.0026 | 0.0000 |
| chronos | observations | 10 | 28 | updated | 0.5836 | 0.4047 | 0.0027 | 17.5750 |
| chronos | observations | 20 | 28 | frozen | 0.7007 | 0.3933 | 0.0025 | 0.0000 |
| chronos | observations | 20 | 28 | updated | 0.6399 | 0.4534 | 0.0027 | 28.0493 |
| chronos | weeks | 0 | 28 | frozen | 0.6106 | 0.4098 | 0.0025 | 0.0000 |
| chronos | weeks | 0 | 28 | updated | 0.6106 | 0.4098 | 0.0025 | 0.0000 |
| chronos | weeks | 2 | 30 | frozen | 0.5579 | 0.3598 | 0.0025 | 0.0000 |
| chronos | weeks | 2 | 30 | updated | 0.5841 | 0.4173 | 0.0028 | 40.2107 |
| chronos | weeks | 4 | 29 | frozen | 0.6369 | 0.3658 | 0.0025 | 0.0000 |
| chronos | weeks | 4 | 29 | updated | 0.5475 | 0.3929 | 0.0028 | 46.8154 |
| chronos | weeks | 8 | 29 | frozen | 0.6821 | 0.3386 | 0.0025 | 0.0000 |
| chronos | weeks | 8 | 29 | updated | 0.5200 | 0.3525 | 0.0029 | 52.4453 |
| qwen | observations | 0 | 28 | frozen | 0.6006 | 0.5298 | 0.0095 | 0.0000 |
| qwen | observations | 0 | 28 | updated | 0.6006 | 0.5298 | 0.0046 | 0.0000 |
| qwen | observations | 5 | 30 | frozen | 0.5574 | 0.5285 | 0.0046 | 0.0000 |
| qwen | observations | 5 | 30 | updated | 0.5184 | 0.5200 | 0.0047 | 5.2858 |
| qwen | observations | 10 | 28 | frozen | 0.5529 | 0.5214 | 0.0046 | 0.0000 |
| qwen | observations | 10 | 28 | updated | 0.5163 | 0.5169 | 0.0047 | 8.6106 |
| qwen | observations | 20 | 28 | frozen | 0.6323 | 0.4776 | 0.0045 | 0.0000 |
| qwen | observations | 20 | 28 | updated | 0.4887 | 0.5186 | 0.0048 | 13.1229 |
| qwen | weeks | 0 | 28 | frozen | 0.6006 | 0.5298 | 0.0046 | 0.0000 |
| qwen | weeks | 0 | 28 | updated | 0.6006 | 0.5298 | 0.0046 | 0.0000 |
| qwen | weeks | 2 | 30 | frozen | 0.5087 | 0.4051 | 0.0045 | 0.0000 |
| qwen | weeks | 2 | 30 | updated | 0.5036 | 0.5178 | 0.0048 | 20.2181 |
| qwen | weeks | 4 | 29 | frozen | 0.6098 | 0.3961 | 0.0046 | 0.0000 |
| qwen | weeks | 4 | 29 | updated | 0.4667 | 0.4854 | 0.0049 | 23.6829 |
| qwen | weeks | 8 | 29 | frozen | 0.6659 | 0.3478 | 0.0045 | 0.0000 |
| qwen | weeks | 8 | 29 | updated | 0.4768 | 0.4703 | 0.0049 | 27.6294 |

## Diversability


| Model | crps | coverage90 | width90 | coverage95 | width95 | parameter | process | measurement | lag | endpoint_sd |
|---|---|---|---|---|---|---|---|---|---|---|
| p4c | 0.5300 | 0.4347 | 0.9042 | 0.4993 | 1.0488 | 0.0574 | 0.0210 | 0.0614 | 0.9567 | 0.2681 |
| p40 | 1.1881 | 0.7373 | 5.5334 | 0.7843 | 7.3277 | 10.8076 | 0.0875 | 0.0722 | 0.9942 | 3.4420 |
| p4d | 0.5126 | 0.4392 | 0.8865 | 0.5074 | 1.0265 | 0.0434 | 0.0214 | 0.0632 | 0.9597 | 0.2552 |
| gru | 0.3197 | 0.7485 | 1.2885 | 0.8086 | 1.4680 | 0.1634 | 0.0031 | 0.0728 | 0.9821 | 0.3476 |
| transformer | 0.3243 | 0.7618 | 1.3574 | 0.8137 | 1.5571 | 0.2173 | 0.0037 | 0.0753 | 0.9766 | 0.3764 |
| mamba3 | 0.2845 | 0.8142 | 1.2780 | 0.8693 | 1.4656 | 0.1494 | 0.0051 | 0.0728 | 0.9671 | 0.3413 |
| patchtst | 0.3088 | 0.7670 | 1.2949 | 0.8221 | 1.4794 | 0.1907 | 0.0036 | 0.0737 | 0.9802 | 0.3627 |
| chronos | 0.3500 | 0.6929 | 1.2677 | 0.7530 | 1.4642 | 0.1602 | 0.0042 | 0.0750 | 0.9726 | 0.3354 |
| qwen | 0.2955 | 0.8185 | 1.3674 | 0.8723 | 1.5811 | 0.1864 | 0.0038 | 0.0753 | 0.9793 | 0.3681 |

## Agreement with simulated retained gain

Spearman correlations use descending quality and gain with midranks. Forecast and explanation errors, intervention regret and diversity CRPS are negated. Learning uses the reduction in regret from updating. Each bootstrap reranks both quantities on the same sampled patients. Common masks intersect all forecast horizons. Excluded rows omit the evaluator family. A reversal lists a method ranked higher on quality followed by one ranked higher on gain. These small-model comparisons are exploratory.

| Comparison | Patients | Spearman | 95% interval | Example reversal |
|---|---|---|---|---|
| forecast1-eligible-all | 28 | -0.0667 | [-0.3000, 0.1167] | p4c / transformer |
| forecast1-eligible-excluded | 28 | 0.0714 | [-0.2381, 0.2857] | p4c / transformer |
| forecast1-common-all | 21 | -0.0833 | [-0.3167, 0.1167] | p4c / transformer |
| forecast1-common-excluded | 21 | 0.0476 | [-0.2381, 0.2857] | p4c / transformer |
| forecast5-eligible-all | 28 | -0.0667 | [-0.3167, 0.2000] | p4c / p40 |
| forecast5-eligible-excluded | 28 | -0.0952 | [-0.2619, 0.4286] | p4c / p40 |
| forecast5-common-all | 21 | -0.0667 | [-0.3167, 0.2167] | p4c / p40 |
| forecast5-common-excluded | 21 | -0.0952 | [-0.3333, 0.4524] | p4c / p40 |
| forecast14-eligible-all | 26 | -0.2000 | [-0.4000, 0.1667] | p4c / p40 |
| forecast14-eligible-excluded | 26 | -0.1429 | [-0.3095, 0.4286] | p4c / p40 |
| forecast14-common-all | 21 | -0.2000 | [-0.3833, 0.1667] | p4c / p40 |
| forecast14-common-excluded | 21 | -0.1429 | [-0.3571, 0.4762] | p4c / p40 |
| forecast30-eligible-all | 25 | -0.3167 | [-0.3667, 0.2167] | p4c / p40 |
| forecast30-eligible-excluded | 25 | -0.1429 | [-0.2857, 0.5244] | p4c / p40 |
| forecast30-common-all | 21 | -0.3167 | [-0.4000, 0.2000] | p4c / p40 |
| forecast30-common-excluded | 21 | -0.1429 | [-0.3571, 0.4762] | p4c / p40 |
| explain-eligible-all | 30 | 0.3333 | [-0.1167, 0.4167] | gru / p4c |
| explain-eligible-excluded | 30 | 0.5238 | [0.0476, 0.6429] | transformer / p40 |
| intervene-eligible-all | 30 | 0.0251 | [-0.0586, 0.2427] | p4c / p40 |
| intervene-eligible-excluded | 30 | -0.3952 | [-0.3952, -0.0359] | p4c / p40 |
| observations0-eligible-all | 28 | undefined | undefined | — |
| observations0-eligible-excluded | 28 | undefined | undefined | — |
| observations5-eligible-all | 30 | -0.2929 | [-0.6781, 0.3051] | p4c / transformer |
| observations5-eligible-excluded | 30 | 0.0120 | [-0.5708, 0.4149] | p4c / transformer |
| observations10-eligible-all | 28 | -0.4603 | [-0.7619, 0.0753] | p4c / p40 |
| observations10-eligible-excluded | 28 | -0.2275 | [-0.6593, 0.3234] | p4c / p40 |
| observations20-eligible-all | 28 | -0.4770 | [-0.7448, -0.1255] | p4c / p40 |
| observations20-eligible-excluded | 28 | -0.2515 | [-0.6347, 0.2036] | p4c / p40 |
| weeks0-eligible-all | 28 | undefined | undefined | — |
| weeks0-eligible-excluded | 28 | undefined | undefined | — |
| weeks2-eligible-all | 30 | -0.5607 | [-0.8117, -0.0753] | p4c / p40 |
| weeks2-eligible-excluded | 30 | -0.3713 | [-0.7306, 0.1796] | p4c / p40 |
| weeks4-eligible-all | 29 | -0.5272 | [-0.7782, 0.0084] | p4c / transformer |
| weeks4-eligible-excluded | 29 | -0.3234 | [-0.6826, 0.3473] | p4c / transformer |
| weeks8-eligible-all | 29 | -0.6667 | [-0.7951, -0.3598] | p4c / transformer |
| weeks8-eligible-excluded | 29 | -0.5238 | [-0.7143, -0.1667] | p4c / transformer |
| diverse-eligible-all | 30 | 0.3833 | [0.2333, 0.4833] | p4c / p40 |
| diverse-eligible-excluded | 30 | 0.5238 | [0.3571, 0.6429] | p4c / p40 |

## Policy budgets


| Action space | Model | Seed | Decisions | Validations | Best validation gain | Equal | Random | Violations |
|---|---|---|---|---|---|---|---|---|
| library | ppo | 1701 | 270336 | 11 | 6.4952 | 6.0237 | 5.8082 | 0 |
| library | ppo | 1702 | 270336 | 11 | 6.4952 | 6.0237 | 5.8082 | 0 |
| library | ppo | 1703 | 270336 | 11 | 6.4952 | 6.0237 | 5.8082 | 0 |
| library | rppo | 1701 | 270336 | 11 | 6.4952 | 6.0237 | 5.8082 | 0 |
| library | rppo | 1702 | 270336 | 11 | 6.4952 | 6.0237 | 5.8082 | 0 |
| library | rppo | 1703 | 270336 | 11 | 6.4952 | 6.0237 | 5.8082 | 0 |
| policy | ppo | 1701 | 270336 | 11 | 2.3337 | 6.0237 | 2.5339 | 0 |
| policy | ppo | 1702 | 270336 | 11 | 2.3314 | 6.0237 | 2.5339 | 0 |
| policy | ppo | 1703 | 294912 | 12 | 2.3338 | 6.0237 | 2.5339 | 0 |
| policy | rppo | 1701 | 294912 | 12 | 2.5397 | 6.0237 | 2.5339 | 0 |
| policy | rppo | 1702 | 270336 | 11 | 2.3315 | 6.0237 | 2.5339 | 0 |
| policy | rppo | 1703 | 319488 | 13 | 2.5022 | 6.0237 | 2.5339 | 0 |

The encrypted checkpoints contain training curves and joint policy diagnostics. The two policy classes use the same action masks. Simulation assumes the fitted generator and a hypothetical baseline at 52 weeks. Structural similarity can favor the generator family. Results describe simulations and cannot establish clinical effects. Observation-count prefixes omit the unrevealed remainder of an interrupted visit before scoring the next complete visit.
