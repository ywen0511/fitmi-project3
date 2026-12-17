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

Run v1-20261217a-r1 covers fold zero and 1 training seed(s). The independent evaluator reports the change from baseline to day 182 in the unclipped expected ArmCAM-scale index. Each patient contributes eight paired simulation replicates. Each interval resamples the 30 patients as clusters 2,000 times after averaging replicates and available training seeds. The largest mean among the nine primary scheduling comparisons belongs to mamba3. Selection by sample mean does not establish superiority.

![Paired simulated gain intervals](paired.svg)

| Method | Gain | Difference from P4C-CEM | 95% interval | Interval vs zero | Seed SD | S1 difference | S2 difference |
|---|---|---|---|---|---|---|---|
| p4c | 5.8268 | 0.0000 | [0.0000, 0.0000] | includes zero | — | 0.0000 | 0.0000 |
| p40 | 5.8561 | 0.0293 | [0.0199, 0.0390] | above | — | 0.0170 | 0.0348 |
| p4d | 5.8275 | 0.0007 | [-0.0035, 0.0049] | includes zero | — | -0.0011 | 0.0001 |
| gru | 5.6903 | -0.1364 | [-0.1526, -0.1193] | below | — | -0.1689 | 0.0389 |
| transformer | 5.8872 | 0.0604 | [0.0490, 0.0725] | above | — | 0.0634 | 0.1075 |
| mamba3 | 5.9284 | 0.1016 | [0.0888, 0.1125] | above | — | 0.0560 | 0.1066 |
| patchtst | 5.8049 | -0.0218 | [-0.0523, 0.0075] | includes zero | — | -0.0313 | 0.0706 |
| chronos | 5.6698 | -0.1569 | [-0.2025, -0.1139] | below | — | -0.1854 | 0.0028 |
| qwen | 5.8614 | 0.0346 | [0.0219, 0.0465] | above | — | -0.0217 | 0.0829 |
| policy-equal | 6.1658 | 0.3390 | [0.3217, 0.3567] | above | — | 0.2650 | 0.3590 |
| policy-greedy | 5.8742 | 0.0474 | [0.0379, 0.0565] | above | — | 0.0438 | 0.0584 |
| policy-ppo | 2.5075 | -3.3193 | [-3.4456, -3.2333] | below | — | -2.7224 | -2.2465 |
| policy-rppo | 2.7071 | -3.1196 | [-3.2445, -3.0350] | below | — | -2.5149 | -2.0752 |
| policy-random | 5.2060 | -0.6208 | [-0.6591, -0.5883] | below | — | -0.5355 | -0.3542 |
| library-equal | 6.1658 | 0.3390 | [0.3217, 0.3567] | above | — | 0.2650 | 0.3590 |
| library-greedy | 6.2583 | 0.4315 | [0.4025, 0.4596] | above | — | 0.3575 | 0.4119 |
| library-cem | 6.4041 | 0.5773 | [0.5514, 0.6017] | above | — | 0.5033 | 0.4945 |
| library-ppo | 6.6239 | 0.7971 | [0.7602, 0.8328] | above | — | 0.7231 | 0.6160 |
| library-rppo | 6.6239 | 0.7971 | [0.7602, 0.8328] | above | — | 0.7231 | 0.6160 |
| library-random | 5.9556 | 0.1289 | [0.1024, 0.1513] | above | — | 0.0806 | 0.2405 |
| population | 5.8163 | -0.0105 | [-0.0208, -0.0015] | below | — | -0.0019 | -0.0090 |
| frozen | 5.7963 | -0.0305 | [-0.0507, -0.0141] | below | — | -0.0324 | -0.0168 |

A value of zero inside the interval leaves the direction uncertain. The eight-plan library is a separate constrained comparison. The disjoint training check compares the validation-selected neural rival with P4C on a separate generator fit. Its paired difference is -0.1236 with interval [-0.1578, -0.0936].

## Conditional forecast performance

The groups contain 30 paired A participants and 200 total test participants. The horizon mask determines which participants contribute. Values average seed-specific patient-balanced estimates. Predictive scores use a Gaussian approximation. Unknown schedules are unsupported by the conditional twins. Native controls are evaluated separately on the next eligible within-task target.

| Group | Model | Horizon | Eligible | Excluded | Targets | RMSE | MAE | CRPS | 90% coverage | 90% width | 95% coverage | 95% width |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| paired | p4c | 1 | 28 | 2 | 176 | 0.3135 | 0.2188 | 0.1613 | 0.8681 | 0.8362 | 0.8964 | 0.9964 |
| paired | p4c | 5 | 28 | 2 | 197 | 0.4060 | 0.2870 | 0.2154 | 0.7384 | 0.9835 | 0.8044 | 1.1719 |
| paired | p4c | 14 | 26 | 4 | 184 | 0.3750 | 0.2577 | 0.1872 | 0.8007 | 0.9471 | 0.8616 | 1.1286 |
| paired | p4c | 30 | 25 | 5 | 203 | 0.5029 | 0.3534 | 0.2661 | 0.7647 | 1.1226 | 0.8008 | 1.3376 |
| conditional | p4c | 1 | 166 | 34 | 667 | 0.3636 | 0.2508 | 0.1837 | 0.8225 | 0.9165 | 0.8678 | 1.0921 |
| conditional | p4c | 5 | 172 | 28 | 795 | 0.4453 | 0.2947 | 0.2205 | 0.7831 | 1.0349 | 0.8444 | 1.2332 |
| conditional | p4c | 14 | 153 | 47 | 749 | 0.4961 | 0.3222 | 0.2346 | 0.8056 | 1.1117 | 0.8662 | 1.3247 |
| conditional | p4c | 30 | 164 | 36 | 838 | 0.4897 | 0.3312 | 0.2441 | 0.8153 | 1.1952 | 0.8618 | 1.4242 |
| paired | p40 | 1 | 28 | 2 | 176 | 0.3129 | 0.2180 | 0.1632 | 0.8450 | 0.8201 | 0.9009 | 0.9772 |
| paired | p40 | 5 | 28 | 2 | 197 | 0.4255 | 0.3024 | 0.2247 | 0.7140 | 0.9926 | 0.7987 | 1.1828 |
| paired | p40 | 14 | 26 | 4 | 184 | 0.5313 | 0.3276 | 0.2352 | 0.7844 | 1.0322 | 0.8579 | 1.2299 |
| paired | p40 | 30 | 25 | 5 | 203 | 0.9005 | 0.4919 | 0.3584 | 0.7490 | 1.5059 | 0.8169 | 1.7944 |
| conditional | p40 | 1 | 166 | 34 | 667 | 0.3635 | 0.2533 | 0.1852 | 0.8168 | 0.9059 | 0.8708 | 1.0795 |
| conditional | p40 | 5 | 172 | 28 | 795 | 0.4655 | 0.3050 | 0.2282 | 0.7612 | 1.0446 | 0.8384 | 1.2447 |
| conditional | p40 | 14 | 153 | 47 | 749 | 0.6476 | 0.3815 | 0.2779 | 0.8089 | 1.3188 | 0.8590 | 1.5715 |
| conditional | p40 | 30 | 164 | 36 | 838 | 0.9536 | 0.4632 | 0.3383 | 0.8346 | 1.7421 | 0.8799 | 2.0759 |
| paired | p4d | 1 | 28 | 2 | 176 | 0.3145 | 0.2226 | 0.1620 | 0.8810 | 0.8427 | 0.9138 | 1.0041 |
| paired | p4d | 5 | 28 | 2 | 197 | 0.4097 | 0.2903 | 0.2159 | 0.7542 | 0.9817 | 0.8424 | 1.1698 |
| paired | p4d | 14 | 26 | 4 | 184 | 0.3679 | 0.2490 | 0.1824 | 0.8169 | 0.9429 | 0.8638 | 1.1236 |
| paired | p4d | 30 | 25 | 5 | 203 | 0.4920 | 0.3470 | 0.2628 | 0.7383 | 1.0734 | 0.8191 | 1.2791 |
| conditional | p4d | 1 | 166 | 34 | 667 | 0.3570 | 0.2488 | 0.1806 | 0.8306 | 0.9415 | 0.8837 | 1.1218 |
| conditional | p4d | 5 | 172 | 28 | 795 | 0.4465 | 0.2959 | 0.2215 | 0.7907 | 1.0564 | 0.8563 | 1.2587 |
| conditional | p4d | 14 | 153 | 47 | 749 | 0.4974 | 0.3249 | 0.2363 | 0.8119 | 1.1453 | 0.8651 | 1.3647 |
| conditional | p4d | 30 | 164 | 36 | 838 | 0.4944 | 0.3377 | 0.2472 | 0.8109 | 1.2184 | 0.8712 | 1.4518 |
| paired | gru | 1 | 28 | 2 | 176 | 0.4443 | 0.3295 | 0.2370 | 0.8993 | 1.4290 | 0.9384 | 1.7027 |
| paired | gru | 5 | 28 | 2 | 197 | 0.4336 | 0.3187 | 0.2291 | 0.9167 | 1.4791 | 0.9445 | 1.7625 |
| paired | gru | 14 | 26 | 4 | 184 | 0.3956 | 0.2883 | 0.2032 | 0.9282 | 1.3279 | 0.9575 | 1.5823 |
| paired | gru | 30 | 25 | 5 | 203 | 0.5385 | 0.3579 | 0.2594 | 0.9189 | 1.4318 | 0.9379 | 1.7061 |
| conditional | gru | 1 | 166 | 34 | 667 | 0.4332 | 0.3397 | 0.2432 | 0.8279 | 1.3969 | 0.8822 | 1.6645 |
| conditional | gru | 5 | 172 | 28 | 795 | 0.4679 | 0.3360 | 0.2434 | 0.8675 | 1.4070 | 0.9078 | 1.6766 |
| conditional | gru | 14 | 153 | 47 | 749 | 0.4906 | 0.3291 | 0.2373 | 0.8935 | 1.3644 | 0.9322 | 1.6258 |
| conditional | gru | 30 | 164 | 36 | 838 | 0.4686 | 0.3213 | 0.2329 | 0.9033 | 1.3849 | 0.9431 | 1.6503 |
| paired | transformer | 1 | 28 | 2 | 176 | 0.6488 | 0.5566 | 0.4219 | 0.4825 | 1.1348 | 0.5506 | 1.3521 |
| paired | transformer | 5 | 28 | 2 | 197 | 0.5308 | 0.4358 | 0.3156 | 0.6542 | 1.2371 | 0.7707 | 1.4741 |
| paired | transformer | 14 | 26 | 4 | 184 | 0.4348 | 0.3106 | 0.2275 | 0.8358 | 1.1355 | 0.8868 | 1.3530 |
| paired | transformer | 30 | 25 | 5 | 203 | 0.5756 | 0.4028 | 0.2945 | 0.7733 | 1.2981 | 0.8342 | 1.5467 |
| conditional | transformer | 1 | 166 | 34 | 667 | 0.6229 | 0.5378 | 0.4118 | 0.4800 | 1.0996 | 0.5501 | 1.3103 |
| conditional | transformer | 5 | 172 | 28 | 795 | 0.5655 | 0.4444 | 0.3312 | 0.6247 | 1.1432 | 0.7124 | 1.3622 |
| conditional | transformer | 14 | 153 | 47 | 749 | 0.5401 | 0.3778 | 0.2796 | 0.7476 | 1.1499 | 0.8101 | 1.3702 |
| conditional | transformer | 30 | 164 | 36 | 838 | 0.4895 | 0.3523 | 0.2554 | 0.7924 | 1.1757 | 0.8574 | 1.4009 |
| paired | mamba3 | 1 | 28 | 2 | 176 | 0.5006 | 0.3712 | 0.2742 | 0.8040 | 1.3835 | 0.8667 | 1.6485 |
| paired | mamba3 | 5 | 28 | 2 | 197 | 0.4349 | 0.3170 | 0.2271 | 0.9229 | 1.4323 | 0.9521 | 1.7067 |
| paired | mamba3 | 14 | 26 | 4 | 184 | 0.4256 | 0.3045 | 0.2142 | 0.9259 | 1.2919 | 0.9750 | 1.5394 |
| paired | mamba3 | 30 | 25 | 5 | 203 | 0.5558 | 0.3884 | 0.2770 | 0.8704 | 1.3676 | 0.9170 | 1.6296 |
| conditional | mamba3 | 1 | 166 | 34 | 667 | 0.4560 | 0.3573 | 0.2603 | 0.8034 | 1.3791 | 0.8681 | 1.6433 |
| conditional | mamba3 | 5 | 172 | 28 | 795 | 0.4591 | 0.3304 | 0.2385 | 0.8898 | 1.3931 | 0.9372 | 1.6600 |
| conditional | mamba3 | 14 | 153 | 47 | 749 | 0.5088 | 0.3488 | 0.2503 | 0.8952 | 1.3461 | 0.9312 | 1.6040 |
| conditional | mamba3 | 30 | 164 | 36 | 838 | 0.4939 | 0.3601 | 0.2549 | 0.8703 | 1.3667 | 0.9373 | 1.6285 |
| paired | patchtst | 1 | 28 | 2 | 176 | 0.6363 | 0.5203 | 0.3834 | 0.6728 | 1.3888 | 0.7204 | 1.6548 |
| paired | patchtst | 5 | 28 | 2 | 197 | 0.5564 | 0.4240 | 0.3061 | 0.7676 | 1.4310 | 0.8541 | 1.7051 |
| paired | patchtst | 14 | 26 | 4 | 184 | 0.4712 | 0.3177 | 0.2373 | 0.8624 | 1.3034 | 0.9122 | 1.5531 |
| paired | patchtst | 30 | 25 | 5 | 203 | 0.6132 | 0.4132 | 0.3050 | 0.8131 | 1.4166 | 0.9072 | 1.6879 |
| conditional | patchtst | 1 | 166 | 34 | 667 | 0.6227 | 0.4966 | 0.3798 | 0.6135 | 1.3296 | 0.6820 | 1.5843 |
| conditional | patchtst | 5 | 172 | 28 | 795 | 0.5896 | 0.4447 | 0.3328 | 0.6983 | 1.3565 | 0.7646 | 1.6163 |
| conditional | patchtst | 14 | 153 | 47 | 749 | 0.5790 | 0.4027 | 0.2963 | 0.7961 | 1.3306 | 0.8572 | 1.5856 |
| conditional | patchtst | 30 | 164 | 36 | 838 | 0.5048 | 0.3545 | 0.2610 | 0.8347 | 1.3447 | 0.8883 | 1.6023 |
| paired | chronos | 1 | 28 | 2 | 176 | 0.5481 | 0.4155 | 0.3266 | 0.6391 | 1.1529 | 0.6753 | 1.3738 |
| paired | chronos | 5 | 28 | 2 | 197 | 0.5127 | 0.3913 | 0.2881 | 0.7000 | 1.2096 | 0.7937 | 1.4413 |
| paired | chronos | 14 | 26 | 4 | 184 | 0.4249 | 0.3081 | 0.2274 | 0.7931 | 1.0923 | 0.8409 | 1.3015 |
| paired | chronos | 30 | 25 | 5 | 203 | 0.5862 | 0.4210 | 0.3132 | 0.7232 | 1.2117 | 0.7671 | 1.4439 |
| conditional | chronos | 1 | 166 | 34 | 667 | 0.4985 | 0.3863 | 0.3036 | 0.6152 | 1.0891 | 0.6864 | 1.2978 |
| conditional | chronos | 5 | 172 | 28 | 795 | 0.5210 | 0.3894 | 0.2963 | 0.6744 | 1.1147 | 0.7357 | 1.3282 |
| conditional | chronos | 14 | 153 | 47 | 749 | 0.5329 | 0.3778 | 0.2833 | 0.7279 | 1.1016 | 0.7853 | 1.3127 |
| conditional | chronos | 30 | 164 | 36 | 838 | 0.5146 | 0.3716 | 0.2779 | 0.7301 | 1.1234 | 0.7999 | 1.3387 |
| paired | qwen | 1 | 28 | 2 | 176 | 0.5654 | 0.4703 | 0.3423 | 0.6765 | 1.4053 | 0.7301 | 1.6745 |
| paired | qwen | 5 | 28 | 2 | 197 | 0.4256 | 0.2957 | 0.2245 | 0.9030 | 1.4598 | 0.9338 | 1.7395 |
| paired | qwen | 14 | 26 | 4 | 184 | 0.3759 | 0.2703 | 0.1921 | 0.9410 | 1.3105 | 0.9590 | 1.5615 |
| paired | qwen | 30 | 25 | 5 | 203 | 0.5475 | 0.3815 | 0.2728 | 0.8809 | 1.4018 | 0.9349 | 1.6703 |
| conditional | qwen | 1 | 166 | 34 | 667 | 0.5120 | 0.4197 | 0.3107 | 0.6987 | 1.3403 | 0.7604 | 1.5970 |
| conditional | qwen | 5 | 172 | 28 | 795 | 0.5007 | 0.3525 | 0.2594 | 0.8253 | 1.3548 | 0.8698 | 1.6144 |
| conditional | qwen | 14 | 153 | 47 | 749 | 0.5088 | 0.3334 | 0.2428 | 0.8816 | 1.3331 | 0.9269 | 1.5885 |
| conditional | qwen | 30 | 164 | 36 | 838 | 0.4945 | 0.3369 | 0.2435 | 0.8879 | 1.3517 | 0.9246 | 1.6107 |

| Native control | Targets | RMSE | MAE | CRPS |
|---|---|---|---|---|
| chronos | 599 | 27.3365 | 3.6435 | 4.6967 |
| qwen | 599 | 0.4702 | 0.2683 | 0.2060 |

## Explainability


| Model | mae | agreement | recovery |
|---|---|---|---|
| p4c | 0.0175 | 0.9650 | 0.0193 |
| p40 | 0.0163 | 0.9621 | 0.0176 |
| p4d | 0.0175 | 0.9679 | 0.0194 |
| gru | 0.0086 | 0.9762 | 0.0073 |
| transformer | 0.0092 | 0.8929 | 0.0077 |
| mamba3 | 0.0075 | 0.9587 | 0.0059 |
| patchtst | 0.0059 | 0.9996 | 0.0054 |
| chronos | 0.0112 | 0.8896 | 0.0100 |
| qwen | 0.0078 | 0.9792 | 0.0071 |

## Intervenability


| Model | mae | rank | top | regret |
|---|---|---|---|---|
| p4c | 0.6120 | 0.7910 | 1.0000 | 0.0000 |
| p40 | 3.9695 | 0.9746 | 0.0000 | 0.4582 |
| p4d | 0.6046 | 0.8199 | 1.0000 | 0.0000 |
| gru | 0.5121 | 0.9275 | 0.0333 | 0.5332 |
| transformer | 0.1604 | 0.9411 | 0.6667 | 0.1252 |
| mamba3 | 0.1397 | 0.9710 | 0.9667 | 0.0232 |
| patchtst | 0.4062 | 0.8732 | 0.0000 | 0.7821 |
| chronos | 0.3397 | 0.9471 | 0.0000 | 0.4613 |
| qwen | 0.3866 | 0.9179 | 0.0000 | 0.5343 |

## Learnability


| Model | Axis | Prefix | Eligible | Condition | Forecast RMSE | Regret | Update seconds | Belief change |
|---|---|---|---|---|---|---|---|---|
| p4c | observations | 0 | 28 | frozen | 0.6196 | 0.0000 | 0.0003 | 0.0000 |
| p4c | observations | 0 | 28 | updated | 0.6196 | 0.0000 | 0.0001 | 0.0000 |
| p4c | observations | 5 | 30 | frozen | 0.5509 | 0.0000 | 0.0002 | 0.0000 |
| p4c | observations | 5 | 30 | updated | 0.6801 | 0.0000 | 0.0129 | 728.0017 |
| p4c | observations | 10 | 28 | frozen | 0.5234 | 0.0000 | 0.0001 | 0.0000 |
| p4c | observations | 10 | 28 | updated | 0.5323 | 0.0000 | 0.0142 | 912.5690 |
| p4c | observations | 20 | 28 | frozen | 0.6171 | 0.0000 | 0.0001 | 0.0000 |
| p4c | observations | 20 | 28 | updated | 0.3747 | 0.0000 | 0.0152 | 933.8259 |
| p4c | weeks | 0 | 28 | frozen | 0.6196 | 0.0000 | 0.0001 | 0.0000 |
| p4c | weeks | 0 | 28 | updated | 0.6196 | 0.0000 | 0.0001 | 0.0000 |
| p4c | weeks | 2 | 30 | frozen | 0.4838 | 0.0052 | 0.0001 | 0.0000 |
| p4c | weeks | 2 | 30 | updated | 0.3293 | 0.0052 | 0.0158 | 852.9045 |
| p4c | weeks | 4 | 29 | frozen | 0.5217 | 0.0018 | 0.0002 | 0.0000 |
| p4c | weeks | 4 | 29 | updated | 0.2830 | 0.0018 | 0.0187 | 1049.5072 |
| p4c | weeks | 8 | 29 | frozen | 0.5458 | 0.0077 | 0.0002 | 0.0000 |
| p4c | weeks | 8 | 29 | updated | 0.3050 | 0.0077 | 0.0223 | 1314.7991 |
| p40 | observations | 0 | 28 | frozen | 0.6216 | 0.4920 | 0.0192 | 0.0000 |
| p40 | observations | 0 | 28 | updated | 0.6216 | 0.4920 | 0.0001 | 0.0000 |
| p40 | observations | 5 | 30 | frozen | 0.5564 | 0.4947 | 0.0003 | 0.0000 |
| p40 | observations | 5 | 30 | updated | 0.6780 | 0.4924 | 0.0056 | 639.2431 |
| p40 | observations | 10 | 28 | frozen | 0.5143 | 0.4302 | 0.0001 | 0.0000 |
| p40 | observations | 10 | 28 | updated | 0.5330 | 0.5025 | 0.0064 | 802.8492 |
| p40 | observations | 20 | 28 | frozen | 0.6190 | 0.4069 | 0.0001 | 0.0000 |
| p40 | observations | 20 | 28 | updated | 0.3953 | 0.4776 | 0.0076 | 819.1632 |
| p40 | weeks | 0 | 28 | frozen | 0.6216 | 0.4920 | 0.0001 | 0.0000 |
| p40 | weeks | 0 | 28 | updated | 0.6216 | 0.4920 | 0.0001 | 0.0000 |
| p40 | weeks | 2 | 30 | frozen | 0.4849 | 0.3690 | 0.0002 | 0.0000 |
| p40 | weeks | 2 | 30 | updated | 0.3179 | 0.3924 | 0.0088 | 762.4614 |
| p40 | weeks | 4 | 29 | frozen | 0.5182 | 0.3258 | 0.0002 | 0.0000 |
| p40 | weeks | 4 | 29 | updated | 0.2804 | 0.2854 | 0.0104 | 991.3671 |
| p40 | weeks | 8 | 29 | frozen | 0.5365 | 0.3192 | 0.0002 | 0.0000 |
| p40 | weeks | 8 | 29 | updated | 0.3027 | 0.2162 | 0.0135 | 1190.7487 |
| p4d | observations | 0 | 28 | frozen | 0.6170 | 0.0000 | 0.0003 | 0.0000 |
| p4d | observations | 0 | 28 | updated | 0.6170 | 0.0000 | 0.0001 | 0.0000 |
| p4d | observations | 5 | 30 | frozen | 0.5519 | 0.0000 | 0.0002 | 0.0000 |
| p4d | observations | 5 | 30 | updated | 0.6835 | 0.0000 | 0.0063 | 672.8346 |
| p4d | observations | 10 | 28 | frozen | 0.5179 | 0.0000 | 0.0001 | 0.0000 |
| p4d | observations | 10 | 28 | updated | 0.5365 | 0.0000 | 0.0072 | 860.1015 |
| p4d | observations | 20 | 28 | frozen | 0.6170 | 0.0000 | 0.0001 | 0.0000 |
| p4d | observations | 20 | 28 | updated | 0.3802 | 0.0000 | 0.0080 | 885.9163 |
| p4d | weeks | 0 | 28 | frozen | 0.6170 | 0.0000 | 0.0001 | 0.0000 |
| p4d | weeks | 0 | 28 | updated | 0.6170 | 0.0000 | 0.0001 | 0.0000 |
| p4d | weeks | 2 | 30 | frozen | 0.4823 | 0.0052 | 0.0001 | 0.0000 |
| p4d | weeks | 2 | 30 | updated | 0.3257 | 0.0052 | 0.0100 | 803.3179 |
| p4d | weeks | 4 | 29 | frozen | 0.5207 | 0.0018 | 0.0002 | 0.0000 |
| p4d | weeks | 4 | 29 | updated | 0.2832 | 0.0018 | 0.0129 | 1001.3407 |
| p4d | weeks | 8 | 29 | frozen | 0.5452 | 0.0077 | 0.0002 | 0.0000 |
| p4d | weeks | 8 | 29 | updated | 0.3051 | 0.0200 | 0.0169 | 1243.9124 |
| gru | observations | 0 | 28 | frozen | 0.6285 | 0.6996 | 0.0025 | 0.0000 |
| gru | observations | 0 | 28 | updated | 0.6285 | 0.6996 | 0.0023 | 0.0000 |
| gru | observations | 5 | 30 | frozen | 0.5273 | 0.7069 | 0.0023 | 0.0000 |
| gru | observations | 5 | 30 | updated | 0.4961 | 0.6331 | 0.0024 | 2.0140 |
| gru | observations | 10 | 28 | frozen | 0.5332 | 0.7186 | 0.0023 | 0.0000 |
| gru | observations | 10 | 28 | updated | 0.4750 | 0.5913 | 0.0024 | 3.9663 |
| gru | observations | 20 | 28 | frozen | 0.6107 | 0.7021 | 0.0023 | 0.0000 |
| gru | observations | 20 | 28 | updated | 0.4724 | 0.5086 | 0.0025 | 7.1582 |
| gru | weeks | 0 | 28 | frozen | 0.6285 | 0.6996 | 0.0023 | 0.0000 |
| gru | weeks | 0 | 28 | updated | 0.6285 | 0.6996 | 0.0023 | 0.0000 |
| gru | weeks | 2 | 30 | frozen | 0.4781 | 0.6691 | 0.0023 | 0.0000 |
| gru | weeks | 2 | 30 | updated | 0.3875 | 0.4642 | 0.0025 | 14.3143 |
| gru | weeks | 4 | 29 | frozen | 0.5949 | 0.6995 | 0.0023 | 0.0000 |
| gru | weeks | 4 | 29 | updated | 0.4238 | 0.4364 | 0.0026 | 18.7398 |
| gru | weeks | 8 | 29 | frozen | 0.6066 | 0.6602 | 0.0023 | 0.0000 |
| gru | weeks | 8 | 29 | updated | 0.3807 | 0.4299 | 0.0026 | 23.4366 |
| transformer | observations | 0 | 28 | frozen | 0.5602 | 0.0000 | 0.0048 | 0.0000 |
| transformer | observations | 0 | 28 | updated | 0.5602 | 0.0000 | 0.0045 | 0.0000 |
| transformer | observations | 5 | 30 | frozen | 0.5211 | 0.0000 | 0.0044 | 0.0000 |
| transformer | observations | 5 | 30 | updated | 0.5936 | 0.1045 | 0.0045 | 21.3336 |
| transformer | observations | 10 | 28 | frozen | 0.5167 | 0.0000 | 0.0044 | 0.0000 |
| transformer | observations | 10 | 28 | updated | 0.6362 | 0.1723 | 0.0046 | 29.6984 |
| transformer | observations | 20 | 28 | frozen | 0.6037 | 0.0000 | 0.0045 | 0.0000 |
| transformer | observations | 20 | 28 | updated | 0.6207 | 0.1292 | 0.0047 | 35.5752 |
| transformer | weeks | 0 | 28 | frozen | 0.5602 | 0.0000 | 0.0045 | 0.0000 |
| transformer | weeks | 0 | 28 | updated | 0.5602 | 0.0000 | 0.0044 | 0.0000 |
| transformer | weeks | 2 | 30 | frozen | 0.4567 | 0.0052 | 0.0045 | 0.0000 |
| transformer | weeks | 2 | 30 | updated | 0.6373 | 0.0536 | 0.0047 | 47.8653 |
| transformer | weeks | 4 | 29 | frozen | 0.5889 | 0.0018 | 0.0045 | 0.0000 |
| transformer | weeks | 4 | 29 | updated | 0.6134 | 0.0738 | 0.0048 | 57.4663 |
| transformer | weeks | 8 | 29 | frozen | 0.6293 | 0.0077 | 0.0045 | 0.0000 |
| transformer | weeks | 8 | 29 | updated | 0.5834 | 0.0607 | 0.0049 | 65.2348 |
| mamba3 | observations | 0 | 28 | frozen | 0.6409 | 0.0000 | 0.0033 | 0.0000 |
| mamba3 | observations | 0 | 28 | updated | 0.6409 | 0.0000 | 0.0029 | 0.0000 |
| mamba3 | observations | 5 | 30 | frozen | 0.5620 | 0.0000 | 0.0029 | 0.0000 |
| mamba3 | observations | 5 | 30 | updated | 0.5242 | 0.0000 | 0.0031 | 13.9427 |
| mamba3 | observations | 10 | 28 | frozen | 0.5686 | 0.0000 | 0.0028 | 0.0000 |
| mamba3 | observations | 10 | 28 | updated | 0.4806 | 0.0000 | 0.0030 | 22.1105 |
| mamba3 | observations | 20 | 28 | frozen | 0.6208 | 0.0000 | 0.0029 | 0.0000 |
| mamba3 | observations | 20 | 28 | updated | 0.4781 | 0.0249 | 0.0030 | 33.6156 |
| mamba3 | weeks | 0 | 28 | frozen | 0.6409 | 0.0000 | 0.0028 | 0.0000 |
| mamba3 | weeks | 0 | 28 | updated | 0.6409 | 0.0000 | 0.0028 | 0.0000 |
| mamba3 | weeks | 2 | 30 | frozen | 0.5033 | 0.0052 | 0.0028 | 0.0000 |
| mamba3 | weeks | 2 | 30 | updated | 0.4592 | 0.0411 | 0.0031 | 73.9406 |
| mamba3 | weeks | 4 | 29 | frozen | 0.6024 | 0.0018 | 0.0028 | 0.0000 |
| mamba3 | weeks | 4 | 29 | updated | 0.4439 | 0.0433 | 0.0031 | 116.3734 |
| mamba3 | weeks | 8 | 29 | frozen | 0.6393 | 0.0077 | 0.0028 | 0.0000 |
| mamba3 | weeks | 8 | 29 | updated | 0.4693 | 0.0730 | 0.0031 | 172.5586 |
| patchtst | observations | 0 | 28 | frozen | 0.6363 | 0.9512 | 0.0017 | 0.0000 |
| patchtst | observations | 0 | 28 | updated | 0.6363 | 0.9512 | 0.0014 | 0.0000 |
| patchtst | observations | 5 | 30 | frozen | 0.5571 | 0.9545 | 0.0014 | 0.0000 |
| patchtst | observations | 5 | 30 | updated | 0.5771 | 0.9460 | 0.0015 | 6.0523 |
| patchtst | observations | 10 | 28 | frozen | 0.5479 | 0.9430 | 0.0014 | 0.0000 |
| patchtst | observations | 10 | 28 | updated | 0.5170 | 0.8748 | 0.0016 | 8.7424 |
| patchtst | observations | 20 | 28 | frozen | 0.6747 | 0.8861 | 0.0014 | 0.0000 |
| patchtst | observations | 20 | 28 | updated | 0.5805 | 0.8308 | 0.0016 | 15.1214 |
| patchtst | weeks | 0 | 28 | frozen | 0.6363 | 0.9512 | 0.0014 | 0.0000 |
| patchtst | weeks | 0 | 28 | updated | 0.6363 | 0.9512 | 0.0014 | 0.0000 |
| patchtst | weeks | 2 | 30 | frozen | 0.5445 | 0.7793 | 0.0014 | 0.0000 |
| patchtst | weeks | 2 | 30 | updated | 0.6423 | 0.7363 | 0.0016 | 28.2378 |
| patchtst | weeks | 4 | 29 | frozen | 0.6439 | 0.7585 | 0.0014 | 0.0000 |
| patchtst | weeks | 4 | 29 | updated | 0.6322 | 0.7569 | 0.0017 | 34.8545 |
| patchtst | weeks | 8 | 29 | frozen | 0.6787 | 0.6831 | 0.0015 | 0.0000 |
| patchtst | weeks | 8 | 29 | updated | 0.6030 | 0.6995 | 0.0017 | 41.0547 |
| chronos | observations | 0 | 28 | frozen | 0.5294 | 0.5298 | 0.0071 | 0.0000 |
| chronos | observations | 0 | 28 | updated | 0.5294 | 0.5298 | 0.0025 | 0.0000 |
| chronos | observations | 5 | 30 | frozen | 0.5335 | 0.5285 | 0.0025 | 0.0000 |
| chronos | observations | 5 | 30 | updated | 0.5180 | 0.5313 | 0.0027 | 11.0964 |
| chronos | observations | 10 | 28 | frozen | 0.5272 | 0.5214 | 0.0026 | 0.0000 |
| chronos | observations | 10 | 28 | updated | 0.5194 | 0.5247 | 0.0027 | 30.0563 |
| chronos | observations | 20 | 28 | frozen | 0.6304 | 0.4776 | 0.0025 | 0.0000 |
| chronos | observations | 20 | 28 | updated | 0.5753 | 0.4848 | 0.0027 | 47.4711 |
| chronos | weeks | 0 | 28 | frozen | 0.5294 | 0.5298 | 0.0026 | 0.0000 |
| chronos | weeks | 0 | 28 | updated | 0.5294 | 0.5298 | 0.0026 | 0.0000 |
| chronos | weeks | 2 | 30 | frozen | 0.5199 | 0.4051 | 0.0026 | 0.0000 |
| chronos | weeks | 2 | 30 | updated | 0.4574 | 0.4534 | 0.0028 | 66.9827 |
| chronos | weeks | 4 | 29 | frozen | 0.6207 | 0.3961 | 0.0025 | 0.0000 |
| chronos | weeks | 4 | 29 | updated | 0.4651 | 0.4309 | 0.0028 | 77.9534 |
| chronos | weeks | 8 | 29 | frozen | 0.6789 | 0.3478 | 0.0025 | 0.0000 |
| chronos | weeks | 8 | 29 | updated | 0.4387 | 0.3615 | 0.0029 | 87.4749 |
| qwen | observations | 0 | 28 | frozen | 0.5850 | 0.5298 | 0.0095 | 0.0000 |
| qwen | observations | 0 | 28 | updated | 0.5850 | 0.5298 | 0.0046 | 0.0000 |
| qwen | observations | 5 | 30 | frozen | 0.5355 | 0.5285 | 0.0045 | 0.0000 |
| qwen | observations | 5 | 30 | updated | 0.5080 | 0.5285 | 0.0047 | 2.3884 |
| qwen | observations | 10 | 28 | frozen | 0.5353 | 0.5214 | 0.0046 | 0.0000 |
| qwen | observations | 10 | 28 | updated | 0.5236 | 0.5214 | 0.0047 | 4.1214 |
| qwen | observations | 20 | 28 | frozen | 0.6253 | 0.4776 | 0.0045 | 0.0000 |
| qwen | observations | 20 | 28 | updated | 0.4793 | 0.5056 | 0.0048 | 6.9574 |
| qwen | weeks | 0 | 28 | frozen | 0.5850 | 0.5298 | 0.0046 | 0.0000 |
| qwen | weeks | 0 | 28 | updated | 0.5850 | 0.5298 | 0.0046 | 0.0000 |
| qwen | weeks | 2 | 30 | frozen | 0.4946 | 0.4051 | 0.0045 | 0.0000 |
| qwen | weeks | 2 | 30 | updated | 0.5337 | 0.5706 | 0.0048 | 11.9021 |
| qwen | weeks | 4 | 29 | frozen | 0.5813 | 0.3961 | 0.0046 | 0.0000 |
| qwen | weeks | 4 | 29 | updated | 0.4754 | 0.5681 | 0.0049 | 14.6380 |
| qwen | weeks | 8 | 29 | frozen | 0.6228 | 0.3478 | 0.0045 | 0.0000 |
| qwen | weeks | 8 | 29 | updated | 0.5095 | 0.5408 | 0.0048 | 17.2988 |

## Diversability


| Model | crps | coverage90 | width90 | coverage95 | width95 | parameter | process | measurement | lag | endpoint_sd |
|---|---|---|---|---|---|---|---|---|---|---|
| p4c | 0.5312 | 0.4329 | 0.9004 | 0.4974 | 1.0444 | 0.0565 | 0.0208 | 0.0614 | 0.9568 | 0.2664 |
| p40 | 1.2201 | 0.7406 | 5.7090 | 0.7867 | 7.6126 | 11.8901 | 0.0889 | 0.0721 | 0.9943 | 3.5943 |
| p4d | 0.5125 | 0.4396 | 0.8886 | 0.5080 | 1.0290 | 0.0443 | 0.0217 | 0.0633 | 0.9599 | 0.2571 |
| gru | 0.3059 | 0.7813 | 1.3199 | 0.8377 | 1.5099 | 0.1773 | 0.0029 | 0.0731 | 0.9840 | 0.3569 |
| transformer | 0.3416 | 0.7769 | 1.4420 | 0.8324 | 1.6680 | 0.2343 | 0.0036 | 0.0754 | 0.9814 | 0.3910 |
| mamba3 | 0.2584 | 0.8540 | 1.3027 | 0.9063 | 1.5033 | 0.1482 | 0.0054 | 0.0745 | 0.9650 | 0.3403 |
| patchtst | 0.2913 | 0.8161 | 1.3451 | 0.8652 | 1.5285 | 0.2125 | 0.0039 | 0.0733 | 0.9814 | 0.3882 |
| chronos | 0.3480 | 0.7128 | 1.3057 | 0.7705 | 1.5109 | 0.1772 | 0.0033 | 0.0760 | 0.9804 | 0.3497 |
| qwen | 0.3109 | 0.8065 | 1.3573 | 0.8617 | 1.5716 | 0.1751 | 0.0041 | 0.0754 | 0.9775 | 0.3611 |

## Agreement with simulated retained gain

Spearman correlations use descending quality and gain with midranks. Forecast and explanation errors, intervention regret and diversity CRPS are negated. Learning uses the reduction in regret from updating. Each bootstrap reranks both quantities on the same sampled patients. Common masks intersect all forecast horizons. Excluded rows omit the evaluator family. A reversal lists a method ranked higher on quality followed by one ranked higher on gain. These small-model comparisons are exploratory.

| Comparison | Patients | Spearman | 95% interval | Example reversal |
|---|---|---|---|---|
| forecast1-eligible-all | 28 | -0.1333 | [-0.3333, 0.0667] | p4c / p4d |
| forecast1-eligible-excluded | 28 | -0.0952 | [-0.3571, 0.1429] | p4c / p4d |
| forecast1-common-all | 21 | 0.0333 | [-0.4167, 0.0667] | p4c / transformer |
| forecast1-common-excluded | 21 | 0.0952 | [-0.3571, 0.1429] | p4c / transformer |
| forecast5-eligible-all | 28 | 0.0500 | [-0.2333, 0.4000] | p4c / p40 |
| forecast5-eligible-excluded | 28 | 0.0238 | [-0.2857, 0.5476] | p4c / p40 |
| forecast5-common-all | 21 | 0.0500 | [-0.3000, 0.3837] | p4c / p40 |
| forecast5-common-excluded | 21 | 0.0238 | [-0.3333, 0.4762] | p4c / p40 |
| forecast14-eligible-all | 26 | -0.1667 | [-0.5000, 0.1833] | p4c / p40 |
| forecast14-eligible-excluded | 26 | -0.1429 | [-0.4524, 0.3571] | p4c / p40 |
| forecast14-common-all | 21 | -0.1333 | [-0.5500, 0.2000] | p4c / p40 |
| forecast14-common-excluded | 21 | -0.0952 | [-0.5238, 0.3815] | p4c / p40 |
| forecast30-eligible-all | 25 | 0.0000 | [-0.3833, 0.2500] | p4c / p40 |
| forecast30-eligible-excluded | 25 | 0.1667 | [-0.2863, 0.5006] | p4c / p40 |
| forecast30-common-all | 21 | -0.0833 | [-0.4337, 0.2500] | p4c / p40 |
| forecast30-common-excluded | 21 | 0.0476 | [-0.3810, 0.3810] | p4c / p40 |
| explain-eligible-all | 30 | 0.1667 | [0.0167, 0.3500] | p4c / p4d |
| explain-eligible-excluded | 30 | 0.2381 | [0.0476, 0.4762] | p4c / p4d |
| intervene-eligible-all | 30 | 0.3264 | [0.1277, 0.5255] | p4c / p40 |
| intervene-eligible-excluded | 30 | 0.2515 | [0.0246, 0.3660] | p4c / p40 |
| observations0-eligible-all | 28 | undefined | [-1.0000, 1.0000] | — |
| observations0-eligible-excluded | 28 | undefined | [-1.0000, 1.0000] | — |
| observations5-eligible-all | 30 | -0.3220 | [-0.6139, -0.0348] | p4c / transformer |
| observations5-eligible-excluded | 30 | -0.1903 | [-0.5455, 0.2182] | p4c / transformer |
| observations10-eligible-all | 28 | -0.3917 | [-0.6755, -0.3046] | p4c / p40 |
| observations10-eligible-excluded | 28 | -0.2664 | [-0.6001, -0.1395] | p4c / p40 |
| observations20-eligible-all | 28 | -0.7113 | [-0.8476, -0.3917] | p4c / p40 |
| observations20-eligible-excluded | 28 | -0.6826 | [-0.8264, -0.2664] | p4c / p40 |
| weeks0-eligible-all | 28 | undefined | [-1.0000, 1.0000] | — |
| weeks0-eligible-excluded | 28 | undefined | [-1.0000, 1.0000] | — |
| weeks2-eligible-all | 30 | -0.4268 | [-0.7782, -0.1925] | p4c / p40 |
| weeks2-eligible-excluded | 30 | -0.3473 | [-0.7306, -0.0120] | p4c / p40 |
| weeks4-eligible-all | 29 | -0.5774 | [-0.7280, -0.2762] | p4c / transformer |
| weeks4-eligible-excluded | 29 | -0.5150 | [-0.6826, -0.0599] | p4c / transformer |
| weeks8-eligible-all | 29 | -0.5833 | [-0.7504, -0.3092] | p4c / p4d |
| weeks8-eligible-excluded | 29 | -0.5000 | [-0.6667, -0.1429] | p4c / p4d |
| diverse-eligible-all | 30 | 0.1500 | [-0.0004, 0.3167] | p4c / p40 |
| diverse-eligible-excluded | 30 | 0.3333 | [0.1667, 0.5238] | p4c / p40 |

## Policy budgets


| Action space | Model | Seed | Decisions | Validations | Best validation gain | Equal | Random | Violations |
|---|---|---|---|---|---|---|---|---|
| library | ppo | 1701 | 270336 | 11 | 6.4952 | 6.0237 | 5.8082 | 0 |
| library | rppo | 1701 | 270336 | 11 | 6.4952 | 6.0237 | 5.8082 | 0 |
| policy | ppo | 1701 | 270336 | 11 | 2.3337 | 6.0237 | 2.5339 | 0 |
| policy | rppo | 1701 | 294912 | 12 | 2.5397 | 6.0237 | 2.5339 | 0 |

The encrypted checkpoints contain training curves and joint policy diagnostics. The two policy classes use the same action masks. Simulation assumes the fitted generator and a hypothetical baseline at 52 weeks. Structural similarity can favor the generator family. Results describe simulations and cannot establish clinical effects. Observation-count prefixes omit the unrevealed remainder of an interrupted visit before scoring the next complete visit.
