# Panel selection

The five competitive slots in protocol order are boosting, gru, transformer, mamba2, ode-rnn. The fixed comparisons are p4c, p4d, p40, qwen3-8b, chronos2. Unsupported anchors retain their control role only.

Primary environment family gru. Alternate family transformer. Both require independent training and validation in each fold.

The [committed expansion](../../plans/v2/expanded.json) contains 1,514 rows with canonical digest `d1ce306317c2673a292ae39d9a14c23f41b190c5adb27ac335d3fdccd5b8d21d`. All choices below use development evidence.

## Candidate scores

Short and long errors average patient-balanced RMSE across visit and calendar horizons, respectively. Calibration is the mean absolute 90% coverage error. Response error averages absolute contrast errors on all 1,128 unordered plan pairs relative to the prespecified heterogeneous fixture. Lower is better on each axis. Percentiles use eligible within-group midranks. Cost is elapsed refit time in seconds.

| ID | Candidate | Short | Long | Calibration | Response | Pareto | Four percentiles | Worst | CRPS | Cost | Disposition |
|---:|---|---:|---:|---:|---:|---|---|---:|---:|---:|---|
| 1 | last | — | — | — | — | — | — | — | — | 1.46053 | forecast only |
| 2 | mixed-ar | 0.346113 | 0.44373 | 0.0246189 | 0.422699 | True | 0.666667, 1, 0.666667, 0.666667 | 1 | 0.195865 | 1.7515 | lost ranking or tie break |
| 3 | boosting | 0.333325 | 0.410766 | 0.0518166 | 0.415156 | True | 0.333333, 0.666667, 1, 0.333333 | 1 | 0.184788 | 55.7166 | selected |
| 4 | lstm | 0.343562 | 0.439358 | 0.0683425 | 0.367269 | True | 1, 1, 0.5, 0.5 | 1 | 0.183733 | 54.5312 | lost ranking or tie break |
| 5 | gru | 0.338196 | 0.419605 | 0.0811245 | 0.432572 | True | 0.5, 0.5, 1, 1 | 1 | 0.181353 | 43.4677 | selected |
| 6 | transformer | 0.411505 | 0.439452 | 0.13373 | 0.524207 | True | 1, 1, 1, 1 | 1 | 0.20767 | 30.5192 | selected |
| 7 | s4 | 0.353404 | 0.411603 | 0.0840094 | 0.367046 | — | — | — | 0.184101 | 49.1427 | SciPy and upstream HiPPO agreement only. Full S4 upstream comparison unresolved. |
| 8 | s5 | 0.351353 | 0.436227 | 0.107908 | 0.475525 | True | 0.666667, 0.666667, 1, 0.333333 | 1 | 0.184799 | 60.3391 | lost ranking or tie break |
| 9 | mamba2 | 0.351127 | 0.403024 | 0.0695538 | 0.619021 | True | 0.333333, 0.333333, 0.333333, 1 | 1 | 0.181785 | 121.662 | selected |
| 10 | ode-rnn | 0.34381 | 0.428526 | 0.0686051 | 0.424066 | True | 0.5, 1, 1, 0.5 | 1 | 0.182255 | 82.2977 | selected |
| 11 | ou | 0.357495 | 0.406476 | 0.00728533 | 0.536893 | True | 1, 0.333333, 0.333333, 1 | 1 | 0.19622 | 1.58013 | lost ranking or tie break |
| 12 | p40 | 0.451369 | 0.515377 | 0.110176 | 0.303489 | — | — | — | 0.229042 | 24.0352 | unsupported posterior uncertainty |
| 13 | p4d | 0.433707 | 0.492825 | 0.074807 | 0.37698 | — | — | — | 0.220093 | 19.0618 | unsupported posterior uncertainty |
| 14 | p4c | 0.435443 | 0.488716 | 0.0517686 | 0.374562 | — | — | — | 0.218227 | 22.3964 | unsupported posterior uncertainty, ELBO convergence |
| 15 | mamba3 | 0.37664 | 0.483528 | 0.0776043 | 0.538167 | True | 1, 1, 0.666667, 0.666667 | 1 | 0.20143 | 126.717 | lost ranking or tie break |
| 16 | patchtst | 0.367965 | 0.44262 | 0.0862983 | 0.445034 | — | — | — | 0.191662 | 23.7909 | Masked patch transformer component checks only. Upstream PatchTST comparison unresolved. |
| 17 | chronos2 | 0.348494 | 0.391059 | 0.0513905 | 0.346914 | — | — | — | 0.175999 | 26.7929 | anchor |
| 18 | qwen3-8b | 0.350568 | 0.393087 | 0.0450516 | 0.431942 | — | — | — | 0.174561 | 33.5475 | anchor |
| 19 | gru-d | 0.331076 | 0.438883 | 0.0658013 | 0.352869 | — | — | — | 0.179849 | 40.4789 | GRU equivalence only. Full GRU-D decay comparison unresolved. |
| 20 | neural-cde | 0.352169 | 0.427396 | 0.0604851 | 2.67996 | True | 1, 0.5, 0.5, 1 | 1 | 0.182899 | 136.178 | lost ranking or tie break |
| 21 | p4c-gru | 0.379747 | 0.472082 | 0.0407876 | 0.55186 | — | — | — | 0.202886 | 117.692 | unsupported posterior uncertainty, P4C prior unsupported and hybrid component removal evidence pending |

## Environment ranking

Each component contributes one fifth of the mean percentile rank among eligible families. A smaller value is better. The 30-day RMSE and then refit seconds break ties. The spread column measures discrepancy in within-person predictive dispersion. The last bias averages absolute errors stratified by dose and elapsed gap.

| Candidate | Visit RMSE | Calendar RMSE | Calibration | Spread | Dose and gap bias | Mean percentile | 30-day RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| gru | 0.338196 | 0.419605 | 0.0811245 | 0.153668 | 0.194448 | 0.5 | 0.454128 |
| transformer | 0.411505 | 0.439452 | 0.13373 | 0.181481 | 0.207839 | 1 | 0.460118 |
| p4c | 0.435443 | 0.488716 | 0.0517686 | 0.251262 | 0.21943 | — | 0.513921 |
| p4c-gru | 0.379747 | 0.472082 | 0.0407876 | 0.188769 | 0.213508 | — | 0.511373 |

## Fixed-plan sensitivity

Each of 51 patients contributes equally to mean regret. A separate development LSTM provides the simulated reference. A universal schedule was selected on 64 different development patients. Positive paired differences indicate lower regret from the personalized recommendation. Intervals use 2,000 patient bootstrap samples. No outcome represents a clinical effect.

| Model | Modal share | Tied optima | Regret | Universal regret | Shuffled regret | Benefit over universal (95% interval) | Benefit over shuffled (95% interval) |
|---|---:|---:|---:|---:|---:|---|---|
| mixed-ar | 0.294118 | 0 | 0.0813739 | 0 | 0.0800234 | -0.0813739 (-0.0860964 to -0.0769561) | -0.00135048 (-0.00773402 to 0.00493974) |
| boosting | 0.529412 | 0 | 0.0927949 | 0 | 0.0927747 | -0.0927949 (-0.0974861 to -0.087981) | -2.01729e-05 (-0.0059883 to 0.00598372) |
| lstm | 0.54902 | 0 | 0.0316828 | 0 | 0.0326653 | -0.0316828 (-0.0417747 to -0.0217227) | 0.000982541 (-0.0128325 to 0.0149751) |
| gru | 1 | 0 | 0 | 0 | 0 | 0 (0 to 0) | 0 (0 to 0) |
| transformer | 0.666667 | 0 | 0.0314729 | 0 | 0.0321573 | -0.0314729 (-0.0442385 to -0.0198729) | 0.000684494 (-0.0161298 to 0.0178382) |
| s4 | 0.862745 | 0 | 0.0634301 | 0 | 0.0624237 | -0.0634301 (-0.0696821 to -0.0562418) | -0.00100641 (-0.010124 to 0.00840712) |
| s5 | 0.372549 | 0 | 0.0616283 | 0 | 0.0641198 | -0.0616283 (-0.0743276 to -0.0492509) | 0.00249153 (-0.0152303 to 0.0218936) |
| mamba2 | 0.705882 | 0 | 0.0645612 | 0 | 0.0647373 | -0.0645612 (-0.0658252 to -0.0633449) | 0.000176153 (-0.000335619 to 0.000713601) |
| ode-rnn | 1 | 0 | 0 | 0 | 0 | 0 (0 to 0) | 0 (0 to 0) |
| ou | 0.941176 | 0 | 0.0663167 | 0 | 0.0663314 | -0.0663167 (-0.0674824 to -0.0651878) | 1.47064e-05 (-0.000321258 to 0.000407364) |
| p40 | 0.705882 | 0 | 0.069512 | 0 | 0.0698204 | -0.069512 (-0.0713465 to -0.0677587) | 0.000308464 (-0.00085773 to 0.00160287) |
| p4d | 0.980392 | 0 | 0.0711909 | 0 | 0.0712427 | -0.0711909 (-0.0730714 to -0.0694198) | 5.18125e-05 (-0.000609195 to 0.000764632) |
| p4c | 0.960784 | 0 | 0.0709472 | 0 | 0.0708773 | -0.0709472 (-0.0729641 to -0.0690012) | -6.98297e-05 (-0.00113689 to 0.000997235) |
| mamba3 | 0.54902 | 0 | 0.0499143 | 0 | 0.0498412 | -0.0499143 (-0.0570885 to -0.0418069) | -7.30469e-05 (-0.0106392 to 0.0107997) |
| patchtst | 0.960784 | 0 | 0.0626599 | 0 | 0.0626964 | -0.0626599 (-0.0647656 to -0.0594184) | 3.65138e-05 (-0.00374429 to 0.00378444) |
| chronos2 | 0.588235 | 0 | 0.0742837 | 0 | 0.0749787 | -0.0742837 (-0.0806257 to -0.0674498) | 0.000695031 (-0.00670963 to 0.00846352) |
| qwen3-8b | 0.882353 | 0 | 0.00972656 | 0 | 0.00957981 | -0.00972656 (-0.0178198 to -0.00300047) | -0.000146746 (-0.00907715 to 0.00882867) |
| gru-d | 0.843137 | 0 | 0.0100029 | 0 | 0.0111536 | -0.0100029 (-0.0164442 to -0.00376111) | 0.00115063 (-0.00877493 to 0.0111402) |
| neural-cde | 0.294118 | 0 | 0.110659 | 0 | 0.110122 | -0.110659 (-0.113728 to -0.107648) | -0.000537206 (-0.00304977 to 0.00185255) |
| p4c-gru | 0.392157 | 0 | 0.109477 | 0 | 0.109539 | -0.109477 (-0.112249 to -0.106695) | 6.20389e-05 (-0.00194685 to 0.00202589) |
