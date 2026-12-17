# Restored panel feedback

Each comparison uses 786 locked probes across weeks 2, 12 and 22, with warm, cold and observed training histories. The last column counts probes at which the selected allocation changed after both rounds. The same person contributes multiple probes. The cancellation check alone cannot establish improved outcomes.

| Model | Responsive | Independently repeated | Median span | Maximum span | Ranking changes | Allocation changes |
|---|---:|---:|---:|---:|---:|---:|
| [mixed-ar](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-fixed-2) | 786 | 114 | 0.0115965 | 0.0595518 | 786 | 635 |
| [boosting](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-fixed-3) | 785 | 114 | 0.0776295 | 0.582028 | 786 | 644 |
| [lstm](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-fixed-4) | 786 | 114 | 0.0164958 | 0.157799 | 786 | 190 |
| [gru](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-fixed-5) | 786 | 114 | 0.0115784 | 0.0432862 | 786 | 167 |
| [transformer](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-fixed-6) | 786 | 114 | 0.0178105 | 0.0532977 | 786 | 458 |
| [ou](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-fixed-11) | 786 | 114 | 0.0255748 | 0.204017 | 786 | 130 |
| [p40](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-fixed-12) | 587 | 114 | 0.000529654 | 0.153895 | 647 | 87 |
| [p4d](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-fixed-13) | 325 | 114 | 0.000204904 | 0.0817249 | 489 | 80 |
| [p4c](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-fixed-14) | 396 | 114 | 0.000286335 | 0.0941695 | 473 | 91 |
