# V1 progress at 2026-12-17 06:07 UTC

92 of 250 cells finished computation. 18 have downloaded, decrypted and reloaded result packages. 74 finished cells await delivery verification. Recorded GPU time for completed cells totals 0.093 hours.

| Family | Expected | Planned | Running | Paused | Failed | Blocked | Computed | Verified | Rechecked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reference | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |
| diagnostic | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |
| panel | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 4 |
| select | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |
| environment | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |
| native | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 2 |
| fit | 27 | 18 | 0 | 0 | 0 | 0 | 9 | 2 | 2 |
| forecast | 27 | 18 | 0 | 0 | 0 | 0 | 9 | 2 | 2 |
| explain | 27 | 18 | 0 | 0 | 0 | 0 | 9 | 2 | 1 |
| intervene | 27 | 18 | 0 | 0 | 0 | 0 | 9 | 1 | 1 |
| learn | 27 | 18 | 1 | 0 | 0 | 0 | 8 | 0 | 0 |
| diverse | 27 | 18 | 0 | 0 | 0 | 0 | 9 | 1 | 1 |
| cem | 27 | 18 | 6 | 0 | 0 | 0 | 3 | 0 | 0 |
| tune | 12 | 0 | 0 | 0 | 0 | 0 | 12 | 0 | 0 |
| policy | 19 | 8 | 1 | 0 | 0 | 0 | 10 | 0 | 0 |
| ppo | 12 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 |
| control | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| analysis | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Total | 250 | 150 | 8 | 0 | 0 | 0 | 92 | 18 | 17 |

Verification here includes source identity, checksums, decryption, checkpoint reload and recovery round trip. Scientific replay and final acceptance are assessed separately. The study remains open until all mandatory checks pass. See [operating instructions](RUNBOOK.md) and [aggregate results](RESULTS.md).

## Restored encrypted releases

- [reference](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-reference) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-reference-11a96806169a6bc6)
- [posterior-check](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-posterior-check) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-posterior-check-db030b9e0f77cc41)
- [panel-p4c](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-panel-p4c) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-panel-p4c-87dba4aa6781cc65)
- [panel-gru](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-panel-gru) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-panel-gru-caaf1ae828deed80)
- [panel-transformer](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-panel-transformer) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-panel-transformer-7b7e8c65e946a182)
- [panel-residual](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-panel-residual) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-panel-residual-1a079ce7022baa99)
- [selection](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-selection) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-selection-c64b2aa5a3aa921a)
- [environment](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-environment) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-environment-19c433c791a2fa5d)
- [native-chronos](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-native-chronos) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-native-chronos-6ee351faefe5147a)
- [native-qwen](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-native-qwen) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-native-qwen-b7a1099a1b963956)
- [fit-p4c-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-fit-p4c-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-fit-p4c-1701-0d414ca9d83637af)
- [forecast-p4c-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-forecast-p4c-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-forecast-p4c-1701-53036eb5d80da59e)
- [explain-p4c-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-explain-p4c-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-explain-p4c-1701-296f0ff766731685)
- [intervene-p4c-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-intervene-p4c-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-intervene-p4c-1701-991fcc8a0b82c05c)
- [diverse-p4c-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-diverse-p4c-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-diverse-p4c-1701-07a840c300fce503)
- [fit-p40-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-fit-p40-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-fit-p40-1701-25553290e0b82d89)
- [forecast-p40-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-forecast-p40-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-forecast-p40-1701-ec9a21adec68d11d)
- [explain-p40-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-explain-p40-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-explain-p40-1701-c32deb03478eb6f7)
