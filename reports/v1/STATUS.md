# V1 progress at 2026-12-17 06:23 UTC

116 of 250 cells finished computation. 47 have downloaded, decrypted and reloaded result packages. 69 finished cells await delivery verification. Recorded GPU time for completed cells totals 0.119 hours.

| Family | Expected | Planned | Running | Paused | Failed | Blocked | Computed | Verified | Rechecked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reference | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |
| diagnostic | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |
| panel | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 4 |
| select | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |
| environment | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 1 |
| native | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 2 | 2 |
| fit | 27 | 5 | 7 | 0 | 0 | 0 | 15 | 5 | 5 |
| forecast | 27 | 15 | 0 | 0 | 0 | 0 | 12 | 5 | 5 |
| explain | 27 | 16 | 2 | 0 | 0 | 0 | 9 | 5 | 5 |
| intervene | 27 | 16 | 2 | 0 | 0 | 0 | 9 | 5 | 5 |
| learn | 27 | 16 | 2 | 0 | 0 | 0 | 9 | 5 | 5 |
| diverse | 27 | 16 | 2 | 0 | 0 | 0 | 9 | 4 | 4 |
| cem | 27 | 16 | 2 | 0 | 0 | 0 | 9 | 4 | 4 |
| tune | 12 | 0 | 0 | 0 | 0 | 0 | 12 | 4 | 4 |
| policy | 19 | 8 | 0 | 0 | 0 | 0 | 11 | 0 | 0 |
| ppo | 12 | 8 | 0 | 0 | 0 | 0 | 4 | 0 | 0 |
| control | 6 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 |
| analysis | 2 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| Total | 250 | 117 | 17 | 0 | 0 | 0 | 116 | 47 | 47 |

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
- [learn-p4c-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-learn-p4c-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-learn-p4c-1701-5cfa2dfc809b1f9a)
- [diverse-p4c-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-diverse-p4c-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-diverse-p4c-1701-07a840c300fce503)
- [cem-p4c-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-cem-p4c-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-cem-p4c-1701-cfe25f44c0d6cce1)
- [fit-p40-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-fit-p40-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-fit-p40-1701-25553290e0b82d89)
- [forecast-p40-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-forecast-p40-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-forecast-p40-1701-ec9a21adec68d11d)
- [explain-p40-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-explain-p40-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-explain-p40-1701-c32deb03478eb6f7)
- [intervene-p40-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-intervene-p40-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-intervene-p40-1701-46059259804bc370)
- [learn-p40-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-learn-p40-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-learn-p40-1701-fda09e8de74d52a2)
- [diverse-p40-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-diverse-p40-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-diverse-p40-1701-d00c304d7c186d56)
- [cem-p40-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-cem-p40-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-cem-p40-1701-d274558b17f4ef1f)
- [fit-p4d-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-fit-p4d-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-fit-p4d-1701-bd4037f00ca36530)
- [forecast-p4d-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-forecast-p4d-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-forecast-p4d-1701-6b1105ba60daa109)
- [explain-p4d-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-explain-p4d-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-explain-p4d-1701-793ed61bc44405fb)
- [intervene-p4d-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-intervene-p4d-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-intervene-p4d-1701-966b361bf6a9dcaa)
- [learn-p4d-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-learn-p4d-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-learn-p4d-1701-52fbcdec1cf12291)
- [diverse-p4d-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-diverse-p4d-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-diverse-p4d-1701-8774ddea6b60e921)
- [cem-p4d-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-cem-p4d-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-cem-p4d-1701-f2f459c7ec60bfb4)
- [tune-gru-64](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-tune-gru-64) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-tune-gru-64-73d58eb124107c6f)
- [tune-gru-128](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-tune-gru-128) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-tune-gru-128-dd1e7e5ae9c2fae8)
- [fit-gru-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-fit-gru-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-fit-gru-1701-e99e01c3c1edc42a)
- [forecast-gru-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-forecast-gru-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-forecast-gru-1701-50a52543008cee2b)
- [explain-gru-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-explain-gru-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-explain-gru-1701-d5e14272f89fe3f7)
- [intervene-gru-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-intervene-gru-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-intervene-gru-1701-56ba8f299da85310)
- [learn-gru-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-learn-gru-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-learn-gru-1701-98e0ba9681da8a7a)
- [diverse-gru-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-diverse-gru-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-diverse-gru-1701-e7d95866a9977271)
- [cem-gru-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-cem-gru-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-cem-gru-1701-615543eab26b6a87)
- [tune-transformer-64](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-tune-transformer-64) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-tune-transformer-64-bc7d0bfe2ea6e2fe)
- [tune-transformer-128](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-tune-transformer-128) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-tune-transformer-128-5f00bb304e7fa510)
- [fit-transformer-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-fit-transformer-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-fit-transformer-1701-51a9e86f062049ea)
- [forecast-transformer-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-forecast-transformer-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-forecast-transformer-1701-54c4af614b64874b)
- [explain-transformer-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-explain-transformer-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-explain-transformer-1701-3e382a9d5d78f55c)
- [intervene-transformer-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-intervene-transformer-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-intervene-transformer-1701-10bcd3eeea5f5822)
- [learn-transformer-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-learn-transformer-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-learn-transformer-1701-6ee18b365dc774d0)
