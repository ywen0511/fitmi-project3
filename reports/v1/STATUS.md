# V1 progress at 2026-12-17 06:02 UTC

60 of 250 cells finished computation. 8 have downloaded, decrypted and reloaded result packages. 52 finished cells await delivery verification. Recorded GPU time for completed cells totals 0.078 hours.

| Family | Expected | Planned | Running | Paused | Failed | Blocked | Computed | Verified | Rechecked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reference | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 |
| diagnostic | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 |
| panel | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 4 | 0 |
| select | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 |
| environment | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 |
| native | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| fit | 27 | 19 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| forecast | 27 | 19 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| explain | 27 | 19 | 0 | 0 | 0 | 0 | 8 | 0 | 0 |
| intervene | 27 | 19 | 1 | 0 | 0 | 0 | 7 | 0 | 0 |
| learn | 27 | 19 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| diverse | 27 | 19 | 1 | 0 | 0 | 0 | 7 | 0 | 0 |
| cem | 27 | 19 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| tune | 12 | 0 | 2 | 0 | 0 | 0 | 10 | 0 | 0 |
| policy | 19 | 17 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| ppo | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| control | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| analysis | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Total | 250 | 170 | 20 | 0 | 0 | 0 | 60 | 8 | 0 |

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
