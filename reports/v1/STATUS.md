# V1 progress at 2026-12-17 05:59 UTC

8 of 250 cells finished computation. 2 have downloaded, decrypted and reloaded result packages. 6 finished cells await delivery verification. Recorded GPU time for completed cells totals 0.007 hours.

| Family | Expected | Planned | Running | Paused | Failed | Blocked | Computed | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reference | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| diagnostic | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| panel | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 0 |
| select | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| environment | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| native | 2 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| fit | 27 | 24 | 3 | 0 | 0 | 0 | 0 | 0 |
| forecast | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 0 |
| explain | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 0 |
| intervene | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 0 |
| learn | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 0 |
| diverse | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 0 |
| cem | 27 | 27 | 0 | 0 | 0 | 0 | 0 | 0 |
| tune | 12 | 8 | 4 | 0 | 0 | 0 | 0 | 0 |
| policy | 19 | 19 | 0 | 0 | 0 | 0 | 0 | 0 |
| ppo | 12 | 12 | 0 | 0 | 0 | 0 | 0 | 0 |
| control | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| analysis | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| Total | 250 | 233 | 8 | 1 | 0 | 0 | 8 | 2 |

Verification here includes source identity, checksums, decryption, checkpoint reload and recovery round trip. Scientific replay and final acceptance are assessed separately. The study remains open until all mandatory checks pass. See [operating instructions](RUNBOOK.md) and [aggregate results](RESULTS.md).

## Restored encrypted releases

- [reference](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-reference) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-reference-11a96806169a6bc6)
- [posterior-check](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-r1-posterior-check) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-r1-posterior-check-db030b9e0f77cc41)
