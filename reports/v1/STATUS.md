# V1 progress at 2026-12-17 05:51 UTC

72 of 208 cells finished computation. 30 have downloaded, decrypted and reloaded result packages. 42 finished cells await delivery verification. Recorded GPU time for completed cells totals 0.092 hours.

| Family | Expected | Planned | Running | Paused | Failed | Blocked | Computed | Verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reference | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| diagnostic | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| panel | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 4 |
| select | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| environment | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| native | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 0 |
| fit | 21 | 12 | 0 | 0 | 0 | 0 | 9 | 4 |
| forecast | 21 | 12 | 0 | 0 | 0 | 0 | 9 | 4 |
| explain | 21 | 12 | 0 | 0 | 0 | 0 | 9 | 1 |
| intervene | 21 | 12 | 0 | 0 | 0 | 0 | 9 | 1 |
| learn | 21 | 12 | 9 | 0 | 0 | 0 | 0 | 0 |
| diverse | 21 | 21 | 0 | 0 | 0 | 0 | 0 | 0 |
| cem | 21 | 12 | 9 | 0 | 0 | 0 | 0 | 0 |
| tune | 12 | 0 | 0 | 0 | 0 | 0 | 12 | 12 |
| policy | 19 | 8 | 1 | 0 | 0 | 0 | 10 | 0 |
| ppo | 12 | 8 | 0 | 0 | 0 | 0 | 4 | 0 |
| control | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| analysis | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| Total | 208 | 117 | 19 | 0 | 0 | 0 | 72 | 30 |

Verification here includes source identity, checksums, decryption, checkpoint reload and recovery round trip. Scientific replay and final acceptance are assessed separately. The study remains open until all mandatory checks pass. See [operating instructions](RUNBOOK.md) and [aggregate results](RESULTS.md).

## Restored encrypted releases

- [reference](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-reference) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-reference-19bbc33167a73c3a)
- [posterior-check](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-posterior-check) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-posterior-check-8382f310d56c775a)
- [panel-p4c](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-panel-p4c) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-panel-p4c-08f40a254ab003f8)
- [panel-gru](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-panel-gru) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-panel-gru-0c81da270c2eed91)
- [panel-transformer](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-panel-transformer) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-panel-transformer-e03b88af17d608e7)
- [panel-residual](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-panel-residual) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-panel-residual-a7b6b1e8d9a318a0)
- [selection](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-selection) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-selection-b06b85782cb25873)
- [environment](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-environment) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-environment-f912915f43c0e2a5)
- [tune-gru-64](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-tune-gru-64) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-tune-gru-64-8cc7806edf28410e)
- [tune-gru-128](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-tune-gru-128) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-tune-gru-128-63c478e3fa36c4f8)
- [tune-transformer-64](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-tune-transformer-64) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-tune-transformer-64-ec30ba53f8bfb8a3)
- [tune-transformer-128](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-tune-transformer-128) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-tune-transformer-128-516fa57a63589031)
- [fit-transformer-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-fit-transformer-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-fit-transformer-1701-8493c13076c82c96)
- [forecast-transformer-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-forecast-transformer-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-forecast-transformer-1701-200c884e13988bd1)
- [tune-mamba3-64](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-tune-mamba3-64) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-tune-mamba3-64-770d11dd5fb2c7c5)
- [tune-mamba3-128](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-tune-mamba3-128) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-tune-mamba3-128-57d6675b0706156b)
- [tune-patchtst-64](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-tune-patchtst-64) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-tune-patchtst-64-1cba802f4d82785d)
- [tune-patchtst-128](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-tune-patchtst-128) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-tune-patchtst-128-fdac08de0509e89c)
- [fit-patchtst-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-fit-patchtst-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-fit-patchtst-1701-8ed50106598c0c85)
- [forecast-patchtst-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-forecast-patchtst-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-forecast-patchtst-1701-5b42f6297eb11b97)
- [tune-chronos-64](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-tune-chronos-64) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-tune-chronos-64-65c164400d34a75d)
- [tune-chronos-128](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-tune-chronos-128) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-tune-chronos-128-204242b6112d8e5b)
- [fit-chronos-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-fit-chronos-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-fit-chronos-1701-0570376024856a75)
- [forecast-chronos-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-forecast-chronos-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-forecast-chronos-1701-8b2f01899dc6f06a)
- [explain-chronos-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-explain-chronos-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-explain-chronos-1701-1484e1979992605e)
- [intervene-chronos-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-intervene-chronos-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-intervene-chronos-1701-57c8ea7606a94830)
- [tune-qwen-64](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-tune-qwen-64) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-tune-qwen-64-0e8756277bef63f4)
- [tune-qwen-128](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-tune-qwen-128) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-tune-qwen-128-cda2ddfd4ac3d8ec)
- [fit-qwen-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-fit-qwen-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-fit-qwen-1701-164451f68bfd8a5a)
- [forecast-qwen-1701](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v1-20261217a-forecast-qwen-1701) and [recovery](https://github.com/ywen0511/fitmi-project3/releases/tag/recovery-v1-20261217a-forecast-qwen-1701-1f31775eb2431ce6)
