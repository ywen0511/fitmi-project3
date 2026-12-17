# Development feedback gate

Production revision [26114ecabec1](https://github.com/ywen0511/fitmi-project3/commit/26114ecabec1c9841bd904ae6a3e0e49861e7257). [Encrypted trajectories and intervention traces](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-milestone).

Fresh-process replay matched 6 of 6 paths, 144 of 144 weekly choices and both rounds of plan values through washout and the day-182 assessment. Each twin used the same three development cases. The independent LSTM environment trained on a disjoint half of the development pool.

| Role | Probes | Responsive | Rank changes | Allocation changes | Median contrast span | Maximum span | Maximum repeat difference | Failed checks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU | 384 | 384 | 384 | 28 | 0.01619599 | 0.1430815 | 0 | 0 |
| P4C | 384 | 73 | 220 | 22 | 4.166329e-05 | 0.01516521 | 0 | 0 |
| Environment LSTM | 384 | 384 | 384 | 223 | 0.01606649 | 0.021434 | 0 | 0 |

The positive fixture reversed the preferred task with span 74. The null and the deliberately restored V1 common offset both left the allocation unchanged, with spans 0 and 0. The checker rejected the common offset. All three fixture outcomes matched their specification.

Each probe varies one revealed response at weeks 2, 12 or 22. The span measures the largest change in a pairwise comparison among 64 first-round candidates. Zero checks failed on replay, withheld updates or private-input perturbations. Rank changes include small numerical differences. Responsiveness requires a span exceeding ten times the locked tolerance. Multiple probes come from each person.

This passes the development loop requirement only. The primary posterior diagnostic failed convergence. These tests establish neither improved retained gain nor clinical efficacy.

## Restored fit SHA-256 values

- [GRU](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-development-5) `4c7d71b9c54e20ccb454ad5e86d6ff8cc8ac52fa6ba9c44ababd16ba0708bacd`
- [P4C](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-development-14) `21db808081537b62f76c106611db990e8470ee63d0a72809f79acbb532214338`
- [Environment LSTM](https://github.com/ywen0511/fitmi-project3/releases/tag/results-v2-20261217a-development-4) `c5fc3cf20c7a1530c68970b5c6b69e8bd62d42d3554c43514998788aacdd127b`

## Reproduction

```bash
"$UCB_PYTHON" scripts/v2.py verify milestone
"$UCB_PYTHON" scripts/v2_report.py
```
