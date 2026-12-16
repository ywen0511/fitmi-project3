# FitMi Project 3

**Remote research agent: start with [AGENT_HANDOFF.md](AGENT_HANDOFF.md).** It defines the research questions, the order of experiments, the split and observation rules, and the release contract. Work only inside the existing private GitHub project.

This project compares a one-state practice–time P4C twin without a performance ceiling to learned, time-series and language-model alternatives. It tests four digital-twin capabilities and separately evaluates six-month scheduling outcomes in one shared patient simulator.

## Private inputs

Use an authorized environment with Python 3.11, NumPy and an authenticated GitHub CLI. From the repository root run:

```bash
bash scripts/fetch.sh
python -m p3.cohort
python -m p3.splits
```

The separate **assessment-v1** release provides the calibration observations. Read the [data contract](docs/DATA.md) and [operations runbook](docs/OPERATIONS.md). The private **inputs-v1** release contains all 9,703 target episodes, their visit context and the decoded historical P4C reference posterior. Patient timelines remain sensitive after replacing identifiers. Keep the repository private. Do not mirror, fork, send records to an API, or upload to external trackers, file stores or model hubs.

## Status

The input snapshot, reference implementation and execution tools are provided for the GPU agent. Training the new candidates, choosing the environment and running the benchmark are remote work. Historical estimates are reference material only. No scheduling benefit or clinical effectiveness has been established.

