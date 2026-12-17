# FitMi Project 3

**Remote research agent: start with [AGENTS.md](AGENTS.md).** It defines the research questions, the order of experiments, the split and observation rules, and the release contract. Work only inside the existing GitHub project.

This project compares a one-state practice–time P4C twin without a performance ceiling to learned, time-series and language-model alternatives. It tests four digital-twin capabilities and separately evaluates six-month scheduling outcomes in one shared patient simulator.

## Private inputs

Use an authorized environment with uv, Python 3.11, Git and GitHub CLI. Public inputs can be downloaded without signing in. Training can start with read access and encrypted publication waits for coordinator write permission. All pilot tasks use one shared uv environment named `ucb_proj`. Run the CPU preflight from the repository root.

```bash
bash scripts/bootstrap.sh
source scripts/ucb_env.sh --require
```

The separate **assessment-v1** release provides the calibration observations. Read the [data contract](docs/DATA.md) and [operations runbook](docs/OPERATIONS.md). The **inputs-v1** release contains all 9,703 target episodes, their visit context and the decoded historical P4C reference posterior. Patient timelines remain sensitive after replacing identifiers. The original inputs are unencrypted and visible if the repository is public. New result and recovery uploads use encrypted assets in either visibility mode. See [key custody and storage limits](AGENTS.md#storage-release-keys-and-disk-limits). Do not mirror, fork, send records to an API, or upload to external trackers, file stores or model hubs.

## Status

The input snapshot, reference implementation and execution tools are provided for the GPU agent. Training the new candidates, choosing the environment and running the benchmark are remote work. Historical estimates are reference material only. No scheduling benefit or clinical effectiveness has been established.

