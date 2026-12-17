# Restricted execution

Use the approved coordinator checkout with the restricted configuration in .git/start. Its shared V2_ROOT contains a separate pinned clone per commit, records, restored exports and input links. Use the same absolute UCB_PROJ_ENV on the compute host. Never print credentials, patient rows or worker logs in reports.

```bash
umask 077
source .git/start
source scripts/ucb_env.sh --require
uv pip check --python "$UCB_PYTHON"
bash scripts/fetch.sh
"$UCB_PYTHON" -m p3.splits
"$UCB_PYTHON" scripts/v2.py plan
"$UCB_PYTHON" scripts/v2.py status
"$UCB_PYTHON" scripts/v2_report.py
```

For scientific jobs use the pinned revision on the compute host with the restricted compute configuration, offline environment and original device allowlist. Set CELL to a locked ID. For a new job use the reviewed deployed revision. Resume only the recorded revision and only when the worker has exited. The launcher checks dependencies, device occupancy and a per-cell lock.

```bash
source "$V2_ROOT/compute"
"$UCB_PYTHON" scripts/v2.py preflight
"$UCB_PYTHON" scripts/v2.py run "$CELL" --watch
"$UCB_PYTHON" scripts/v2.py resume "$CELL" --watch
```

Only the coordinator runs the single publication process. It encrypts recovery and results separately and checks downloads before cleanup. The coordinator uses the repository and V2 branch guards.

```bash
"$UCB_PYTHON" scripts/v2.py publish --watch
"$UCB_PYTHON" scripts/v2.py verify "$CELL"
```

The original commands for reference comparisons use scripts/v2_arch.py, scripts/v2_structured.py, scripts/v2_continuous.py and scripts/v2_selective.py with argument 9 or 15 for the latter. Run the latter on the approved compute host with the availability guard enabled. See [compute accounting](COMPUTE.md) for encrypted release links.
