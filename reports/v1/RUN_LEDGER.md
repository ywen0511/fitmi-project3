# V1 execution ledger

Run v1-20261217a started 2026-12-17 05:20:58 UTC. The 48-hour checkpoint is 2026-12-19 05:20:58 UTC and the cutoff is 2026-12-20 05:20:58 UTC. The starting commit is 3f61e47801b854b419a843c2e93635e745642e15. Fold zero was previously examined in V0. No pilot results or scientific parameters are imported.

One authorized RTX host, no Slurm. At intake all eight GPUs were occupied by other users. No reservations. CPU setup proceeds independently. GPU-only work remains pending until a device is available.

05:23 UTC. A second host was authorized and designated for V1 computation. Seven idle devices at intake are candidates subject to launch-time checks. Exclude the occupied eighth device for this run. A private shared filesystem passed the bidirectional marker test. The original host remains the publishing coordinator.

05:41 UTC. GRU was selected on the panel and independently refit using seed 3101. The immutable environment source starts with cd6f726. The encrypted artifact and its record hold the weights, preprocessing and checksum. Freeze this artifact across comparisons. Start the primary models from fresh seeds. Parallel dispatchers use distinct queues and per-cell nonblocking locks. Each GPU worker rechecks its specific device before CUDA initialization.
