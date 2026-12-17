# FitMi V2.1

Run v2-20261217a started 2026-12-17 14:23:33 UTC. The status milestone is December 19 at 14:23:33 UTC and cutoff December 20 at 14:23:33 UTC. Assignment dbfd771b868eb45c63ee589321cb5ae27b7bb1b2 has SHA-256 f49cc625fc256f0bc2c3b10e10dfec036e4e143157ab75d2c7606b6218b830f9.

No prior V2 job or delivery queue was found. Preserve previous branches, runs and releases. The coordinator and compute host share one uv-managed Python environment and restricted storage. Only the compute host can launch scientific GPU work. The original seven-device allowlist is unchanged. Recheck availability immediately before CUDA initialization and yield to other users. Never reserve a device between workers.

The V1 r1 artifacts are restored for diagnosis only. Old launch and report paths contain a fixed V1 branch, clock, storage root, GPU labels, fold, generator, cardinalities and prose. The separate V2 registry derives eligibility from the new design. Passing an execution or recovery check confers no scientific acceptance.

17 December, 14:45 UTC. The initial unfitted CDE transition with two RK4 steps exceeded the absolute 1e-6 reference threshold at width 64 (2.400e-6). Increased solver resolution to four steps before training. Retained the tolerance, masked long-gap sequence and independent dopri5 reference. Reference comparisons include parameter updates.

14:45 UTC. Dispatch of inner-{10,20}-{0,1} raced the deployment pointer and selected fb83b41 before the sequence module was present. Four import failures before initialization, no optimizer updates or fit artifacts. Kept all original job directories and attempt records under attempts/fb83b41. Started clean attempts for the same four locked cells after verifying deployed revision 76171b7.
