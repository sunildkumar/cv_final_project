# 2026-12-15 — Bottle horizons; Expansion

## Work and tooling

Root coordinated four diagnostic studies and an expanded collection. Sol
agents scale3, horizons and physical own collection, horizon and subtype,
and physical probes respectively. Root owns the spatial forecast and launches.

## Human diagnosis and implementation

Sunil asked about sample size and approved the studies and expanded enrollment.

## Agent failures and corrections

Pending qualification and checks.

## Verification and evidence

Original training and validation scenes only for diagnostics. New enrollment
adds 2,300 training and 270 validation scenes with five attempts each.
Preserve scene generation and action noise to isolate size. Keep assessment sealed.

Spatial qualification at 26f14ec on BS2 failed before loading data. The
allocator rejected reset_peak_memory_stats before CUDA initialization.
Select the admitted device first. CPU integration also caught the absent
beta keyword in a loss method and the need for a floating-point tolerance.
The first physical and horizon test attempts encountered uv cache access
and a test import error. Reused the synced environment and fixed the import.

## Evidence update

All 15 horizon fits succeeded. The 2 s baseline and forecast class decisions
matched the earlier saved decisions for every seed. Independently replayed
spatial macro-F1 and physical probe metrics with identical validation rows.
The initial plot obscured coverage labels. Revised it to show paired gain
intervals and counts under the axis. CPU suite passed 606 with nine skips
outside the sandbox after a blocked multiprocessing socket test in sandbox.

- [Horizon and failure analysis](../experiments/bottle-horizons.md)
- [Spatial prediction](../experiments/bottle-spatial.md)
- [Physical probes](../experiments/bottle-physical.md)
- [Scale expansion](../experiments/bottle-scale3.md)

Scale qualification failed on FC0 when the second attempt did not match
the first reset. The temporary record was discarded by the existing code,
so the RGB and physical-state hash checks cannot be distinguished. FC1
twice and FC3 once rejected CUDA model placement. Preserved failed attempts
outside active qualification paths after checking process exit and leases.
FC2 qualified but acquired another user. BS1 passed on four boards but
the host became unreachable through the configured SSH jump and via BS2.
