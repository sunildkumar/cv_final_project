# Scale3 throughput diagnostic

Review the active [Scale3 collection](bottle-scale3.md) without changing
its protocol or dispatch. Identify what limits per-scene throughput and
why the Floodcity qualification rejected its reset check. Inspect the
collector, policy inference, simulator reset, and receipt requirements.

Rank changes by implementation and qualification effort, likely time
saved, and whether already running workers and sealed parts can be
retained. Evaluate safe intra-worker parallelism and batched inference
under a single device lease. Use source and recorded evidence only. No
launches, GPU tests, collection edits, or relaxed acceptance bounds.
