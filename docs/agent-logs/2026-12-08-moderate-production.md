# 2026-12-08 — Moderate production

Sunil selected moderate placement with five independent native draws per scene. The collection agent adapted the pilot schedule and retained raw reset images at the encoder agent’s request to avoid future-dependent compression artifacts. Collection uses Git, uv, SSH and tmux. Verification and failures are recorded below as work proceeds.

[PR #55](https://github.com/sunildkumar/cv_final_project/pull/55) · [Experiment](../experiments/task3-moderate.md)

Floodcity was occupied. Five leased Bumbershoot workers collected all 1,000 episodes. The local annotation loop used the existing #49 prompt, with namespaced review IDs and a separate ledger. The first audit during collection stopped on an expected missing receipt. Running it again after completion verified all receipts and disjointness against older records. The CPU suite passed 199 tests with 27 skipped. Local and shared final label hashes matched. All timeout IDs and video hashes matched. There were 46 unresolved responses. No human review or timing-accuracy verification is claimed.
