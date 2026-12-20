# 2026-12-17 — Bottle assessment features

## Work and tooling

H1 prepared the independent assessment data role, reused the established event detector and target builder, and implemented sealed enrollment, feature sharding and pooling. H2 owns scoring and the release receipt; H3 owns Qwen inference. The coordinator owns release. The fresh and original test inputs remained unopened during implementation.

## Agent failures and corrections

The assigned checkout was outside the default sandbox's writable path; edits used the approved isolated checkout. An initial SSH alias was incorrect and was replaced with the configured `bumbershoot2` alias.

## Human diagnosis and implementation

No human implementation or review is recorded in this H1 log yet.

## Verification and evidence

Python compilation and `git diff --check` passed. BS2 reported both GPUs idle at 2 MiB each and 2.8 TB shared disk space available. Development replay at f886ad6 compared the seven arrays against the locked archived labels and reproduced all 35,404 rows exactly. Hardware qualification passed both BS2 boards with zero relative L2 error and finite outputs; the initial launch failed because the checkout did not yet contain an outputs directory, corrected before dispatch. Nineteen CPU stream/role tests passed, and a synthetic reverse-order combination check recovered the exact positions. After coordinated release, enrollment, both feature worker shards and combination all exited zero. Independent checks after publication confirmed all 7,201 matched roster-to-label mappings, exact t+40 endpoints, chronological membership, no train rows and 64 sampled bitwise global means. See the [feature experiment report](../experiments/bottle-paper-07-features.md) for commands, support, receipt hashes and numerical results.

## Remaining limitations

H1 completed fresh assessment feature extraction only after the verified freeze and release. The feature report records the role, data and output verification; model scoring is owned by H2/H3. The agent performed automated checks; no independent human review of all feature bytes is recorded.
