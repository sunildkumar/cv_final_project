# 2026-12-15 — Bottle holdout; Preparation

PR [#95](https://github.com/sunildkumar/cv_final_project/pull/95).

## Work and tooling

The owner authorized PAPER-07 preparation while preserving both sealed
partitions. The parent Codex agent assigned the checklist and verification.
The preparation agent audited development-only source and artifact paths,
wrote the release checklist and a bounded verification command, and used
GitHub CLI and BS2 CPU. The #92 and #93 operators reported development
status and did not work on the holdout. The user retains authority over
final comparisons and the explicit fresh-cohort release.

## Agent failures and corrections

The preparation ticket first committed on `codex/paper-guidance` because
the workdir binding was unset. The agent copied that commit to the intended
`codex/paper-freeze` branch, then restored the original pointer to
`6842d64` with the parent agent's approval and a compare-and-swap check on
the exact old commit. Only the unchanged accidentally added file was removed.
Original tracked and untracked changes were preserved, confirmed by the same
three-path status before and after the correction.

Archive inspection identified different field names for the Qwen manifest
and a seed field missing in the historically saved matched forecast head.
The verifier uses the true archived endpoint and row keys. For the spatial
forecast head it binds the seed to the source directory and configuration
and verifies the selected head epoch and file hash.

The initial BS2 artifact audit rejected the standard global normalization
file because the verifier incorrectly required exactly two fields. The
archived file also stores nullable grid metadata. The corrected check
validates exactly the global mean and scale tensors consumed by the scorer
and retains the digest of the whole file.

## Human diagnosis and implementation

No new human implementation or independent research review is recorded.
The parent authorized the scoped pointer recovery after the ticket was
preserved. The owner has not released the fresh cohort.

## Verification and evidence

See the [verification report](../experiments/bottle-paper-07-preflight.md) and
[candidate checklist](../experiments/bottle-paper-07-candidate.md). The command
does not accept any dataset input path from the caller. It uses exact named
development artifacts only and returns an evidence report with release
withheld. The metadata verifier did not open feature payloads. The separate CPU
replay verified and read exactly the two approved development pooled
payloads, restored the original train-only stats, and matched all stored
validation decisions for the three seeds in each spatial arm. The
later raw trace opened only two approved development videos and reused
archived GPU receipt evidence to verify 24 end-to-end subset decisions.
The BS2 focused intake, verifier, label and clock suite passed 31 tests
at the raw trace source. No fresh or old assessment file, new GPU task,
model fitting or tracking service was accessed.

## Remaining limitations

Cached-feature scoring parity and exact train-only spatial normalization
and bounded development raw-video parity are now verified. The later
assessment executor still requires acceptance for its separate role and
specific hardware/runtime profile. No final arm selection, sealed run plan,
or release exists. Optional controls and reviewers' onset package
have independent dependencies.

The independent review found that the first raw trace inherited a prior
whole-file verification without rebinding the open NPY payloads. The
corrected trace rehashes both files and samples through the same open file
handles, checks for mutation during both operations, and matches the
sampled hashes to the earlier trace. The paired-grid/global mutation
regression and 18 related tests passed on BS2. The corrected replay exited
zero. The candidate now defines the 40-frame bound as timely, retains
too-early first alerts, and distinguishes pre-confirmation and native
censoring risk time. No release or test access occurred.

After #92 and #93 completed, the agent bound the final validation receipts
on BS2 CPU. Checks covered the 18 supervised archives and checkpoint/config
identities, both extraction shard receipts, and all six Qwen ledgers and
completion records. The candidate now enumerates the proposed defaults
with no inferred owner approval. PAPER-05a requires separate latest-frame
encoding if released. There was no new inference, fitting, GPU job, or
assessment access.

The final preparation extension qualified create-once and exact-resume
behavior using the six existing matched-spatial development archives.
The BS2 run separated start and finalization into distinct invocations,
matched the published paired point/interval and counts, and rejected a
second finalization. The 20 focused receipt/intake/preflight tests and
six historical scorer compatibility tests passed. No model inference,
new experiment, or assessment data access occurred.

The integration audit found a conflict between the #95 scorer signature and
the finalized #92 scorer. The correction uses byte-identical #92 source and
its explicit contrast API. Git merge-tree accepted both branches without a
conflict. The initial receipt stays in its original directory. The new
code hashes required a fresh development receipt, whose matched counts and
estimates were identical. All 26 targeted server tests passed and duplicate
finalization was rejected again.
