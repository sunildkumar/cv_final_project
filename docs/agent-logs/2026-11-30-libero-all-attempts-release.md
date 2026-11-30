# 2026-11-30 — LIBERO all-attempts release

PR [#32](https://github.com/sunildkumar/cv_final_project/pull/32)

## Work and tooling

Sunil asked for the dataset and a coded publication workflow. Codex added
a sealed release scope, built the VideoFolder inventory on floodcity,
and implemented publication with pinned readback and a persistent receipt.

## Agent failures and corrections

The initial package followed the nine-task quota-selected scope. Sunil
clarified that task 4 and every generated production rollout should be
included. Codex built a separate all-attempts release and preserved the
original collection receipts and outcomes.

## Human diagnosis and implementation

Sunil directed inclusion of all recorded attempts, chose publication under
his Hugging Face account, and configured the server login.

## Verification and evidence

- CPU tests exercised scoped packaging, the original full-quota path,
  inclusion of a budget-exhausted task, and retries after a readback error.
- The local VideoFolder dataset loaded 1,073 rows and matched all original
  attempt identities and outcomes. The audit decoded 20 representative clips.
- [Release report and reproduction commands](../experiments/libero-all-attempts-release.md)

## Remaining limitations

Experimental splits remain unassigned. Embeddings and model fitting are
later steps. Publication evidence must identify the immutable Hub revision.
