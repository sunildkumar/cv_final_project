# 2026-11-24 — Synthetic embeddings; Training loader

PR: [#14](https://github.com/sunildkumar/cv_final_project/pull/14).

## Work and tooling

`gru_models` implemented the manifest-backed PyTorch dataset and CPU tests.
`pilot_tickets` independently reproduced loader issues. The lead coordinated
the fixes, ran the integrated suites, and prepared the stacked PR.

## Agent failures and corrections

The loader accepted a copied payload when its identity and timing arrays were
removed, and could accept a shifted future range. The implementer required
payload identity and timing, checked exact future intervals against the source,
and added cross-split latest-clip and observed/future role checks. A negative
test fixture was corrected to exercise the intended width check, and a manual
smoke command was corrected to use the cache's actual exported function name.

## Human diagnosis and implementation

Sunil requested normalized coordinates and split isolation. No human
implementation or review is recorded here.

## Verification and evidence

- 45 focused loader CPU tests passed. The reviewer also ran 65 combined cache
  and loader tests.
- The lead ran `make test-encoder PYTEST_ARGS=-q` on the combined stack with
  147 passing tests and `make test PYTEST_ARGS=-q` with 94 passed and 3 skipped.
- The lead verified a three-split FFV1 export through the fake-encoder cache
  and normalized loader, including the future embedding and mask shapes.

## Remaining limitations

This validates the data path. No full dataset, pretrained cache, or forecasting
fit was run.
