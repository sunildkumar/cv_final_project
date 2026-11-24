# 2026-11-24 — Single-example fit; Encoder qualification

PR: [#16](https://github.com/sunildkumar/cv_final_project/pull/16).

## Work and tooling

`gru_models` added configurable XY outputs to the four forecasting models.
`architecture_tickets` implemented the bounded CPU one-example gate and checked
checkpoint reload. `pilot_tickets` prepared the separate Linux CUDA 12.8 lock,
three-split fixture, and guarded encoding command. The lead reviewed the changes,
ran integrated tests, and coordinated qualification through GitHub and SSH.

## Agent failures and corrections

The fit agent's first test run found an unbound local after a finiteness check
was placed at the wrong indentation. The agent corrected it and reran the tests.
The server probe found driver 575.57.08 with CUDA 12.9 support, so the repository's
CUDA 13 environment was unsuitable for this host. The encoder gets its own
CUDA 12.8 environment and the existing server and root locks are preserved.

## Human diagnosis and implementation

Sunil authorized bounded qualification on GPU 0 and requested that server code
be fetched through GitHub. No human implementation or review of this change has
been recorded.
Sunil identified that the PR description omitted the per-model results table
and requested a repository rule to put experimental evidence directly in PRs.

## Verification and evidence

- All four CPU fits reached the tolerance on a fake-embedding fixture and matched
  their predictions after checkpoint reload. The targeted tests also exercised
  step-cap failures, train-only selection, and auxiliary gradient masking.
- `make test-encoder PYTEST_ARGS=-q` passed 198 tests. The core suite passed 94
  tests with 9 optional skips. `uv lock --project encoder-cu128 --check` passed.
- The lead confirmed SSH access, GPU identities, x86-64, glibc 2.35 and managed
  Python 3.12.9 on `floodcity`. Its checkout fast-forwarded through GitHub.
- The qualification wrapper passed Bash and embedded Python syntax checks. Its
  host-local GPU lock is held through occupancy checks and encoding.
- The lead verified real V-JEPA encoding on physical GPU 0 and all four S4 fits
  on the same cached train example. GPU 0 was idle again after qualification.
  The [S4 experiment report](../experiments/s4-single-example-fit.md) records
  the method, exact reproduction commands, artifacts, and measured results.
- Following Sunil's review, the lead moved the detailed results into the
  standalone report, kept the headline table in the PR description, and added
  both requirements to `AGENTS.md`.

## Remaining limitations

The full cache and S5 comparison are outside this qualification. Fitting one
training example can establish plumbing, but cannot establish generalization.
