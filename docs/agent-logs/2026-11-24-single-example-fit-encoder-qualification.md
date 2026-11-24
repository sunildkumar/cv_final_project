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
- On `floodcity`, fetched exact commit `c640cd65889528e14d9740cbe8925c7d0990743e`
  from GitHub and ran with uv 0.11.17, Python 3.12.9, torch 2.11.0+cu128, and
  Transformers 5.22.2. Qualified physical GPU 0 (`GPU-99a8056a-a202-2247-a469-58244896e077`)
  on three trajectories and nine clips. The pinned V-JEPA checkpoint produced
  finite `[2,1024]` observed and `[1,1024]` future embeddings per trajectory.
  Wall time was 45.29 s including checkpoint resolution and loading. PyTorch
  peaked at 1.68 GiB allocated and 1.95 GiB reserved. GPU 0 was idle afterward.
- The real-cache S4 gate passed on `train/000000`. Final XY pixel errors and
  optimizer steps were MLP 0.312 (80), GRU 0.425 (29), auxiliary GRU 0.396 (29),
  and transformer 0.261 (68). All predictions restored exactly. The auxiliary
  MSE fell from 6.204 to 0.280.
- Reports and logs on `floodcity` are under
  `~/cv_final_project/outputs/encoder-cu128-qualification.DmAzIx/`. The source
  manifest SHA-256 is `88b521bfbe13905464bfcfbce2125c5ec1b193cf5756899875492b0b69fc81d0`
  and cache manifest SHA-256 is `fa93eaeec5e8c941510c88e2773d0542e4dc21114aaefcd0fa131989b23c892d`.
- Copied the measured errors and optimizer steps into the PR description and
  added the reporting rule to `AGENTS.md`. The S4 run recorded only initial and
  final losses locally. No W&B loss curves exist for it.

## Remaining limitations

The full cache and S5 comparison are outside this qualification. Fitting one
training example can establish plumbing, but cannot establish generalization.
