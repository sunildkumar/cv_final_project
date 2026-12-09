# 2026-12-08 — Raw token training

## Work and tooling

Codex implemented the Lightning heads and metrics. The data agent extracts
and verifies frozen tokens. The models agent owns leased launches, independent
checks and plots. See the [protocol](../experiments/raw-token-forecast.md).

## Agent failures and corrections

No observed runtime failures at protocol freeze.

## Human diagnosis and implementation

The user chose unprojected tokens and paired future supervision. No manual
verification of the provisional onset labels is claimed.

## Verification and evidence

Nineteen focused CPU tests passed, including identical paired initialization,
shuffle and RNG, first-block gradients, token permutation behavior and exact
four-clip masks. GPU qualification pending.

## Remaining limitations

The tiny test checks wiring. Production metrics and held-out release pending.

## Qualification update

GPU runs completed on the training-only subset. The independent audit checked
masks, losses, ranks, paired seeds and ordering. Larger microbatches did not
consistently improve throughput. Kept the original microbatch. Added exact
mean staging, checksum verification, initial gradient probes and a regression
test exercising the three-arm seal and refusal of altered selections.
Twenty-one focused CPU tests passed. No held-out model scoring yet.
