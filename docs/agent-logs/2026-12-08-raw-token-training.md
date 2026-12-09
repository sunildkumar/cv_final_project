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

The models agent caught a staged archive path bug before production. The
argument parser returned a string, but the integrity check required a Path.
Converted it at the CLI boundary and extended the end-to-end sealed scoring
test to fit the pooled arm through the real staged archive argument. All 21
focused tests passed again. Production pin changed to a196afe.

The orchestration agent coordinated leases with the execution agent, who independently verified all three validation selections, masks and checkpoint hashes. We recorded paired intervals and overfitting in the report. No held-out scores were used here. Follow-up calibration, replication and scaling belong to #64.
