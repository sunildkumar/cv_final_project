# 2026-12-09 — Bottle oracle classification

## Work and tooling

Codex predeclared and implemented the matched actual-future comparison. The
collection agent owned rollout production and labels. The coordinator reviewed
the design and requested matched concatenated heads, an identical regularization
grid, a future-only diagnostic, and intra-only footage. See the
[experiment report](../experiments/libero-bottle-oracle.md).

## Agent failures and corrections

The proposed feature average would discard the temporal identity of the
embeddings. Before fitting, Codex adopted separate current and future slots,
with a duplicated current slot in the baseline and the same model dimensions
and regularization grid in both arms.

The original Codex worker was interrupted before starting an oracle GPU job.
The recovery agent checked the remote sessions and both GPU lock conventions,
then resumed from the exact committed source. The default GitHub SSH route
failed public-key authentication. The authenticated HTTPS Git credential
helper pushed and fetched the same source.

The shared filesystem initially exposed the production manifest on
`bumbershoot2` without the just-published acceptance file. The checksum
preflight stopped before creating a run. A fresh read from both hosts matched
the acceptance hash and the next preflight passed.

The first online fit stopped before saving the first selected checkpoint.
The installed W&B 0.31.2 run object uses the `url` property and raised
`AttributeError` for `get_url()`. The incomplete W&B run and server log were
retained. The retry uses a fresh output directory and the same development
cache, protocol and fitting budget. The correction changes tracking only.
The original run logged the first three candidates and no test results.
[Incomplete W&B run](https://forge.coreweave.com/wandb/cv-final-project/libero-bottle-oracle/runs/fweq17qq).

## Human diagnosis and implementation

No human diagnosis, code, or review recorded.

## Verification and evidence

- CPU verification at `f370d37` passed with 173 tests and 20 skips.
- Independent smoke reconstruction matched all 15 raw grasp, release and
  endpoint records. The source videos passed exact cadence, frame count,
  geometry and intra-only checks. All ten representative current clips matched
  independently decoded physical video prefixes pixel for pixel.
- The pinned encoder on `bumbershoot2` GPU 1 produced the two-attempt cache
  with shape `[2, 2, 5, 1024]`. Cache receipt, shape, finiteness and distinct
  clip fingerprints passed. Both GPU locks were released after exit.
- The collection audit accepted 200 starts and 1,000 attempts. The oracle
  independently matched the dispatch and split-level eligibility checks and
  froze 462 eligible attempts. Development encoding began on the qualified
  physical GPU while the test feature cache was absent.
- After the tracking correction, all 45 development candidates ran. The
  independent audit checked scaling, histories, chosen states and validation
  thresholds, and sealed all 15 checkpoints before test encoding.
- The held-out score covered 60 attempts from 24 scenes. At the primary
  lead, balanced accuracy gained 25.1 percentage points with a paired
  95% interval of +9.1 to +40.9. An independent audit reloaded the sealed
  weights, checked test logits, and verified the metrics and bootstrap.
  Both GPU leases were released, and the final PNG and PDF were inspected.
  [Results and reproduction](../experiments/libero-bottle-oracle.md#held-out-results).

## Remaining limitations

The causal features are aligned using retrospective release, and the oracle
uses actual future video. This comparison estimates information in the recorded
future under this protocol.
