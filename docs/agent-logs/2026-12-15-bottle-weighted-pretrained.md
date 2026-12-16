# 2026-12-15 — Bottle weighting; Pretrained prediction

## Work and tooling

Root prepared initial launch and verification work directly and handled
job admission and result collection. After Sunil directed that all work
have documented tickets and be delegated, the horizons agent recorded
owners, acceptance criteria, and the verification queue before proceeding
with F2 result reporting and draft PR preparation. The horizons agent
implemented and verified linear importance weighting. The physical agent
owns the pretrained predictor report and validation. The trajectory agent
owns the I8 single-video PCA. The scale3 agent monitors the separate expanded
development collection. See the [ticket queue](../bottle-forecasting-backlog.md).

## Human diagnosis and implementation

Sunil proposed weighting embedding loss with linear classifier coefficients
and retained the vision-only constraint. The experiment compares a learned
weight vector with uniform weights and a shuffle to test the value of
associating each weight with its original coordinate. Sunil required
documented tickets before delegated work proceeded. No human score replay
or model implementation is recorded here.

## Agent failures and corrections

Two earlier JEPA qualification attempts on Floodcity GPUs stopped before
fitting. They encountered CUDA memory initialization or feature allocation
failures. The implementation now initializes CUDA before measuring memory.
The initial released-mask assumption also needed correction. Inspection
found the learned 384-value mask at slot 0 and zeros at the other indices.
The revised adapter uses slot 0 and verifies native parity. The team moved
the transfer study to a qualified explicit CPU path. Earlier GPU attempts
provide no transfer scores. See the [transfer protocol](../experiments/bottle-jepa.md).

The CPU uniform F2 forecasts reproduced the historical GPU H40 membership
while matching only 91.39–93.35% of its decisions. The report draws its
paired differences from the internally matched CPU controls.

## Verification and evidence

The project suite passed 613 tests and skipped 9. Focused CPU fixtures
also exercised fixed fitting, coordinate centering, loss controls, and
the bootstrap. The horizons agent replayed all three F2 probability
archives, confirmed saved scores and intervals, checked every validation
membership field against H40, and verified exact weight permutations and
unit means. The design and measured outcomes appear in the
[F2 report](../experiments/bottle-weighted.md). It uses 700 training and
30 validation scenes and 1,429 matched development validation windows.
No test data was accessed.


## I8 trajectory

The trajectory agent froze the selection and projection rules before coding,
then used Git, SSH, locked uv, PyTorch and NumPy for Bumbershoot2 CPU replay
and Matplotlib for the local figure. The first render placed the horizontal
axis label over the legend and overlapped two time labels. The agent moved
the labels and inspected the corrected render.

The CPU replay regenerated the released labels from the event inventory,
matched all 1,429 saved validation row IDs, and recovered standardized MSE
0.41594258 versus 0.41594255 in the fit audit. The trajectory agent checked
the selected source video against its cache SHA-256 and 20 Hz receipt and
confirmed exact 40-frame offsets for all 11 target pairs. Training-only PCA
retained 34.28% of training-current variance in two components. The CPU
suite independently returned 613 passed and 9 skipped. No human verification
of I8 is recorded. [I8 report](../experiments/bottle-trajectory.md)

## C1b cohort trajectories

The trajectory agent documented the eligibility, distance controls and
bootstrap before execution. The lead reviewed the protocol and requested
that the figure disclose late-terminal selection and the effect of scene
appearance. The trajectory agent used locked uv, PyTorch and NumPy for
the pinned Bumbershoot2 CPU replay and Matplotlib for the figure.
The agent increased the separation between the legend and axis labels
after inspecting the first render.

A separate raw-cache check verified 27 unique scene identities, exact
endpoints for all 135 matched pairs, the plotted PCA coordinates and the
absolute distances at every origin. The cohort retained 22 successes and
five tip failures with terminal confirmation after 4.75 s. Within-rollout
distances were smaller in both groups. Cross-outcome contrast intervals
included zero. No human verification or test access is recorded.
[C1b experiment report](../experiments/bottle-trajectory-cohort.md)

## C2c future state readouts

The horizons agent committed the ticket and frozen protocol before writing
the probe. Root approved the protocol before fitting and requested
reconciliation with the earlier terminal-tip diagnostic. The agent reused
the receipt and telemetry checks and frozen forecast inference, then ran
the study on Floodcity CPU with three threads. The first SSH alias timed
out before the run. The working Floodcity alias connected, and the pinned
worker and replay exited successfully.

Eight focused CPU tests passed. The initial full-suite attempt could not
start the PyTorch shared-memory manager and the offline W&B worker under
the sandbox. The same full-suite command outside the sandbox passed 665
tests and skipped 6. Local replay exactly matched the server summary and
all validation membership fields in the physical and two-second archives.
All 84 terminal-tip failure windows belonged to the 194 future tilt
positives. The readout metric increased for support, and the agent
documented the post-hoc association with elapsed time. No test data or
human result replay is recorded. [C2c experiment report](../experiments/bottle-future-events.md)

## P0.1 and P0.2 oracle diagnostics

The trajectory agent froze the protocol before implementation. The lead
reviewed the planned FP64 class centering, rank check, and absolute error
comparisons. The trajectory agent used locked uv, PyTorch and NumPy for
the Bumbershoot2 CPU replay and Matplotlib for the inspected figure.
The independent check initially applied zero absolute tolerance to the
basis orthogonality check and flagged an off-diagonal rounding difference
of 3.33 × 10⁻¹⁶. It passed using the production check's 10⁻¹² tolerance.

The replay checked both frozen oracle sources, the released labels and
exact 40-frame pairs, all 66 seed/arm/alpha scores, and 2,000 shared
bootstrap and permutation draws. It reproduced 78.91% macro-F1 for the
separate trained current-only baseline on the matched rows. The local
verification returned three focused tests and 640 full-suite tests
passed, with nine skipped in the full suite. No human score replay or
test-scene access is recorded.
[P0.1/P0.2 report](../experiments/bottle-oracle-diagnostics.md)

## P0.3 and P0.4 phase diagnostics

Sunil approved the CPU diagnostics on the fixed continuous v1 development
cohort. The phase diagnostics agent froze the protocol in `52a4b35`
before implementing either ticket. The lead reviewed the protocol and asked
that empirical probabilities and class-adjusted decisions be kept distinct.
The phase diagnostics agent used PyTorch, NumPy and locked uv on Floodcity
CPU, W&B for the deterministic elapsed-time fit, and Matplotlib for the
inspected figure. No additional human diagnosis or implementation is recorded.

A synthetic reconstruction test exposed an integer output buffer when a
stratum had no windows. The phase diagnostics agent changed it to a float
buffer and confirmed that the empty stratum yields undefined bootstrap draws.
The focused and related CPU test run passed all 21 tests. All reconstructed
label arrays and archived assessment row, scene and class identities matched.
All three checkpoint replays matched audit MSE within 6.0e-8 and the
current-only scores matched within 1e-12. A separate calculation from the raw
NPZ reproduced every elapsed-time decision, the clock confusion matrix and
both matched MLP error estimates.

The joint elapsed-time sensitivity retained 73 failure and 168 completion
windows. The phase diagnostics agent documented this limited support in the
report and inspected the generated figure. The CPU run used source
`99aefaaa9ab3e369dd268a93a3e063b5ea6b9a28`. No reserved test evaluation
was performed. [P0.3/P0.4 report](../experiments/bottle-phase-diagnostics.md)


## E6 completion

The physical agent used SSH and NumPy for a read-only replay of the
Bumbershoot2 CPU build at `b71bf11447d8c00058cc23b455c9ac9ce38915d3`.
The proof-gated continuation and build both exited 0. The agent independently
matched all 1,429 validation rows against released labels, replayed metrics
from five probability arrays, reconciled 85 logged fit epochs, checked
native parity and frozen and updated parameter fingerprints, and computed
paired macro-F1 and failure recall on 2,000 scene draws. Sunil authorized
finish and reporting on the existing fit. No human score replay or reserved
test access is recorded. [E6 report](../experiments/bottle-jepa.md)

## Stacked PR merge review

- **M1 — Integration and preservation.** Verify the current main and #82–90
  stack ancestry, repository hygiene, hosted checks and review state, and
  run the locked CPU suite on the combined tree. Identify a merge method
  that preserves incremental history and excludes #37.
- **M2 — Data, cache, and worker review.** Inspect the changed data paths,
  cache and provenance controls, checkpoint and worker behavior, and split
  isolation. Record any defects and focused verification.
- **M3 — Models and evidence review.** Inspect model and evaluation changes,
  compare reported evidence with its recorded scope, and verify material
  findings with focused CPU checks where available.

### M1 integration findings

The merge-review agent fetched the nine GitHub heads and main over HTTPS.
Main `198e77a` was an ancestor of every head, each head was an ancestor of
the next, and the original #90 head `4cf5c74` contained all 76 stacked
commits. Both #37 changes were absent by ancestry and patch ID. The history
contained only source, tests, scripts, and documentation, with no binary
diffs or matches for known token, private-key, or credential patterns in
added lines. GitHub reported no review requests or threads and allowed
merge commits with automatic branch deletion disabled.

Core CI for #89 and #90 failed while encoder, Hub, and GitGuardian passed.
The #90 log showed six test modules importing optional PyTorch during core
collection. The merge-review and model-review agents added the existing
optional dependency guards where model tests require PyTorch. The data-review
agent handled the Scale3 cache path so its CPU checks can run with core
dependencies. The first local reproduction used an encoder-enabled
environment, so it missed the core dependency issue. Verification uses
separate environments for core, encoder, Hub, and offline W&B.

The final local CPU runs passed 336 core tests (70 skipped), 642 encoder
tests (9 skipped), and 39 Hub tests (1 skipped). Running the full encoder
suite with offline W&B and the existing optional training environment passed
694 tests (4 skipped). The combined tree passed `git diff --check`.

### M2 data and worker findings

The data-review agent found that the Scale3 cache accepted the correct
number of scenes without checking frozen scene membership and that the
weighted worker could leave an active stage after an environment setup
failure. Commit `f270919` validates the original and expansion cohort IDs,
makes the optional imports lazy on the Scale3 cache path, and runs worker
environment setup before recording an active stage. Synthetic regression
checks and the core and encoder suites covered the changes. No live
worker or new cache was run during this review.

### M3 model findings

The model-review agent found that the V-JEPA transfer loader checked tensor
shapes but could accept a different same-shaped predictor. Commit `a89aff3`
checks the pinned predictor configuration before transferring weights and
adds a regression check for a mismatched activation configuration. The
experiment report records the configuration contract. CPU verification used
synthetic inputs without obtaining a checkpoint or refitting any model.
