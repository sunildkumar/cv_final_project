# 2026-12-08 — Raw follow-ups

## Work and tooling

Codex extended the training CLI, planned validation-driven comparisons and
added full-active alarm calibration. The models agent coordinates leased
workers. The data agent assesses expansion and provenance. See the
[decision plan and report](../experiments/raw-followups.md).

## Agent failures and corrections

The extension test fixture initially omitted the normalized success field.
Corrected it to match production inventory records. No real data changed.

## Human diagnosis and implementation

The user authorized overnight follow-ups. No new human timing verification
is claimed here.

## Verification and evidence

22 focused CPU tests passed, including rejection of changed held-out scene
membership, paired catalog generation and replay of the frozen threshold.

## Remaining limitations

No follow-up scores at protocol freeze. Earlier test exposure is documented.

The initial extension check assumed token manifests included initial image
hashes. They contain scene hashes and receipt hashes instead. Enforce image
disjointness when present and rely on the data agent's separate receipt-level
audit for this collection. Added local staged-versus-shared tensor equality
coverage. All 23 focused tests passed.

The first repeat contribution implemented and unit-tested paired first-alert
agreement but omitted the helper from the CSV export. A missing-column check
caught this. Added it to the export, exercised the full rescoring path and
verified the counts against an independent direct calculation. All 11 tests
in the raw-token module passed.

The execution agent verified the three initial checkpoints and all pooled seed fits. The training agent reported the first eight completed fits, held active thresholds fixed across repeat annotations and tabulated paired first alerts. The tables contain validation aggregates only. Follow-up jobs remain active.

Added secondary five-annotation scoring before annotation handoff. CPU fixture verifies exact boundaries, point masses, Gaussian midpoint, misses, success alarms and expected Brier decomposition. All choices stay fixed.

All 28 focused tests passed. The verified five-label handoff retained all 101 validation failures. Ran Gaussian and empirical sensitivity on eight completed fits, preserving thresholds and checking full active support and annotation identities.

Added the requested horizon comparison to the same campaign. Bound auxiliary lookup, labels, masks and lead metrics to the configured number of frames. Keep the new output tree separate from legacy 64-frame aggregators.

Added native and common scoring with explicit support checks. Twenty-nine focused tests passed, including unchanged first crossing and inclusive lower warning boundary.

Matched BS2 raw expansion finished. Added reproduction commands and refreshed all three aggregate tables to include this fit. The independent execution audit confirmed the observed and active AP changes.

The data agent independently reconstructed all 36 five-label rows including credit at the inclusive 0.8 s boundary. Added W&B links, tie-aware scene intervals and horizon commands. Parent approved a bounded freeze review, preserving original replication. No test release.

Encoded the 33 identities, cohort hashes and exact whole-family seal checks. Registry coverage fixture passed. No seal created.

All 12 pooled horizon fits finished. Recorded the validation-motivated held-out contrast and independent annotation procedure before test access. Every other candidate remains fixed at registry revision 14a72f4.

Created and locally rehashed the 12-entry pooled catalog at 6ad172a. The
parent reviewed it and explicitly released only those 12 tests, with all
other identities held fixed. The execution agent stages test means and
scores sealed fits. The data agent independently obtains four new blinded
draws per timed failure. The training agent added catalog-bound scoring
and expanded the same paired bootstrap to empirical and minimum-lead
credit. The CPU fixture rejects an altered first timestamp. All 31 focused
tests passed before held-out reporting.

All 12 released GPU tests completed. The execution agent independently reconstructed 21 native/common rows and four mean contrasts. The report records higher realized false alarms on test and uncertainty in the hard minimum-lead effect. Repeated timestamps remain provisional. No pending fit changed.

Reported all nine nested pooled validation fits without changing the pending queue. Refreshed aggregate tables and documented prefix verification and realized local versus shared staging.

Verified and copied the next eight-fit catalog, including six expanded pooled runs, the narrow pooled head and the expanded 190-scene raw head. Test scoring still requires parent release for this catalog.

Parent verified and released only the second eight-entry catalog. Added shared scene resampling across fixed families. The first fixture compared floating interval endpoints exactly, failing at 7e−17. It now checks both against the known value with numerical tolerance. All 32 focused tests passed.

The execution agent independently reconstructed all seven second-release pooled tests. In an interim message I misstated original seed-2026 test active AP as .442. Checking the actual row gave .4536179 and I immediately corrected the message. The report uses .454. Scene intervals preserve paired trajectories and seeds.

The eighth second-release test ran on its matching 4090. Independent verification covered all eight rows and 72 pooled paired intervals. Reported the standalone 190-scene raw result while retaining the original raw comparison gate.

The short pair and shallow control completed. Copied and rehashed their separate whole-family catalogs. Awaiting review before any further held-out scoring.

Parent verified both catalogs and released these three fits. The execution agent independently reconstructed all native/common scores and eight short-pair intervals. Recorded the reversal in native ranking and conditional warning improvement. The primary family remains held.

Both higher-weight validation screens completed. The matched 3090 control passed per-step order and RNG checks. Recorded clipping and hardware caveats. No new tuning was introduced.

All 33 predeclared fits completed. The final catalogs cover six primary
runs, two auxiliary weighting screens and two matched 280-scene scaling
controls. Each retained its original settings and selection. Awaiting
parent review before release.

The final 10 selections passed parent review and were released under the
fixed protocol. The execution agent independently verified all four 3090
tests and matched eight AP/BCE traces over 907 epochs against W&B. All 33
validation fits are represented in the refreshed tables.

After scoring, added a descriptive paired scene interval for the original
observed-support primary AP endpoint. Existing common-window contrasts
remain unchanged. The added interval skips comparisons across different
native horizons. No selection or threshold was changed.

All 33 tests finished under the seven reviewed catalogs. Independent checks
matched all test W&B metrics and the original 200 paired interval rows.
Failure GPU leases were released. The primary result and weight, scale and
depth controls are reported in raw-held-out-attention.md.

The independent reviewer also matched the 23 descriptive native observed
intervals. All 223 final rows now have independent reconstruction. Local
report links and git diff whitespace checks passed.
