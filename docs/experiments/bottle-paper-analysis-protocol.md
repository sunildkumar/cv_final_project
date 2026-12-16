# Validation-only paper analysis protocol

Frozen before data analysis, from PAPER-02/02a, 03/03a, 04 and 06 in
[PR #91's ticket queue](bottle-paper-tickets.md). Use continuous v1
development cache and event inventory and the H40 fit-audit checkpoints
(seeds 2026–2028, standard current and MLP forecast, fixed actual-future
teacher and F2 linear future subspace). Use the fit-audit train/validation
membership, published label archive and normalization. No new fitted visual
model, checkpoint selection, GPU, test access or scaling. The validation
estimates are exploratory.

- Rebuild pilot labels and verify exact row, scene, attempt and endpoint
  identity. Reuse all validation preterminal and native-boundary-censored
  scoreable endpoints for streaming; mark unknown targets and absent exact
  future rows separately. Compare reconstructed probabilities against both
  visual archives on the exact matched cohort. For classification and MSE
  use the matched 1,429 windows.
- Warnings use two consecutive scores at or above threshold, exactly 10
  frames apart, issuing at the second endpoint. Replay strictly before the
  first logged terminal; censored episodes stop at the native boundary.
  For each arm average the three visual seed probabilities, or use the
  original smoothed (pre-prior-adjustment) clock failure probability.
  Sweep thresholds 0 to 1 by 0.01 plus an always-silent sentinel. Select at
  false-alarm fractions 0%, 5%, 10% and 20%; primary 10%. Within each budget
  maximize timely-failure fraction, then minimize success false alarms,
  then choose the higher threshold. Keep these fixed in resamples. Report
  issue time relative to confirmation for all alerted failures and timely,
  too early (>2 s), missed, and late if observable. Lead >=0.5 and >=1 s
  fractions use all failures and restrict to the timely horizon. Keep
  censored alert rates separate. Use first endpoint at or after landmarks
  first, 1, 2 and 3 s, and common known-target observable endpoints, with
  no substitution beyond the designated endpoint. For clock classification
  retain the original prior-adjusted decisions and tie rule. Report terminal
  and censoring exclusions and unknown targets.
- Embedding analysis uses MLP-normalized global MSE, matched persistence
  MSE and F2-normalized mean squared projected error per axis. Compare
  forecast deployable head and fixed teacher predicted/actual future.
  Use true-class log-probability minus maximum alternative log-probability
  (equivalent to logit margin). For each seed and error axis, use quartiles
  computed without decisions, using rank boundaries defined by linear
  quantiles. Show means and within-stratum Q4 minus Q1 differences by
  class, 2 s endpoint bands, and lead bins of 10 frames for fail/complete.
  Report support and intervals; undefined cells stay undefined.
- Subtype/phase uses the first-terminal inventory. Phase is before a
  confirmed grasp, from grasp through before logged release, or at/after
  release, with the latter taking precedence. Compare fail assignments to
  continue/complete, false fail by true class and phase, paired visual
  transitions, fixed-teacher rescue/regression, and selected warnings
  by subtype. Keep censoring and recovered misses explicit.
- Scene bootstrap uses 2,000 draws of the sorted 30 validation scenes,
  NumPy default_rng seed 2026, whole scenes, paired across metrics, and
  2.5th/97.5th percentiles of defined draws. Use equally weighted per-seed
  statistics for classification and error analyses, and archive seed-level
  probabilities and results. Warning intervals condition on selected thresholds.
- Case strata use fixed seed 2026: correct causal fail, causal missed fail
  with fixed teacher predicted error/actual rescue, both causal and both
  teacher inputs wrong, causal forecast false fail, and current correct
  shifted to forecast error. Also include fixed-teacher actual degradation
  and an attempt-level streaming miss/false alarm when supported. Use seed
  2026 model decisions for window panels. Draw two cases per stratum from
  distinct scenes when possible, preferring scenes unused by earlier strata;
  retain scarcity and report stratum sizes. Decode current (t−15…t) and
  exact target (t+25…t+40) with distinct labels and marked confirmation.
- Blinded onset cohort before scores: from validation event/footage inventory,
  sample up to three from each logged failure subtype and three successful
  recovered misses, prioritizing distinct scenes. Add up to three validation
  entries from the existing grasp review inventory as an ambiguity-enriched
  control. If that manifest cannot be linked, explicitly report coverage.
  Shuffle and rename videos, with absolute frame indices starting at 0 and
  the same styling for all cases. Review packets omit event subtype,
  confirmation frame, trajectories' IDs and model scores. Keep the
  unblinding map in a separate analyst directory.

## Visible onset rubric and review

Two reviewers independently identify the earliest defensible visible evidence
that is sustained or leads to the eventual observed outcome, using frames at
20 Hz. A missed grasp requires a visible unsuccessful lift or withdrawal
without the bottle following a grasp attempt. A tip requires visible bottle
rotation away from upright that persists or progresses. An off-target drop
requires separation from the gripper and visibly landing or resting away
from the target. Unstable placement requires visible post-release motion or
loss of support. For successful recovery mark the failed pickup and later
successful lift separately. If occlusion, image perspective or ambiguity
prevents a defensible onset, mark it unavailable. Give an inclusive
uncertainty interval when an exact frame is ambiguous, and record evidence
and later recovery. Keep both raw reviews, compare interval intersection,
availability, and subtype, then adjudicate before revealing the map. Report
signed onset minus confirmation in seconds by subtype and recompute lead
time with the same alerts and both interval endpoints. Review packets,
illustrative cases and agreement are separate deliverables.
