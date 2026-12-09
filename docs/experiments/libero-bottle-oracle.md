# Matched actual-future oracle for LIBERO Goal 2

## Question and frozen protocol

Does observed video at a fixed future offset add information about stable
upright placement beyond video available at a pre-release cutoff? The endpoint
is the collection's audited binary stable upright supported placement at
release +2.0 s. Release is retrospectively detected from simulator contacts.
The lead times define an event-aligned evaluation and require a known release
time to construct. Oracle inference uses actual future RGB.

- **Data.** New LIBERO Goal 2 collection from the bottle-data study. Each group
  is one independently generated initial scene. Freeze the receipt manifest
  and rank all group IDs by SHA256 of the UTF-8 string `2026:<group_id>` before
  filtering. Assign the first 70% to train, the next 15% to validation and
  the remaining 15% to test, rounding both boundaries down. Require both
  labels per split. An episode must have a measured target, 16 native frames
  ending at each current cutoff, and 16 frames ending at each oracle cutoff.
  Use the intersection across all arms and leads. Report attrition by reason.
- **Inputs.** Agentview, 256 × 256, contiguous 20 Hz. Cutoffs are
  `release_frame - [4, 8, 16, 32, 40]` at 0.2, 0.4, 0.8, 1.6 and 2.0 s
  before release. The oracle cutoff is always exactly 40 frames later than
  the current cutoff. Both 16-frame clips end inclusively at their own
  cutoff. Decode the original frame indices and verify constant timestamps,
  exact frame counts, SHA256, and intra-only encoding. The latest oracle frame
  ranges from release to release +1.8 s. The label is measured at release +2 s.
- **Encoder.** Frozen `facebook/vjepa2-vitl-fpc64-256` at
  `b3c1679b7c34d3255ef3547f27c7b226aefab26f` in evaluation mode. Use its
  spatial preprocessing and dynamic 16-frame encoder path with SDPA and
  BF16 CUDA autocast. Mean-pool all encoder tokens in FP32. There is no
  predictor or interpolation in feature extraction. Audit clip bounds and
  fingerprint decoded inputs and original video files.
- **Matched arms.** Current-only receives `[current, current]`. Oracle
  receives `[current, actual_future]`. Both use the same linear head with
  `2D+1` trainable parameters and the same fitting and selection procedure.
  The duplicate baseline has a lower effective rank because it receives
  one unique vector. Report its centered training rank alongside the oracle
  rank. A diagnostic future-only arm receives `[actual_future, actual_future]`.
  Report the no-information baselines, BA 0.5 and AP equal to prevalence.
- **Fitting budget and selection.** One deterministic zero-initialized CPU
  logistic fit per lead, arm and L2 coefficient in {0.01, 0.1, 1.0}, for 45
  fits. Fit featurewise scaling on train only (standard deviation floor
  1e-6). Optimize inverse class-frequency balanced BCE plus
  `lambda ||w||² / 2` with full-batch Adam for 150 updates. Use learning rate
  0.03 and Adam defaults. Evaluate at initialization and after each update.
  Select once by lowest unweighted validation BCE, with ties favoring
  stronger L2 and earlier updates. Choose each arm/lead's logit decision
  threshold to maximize validation balanced accuracy, then choose the
  smallest absolute threshold and finally the larger threshold in a tie.
  Candidates are observed validation logits plus all-positive (smallest
  logit) and all-negative (next representable value above largest logit)
  boundaries and zero. Save checkpoint weights, scaling, and thresholds
  before reading the test feature cache. Log train/validation losses and
  selection to W&B. The classifier has no pixel regression objective.
- **Primary comparison.** Oracle minus current-only balanced accuracy at
  0.8 s on the sealed test split. Also report absolute BA, AP, prevalence
  and counts, and differences over the full lead range. Success is the
  positive label. AP is the noninterpolated precision-recall step area with
  ties grouped. Use one paired 2,000-replicate scene bootstrap across arms
  and leads (PCG64 seed 2026, percentile 95% intervals). Keep all attempts
  for a sampled scene. Skip and count draws without both labels. This
  quantifies sampling uncertainty over observed scenes for the fixed
  selected heads. It does not quantify fitting or simulator variation.

Protocol established before production receipt or test-score access.
