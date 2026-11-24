# Synthetic forecasting pilot tickets

**Status:** Planned. First verify that the four existing model architectures can
fit a controlled +3 s position target from frozen clip embeddings. Use constant
acceleration for both the fitting gate and the held-out pilot, with the existing
circle/square distributions, in-range initial speeds of 1.0–2.0 px/s and
acceleration magnitudes of 0.05–0.15 px/s². Use 5,000 training, 2,500 validation,
and 2,500 test trajectories, for 10,000 examples and 20,000 files across the
observed and future video folders. Constant velocity is an optional correctness
fixture. Reserve slow/fast holdout configurations, bouncing, velocity probes,
architecture sweeps, and robotics for separate work.
See [generator](synthetic-motion.md), [encoder](video-pipeline.md), and
[model contracts](https://github.com/sunildkumar/cv_final_project/blob/7110129f1e73938063433baffb5ded6fb9f3335b/docs/modeling-tickets.md).

| Ticket | Proposed accountable role | Depends on | Exit evidence |
| --- | --- | --- | --- |
| S0 Generate videos and exact labels | Data export implementer | Timing and manifest below | Repeatable fixture, frame and label audit |
| S1 Cache embeddings from a folder | Encoder implementer | Shared timing and manifest below, real export from S0 for qualification | CPU fixture and bounded pretrained encoder check |
| S2 Load labeled examples | Training data implementer | Shared manifest and cache contracts | Normalized batches and split isolation checks |
| S4 Fit one example per architecture | Model implementer | S0–S2 and qualified cache | Four fitting records and restored predictions |
| S5 Run the bounded end-to-end pilot | Run owner, independent reviewer for results | S4 | Four comparable held-out reports |

Aditya owns data, so coordinate the S0 export contract with him. Implementation
of S0–S2 can proceed in parallel against fixtures once the contracts are agreed.
Assignment of specific implementers and any GPU access remain open.
The leakage work planned under S3 is enforced and tested in S0–S2.

## Shared timing and artifact contract

Use zero-based frame indices at 9 fps, with native 80×80 renders. Use two
overlapping 64-frame observed clips `[0, 63]` and `[9, 72]` with inclusive bounds.
The cutoff is frame 72 (8 s). The XY label is frame 99 (11 s), an offset of 27
frames or +3 s. The optional 64-frame auxiliary target is `[73, 136]`, wholly
after cutoff, and has its own start offset of one frame. It is a clip embedding,
distinct from the point label at frame 99. Use one window per trajectory in this
pilot, with one inference per example. M1 uses the last observed embedding, and
M2–M4 receive both in time order.

Render 137 real frames at `dt = 1/9`, including the future supervision tail.
Render each trajectory continuously, then write frames `[0, 72]` to its
observed video and `[73, 136]` to its future ground-truth video. Store these in
separate folders under the same split and associate both with the same trajectory
ID. Observed local frame indices are `[0, 72]`. Future local indices are `[0, 63]`
with absolute offset 73, so the +3 s label at absolute frame 99 is future local
frame 26. The observed and future files form one example.
Visibility must hold through frame 136. At the pilot's maximum initial speed of
2.0 px/s, acceleration of 0.15 px/s², and radius of 4 px, the conservative
travel bound is about 47.35 px. The 80×80 canvas has 71 px available. Recheck
this bound before changing motion settings. Future slow/fast configurations
should classify by initial speed because instantaneous speeds can overlap under
acceleration.

Use immutable source and cache manifests. Source records carry schema version,
stable sample and parent trajectory IDs, split, and separate observed and future
entries. Each entry has a relative path, content hash, frame rate and count,
native width and height, absolute frame offset, and valid local frame range.
Record explicit inclusive clip ranges, cutoff and target frame, and the exact raw
pixel `(x,y)` label. Dataset provenance includes resolved generator settings,
seed, source revision, and software versions.
Use the same source manifest hash in derived cache and run records. The cache tool
can also run without labels when given explicit sampling settings. The supervised
loader requires the source IDs, split assignments, and labels to bind exactly.

## S0 — Deterministic video and label export

Extend `cv_final_project.generate_motion` using the existing `MotionDataset`,
continuous positions, and renderer. The existing command exports observed arrays
and coordinate labels in NPZ plus preview images. Add a separate video export mode
with a declared timing profile and preserve the existing export behavior. Render
under bounds that include the last frame, then write the paired files to separate
observed and future folders within each split. Publish the source manifest only
after both files for every pair are written. Use explicit,
fixed video encoding and no temporal interpolation. Keep output out of Git.

The full export is an explicit opt-in using the pilot configuration. For a smoke
test, supply a separate config with tiny split counts.

```sh
uv run --locked python -m cv_final_project.generate_motion \
  --format paired-video --config configs/motion-acceleration-pilot.json \
  --output outputs/motion-acceleration-pilot
```

Assign each independent trajectory to one split before rendering or windowing.
All views, windows and derived artifacts from that trajectory inherit its split.
Keep the existing RNG keyed by seed, split name, and sample index. Freeze split
membership and record trajectory IDs independent of the split label, for example
by hashing canonical trajectory parameters and frame sampling.

Accept when two tiny exports from the same config produce identical IDs, labels,
and decoded frames in the same environment. Audit a known trajectory against
the analytic formula, round-trip the two frame counts, offsets and cadence, check
that adjacent boundary frames match the continuous render, check on-screen bounds
through the tail, and confirm existing NPZ export behavior. Record encoder/container
settings and versions. Compare decoded content across repeats without assuming
byte-identical container metadata. Test that cross-split trajectory IDs are
rejected, including a relabeled copy of a trajectory.

## S1 — Stand-alone video folder to embedding cache

Provide a CLI with explicit observed input folder, new output folder, pinned
model revision, device/batch settings, and either a source manifest or an explicit
sampling profile. Discover observations only within the declared observed folder.
Future ground-truth folders are excluded from observation discovery. Load auxiliary
targets only with explicit opt-in, using separately declared future files from
the source manifest. Verify the paired hashes, trajectory ID and split. Reuse the
existing PyAV decoding utilities where suitable and `FrozenVJEPAEncoder` for the
300M ViT-L checkpoint, RGB input, checkpoint spatial
preprocessing, and token mean pooling. The embedder consumes 64 real frames per
clip and returns CPU `float32` vectors. Deterministically discover files, preserve
relative paths and IDs, and fail with useful errors for unreadable or too-short
videos and cadence mismatches. Do not pad with duplicated frames or use future
pixels in a clip ending by the cutoff.
Check that every observed frame is at or before the declared cutoff and every
auxiliary frame is after it. Record exact decoded observation-window hashes to
catch copied inputs even when their IDs or file paths differ.

Write one NPZ per example with `observed_embeddings [S,D]`, optional
`future_embeddings [K,D]` and boolean `future_mask [K]`, frame ranges, and sample
ID. Keep future arrays distinct. For the joint run, require `K=1` with a valid
target for each selected trajectory. Record source identities and exact cache
provenance including file hashes, checkpoint ID/revision, clip timing,
preprocessing, pooling, dtype, device, versions, shape and failures. Write the
cache manifest last and refuse accidental overwrites.

Accept when an offline fake-encoder test checks ordering, exact decoded frame
selection, separation of targets, output shape and alias/collision handling.
Include negative tests for a future frame in observed input, observed discovery
reaching the future folder, incorrect pair offsets or hashes, mismatched split
or trajectory ID, and duplicate decoded observed windows across splits. For
pretrained qualification, encode a few real generated clips and check finite,
width-1024 features plus provenance. Record elapsed
time and memory for planning a larger cache. This qualification awaits an
approved device and budget.

## S2 — Labeled embedding loader

Add a manifest-backed PyTorch dataset and standard `DataLoader` batching. Join
by sample ID and bind cache contents to the source manifest identity. Validate
the observed and future hashes and split against the source where applicable.
Normalize targets once to `float32 [2]` in `[0,1]` using `(x/(W-1), y/(H-1))` from the native
canvas dimensions. Reject mixed manifests or split assignments, invalid geometry,
incorrect cutoff-to-label offsets, missing or duplicate records,
nonfinite values and coordinate or embedding shape errors instead of clipping or
silently dropping rows. Model input is `observed_embeddings` only. Return XY and
auxiliary targets/masks separately, with metadata separate from model input.
Shuffle train reproducibly and keep evaluation order fixed. Fit any learned
preprocessing on train only.

For the three pilot splits, build standard PyTorch loaders together:

```python
from cv_final_project.synthetic_embedding_data import make_synthetic_embedding_loaders

train_loader, val_loader, test_loader = make_synthetic_embedding_loaders(
    source_manifest, cache_manifest, batch_size=32, seed=2026,
)
```

Pass `require_future=True` for the auxiliary GRU. The loaders keep the final
partial batch in each split.

Accept when CPU tests check normalization on a non-square canvas, batch and
singleton shapes, rejection of mixed manifests or splits and wrong label offsets,
and optional target handling. Validate the source/cache join and zero cross-split
trajectory ID or decoded-window hash collisions on the actual dataset before
fitting. Keep privileged positions, velocity, acceleration, radius and shape
metadata outside model inputs. Load NPZ with `allow_pickle=False`.

## S4 — One-example fitting gate for all four models

Use one fixed train example from the qualified acceleration cache and a shared
regression adapter. Use `output_dim=2` or equivalent two-output adapters on the existing
backbones, while preserving the default scalar event API. M3 shares M2's
recurrent and XY prediction architecture and adds
the existing future head. Use separately instantiated models for independent fits.
Use normalized XY MSE for all four and a declared auxiliary regression loss and
weight for M3. Keep cached features frozen. Use a fresh optimizer and fixed seed
per model. Use plain PyTorch for the pilot. Reassess Lightning when shared
checkpointing, logging, and device handling would materially save code.

Accept when each model reaches a predeclared XY tolerance on the fixed train
example within the agreed step cap, has finite losses and gradients, and
reproduces its prediction after checkpoint reload. For M3 also report the
auxiliary loss before and after optimization and verify that it decreases,
the mask is applied, and it sends a gradient into the future head and backbone.
If a model fails, record diagnostics and stop expansion for that model. Passing
this gate establishes the training plumbing for one example. Even a model that
ignores its input can fit a single target through output biases. If useful, add
a separate two-example check with distinct targets to catch a model that always
returns the same prediction.

## S5 — End-to-end constant acceleration pilot

Separate the data and training work from the experiment launch:

- **S5a:** Generate the approved split inventory. Measure warm encoding on a
  bounded training subset before building the full cache. Validate the completed
  cache against the original manifest and all three splits.
- **S5b:** Use Lightning for fitting and evaluation. Log XY loss and mean
  Euclidean pixel error by split to W&B, plus the masked auxiliary loss and valid
  target count for the auxiliary GRU. Record the sample count for each split.
  Save the checkpoint selected by validation pixel error. Run test evaluation
  separately from fitting on that fixed checkpoint.
- **S5c:** Freeze the protocol, run the comparison, and write a Markdown
  experiment report with reproduction commands, baseline and model results, and
  links to W&B curves and evaluation artifacts.

Run one fresh fit per model on the same frozen acceleration cache, split
inventory and +3 s target so architecture comparisons use identical examples
and embeddings. Compare M2 and M3 with matched recurrent and XY settings, optimizer
budgets, and checkpoint selection rules on separate model instances. Before
launch, pin data, feature and source hashes, model and optimizer settings,
seed, step budget, validation cadence, auxiliary loss and weight, and device.
Use in-range validation mean Euclidean XY error in pixels to choose checkpoints.
Evaluate each chosen checkpoint once on the in-range test split. Slow and fast
holdouts belong to separate follow-up configurations.
For a small fixed set of held-out examples, join the observed and future files
for qualitative playback. Mark the cutoff and show the true position and a
single predicted +3 s dot at absolute frame 99 (future local frame 26). Show
the dot at that frame only to distinguish it from a predicted trajectory.
Report counts and train/validation curves. For metric reporting, scale normalized
XY errors by `(W-1, H-1)` and report mean Euclidean pixel error versus last-position
persistence and the existing centroid quadratic fit. Analytic baselines may use
observed rendered pixels and are reported as references. They never supply model
features or training targets. Use the repo's `cv-final-project` W&B team and
readable run naming convention for tracked runs, with offline tests independent
of tracking credentials.

Accept with four reproducible reports containing the selected checkpoint,
configuration, split membership by ID, timing, and raw metrics. A fit that beats
persistence establishes controlled forecasting evidence for its model. Report
poor fits as observed, with diagnosis before enlarging the campaign. Pending
decisions include step caps, hardware allocation, replication beyond this pilot,
and the execution owner for each ticket. No experiments have run under this plan.
