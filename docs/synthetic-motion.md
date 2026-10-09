# Synthetic motion forecasting

This is the first controlled forecasting task: observe a short
video of one object and regress its center at future times. It is a preliminary
check for the proposal's causal temporal models and horizon ablations. It does
not implement sparse-event labels, V-JEPA embeddings, or choose the project's
real-data domain or final format. The uploaded proposal is a working draft;
its unresolved decisions remain unresolved.

## Generate and inspect

```sh
make setup
make test PYTEST_ARGS="-q"
uv run --locked python -m cv_final_project.generate_motion \
  --config configs/motion-velocity.json --output outputs/motion-velocity --baselines
uv run --locked python -m cv_final_project.generate_motion \
  --config configs/motion-acceleration.json --output outputs/motion-acceleration --baselines
```

Each command creates 640 samples, one compressed `.npz` file per sample, a
`manifest.json`, a contact-sheet preview per split, and `baseline_metrics.json`.
Outputs are ignored by Git. Choose a new output path for each run; an existing
path is refused to prevent overwriting experiments. If a run is interrupted,
its partial directory remains; a completed export has a manifest. Future frames
appear only in preview images, not in saved model input frames.

The velocity config shows every setting explicitly. The acceleration config
uses the same defaults and overrides the acceleration magnitude to 0.05–0.15
pixels/second². Omitted settings always use `MotionConfig` defaults; the manifest
records the full resolved config. Config parsing rejects unknown fields and
invalid ranges. Library use requires only NumPy; Pillow creates previews.

## Data contract and model use

```python
from cv_final_project.synthetic import MotionConfig, MotionDataset, load_sample

config = MotionConfig.from_json("configs/motion-velocity.json")
dataset = MotionDataset(config, "train")
sample = dataset[0]                 # deterministic, generated lazily on CPU
frames, targets = sample.model_arrays(config)
# frames: float32 [8, 1, 64, 64], values in [0, 1]
# targets: float32 [3, 2], coordinates normalized to [0, 1]

saved = load_sample("outputs/motion-velocity/train/000000.npz")
frames, targets = saved.model_arrays(config)
```

Batch samples by stacking arrays to `[B, T, 1, H, W]` and `[B, K, 2]`.
`MotionDataset` supports `len`, integer indexing, and iteration without PyTorch.
To use a framework's data loader, wrap it so `__getitem__` returns only
`sample.model_arrays(config)`, converted to that framework's CPU tensors. Use
regression outputs of size `K * 2` and an MSE or L1 loss. A frozen video encoder
would need a separate RGB, resize, and normalization adapter; this generator
makes no claim of V-JEPA compatibility or feature extraction.

Saved raw `frames` are uint8 `[T, 1, H, W]`. `target_positions` are float64
`[K, 2]` exact continuous centers in **(x, y)** order. Pixel center `(0, 0)` is
upper left; x increases rightward, y downward. Normalize positions by
`(width - 1, height - 1)`, not by the radius or sequence extent. Denormalize
model predictions to pixels before reporting pixel errors.

`observed_positions`, `initial_position`, `initial_velocity`, `acceleration`,
`radius`, and `shape` are privileged diagnostic metadata. Never pass these to
a video model: they would bypass visual perception. `sample_id` identifies the
split/index within a run. Load `.npz` with `allow_pickle=False`; no object arrays
are stored. Keep the manifest alongside exported samples.

## Motion and hyperparameters

At time t seconds the center is `p(t) = p0 + v0*t + 0.5*a*t²`.
Observed frames are at `0, dt, ..., (T-1)*dt`. Horizon h is a positive integer
**frame offset after the last observation**, so its label time is
`(T-1+h)*dt`. Default inputs end at 7 seconds and labels are at 8, 10, and 12
seconds: forecasting distances of 1, 3, and 5 seconds. Changing `dt` changes all
physical times while speeds retain their pixels/second units.

Configure image width/height, context length, frame interval, horizons, seed,
shape choices (`circle`, `square`), radius/half-side range, acceleration magnitude
range, supersampling factor, and each split's count and speed range. Speed is
sampled uniformly by magnitude, with direction uniform on [0, 2π). Acceleration
has its own independently sampled magnitude and direction and is constant for
each trajectory. Shapes are equiprobable; size is uniform and independent of
speed. A zero acceleration range gives constant velocity; a zero speed range
allows initially stationary objects.

White shapes on black backgrounds are area-sampled at subpixel locations using
4× supersampling by default. Continuous labels remain exact; raster centroids
have small quantization errors. Radius is the circle radius or square half-side
in pixels; the minimum of one pixel avoids nearly invisible objects.

Objects stay fully visible through the longest forecast horizon. There are no
bounces, wrapping, clipping, occlusion, noise, or distractors. Configuration
validation uses the conservative travel bound
`v_max * duration + 0.5 * a_max * duration²` against the smaller canvas span
minus object margins. Infeasible settings fail early with suggestions to enlarge
the image or reduce travel. Valid configurations sample every requested speed
without rejection. Initial centers are uniform over the feasible rectangle,
using exact continuous extrema (including acceleration reversals).

That visibility policy couples feasible starting locations to direction, speed,
and duration. It is useful for an easy first task but creates a possible location
shortcut and distribution shift. Later experiments should examine this and add
boundary behavior or a larger shared central start region deliberately.

## Splits and what they test

| Split | Examples | Initial speed (pixels/second) | Intended use |
|---|---:|---:|---|
| train | 256 | 1.0–2.0 | Fit weights |
| validation | 64 | 1.0–2.0 | In-range model selection |
| test | 64 | 1.0–2.0 | In-range held-out evaluation |
| validation_slow | 64 | 0.25–0.75 | Optional slow-speed development |
| validation_fast | 64 | 2.5–3.5 | Optional fast-speed development |
| test_slow | 64 | 0.25–0.75 | Slow-speed extrapolation |
| test_fast | 64 | 2.5–3.5 | Fast-speed extrapolation |

Each sample is a separate trajectory, not an overlapping window from a shared
video. RNG state uses the global seed, SHA-256 of the split name, and sample
index with NumPy PCG64. Sample generation is independent of access order,
parallel workers, split ordering, and other splits' sizes. Reproducibility is
within the recorded implementation/config/NumPy version; cross-version or
cross-platform byte identity is not guaranteed. Reusing a seed/config reproduces
the same dataset, so another run with those settings is not a new holdout.

Ranges refer to **speed at t=0**. With acceleration, instantaneous speeds later
in a clip can overlap across splits. These are initial-speed holdouts, not strict
holdouts of every observed speed. Arbitrary custom split definitions are allowed;
if changing ranges, check the intended ID/OOD relationships yourself. The
provided configs have strict gaps between train and slow/fast ranges.

For a clean speed-extrapolation experiment, select hyperparameters on in-range
validation and reserve the OOD tests. Using OOD validation makes this a
shift-aware model-selection experiment; disclose it. High held-out accuracy is
evidence for these controlled motion distributions, not proof of real-video or
rare-event generalization. Unit tests establish generator behavior, not model
quality.

## Baselines and first local results

The optional sanity run extracts intensity centroids **from observed images**.
It evaluates last-position persistence, least-squares straight-line and quadratic
motion fits, and a trained linear temporal regressor. The regressor learns future
displacement from past displacements relative to the last observed centroid,
using training labels only. No validation or test samples fit its coefficients.
This deliberately easy baseline tests whether the signals and labels agree;
it is not an architecture comparison or a raw-pixel neural model.

Completed on October 8, 2026 with Python 3.12.14, NumPy 2.5.3, Pillow 12.3.0,
seed 2026, on macOS arm64 CPU. Both commands above completed (640 samples each).
Mean Euclidean center error in pixels at **+5 seconds**, on 64 examples per split:

| Motion | Held-out split | Persistence | Velocity fit | Quadratic fit | Trained linear |
|---|---|---:|---:|---:|---:|
| Constant velocity | test | 7.5283 | 0.0546 | 0.2369 | 0.0564 |
| Constant velocity | test_slow | 2.4423 | 0.0457 | 0.2322 | 0.0479 |
| Constant velocity | test_fast | 15.0715 | 0.0562 | 0.2750 | 0.0616 |
| Constant acceleration | test | 8.0554 | 3.3648 | 0.2353 | 0.2472 |
| Constant acceleration | test_slow | 4.8486 | 3.4675 | 0.2094 | 0.2182 |
| Constant acceleration | test_fast | 15.4664 | 3.2864 | 0.2460 | 0.2643 |

`baseline_metrics.json` contains per-coordinate MSE and MAE, mean Euclidean
error at every horizon, and sampled initial-speed extrema for every split. The
quadratic fit extrapolates centroid quantization noise, explaining its higher
error on straight motion. Velocity fitting underfits accelerating trajectories;
the quadratic and trained linear baselines recover the dynamics much better.
These are one-seed sanity results, with no uncertainty estimates or tuning.

Next architecture experiments can compare a current-frame model to a GRU and
causal transformer on identical examples, report pixel errors by horizon/speed,
and repeat across seeds. Start with position regression; add future embeddings
and sparse events as separate experiments once the training pipeline works.
Neither GRU/transformer fitting nor the proposal's event objectives have been
implemented or verified in this change.
