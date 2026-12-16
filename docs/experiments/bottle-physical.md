# Physical state recovery from two-second forecasts

## Question

How much of the physical state recoverable from a true future embedding
survives in forecasts? Use one frozen readout per target for the current
embedding, the predicted future and the true future. A difference measures
recoverability under this readout and can also reflect distribution shift
between actual and forecast embeddings.

## Frozen protocol

Use the [continuous v1 pooled cache](bottle-continuous-cache.md) and the exact
[two-second fit-audit cohort](bottle-fit-audit.md). Use the 33,043 training
windows from 700 scenes to fit the readouts and 1,429 matched windows from
30 previously inspected validation scenes for assessment. Scene membership is
fixed by the matched rows of the released labels file. Every arm uses the
same windows. No test rows or video re-encoding. Verify the raw plan, pooled
index and feature payloads, and labels by SHA-256. For each matched episode
verify its simulator receipt against its cache identity and verify its
observable payload against that receipt. Save the observable hashes and
validation row identities with the results.

At the endpoint of the future clip, 40 frames (2 seconds at 20 Hz) after
the current endpoint, extract bottle center and rotation, gripper center
and opening, and a binary grasp proxy. The proxy requires both finger
contacts and bottle height at least 3 cm above its frame-zero height. Use
the same rule for current-frame telemetry. This is an instantaneous
simulator label, so it excludes contact before a lift and may exclude
intermittent contact during a held grasp. Full matrix rotation error is
sensitive to rotation around the bottle's vertical axis, including where
such a rotation is hard to distinguish visually.

Fit the readouts on standardized true future global embeddings using FP64
ridge regression with penalty 0.01 and an unpenalized intercept. Compute
feature means and population standard deviations on training true futures
only. Fit the continuous outputs with uniform window weighting. Fit the
binary readout using targets −1 and +1 and total weight 0.5 per class.
The fixed decision boundary is zero. Project predicted and reference
rotation matrices to SO(3) before scoring. The budget is one closed-form
fit per readout, with continuous outputs solved jointly. There is no
random probe initialization, epoch schedule, or validation selection.

Apply the frozen readouts to true future embeddings, current embeddings,
and forecast embeddings from the full-training seed 2026, 2027 and 2028
MLP, guided MLP, spatial Transformer and CVAE checkpoints. Use the saved
checkpoint feature normalizations for inference, invert them before
applying the readouts, and verify validation row order and standardized MSE
against the source fit audit. The Transformer uses current 4×4 spatial
features. The CVAE averages its 16 fixed prior samples. Use the fixed
checkpoints selected in the fit audit without adapting any predictor.
Compare against the training target mean (projected for rotation) and
majority grasp class, and against persistence of the exact current
simulator state. The latter control assumes access to telemetry.

Primary metric is mean Euclidean bottle center error in cm. Secondary
metrics are mean geodesic rotation error in degrees, mean Euclidean gripper
center error in cm, mean absolute opening error in mm and grasp balanced
accuracy. Report window-weighted results, per forecast seed and as the
arithmetic mean over three seeds. Use 2,000 paired scene bootstrap draws
with NumPy default_rng(2026) to estimate 95% percentile intervals for each
arm's difference from the current embedding. Scores use raw metric
differences, so negative differences favor the arm for errors and positive
differences favor it for balanced accuracy. A bootstrap sample with a
missing grasp class has undefined balanced accuracy. Report valid draw
counts. Intervals condition on the fitted probes and checkpoints, and
the validation set has already informed earlier studies.

## Reproduction

Run from the physical-study source checkout on a shared server with all
of the fit-audit checkpoints and both rollout collections mounted. Use the
training project's locked uv environment as in the [fit audit](bottle-fit-audit.md).
Set `OUT` to a new output path. The command below runs on CPU.

```bash
set -e
set -a
source ~/cv_final_project/.env
set +a
export WANDB_ENTITY=cv-final-project WANDB_DISABLE_CODE=true WANDB_CONSOLE=off
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=''
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv" run --project training --locked --no-sync python -u -m cv_final_project.bottle_physical \
  ~/cv-bottle-stream-pilot/outputs/pilot \
  ~/cv-bottle-raw-cache/outputs/v1/pooled \
  ~/cv-bottle-raw-cache/outputs/v1/plan.json \
  ~/cv-bottle-fit-audit/outputs \
  "$OUT" --device cpu
```

The output includes `probes.pt`, `observables.json`, `validation.npz`
with prediction and bootstrap arrays, and `results.json` with per-seed
scores, paired intervals, checkpoint hashes, replayed MSE and W&B run URL.
The W&B run records configuration, the fitted probes' training metrics,
and validation metrics. The code uses the training environment's W&B
dependency.

## Results

Run `a7bf85d9666542fc41c7f82548b4154ecb28f3b6` on Floodcity CPU.
[W&B](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/zurfi7ql)
and raw files at `/millcreek/home/sunil/cv-bottle-physical-a7bf85/outputs/probes`.
Training and validation had 6,765 and 350 positive grasp windows respectively.
Forecast rows average three seeds. Position and opening errors are in cm and
mm respectively. Rotation is mean SO(3) angle in degrees. Grasp is balanced
accuracy. The final column is a post-hoc absolute tilt error in degrees.

| Frozen readout input | Bottle cm | Rotation ° | Gripper cm | Opening mm | Grasp % | Tilt ° |
|---|---:|---:|---:|---:|---:|---:|
| Current | 11.31 | 24.12 | 16.89 | 29.03 | 44.45 | 17.21 |
| MLP | 6.99 | 23.54 | 6.49 | 12.70 | 76.45 | 17.20 |
| Guided | 7.03 | 24.44 | 6.38 | 13.09 | 74.57 | 18.20 |
| Transformer | 6.98 | 23.87 | 6.21 | 13.11 | 76.84 | 17.39 |
| CVAE | 6.87 | 23.60 | 6.07 | 12.63 | 71.46 | 17.20 |
| True future | 3.21 | 17.88 | 2.89 | 8.94 | 97.21 | 12.01 |
| Current telemetry carried forward | 9.46 | 16.02 | 16.80 | 39.53 | 44.35 | 12.59 |
| Training constant | 16.93 | 23.76 | 11.81 | 32.23 | 50.00 | 17.21 |

For the MLP, paired 95% intervals for error reduction versus the current
embedding were 2.98–5.56 cm for the bottle and 9.37–11.40 cm for the
gripper. Grasp balanced accuracy rose by 32.0 points (25.0–39.0).
The current embedding control uses a readout trained on true futures.
A supervised mapping from current inputs directly to future state might
perform differently. The representation comparisons do not prove added
information over an optimally trained current-only model.

We also evaluated inclination of the bottle's vertical axis from world
vertical, using arccos of the projected rotation matrix's bottom-right
entry. On the 84 tip-positive windows from 21 episodes, mean absolute tilt
error was 73.05° for current, 73.79° for MLP, 71.29° guided, 73.66° for
Transformer, 74.04° for CVAE and 54.69° for actual future. The readout
struggles even on actual footage. Poor tilt recovery could arise from
the probe itself. See the [spatial report](bottle-spatial.md) for the
independent replay command and shared row check.
