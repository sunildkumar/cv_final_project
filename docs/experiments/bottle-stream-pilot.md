# Two-second streaming bottle pilot

## Frozen protocol

Does seeing the actual future improve three-way classification over current
features alone? Use the [continuous development cache](bottle-continuous-cache.md)
with 700 training and 30 validation scenes. Use all five attempts per scene.
No test use. The first confirmed event wins. A failure is a confirmed pre-release miss
without any later confirmed lift in the recording (15 cm detector), confirmed
tip, or failed placement assessment. Completion requires the stable placement
assessment two seconds after release. Failure wins simultaneous ties.
Use the recorded policy continuation past native success for observed events.
See [collection](goal2-bottle-collection.md). Stop strictly before the event.
For unresolved episodes censor at native end. A timeout alone cannot establish
failure. Retrospective labels cannot be known online. The classifier sees
only the features specified for its arm.

Take 16 frames at 20 Hz every 10 frames. Predict the first event in (t, t+40]
or continue if the whole interval is event-free. Use the same exact future
endpoint for the oracle. Compare all arms on known targets with future footage.
Use global FP32 features for this first comparison. D1 predicts the training
majority, D2 observes elapsed time, D4 observes current, D6 duplicates current,
and D7 observes current and the real future. D6 controls for D7 input size.
No predicted embedding is used. Primary validation metric is window macro-F1.
Use training-only normalization, inverse-frequency cross entropy, 128 hidden
units, GELU, dropout 0.1, AdamW at 0.0003 with 0.01 weight decay, batch 256,
seed 2026, 20 CPU epochs per learned arm. Select each arm by maximum
validation macro-F1 with earliest tie. Report exploratory paired scene bootstrap
intervals on fixed predictions, 2,000 draws with seed 2026, no seed uncertainty.

## Evidence

[Training curves](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/6vbffblm) · Single seed, percentages.
All 3,500 training and 150 validation trajectories contributed. Window counts
in continue, fail, complete order were 19,985 / 8,766 / 4,292 for training
and 849 / 352 / 228 for validation. We excluded 912 and 20 unknown windows
respectively. Every known target had a future clip. Among 233 censored
episodes, 232 lacked a detected attempt. Their earlier observed intervals
can contribute continue windows. The remaining unobserved outcomes are unknown.

| Input | Epoch | Train macro-F1 | Val macro-F1 | Val balanced accuracy | Failure precision | Failure recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority | — | 25.1 | 24.8 | 33.3 | 0.0 | 0.0 |
| Elapsed time | 13 | 51.2 | 50.2 | 64.1 | 31.6 | 74.1 |
| Current | 7 | 85.5 | 80.6 | 82.2 | 64.2 | 65.3 |
| Current twice | 7 | 86.7 | 80.3 | 81.3 | 67.8 | 59.9 |
| Current + actual future | 7 | 96.2 | 94.0 | 94.9 | 90.2 | 91.5 |

The oracle gained 13.44 macro-F1 points over current alone (paired scene
bootstrap 95% interval 10.45–16.73) and 13.74 over duplicated current
(10.75–17.11). This measures access to real future footage. It does not
establish whether a predictor can recover the gain. Validation was also used
for selection. No independent test estimate is claimed.

Correct failure predictions out of positive validation windows, grouped by
recorded rollout status, were 192 versus 247 of 256 missed lifts, 30 versus
67 of 84 tips, 8 versus 8 of 8 off-target drops and 0 versus 0 of 4 unstable
placements for D4 versus D7. Count windows, not unique failures. A warning
anywhere within two seconds can count. Failure confirmation can lag visual
onset. This metric cannot establish two seconds of advance warning.
Current-only weighted training loss fell from 0.308 to 0.217 between epochs
7 and 20 as validation loss rose from 0.384 to 0.414 and macro-F1 fell to
78.6%. The oracle losses moved from 0.099 to 0.035 and 0.131 to 0.153.
This supports early checkpoint selection.

## Reproduction

On Floodcity use a clean checkout at `5c955d88fd62c0d585d81a61e5b870e28b6bcfdb`.
The shared runtime used torch 2.11.0+cu128 on CPU, NumPy 2.5.5 and W&B 0.31.2.
The runner checks frozen event, index and global feature hashes and independent
class counts. The original outputs are in `/millcreek/home/sunil/cv-bottle-stream-pilot/outputs/pilot`.
Use fresh output names. Load the team key privately from the ignored .env.

```bash
cd ~/cv-bottle-stream-pilot
set -a
source ~/cv_final_project/.env
set +a
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-lightning-cu128" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_DISABLE_CODE=true WANDB_CONSOLE=off WANDB_ENTITY=cv-final-project; uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"; run(){ "$uv" run --project training --locked --no-sync python -u "$@"; };
run scripts/bottle-stream-pilot.py /millcreek/home/sunil/cv-bottle-raw-cache/outputs/v1/pooled /millcreek/home/sunil/cv-bottle-raw-events/outputs/events.json outputs/final-check
run scripts/bottle-stream-pilot.py /millcreek/home/sunil/cv-bottle-raw-cache/outputs/v1/pooled /millcreek/home/sunil/cv-bottle-raw-events/outputs/events.json outputs/pilot --fit
```

Inspect coverage.json and config.json before fitting. Results include
fit-epochs.jsonl, fit-validation-predictions.npz, results.json, paired.json,
labels.npz and four selected checkpoints. To reproduce the subtype counts,
join validation prediction episode indices to pooled index records, then
join episode IDs to events.json and group target 1 rows by label_status.
Count predicted class 1 in each group. No raw artifacts are checked into Git.
