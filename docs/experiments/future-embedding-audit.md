# Can the auxiliary head predict the actual future clip?

## Protocol fixed before scoring

Use only original moderate validation episodes retained under the frozen label eligibility rule. Evaluate the single seed 2026, 64-frame horizon, λ=1 and λ=100 auxiliary checkpoints after their existing classification selection files appear. Verify checkpoint and configuration hashes. No tuning, retraining, new checkpoint selection, or held-out scoring. One pass per model. Compare copying the current 2,048 × 1,024 token tensor against the residual prediction. Include every complete target at index i+4, even when the rollout has ended exactly at that clip boundary. Do not extrapolate terminal state into missing embeddings.

Report mean elementwise squared error, fractional reduction versus copying, and mean cosine across matching tokens. Within each scene and clip index, retrieve the correct future among all eligible attempts with complete targets using mean matching-token cosine. Exclude groups of size one only from retrieval. Weight queries equally, report group sizes, chance mean 1/K, fraction of queries tied for best score within absolute 1e−6 and fractional top-one credit shared across tied winners. Retrieval compares attempts within the same layout and time. It can exploit visual continuity or persistent attempt differences.

As a spatial diagnostic, align corresponding 2-frame × 16 × 16 RGB blocks between input and target. Split by mean absolute channel difference above 10 on the 0–255 scale. Report token-weighted errors and cosine in both strata. This retrospective difference is a proxy for visible change, including lighting, occlusion and compression. It is never supplied to the predictor. Contextualized tokens may encode information outside their local patch.

## Reproduction

Revision 891b9c7 on Bumbershoot1, one RTX 4090 under the shared lease. Use the locked training environment from the parent experiment and the original moderate video/token releases. The command resolves the immutable source manifest and label paths from each fit. It opens only validation video and token payloads, verifies hashes and checks the output MSE against the selected training log to within 0.1% relative tolerance. It requires a completed selection receipt. No new training or W&B run is necessary.

```sh
mkdir -p outputs
runs=$HOME/cv-task3-token-training/outputs
bash scripts/future-audit.sh 1 "$runs/production/aux" outputs/one.json
bash scripts/future-audit.sh 1 "$runs/followups/lambda100/aux" outputs/hundred.json
```

The monitor adds a learned residual to each original token. Inference uses BF16 autocast, no dropout and one batch per scene/time group. Errors use float32 predictions and targets, with float64 accumulation. Before measuring change, resize decoded RGB from 256 to 292 square using bilinear interpolation and center crop to 256, matching the pinned encoder geometry. Index the eight temporal tubelets in row-major spatial order. The change mask uses both clips and is for analysis only.

## Validation results

The 30 scenes contain 145 eligible attempts. The 3,331 complete pairs contribute 6,821,888 tokens, including 1,613,201 high-change tokens (23.65%). Retrieval excludes 22 singletons. The remaining 3,309 queries come from 65 two-way, 178 three-way, 160 four-way and 401 five-way groups. Query-weighted random chance is 24.30%.

| Method | MSE ↓ | Mean token cosine ↑ | Retrieval ↑ | Tied queries |
|---|---:|---:|---:|---:|
| Copy | 6.7560 | .6504 | 59.08% | 0 |
| [λ=1, epoch 8](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/2g4o8kxt) | 4.4278 | .7280 | 66.56% | 1 |
| [λ=100, epoch 24](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/vxyd1wth) | 3.9977 | .7578 | 70.08% | 0 |

| Method | High-change MSE | High-change cosine | Low-change MSE | Low-change cosine |
|---|---:|---:|---:|---:|
| Copy | 10.8532 | .4210 | 5.4870 | .7215 |
| λ=1 | 6.1068 | .5960 | 3.9078 | .7689 |
| λ=100 | 5.4215 | .6476 | 3.5567 | .7919 |

The λ=1 forecast reduces squared error by 34.46% overall and 43.73% on visibly changing patches. It identifies the correct future among matched alternatives 7.48 percentage points more often than copying. Copying itself substantially beats chance. Improvement is evidence of predictive information, including on changing regions. This does not establish physical understanding, causal failure prediction or better warning decisions. Scores are descriptive, single-seed validation measurements on correlated windows and classification-selected checkpoints. The matched candidates also depend on which attempts lasted long enough to supply a future clip.

The λ=100 checkpoint further improves all three future-embedding metrics and reduces full MSE by 40.83% relative to copying. It was selected later in training, so this single comparison cannot isolate the effect of loss weight from training duration. Its SHA-256 is b7088399de014ed18cb43f3bf5f15a2b3954fbe44c4dd895fcb206b48cf82cbb.

Artifacts live under ~/cv-embedding-audit/outputs on shared storage. The λ=1 checkpoint SHA-256 is 2ab55c62775abb1ea83db3b09596c64110b86f73c94857f6ca98eb02abdc7812.

## Visualization protocol fixed before rendering

Use λ=1 only. For each eligible validation attempt with eight consecutive complete forecasts starting at clip index 4, rank by fractional MSE reduction across those eight clips. Choose the nearest median and tenth percentile ranks, breaking ties by episode ID. These are representative and weaker examples within that fixed interval, without visual selection. Use all tubelets in order for animation and the final tubelet of the fifth forecast for the still. Show the second RGB frame of each two-frame tubelet in encoder coordinates. Fit a shared three-component PCA to one deterministically sampled clip from one episode in each of the first 32 training scenes, seed 20261209. Fix channel signs by the largest-magnitude loading and clip colors at each training component's 1st and 99th percentiles. Scores use the original 1,024-dimensional tokens.

## Reading and reproducing the visualization

The 118 eligible attempts span input frames 64–191 and future frames 128–255. At each animation step the maps show one of eight tubelets from the current 16-frame clip and the corresponding tubelet from the forecast and target. Each tubelet summarizes two frames. The model sees the entire input clip, including later frames when viewing an early tubelet. No future RGB enters inference. The animation runs at half speed, 5 tubelets/s. The still shows frames 143 and 207 (7.15 s and 10.35 s), aligned to the end of each clip.

The shared training projection captured 21.12% of sampled variance. Colors denote three latent coordinates, not RGB reconstruction or semantic classes. Per-slice cosine averages 256 corresponding 1,024-dimensional token comparisons. Error reduction subtracts forecast MSE from copy MSE, saturating the patch color scale at ±8. The scalar gain uses the untruncated errors. The eight-clip values are ratios of aggregated MSEs.

| Selected attempt | Rank, low to high | Eight-clip reduction | Still copy → forecast MSE | Still cosine |
|---|---:|---:|---:|---:|
| 169 / 3 | 59 of 118 | 38.42% | 8.51 → 4.96 | .537 → .664 |
| 145 / 4 | 13 of 118 | 36.42% | 9.20 → 5.17 | .505 → .651 |

Predictions appear smoother than true maps. Both selected attempts improve over copying. The weaker sequence can have a better individual slice. These fixed-time examples exclude short trajectories and cannot establish the frequency of failures. An optional post hoc alternate still, lowest-slice.png, deliberately selects the lowest improvement in the second row (zero-based slice 25, +22.86%). Disclose this choice if shown.

Run the extraction on the leased GPU using revision 91ffaf1 or later. The shared artifact directory is ~/cv-embedding-audit/outputs/visual. Transfer its NPZ files to a local directory before rendering. The renderer uses Arial on macOS or DejaVu Sans with --fonts pointing at its directory. FFmpeg must be on PATH.

```sh
# Shared host, from the repository under an existing GPU lease
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=src \
  ~/cv-task3-token-training/training/.venv/bin/python -m cv_final_project.future_visual \
  "$runs/production/aux" ~/cv-task3-moderate/outputs/production outputs/visual
# Rendering host
out=outputs/future-embedding-visual
mkdir -p "$out"
rsync -a bumbershoot1:cv-embedding-audit/outputs/visual/ "$out/"
uv run --no-project --with pillow==12.3.0 --with numpy==2.5.3 python scripts/render-future-visual.py "$out"
ffmpeg -i "$out/future.mp4" -filter_complex '[0:v]scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=bayer' -loop 0 "$out/future.gif"
```
