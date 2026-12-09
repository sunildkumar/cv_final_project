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

| Method | High-change MSE | High-change cosine | Low-change MSE | Low-change cosine |
|---|---:|---:|---:|---:|
| Copy | 10.8532 | .4210 | 5.4870 | .7215 |
| λ=1 | 6.1068 | .5960 | 3.9078 | .7689 |

The λ=1 forecast reduces squared error by 34.46% overall and 43.73% on visibly changing patches. It identifies the correct future among matched alternatives 7.48 percentage points more often than copying. Copying itself substantially beats chance. Improvement is evidence of predictive information, including on changing regions. This does not establish physical understanding, causal failure prediction or better warning decisions. Scores are descriptive, single-seed validation measurements on correlated windows and classification-selected checkpoints. The matched candidates also depend on which attempts lasted long enough to supply a future clip.

Artifacts live under ~/cv-embedding-audit/outputs on shared storage. The λ=1 checkpoint SHA-256 is 2ab55c62775abb1ea83db3b09596c64110b86f73c94857f6ca98eb02abdc7812.

## Visualization protocol fixed before rendering

Use λ=1 only. For each eligible validation attempt with eight consecutive complete forecasts starting at clip index 4, rank by fractional MSE reduction across those eight clips. Choose the nearest median and tenth percentile ranks, breaking ties by episode ID. These are representative and weaker examples within that fixed interval, without visual selection. Use all tubelets in order for animation and the final tubelet of the fifth forecast for the still. Show the second RGB frame of each two-frame tubelet in encoder coordinates. Fit a shared three-component PCA to one deterministically sampled clip from one episode in each of the first 32 training scenes, seed 20261209. Fix channel signs by the largest-magnitude loading and clip colors at each training component's 1st and 99th percentiles. Scores use the original 1,024-dimensional tokens.
