# SYN-R2 — Does predicting future embeddings help when XY labels are scarce?

Owner: synthetic_rerun. Status: completed, scored and independently audited. Parent: [SYN-R1](synthetic-single-clip.md) at 7afff0c. Keep this work on codex/synthetic-single-clip, separate from the manuscript.

## Question and controls

Does joint training lower three-second position error relative to direct regression at a fixed number of labeled training trajectories? The hypothesis is that learning from unlabeled video helps most at low label counts. A null or adverse result is informative.

- Reuse the verified SYN-R1 cache, immutable 5,000/2,500/2,500 splits, frozen encoder, frames 9–72 as the only inference input, XY at 99 and auxiliary embedding for frames 36–99. Disclose the 37 shared frames. No new extraction, data, CNNs, VLMs, or sweeps.
- Use 50, 250, 1,250 and 5,000 labeled training trajectories (1%, 5%, 25%, 100%). For each seed 2026, 2027, 2028 generate one independent random permutation of training IDs and take nested prefixes. Save IDs, hashes and seeds. Both models use the same labels, shared initialization, ordered XY batches, validation pool, optimizer and maximum updates. Label budget refers to training only. Use all validation labels for selection, and acknowledge prior S5 test use.
- Each epoch shuffle all 5,000 training examples in batches of 128 for the joint embedding MSE. Pair each step with an equal-sized XY batch from the labeled subset, cycling independently shuffled passes as needed. Use the identical XY stream for direct. At 100% use the same rows for both losses to match R1. Average the losses separately, with joint objective XY MSE + 0.1 times embedding MSE. No unlabeled XY in training, normalization, reporting of training metrics or selection. Verify with a masked-label corruption test.
- Match R1 MLPs, normalization and AdamW settings. At most 240 epochs per fit, patience 10, earliest minimum validation mean Euclidean XY error in native pixels. Check finite losses and log per-epoch train and validation curves and auxiliary MSE to the project W&B team. Freeze exact plan, code, cache and runtime hashes before fitting. Run 24 fits or reuse the R1 full-label pair for 2026 only if exact equivalence is verified.
- Freeze all selections before one test pass per new checkpoint. Primary contrast is joint minus direct at 1%. Report all budgets, per-seed values and paired differences, mean and sample SD across seeds. Show paired 95% trajectory bootstrap intervals on seed-averaged differences (10,000 draws, seed 2026), conditional on fitted runs. Describe instability, overfitting, failures, and uncertainty from the three draws. No test-driven tuning.

## Delivery

Use one authorized idle Bumbershoot2 GPU after UUID, lock and occupancy checks, or server CPU if appropriate. Use a pinned remote Git checkout, separate output directory and durable tmux session. Preserve R1 artifacts. Record launch, checkpoint and score evidence, raw paths and reproduction commands in this report and the branch Agent Log. Deliver a paper-ready table and a line chart of test error vs labeled count (log x, actual count ticks, both models, seed variation), plus fit curves. Have outputs checked independently. No paper edits, external paid calls or merge.

The run will fit all 24 configurations in the [frozen plan](synthetic-label-efficiency-plan.json). Each partial-budget XY stream uses independently shuffled passes through the fixed label bank. The last eight-example auxiliary batch in an epoch receives eight XY examples, and the next epoch picks up where that label stream left off. At 100% the XY and auxiliary batches reuse the same rows in original indexing.

## Test results

Joint training lowered test error by **0.833 px (16.7%)** at the prespecified 50-label budget, with lower error in all three seeds. At 250, 1,250 and 5,000 labels, joint training had higher test error in all three seeds. Each seed and budget scored the same 2,500 previously used S5 test trajectories, one prediction per trajectory at +3.0 seconds.

The first two columns report mean Euclidean XY error in native pixels, averaged across seeds, with sample SD. The contrast is joint minus direct. The intervals resample whole test trajectories with the same draw across seeds and methods, after computing each trajectory's seed-averaged paired difference. They are conditional on the fitted runs and do not estimate variability across new label subsets or training seeds.

| Labeled training trajectories | Direct (px), mean ± SD | Joint (px), mean ± SD | Joint − direct (px), mean ± SD | Paired trajectory 95% interval (px) |
| ---: | ---: | ---: | ---: | ---: |
| **50 (1%)** | 5.000 ± 0.051 | 4.166 ± 0.153 | **−0.833 ± 0.191** | **[−0.882, −0.784]** |
| 250 (5%) | 2.580 ± 0.112 | 2.807 ± 0.305 | +0.227 ± 0.219 | [+0.199, +0.255] |
| 1,250 (25%) | 1.764 ± 0.050 | 1.968 ± 0.278 | +0.204 ± 0.280 | [+0.181, +0.227] |
| 5,000 (100%) | 1.748 ± 0.053 | 1.919 ± 0.175 | +0.171 ± 0.147 | [+0.148, +0.195] |

### Per-seed scores and fitting evidence

The score links open the corresponding W&B training and validation history. Both models had at most 240 epochs and the same patience. Each stopped after ten epochs without a new validation minimum.

| Labeled | Seed | Direct test (px) | Joint test (px) | Joint − direct (px) | Direct selected / run epochs | Joint selected / run epochs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 2026 | [5.055](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/5mcuh343) | [4.105](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/9iyi0ywq) | −0.950 | 6 / 16 | 72 / 82 |
| 50 | 2027 | [4.991](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/vq8qva7e) | [4.054](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/bkyq7xor) | −0.937 | 6 / 16 | 91 / 101 |
| 50 | 2028 | [4.954](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/ksopk51z) | [4.341](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/kqyoe3de) | −0.613 | 13 / 23 | 72 / 82 |
| 250 | 2026 | [2.479](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/azjy6ovm) | [2.695](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/eeilu0sb) | +0.216 | 32 / 42 | 39 / 49 |
| 250 | 2027 | [2.701](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/shavamld) | [3.153](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/0j5djxlk) | +0.452 | 42 / 52 | 14 / 24 |
| 250 | 2028 | [2.561](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/gad4kv2f) | [2.574](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/wbork40o) | +0.013 | 36 / 46 | 35 / 45 |
| 1,250 | 2026 | [1.717](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/21kjh7rx) | [1.770](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/nog951ac) | +0.052 | 52 / 62 | 56 / 66 |
| 1,250 | 2027 | [1.758](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/2e8umsb1) | [2.285](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/wyc7p9vj) | +0.527 | 52 / 62 | 21 / 31 |
| 1,250 | 2028 | [1.817](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/9qdz8fp0) | [1.848](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/qxvvmlkw) | +0.032 | 44 / 54 | 45 / 55 |
| 5,000 | 2026 | [1.715](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/j5oumky7) | [1.719](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/oxtxjymb) | +0.004 | 40 / 50 | 43 / 53 |
| 5,000 | 2027 | [1.809](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/8tfjcxf8) | [2.038](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/zs6t3qk0) | +0.229 | 32 / 42 | 26 / 36 |
| 5,000 | 2028 | [1.720](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/q1ivp5de) | [2.001](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/kh0dghvr) | +0.281 | 43 / 53 | 26 / 36 |

With 50 labels, direct training error was 0.70–1.60 px at selection while its validation error was 4.91–5.19 px. Joint training also showed a gap, with 0.58–1.04 px training error and 4.06–4.31 px validation error. These gaps are consistent with overfitting on the small labeled subsets. Under the matched stopping rule, joint validation error continued to improve long after direct training stopped. Joint validation embedding MSE at 50 labels fell from 0.266–0.269 in the first epoch to 0.020–0.025 at the selected epochs. The longer joint fits are part of the observed comparison.

At the larger budgets, the size of the penalty varied by seed. The +0.527 px contrast for seed 2027 at 1,250 labels was larger than the +0.032 and +0.052 px contrasts in the other seeds. The full-label 2026 pair reproduced both R1 selected epochs and test means, while the two added seeds gave larger joint penalties. All 24 histories were synced to W&B, and the run exited without a failed fit.

### Scope and limitations

The 50-label result applies to this synthetic distribution, this auxiliary weighting, and selection with all 2,500 validation labels. Seeds jointly vary the labeled subset and training randomness, so three runs give limited resolution about either source of variation. The auxiliary clip shares 37 frames with the observation, and the experiment does not isolate the effect of its unseen frames from supervision supplied by overlapping content. The result locates an improvement at the smallest measured budget. It does not identify the threshold between 50 and 250 labels or compare alternative auxiliary treatments.

### Artifact evidence

The completed output is `/millcreek/home/sunil/cv-synthetic-label-efficiency/outputs/syn-r2-20261217`. It contains the seed manifests and their digests in `execution.json`, 24 fit histories and checkpoints, `selections.json`, the single `test-release.json` receipt, `test-predictions.npz`, `results.json`, `label-efficiency.png` and `label-efficiency-fits.png`. The test scores are stored in the sealed output. The W&B links show fit histories. An independent reviewer passed the code and artifact audit, checked all 12 seed-by-budget memberships and all 24 histories and digests, and reproduced the reported test scores, seed summaries and trajectory intervals.

| Artifact | SHA-256 |
| --- | --- |
| Execution record | `408f77b9d0a6eef13aeb940572f029349ebf8a26d028be0298580ce08884a977` |
| Selection manifest | `a3d8594f9322d35a2b9d2b1292783cebb83fdd580263be5200608ce83cd20f01` |
| Per-trajectory test predictions | `6fa66b3d2806cd00973480b0d1f3397062d1e77d37d226389ec6636e19bfba81` |
| Test results | `6fae20c90bf2a07ec589969e9d67f35f74211f389da6427e8d008e09fae53922` |

## Reproduction and launch

The run used detached source commit `46b47bcf48688624f974db71f70e69f5e9866831`, plan SHA-256 `9e52688b4e77ad509e0b2a28d27979198780e73fccdd9733fa8a1dcc6d0b626e` and the locked R1 server runtime. The fit and test cache hashes and runtime lock SHA-256 are in the plan. Source observation and auxiliary vectors came from the sealed R1 development cache. The cache loader checks shape and finiteness of the entire cached XY array as an integrity check. Only training labels at the declared prefix are materialized for XY updates and metrics. Coordinate normalization uses the fixed 79-pixel canvas scale. Held-out validation uses all 2,500 labels at every budget.

The Bumbershoot2 worker acquired both project and host locks for RTX 4090 UUID `GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6` at 2026-12-17 14:24:11 UTC in tmux session `syn-r2`. The control directory is `/millcreek/home/sunil/cv-synthetic-label-efficiency/outputs/syn-r2-control`, with `worker.lease`, `worker.log` and `worker.sh`. The launcher SHA-256 is `8c49ba60fe6de79a4818fe0b51555332ddf502e59cbe988a0ccf9c74fe99b2b4`. The untracked data and artifacts are in sibling `syn-r2-20261217`. The worker attaches the GPU only after verifying the UUID, source, plan, prior exit and live occupancy under both locks.

From the pinned source checkout, acquire both GPU locks, set `CUDA_VISIBLE_DEVICES` to the authorized UUID, and load the project's W&B environment from the root `.env`. Use a new output path.

```bash
export PYTHONPATH="$PWD/src"
r1=/millcreek/home/sunil/cv-synthetic-single-clip/outputs/syn-r1-20261216
runtime=/millcreek/home/sunil/cv-task3-pilot/server
plan=docs/experiments/synthetic-label-efficiency-plan.json
uv run --locked --no-sync --project "$runtime" python -m \
  cv_final_project.synthetic_label_efficiency fit "$r1" "$output" \
  --plan "$plan" --runtime-lock "$runtime/uv.lock"
read -r seal _ < <(sha256sum "$output/selections.json")
uv run --locked --no-sync --project "$runtime" python -m \
  cv_final_project.synthetic_label_efficiency score "$r1" "$output" --seal-sha256 "$seal"
```

From the report checkout, regenerate both plots on CPU using `uv run --locked --no-sync --project "$runtime" python scripts/plot-synthetic-label-efficiency.py "$output"`. The test chart uses thin per-seed lines and mean ± sample SD error bars. Fit curves show all seeds, with dashed training curves, solid validation curves and dots at the selected epochs.
