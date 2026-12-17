# SYN-R1 — Synthetic single-clip forecasting

SYN-R1 asks whether future-embedding supervision improves three-second image-space centroid forecasts after controlling for the observation embedding and coordinate head. Codex synthetic_rerun owns implementation, verification, and execution. The authorized run uses one Bumbershoot2 GPU after lease and launch preflight.

## Declared protocol

Use the S5 9 fps constant-acceleration dataset and its existing 5,000/2,500/2,500 trajectory split. The observation video is frames 9–72 inclusive. The single-frame model receives frame 72. All learned models predict XY at frame 99, exactly 27 frames later. The auxiliary target is the frozen encoder embedding of frames 36–99 inclusive. This interval overlaps 37 observation frames and contains 27 future frames. The centered coordinate is the generator's target object centroid. Persistence predicts the frame-72 centroid.

Compare a fine-tuned ImageNet ResNet18 with an XY MLP, a direct XY MLP over the frozen V-JEPA2 observation embedding, and a matched joint MLP with an additional future-embedding regression head branching from its shared hidden representation. Inference takes only the observation. Use normalized XY MSE and an additional embedding MSE weighted by 0.1 for joint. Train with seed 2026, AdamW, batch size 128, a learning rate of 0.001 on heads and 0.0001 on the pretrained CNN, weight decay 0.0001, and at most 40 epochs for ResNet18 and 240 for each MLP. Select the earliest epoch with minimum validation mean Euclidean centroid error in native pixels. End after 10 epochs without a strict validation improvement or the epoch cap. Score each fixed selection once on test. Use 10,000 paired trajectory bootstrap draws at seed 2026 for the test mean joint-minus-direct error interval. Report W&B learning curves and individual test predictions. Prior S5 runs already evaluated this test split. The previous 240-epoch S5 experiment found continued MLP improvements after 40 epochs, motivating the matched higher MLP ceiling.

## Results

All 7,500 development clips were prepared and all three fits completed on one RTX 4090. The fixed models and persistence were evaluated once on the same 2,500 prior S5 test trajectories. Each trajectory contributes one prediction 3.0 seconds after frame 72. Errors are mean Euclidean distances in native 80 × 80 image pixels.

| Model | Observed input | Best epoch / epochs run | Validation error (px), n=2,500 | Test error (px), n=2,500 |
| --- | --- | ---: | ---: | ---: |
| Centroid persistence | Frame 72 centroid | — | — | 5.058 |
| ImageNet ResNet18 + XY MLP | Frame 72 RGB | 5 / 15 | 5.547 | 5.531 |
| V-JEPA2 + direct XY MLP | Frames 9–72 | 40 / 50 | 1.700 | 1.715 |
| V-JEPA2 + joint XY and future-embedding MLP | Frames 9–72 | 43 / 53 | 1.707 | 1.719 |

The paired mean test difference (joint minus direct) was **+0.0036 px**, with a 95% trajectory-bootstrap interval of **[−0.0274, +0.0349] px**. Both single-clip models had lower test error than either last-frame baseline. The matched direct and joint comparison gives no evidence of improved XY accuracy from this auxiliary objective under the tested weighting and seed.

### Fitting evidence

Validation XY error fell from 10.401 to 1.700 px for direct, from 12.415 to 1.707 px for joint and from 7.425 to 5.547 px for ResNet18. Each model stopped after ten epochs without a new validation minimum. Joint validation future-embedding MSE declined from 0.28476 in the first epoch to 0.02355 at the selected checkpoint. Its training auxiliary MSE declined from 1.62931 to 0.02230. Coordinate and total loss, native-pixel error, and joint auxiliary MSE were logged each epoch. [Direct W&B curves](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/626ah9bb) · [Joint W&B curves](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/pqo9c371) · [ResNet18 W&B curves](https://forge.coreweave.com/wandb/cv-final-project/synthetic-forecasting/runs/5slq69as)

The learning curves use dashed training traces, solid validation traces and markers at the selected epochs. The zoomed examples show forecasts and the exact frame-99 target over the observed frame 72. Both examples were selected by manifest order, and both panels use equal x and y scale.

### Interpretation and limits

The ResNet18 comparison changes both temporal context and backbone, so the gap cannot isolate the effect of temporal input alone. The auxiliary label's 37-frame overlap with the observation limits what the joint loss isolates about forecasting entirely unseen content. The bootstrap quantifies paired trajectory sampling variation for these fixed checkpoints, with one seed and a previously used synthetic test cohort. The comparison covered one auxiliary weight and horizon. No tuning sweep or replication was run.

## Run evidence

The artifacts are under `/millcreek/home/sunil/cv-synthetic-single-clip/outputs/syn-r1-20261216`. They include `development-cache.json`, the three `*-history.json` files, validation-selected weights and `selections.json`, the single `test-release.json` receipt, `results.json`, `test-predictions.npz`, `training-curves.png` and `test-examples-zoom.png`. The data source and legacy observation cache manifests matched the published S5 hashes. The extraction exit code and fit/score exit code were both 0. An independent reviewer also verified the test membership, selection, stopping, forecasts, metrics, paired interval, and artifact digests. Both GPU locks were available after scoring and verification.

| Artifact | SHA-256 |
| --- | --- |
| Development cache manifest | `b15f51c8074fef1b346a27e743250bf114f355fe9c0eaa013581d91bb78c35d6` |
| Frozen selections | `f2fc361eeb0019e4f7746c566eb63fe75f4ea0fee07ccf38f229317d39b11aa8` |
| Per-trajectory test predictions | `e6424ab9cb083c57a7e6318a07a71c3e4ea09c700aacbe0f73af4f1c08741b7f` |
| Test results | `b0ddf6ba01a02b67484e26b98282052a3759e104705e46e672149a9fd15a38c1` |

Both embedding MLPs use shared widths 512 and 256, GELU, and the same XY head and initial weights. The joint MLP adds a linear 1,024-output head. The frozen V-JEPA2 vectors are means over encoder tokens. Direct and joint use the same ordered split and seeded batch permutations. The CNN sees the native 80 × 80 last frame replicated to RGB with ImageNet channel normalization and uses the same MLP widths on its 512-dimensional pooled features. It differs from the embedding models in both temporal input and backbone. Persistence uses the intensity-weighted centroid of the rendered last frame.

The auxiliary target is extracted for train and validation only. The test stage verifies the fixed selections against the full validation histories and checkpoint digests before opening the test cache. Test uses one forecast per trajectory and no test auxiliary targets. The visualization uses the first two examples in manifest order.

The extraction lease on Bumbershoot2 uses one RTX 4090, UUID `GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6`. Its output and worker receipt are under `/millcreek/home/sunil/cv-synthetic-single-clip/outputs/syn-r1-20261216`. It started at 2026-12-17 04:38:47 UTC from extraction commit `506fb946a861ddf20db0d555b0c0a35ecddccdbe`. The manifest join verified all 10,000 unique source and cached trajectory identities before launch.

## Reproduction

Use the original manifests below and an empty output directory on the approved GPU host. The commands assume the same pinned encoder and fit checkouts. Run the extraction module from commit `506fb946a861ddf20db0d555b0c0a35ecddccdbe` and the fitting module from `62e4e0d930f90a22cea18916c2e44f35fca59df0`. The encoder runtime lock SHA-256 is `f6e60c32fcc744dc69b499b242f151e9c9090842bb99a846ce1f8d1944433fc7` and the fit runtime lock SHA-256 is `213c96482edd8416986a445f6a25c7fb4c19b295c3c379640057b86f7db9e8e9`. Both use PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and Transformers 5.22.2. The fit environment uses W&B 0.31.2. The launcher verifies the local ImageNet file in preflight and passes its digest to the fitting command for metadata. The fitting command does not itself authenticate that file. The official ImageNet weight file SHA-256 is `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.

Run each stage after acquiring the project and host locks for the approved UUID and checking occupancy inside the lease. Export `CUDA_VISIBLE_DEVICES` to that UUID and load the root project's W&B credential into the environment. Set `PYTHONPATH="$PWD/src"` in each source checkout.

```bash
s5=/millcreek/home/sunil/cv_final_project/outputs
source_manifest="$s5/s5-acceleration.dzDskd/videos/manifest.json"
legacy_manifest="$s5/s5a-parallel-cache.tZTdk0/cache/embeddings/manifest.json"
encoder_runtime=/millcreek/home/sunil/cv-task3-cache/encoder-cu128
fit_runtime=/millcreek/home/sunil/cv-task3-pilot/server
imagenet_sha=f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec

# Set experiment_output to a new, empty output directory.
uv run --locked --no-sync --project "$encoder_runtime" python -m \
  cv_final_project.synthetic_single_clip extract \
  "$source_manifest" "$legacy_manifest" "$experiment_output"

# Switch to the pinned fit checkout and refresh PYTHONPATH.
printf '%s  %s\n' "$imagenet_sha" "$HOME/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth" |
  sha256sum --check -
uv run --locked --no-sync --project "$fit_runtime" python -m \
  cv_final_project.synthetic_single_clip_fit fit \
  "$experiment_output" --imagenet-sha256 "$imagenet_sha"

read -r selection_sha _ < <(sha256sum "$experiment_output/selections.json")
uv run --locked --no-sync --project "$fit_runtime" python -m \
  cv_final_project.synthetic_single_clip_fit score "$experiment_output" \
  --source "$source_manifest" --legacy "$legacy_manifest" --seal-sha256 "$selection_sha"
```

The output directory contains the worker scripts and receipts. In the run directory, `extract-worker.sh` has SHA-256 `5e3b39d2dead01d4a4c13530e27a9d632fd6184cbe70e5457f6b09780394553c` and `fit-worker.sh` has SHA-256 `acd88cf1d39d6abe987b0fbcd08c26d7e25f06dfabbde742ed302bde3e246185`. The fit worker acquired the same two locks after extraction completed and checked occupancy again. It used a separate immutable checkout. The plotted evidence can be regenerated from the scored artifacts without model inference by running `uv run --locked --no-sync --project "$fit_runtime" python scripts/plot-synthetic-single-clip.py "$experiment_output"` from the report checkout.
