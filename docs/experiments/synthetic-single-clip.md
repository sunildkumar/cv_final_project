# SYN-R1 — Synthetic single-clip forecasting

SYN-R1 asks whether future-embedding supervision improves three-second image-space centroid forecasts after controlling for the observation embedding and coordinate head. Codex synthetic_rerun owns implementation, verification, and execution. The authorized run uses one Bumbershoot2 GPU after lease and launch preflight.

## Declared protocol

Use the S5 9 fps constant-acceleration dataset and its existing 5,000/2,500/2,500 trajectory split. The observation video is frames 9–72 inclusive. The single-frame model receives frame 72. All learned models predict XY at frame 99, exactly 27 frames later. The auxiliary target is the frozen encoder embedding of frames 36–99 inclusive. This interval overlaps 37 observation frames and contains 27 future frames. The centered coordinate is the generator's target object centroid. Persistence predicts the frame-72 centroid.

Compare a fine-tuned ImageNet ResNet18 with an XY MLP, a direct XY MLP over the frozen V-JEPA2 observation embedding, and a matched joint MLP with an additional future-embedding regression head branching from its shared hidden representation. Inference takes only the observation. Use normalized XY MSE and an additional embedding MSE weighted by 0.1 for joint. Train with seed 2026, AdamW, batch size 128, a learning rate of 0.001 on heads and 0.0001 on the pretrained CNN, weight decay 0.0001, and at most 40 epochs for ResNet18 and 240 for each MLP. Select the earliest epoch with minimum validation mean Euclidean centroid error in native pixels. End after 10 epochs without a strict validation improvement or the epoch cap. Score each fixed selection once on test. Use 10,000 paired trajectory bootstrap draws at seed 2026 for the test mean joint-minus-direct error interval. Report W&B learning curves and individual test predictions. Prior S5 runs already evaluated this test split. The previous 240-epoch S5 experiment found continued MLP improvements after 40 epochs, motivating the matched higher MLP ceiling.

## State and dependencies

The S5 source and legacy cache manifest hashes match the historical plan on shared Millcreek storage. Extraction is underway. Fitting and test evaluation are pending.

Both embedding MLPs use shared widths 512 and 256, GELU, and the same XY head and initial weights. The joint MLP adds a linear 1,024-output head. The frozen V-JEPA2 vectors are means over encoder tokens. Direct and joint use the same ordered split and seeded batch permutations. The CNN sees the native 80 × 80 last frame replicated to RGB with ImageNet channel normalization and uses the same MLP widths on its 512-dimensional pooled features. It differs from the embedding models in both temporal input and backbone. Persistence uses the intensity-weighted centroid of the rendered last frame.

The auxiliary target is extracted for train and validation only. The test stage verifies the fixed selections against the full validation histories and checkpoint digests before opening the test cache. Test uses one forecast per trajectory and no test auxiliary targets. The visualization uses the first two examples in manifest order.

The extraction lease on Bumbershoot2 uses one RTX 4090, UUID `GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6`. Its output and worker receipt are under `/millcreek/home/sunil/cv-synthetic-single-clip/outputs/syn-r1-20261216`. It started at 2026-12-17 04:38:47 UTC from extraction commit `506fb946a861ddf20db0d555b0c0a35ecddccdbe`. The manifest join verified all 10,000 unique source and cached trajectory identities before launch.

## Reproduction

Use the original manifests below and an empty output directory on the approved GPU host. The commands assume the same pinned encoder and fit checkouts. Run the extraction module from commit `506fb946a861ddf20db0d555b0c0a35ecddccdbe` and the fitting module from `62e4e0d`. The encoder runtime lock SHA-256 is `f6e60c32fcc744dc69b499b242f151e9c9090842bb99a846ce1f8d1944433fc7` and the fit runtime lock SHA-256 is `213c96482edd8416986a445f6a25c7fb4c19b295c3c379640057b86f7db9e8e9`. Both use PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and Transformers 5.22.2. The fit environment uses W&B 0.31.2. The launcher verifies the local ImageNet file in preflight and passes its digest to the fitting command for metadata. The fitting command does not itself authenticate that file. The official ImageNet weight file SHA-256 is `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.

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

The output directory contains the worker scripts and receipts. In the run directory, `extract-worker.sh` has SHA-256 `5e3b39d2dead01d4a4c13530e27a9d632fd6184cbe70e5457f6b09780394553c` and `fit-worker.sh` has SHA-256 `acd88cf1d39d6abe987b0fbcd08c26d7e25f06dfabbde742ed302bde3e246185`. The fit worker is waiting for extraction to exit successfully and will hold the same two locks after a fresh occupancy check. It uses a separate immutable checkout.
