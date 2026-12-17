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
