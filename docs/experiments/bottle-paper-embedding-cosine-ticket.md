# PAPER-EMB-COS — Standardized embedding cosine distance

Question: how much directional error remains in the fixed future embedding
predictions whose MSE was reported in [the fit audit](bottle-fit-audit.md)?
On the same 1,429 development validation windows from 30 scenes, compare
persistence, selected residual MLP and spatial Transformer, using seeds
2026–2028 and the original archived full-training population normalizers.
No new training, inference fitting, threshold selection, holdout access or
GPU usage. Compute each per-window distance as one minus cosine similarity
of the predicted and actual standardized 1,024-dimensional future embedding;
use FP64 for the cosine arithmetic, equal weighting of windows and of seeds,
and reject zero norms. Verify archived row keys and per-seed MSE from the
same inference pass, with rounded means of 1.1333, 0.4145, and 0.4212 required
for the three arms. Use BS2 CPU in the pinned training runtime and save row
level distances, artifact hashes, seed-level metrics and equal-seed means.
