# Bottle representation pilot

Can existing V-JEPA 2 features locate the bottle and gripper in unseen scenes?
Use the [original development cache](bottle-dynamics-cache.md) only, plan
`977583d61305ce9334932d73b6d1419766e3790539f8ae2dfe9cc4ade3717c13`.
Use dense indices from 140 training and 30 validation scenes, 7,309 and
1,485 windows. Do not select by release. Match telemetry at each current
clip's final frame. A window needs a cached +2 s pair, which limits late coverage.

Compare global means, flattened 4 × 4 grids and learned attention over these
16 cells. Average native 8 × 16 × 16 tokens over time and within spatial
cells. Use train-only standardized inputs, a linear or 64-unit GELU readout
and a shared standardized regression MSE plus balanced binary cross-entropy.
Train six CPU arms for 20 epochs each with AdamW, learning rate 0.0003,
weight decay 0.01, batch 128, seed 2026. Use the final epoch for each arm.
Report mean Euclidean bottle error in cm as primary, plus gripper and relative
position, opening, rotation and binary balanced accuracy against training
means and majority classes. Null scores indicate missing class support.
Report window-weighted development results. Do not treat them as test estimates.

Compare current and future cosine before and after subtracting the training
current mean. Pair each validation window with a random other-scene future
using seed 2026 for a control. Check variance and covariance participation ratio.
No new video encoding or training of the backbone is planned.
