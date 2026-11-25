# S5 synthetic acceleration pilot

## Method

Predict the center position three seconds after the last observed frame from frozen cached video embeddings.
Select each checkpoint by the minimum validation mean Euclidean XY error. Evaluate the fixed selections once on test.
Both centroid references use observed frames. The learned models use only the frozen embeddings as forward inputs.

- Source revision: `acaff90e5d73f0f9fc0fb29034bf120b6d201275`.
- Source manifest SHA-256: `7fb34d4b53e60fabf6e64be90237b938040b964ce02c77656b835d54bf736ccb`.
- Cache manifest SHA-256: `980c03baa3abd942da651b9f7f978dd6f1a25e05fae1a164470992939402dd01`.
- Frozen encoder: `facebook/vjepa2-vitl-fpc64-256` at `b3c1679b7c34d3255ef3547f27c7b226aefab26f`.
- Split counts: 5,000 train, 2,500 validation, 2,500 test trajectories.
- Seed 2026, 20 epochs, batch size 128, Adam learning rate 0.001, future-MSE weight 0.1.
- Fit runtime: NVIDIA A100 80GB PCIe, Python 3.12.9, PyTorch 2.11.0+cu128, Lightning 2.6.6.
- Run artifacts: `/millcreek/home/sunil/cv_final_project/outputs/s5c-parallel-campaign.pgNPK5/campaign/runs`.
- [Frozen execution plan and reproduction commands](s5-synthetic-acceleration-plan.json).

## Results

| Model | Validation mean XY error (px) | Test mean XY error (px) | Beats persistence | Train / validation | Test |
| --- | ---: | ---: | :---: | :---: | :---: |
| Current clip MLP (M1) | 2.9940 | 2.9950 | Yes | Offline | Offline |
| Causal GRU (M2) | 2.7974 | 2.7796 | Yes | Offline | Offline |
| Future embedding GRU (M3) | 2.8731 | 2.8537 | Yes | Offline | Offline |
| Causal transformer (M4) | 4.5287 | 4.5262 | Yes | Offline | Offline |
| Last-centroid persistence | — | 5.0576 | — | — | — |
| Quadratic centroid | — | 0.0396 | Yes | — | — |

M3 − M2 was **+0.0741 px** on the paired test set (95% percentile bootstrap interval [+0.0152, +0.1346] px). The bootstrap draws 2,000 samples of test trajectories with replacement using NumPy PCG64 seed 2026.
This interval describes the fixed checkpoints on this test set. There was one training seed, and the study covers controlled synthetic motion.

| Model | Validation-selected checkpoint SHA-256 |
| --- | --- |
| Current clip MLP (M1) | `c1d32f1bd25304208c5c2d34cccdd19dfcf6100d61f101dfc7087cd1fdb1b489` |
| Causal GRU (M2) | `0c34d9a2f32979aed7521eda7079855a5d7da673137ea7a05f824b91330ff0e5` |
| Future embedding GRU (M3) | `a851da34954ad86aa8740a18efd92518984d65db53b47021b44d02ddf819d32e` |
| Causal transformer (M4) | `480a6e76c99fa2373f1d49b2db7b629882f76af7cd32f924cd865e3562ca8384` |

## Reproduce

Use the verified source and merged cache in the execution plan. The encoder
procedure and measured batch settings are in [PR #18](https://github.com/sunildkumar/cv_final_project/pull/18).
From the pinned training checkout and prepared environment on floodcity, use
the [launch instructions](../../training/README.md#run-the-reviewed-s5c-comparison).
Set a fresh output root in a copy of the plan, compute its SHA-256, and pass
both to the launcher. The baseline, reporting, and playback CLI commands are
in [the training continuation](../../training/finish_pilot.sh).

The per-epoch CSVs and offline W&B bundles are under the fit and test
directories. The baseline predictions and three fixed held-out MP4s are under
`/millcreek/home/sunil/cv_final_project/outputs/s5c-parallel-campaign.pgNPK5/campaign` on floodcity.
