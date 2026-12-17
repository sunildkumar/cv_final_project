# SYN-R2 — Does predicting future embeddings help when XY labels are scarce?

Owner: synthetic_rerun. Status: assigned for execution. Parent: [SYN-R1](synthetic-single-clip.md) at 7afff0c. Keep this work on codex/synthetic-single-clip, separate from the manuscript.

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
