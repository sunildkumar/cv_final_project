# Bottle embedding trajectory

## I8 protocol

Show how one real validation bottle rollout moves through global embedding space, and where a fitted model places the corresponding two-second futures. Reuse the fixed fit-audit cohort and the seed 2026 shallow residual MLP checkpoint. Use the first failure in lexicographic validation scene order with at least 10 matched windows. Fix eligibility and select the scene from cohort metadata before projecting any points. Use no test scenes.

Fit a single centered, unwhitened two-component PCA on all current global embeddings in the fit-audit training cohort. Project past, current, observed future, and predicted future embeddings through that same transform. Index observed positions by their encoded temporal endpoint, and plot each prediction at its target time, two seconds after its origin. Deduplicate observed frame windows by exact temporal identity. Use chronological direction and sparse time labels to keep the plot legible. Include the explained-variance percentages and identify the validation scene, outcome, model and matched-window count.

Accept I8 when the replay checks cover the split, model checkpoint, matched rollout and horizon, PCA fitting uses training currents only, and the rendered plot makes time direction and corresponding observed and predicted futures legible. Preserve the reproduction commands and identify the source revision and outputs. The visualization describes one selected rollout in a low-dimensional projection.

## C1b follow-up

Full validation-cohort comparison of within- and between-trajectory distances stratified by outcome remains queued. Freeze the temporal alignment, aggregation unit and distance baselines before executing that comparison.
