# Does additional training data improve bottle placement forecasts?

## Design fixed before collection

Compare nested sets of 140 and 700 training scenes, five attempts each. Add 560 independent scenes to the original training partition. Hold the same 30 validation scenes fixed. Retire the previously examined 30 assessment scenes. Reserve 150 new scenes for a single matched assessment after model selection. Five attempts from one initial scene remain together. Report eligibility and failures separately from stable placements.

The main cutoff is 0.8 seconds before release. The other four cutoffs are descriptive. Each method sees the same 16 current frames. Forecasts target pooled V-JEPA 2 features two seconds later. Only the diagnostic oracle sees the actual future at evaluation. Release alignment is retrospective. Success means stable supported placement under the collection rule.

## Comparisons

1. Repeat the previous direct and deterministic methods, keeping capacity fixed. Reuse original selected states where the protocol is unchanged. Compare large minus small balanced accuracy and average precision on the same new scenes.
2. At both scales train a conditional VAE for the same target. Draw 100 prior samples per observation with a fixed evaluation seed. Average the frozen oracle's probabilities across samples. Compare against plugging the deterministic Transformer forecast into that same oracle. Also compare with plugging in the mean of the samples. Use the original pooled oracle as a common readout across scales to separate changes in forecasting from changes in the classifier. Show scale-specific readouts separately.
3. Check Brier score, log loss, decision-direction spread and outcome separation. Score distributions with a proper score such as the energy score. Inspect whether samples depend on the latent variable and whether their spread matches observed errors. Additional spread alone is insufficient evidence of better predictions.

Use validation only for checkpoint and threshold selection. Keep the original oracle threshold for literal substitution diagnostics. Distinguish any separately calibrated thresholds. Resample whole scenes jointly across methods for 95% intervals. Keep the scientific unit clear when multiple clips or draws come from one attempt. Report training curves, actual sample counts, model sizes and compute. This is a single-seed comparison on one task. Different objectives and optimization budgets limit causal attribution.

## Execution

Collection, cache verification, deterministic fitting, probabilistic fitting and independent assessment are separate stages. Each fitting report freezes its detailed budget before fitting. No fresh assessment scores enter development.
