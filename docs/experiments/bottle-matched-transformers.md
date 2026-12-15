# Does forecasting help a matched spatial Transformer?

## Protocol declared before fitting

Compare two training procedures with identical inference architecture and
current visual information. Use the [streaming pilot](bottle-stream-pilot.md)
and [forecast study](bottle-stream-forecasts.md) development cache, labels
and matched 2 s rows. The 33,043 training windows come from 700 scenes.
The 1,429 validation windows come from 30 other scenes. Keep test scenes sealed.
Run seeds 2026, 2027 and 2028 for all three methods, including a fresh run
for the previously reported seed. Check that seed against saved classifications.

- Global current-only baseline with the original 128-unit GELU classifier.
- Direct spatial Transformer trained end to end with weighted classification
  loss. No true future embedding enters this model.
- Two-stage spatial Transformer fitted to predict the global future by MSE,
  frozen, then paired with the same classifier trained on current and predicted
  features. The original D7 substitution is a secondary diagnostic.

Both spatial models consume a global current token and 16 current 4×4 grid
tokens. Both have a width-128 two-layer Transformer with four heads and a
zero-initialized residual readout. Concatenate the current global feature
with the transformed feature. Use training-only normalization, matched
initialization and shuffling, AdamW at 0.0003, batch 256, weight decay 0.01,
20 epochs per stage and 0.1 head dropout. Fit the classifier using inverse
training class frequency weights. Select earliest minimum validation MSE
for the predictor and earliest highest validation macro-F1 for classification.
The two-stage method therefore has an additional pretraining stage. Each
component receives 20 epochs of updates in either procedure.

Primary statistic is the mean paired difference in validation window macro-F1
between forecast and direct spatial models. Also compare with the global
baseline. Use 2,000 paired scene bootstrap draws with seed 2026, resampling
each scene with all its windows and the same draw across methods and seeds.
Report the 2.5th and 97.5th percentiles conditional on selected checkpoints
and the three seeds. Report sample SD across seed estimates separately.
The initial exploratory run influenced the comparison. These validation
intervals omit selection uncertainty and cannot establish test performance.
