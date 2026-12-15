# Forecasted embeddings for continuous bottle events

## Protocol frozen before fitting

How much of the [two-second oracle gain](bottle-stream-pilot.md) survives
when a current clip is the only visual observation? Keep the same global
FP32 target, label rules, clip stride and 33,043 matched training windows
(700 scenes) and 1,429 validation windows (30 scenes). No test data.
Forecast only on the same preterminal examples used by classifiers.
Standardize using the training current distribution and predict the residual.
The copy control predicts zero change.

- Residual MLP with two 512-unit GELU layers.
- Transformer with two pre-norm layers, four heads, width 128 and position
  embeddings over a global token and 16 current spatial tokens. Include a
  direct 4×4 grid MLP control, since this input retains spatial information.
- Conditional VAE with width 256 and 16 latents. Add 0.01 times summed
  posterior-to-prior KL to reconstruction MSE. At inference average 16 prior
  draws with fixed noise seed 20261215. The posterior only runs in training.
- Guided residual MLP with unit-weight KL from the frozen D7 distribution
  on real pairs to its distribution on forecast pairs, plus MSE.

Each fit uses seed 2026, CPU, AdamW, batch 256, learning rate 0.0003,
weight decay 0.01 and 20 epochs. Select the earliest minimum validation
forecast MSE. Freeze it, then fit the pilot classifier on current plus predicted
features with the pilot inverse-frequency loss and earliest maximum validation
macro-F1. The direct grid uses the same classifier settings. Also substitute
the predictions into the exact frozen oracle. Check its true-future decisions
against all 1,429 archived predictions before training. Primary comparison is
fresh classifier window macro-F1 against D4 current-only. Report paired 95%
percentile intervals from 2,000 scene bootstrap draws, seed 2026, for fixed
selections. D6 controls duplicated inputs. D7 gives the reference gain.
Validation selection, shared training rows between stages and a single seed
limit inference. No multiple-comparison correction.
