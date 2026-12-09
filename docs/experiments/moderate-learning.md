# Does more moderate training data improve warning?

## Frozen before fitting

Use prior moderate V-JEPA 2 float32 mean embeddings, scene splits and provisional Gemini labels. Discard unresolved timeouts. Only train and validation payloads are opened. At 20 Hz use active complete 16-frame clips, forecasting persistent state 64 frames ahead. Train on observed targets including post-onset. Use equal class weight, then equal episode weight within class. Compare linear logistic and two-layer width-384 GELU MLP with 0.1 dropout. AdamW learning rate 0.001, weight decay 0.01, batch 256, up to 60 epochs with patience eight. Select first maximum observed validation pre-onset AP including successes. Also report all-active pre-onset AP carrying terminal state forward, and successful alarms under the observed validation 5% threshold. This is exploratory validation performance.

For seeds 2026–2028 take nested 35, 70 and 140 training scenes from a seeded permutation. Each seed changes both initialization and scene order. Validation remains fixed. If headroom warrants collection, append 50 fresh training scenes and repeat against the same validation. Consider up to 140 additional scenes after reviewing evidence. No new test evaluation or label corrections.
