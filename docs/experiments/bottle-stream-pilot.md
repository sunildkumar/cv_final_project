# Two-second streaming bottle pilot

## Frozen protocol

Does seeing the actual future improve three-way classification over current
features alone? Use the [continuous development cache](bottle-continuous-cache.md)
with 700 training and 30 validation scenes. Use all five attempts per scene.
No test use. The first confirmed event wins. A failure is a confirmed pre-release miss
without any later confirmed lift in the recording (15 cm detector), confirmed
tip, or failed placement assessment. Completion requires the stable placement
assessment two seconds after release. Failure wins simultaneous ties.
Use the recorded policy continuation past native success for observed events.
See [collection](goal2-bottle-collection.md). Stop strictly before the event.
For unresolved episodes censor at native end. A timeout alone cannot establish
failure. Retrospective labels cannot be known online. The classifier sees
only the features specified for its arm.

Take 16 frames at 20 Hz every 10 frames. Predict the first event in (t, t+40]
or continue if the whole interval is event-free. Use the same exact future
endpoint for the oracle. Compare all arms on known targets with future footage.
Use global FP32 features for this first comparison. D1 predicts the training
majority, D2 observes elapsed time, D4 observes current, D6 duplicates current,
and D7 observes current and the real future. D6 controls for D7 input size.
No predicted embedding is used. Primary validation metric is window macro-F1.
Use training-only normalization, inverse-frequency cross entropy, 128 hidden
units, GELU, dropout 0.1, AdamW at 0.0003 with 0.01 weight decay, batch 256,
seed 2026, 20 CPU epochs per learned arm. Select each arm by maximum
validation macro-F1 with earliest tie. Report exploratory paired scene bootstrap
intervals on fixed predictions, 2,000 draws with seed 2026, no seed uncertainty.
