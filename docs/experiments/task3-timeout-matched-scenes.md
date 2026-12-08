# Does timeout discrimination persist within the same starting scene?

The [timeout campaign](task3-eventual-timeout.md) compares nine fixed models
on held-out scenes. We ask whether a higher predicted timeout score identifies
the unsuccessful attempt when two attempts start in the same scene. A model
could otherwise obtain good aggregate precision by recognizing difficult
initial layouts.

## Prespecified analysis

Use exactly the frozen selections from the campaign. Compare predictions at
the same elapsed time. For each initial scene containing both outcomes,
enumerate all timeout–success pairs. Give one point when the timeout has
the higher score, half for a tie, and zero otherwise. Average the pairs
within each scene and then average the scenes equally. A constant scorer
gets 0.5. Scenes with one outcome still contribute to ordinary AP.

Plot both metrics at each of the first twelve clip boundaries. The primary
summary averages frames 15, 63, 111, 159 and 191 with equal weight. At a fixed
cutoff the elapsed-time baseline is constant, so its AP equals prevalence.
DINO is the same classification-only reference in both panels.

Use 2,000 paired bootstrap samples, seed 2026. Sample held-out scenes with
replacement and keep every attempt, cutoff and model together. Exclude draws
without a mixed scene. Report the 2.5th and 97.5th percentiles. Compare video
MLP with DINO and clock, each residual model with its plain counterpart, and
each recurrent model with the video MLP under the same objective. Intervals
describe scene sampling uncertainty for one fitted seed. They are unadjusted
for multiple comparisons.

## Reproduction

Use the campaign's checkout at revision 0daf650 for training and its independent
selection audit. Run this analysis from the stacked analysis branch after the
test audit passes. In the shared Bumbershoot home, run

```sh
uv run --locked --extra encoder-cpu --with matplotlib==3.11.2 python scripts/task3_timeout_analysis.py ~/cv-task3-timeout/outputs/timeout ~/cv-task3-cache/outputs/production/vjepa/manifest.jsonl outputs/timeout-analysis
```

The command verifies the source manifest and selection digests, matches
predictions by episode and frame, checks labels and recomputes the five saved
AP values. It writes analysis.json, timeout-ap and timeout-matched figures
in PDF and PNG. Raw predictions, checkpoints and W&B run references belong to
the linked campaign. This analysis performs no fitting or checkpoint selection.
