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
[the training campaign](https://github.com/sunildkumar/cv_final_project/pull/46). This analysis performs no fitting or checkpoint selection.

## Held-out results

The paired analysis was fixed in aec91e1 before test scoring. Training used
revision 0daf650 and seed 2026. All nine validation selections were sealed
before CPU test evaluation. We analyzed the frozen prediction files locally
with Python 3.12 and Matplotlib 3.11.2. The local artifacts are under
`outputs/timeout-analysis/` in the project workspace. To regenerate from
Bumbershoot, use the paths above or copy the manifests, plan, selection files,
seal, predictions and cutoff metrics while retaining their directory layout.

All 150 held-out trajectories remained active at every cutoff. Fifty timed out.
Twenty-three of 30 scenes contained both outcomes, yielding 114 comparable
pairs at each cutoff. All 2,000 bootstrap draws included a mixed scene.
The figures use all twelve cutoffs. Tables give five-cutoff means and
95% scene bootstrap intervals on the 0–1 scale.

| Model | Timeout AP | Matched concordance |
|---|---:|---:|
| DINO MLP | 0.7008 [0.63542, 0.76268] | 0.7268 [0.66520, 0.78409] |
| Video MLP | 0.7114 [0.65364, 0.77128] | 0.7551 [0.70833, 0.79868] |
| Video MLP + residual | 0.6960 [0.63786, 0.75404] | 0.7355 [0.68406, 0.78478] |
| RNN | 0.7204 [0.67567, 0.77239] | 0.7428 [0.70350, 0.78551] |
| RNN + residual | 0.7063 [0.65494, 0.76032] | 0.7304 [0.68333, 0.77437] |
| GRU | 0.7202 [0.67635, 0.77164] | 0.7261 [0.68888, 0.76594] |
| GRU + residual | 0.7188 [0.67380, 0.76644] | 0.7210 [0.68636, 0.75463] |
| Transformer | 0.7160 [0.66389, 0.77232] | 0.7486 [0.69800, 0.79334] |
| Transformer + residual | 0.7083 [0.65693, 0.76651] | 0.7420 [0.70067, 0.78158] |
| Clock | 0.3333 [0.24667, 0.43333] | 0.5000 [0.50000, 0.50000] |

### Paired differences

Each row subtracts the reference from the model. The lower bound for the
residual GRU AP contrast rounds close to zero and remains negative.

| Model | Reference | AP difference | Matched difference |
|---|---|---:|---:|
| Video MLP | DINO MLP | 0.0106 [-0.01821, 0.03995] | 0.0283 [-0.01786, 0.07681] |
| Video MLP | Clock | 0.3780 [0.31642, 0.44770] | 0.2551 [0.20833, 0.29868] |
| Video MLP + residual | Video MLP | -0.0154 [-0.02887, -0.00237] | -0.0196 [-0.05070, 0.01212] |
| RNN + residual | RNN | -0.0141 [-0.03315, 0.00097] | -0.0123 [-0.04211, 0.02099] |
| RNN | Video MLP | 0.0091 [-0.01022, 0.03361] | -0.0123 [-0.06333, 0.03841] |
| RNN + residual | Video MLP + residual | 0.0103 [-0.00224, 0.02453] | -0.0051 [-0.04168, 0.02708] |
| GRU + residual | GRU | -0.0014 [-0.02294, 0.01683] | -0.0051 [-0.03333, 0.02143] |
| GRU | Video MLP | 0.0088 [-0.01423, 0.03785] | -0.0290 [-0.06800, 0.01091] |
| GRU + residual | Video MLP + residual | 0.0228 [-0.00002, 0.04724] | -0.0145 [-0.05872, 0.02655] |
| Transformer + residual | Transformer | -0.0077 [-0.02270, 0.01271] | -0.0065 [-0.03913, 0.02333] |
| Transformer | Video MLP | 0.0046 [-0.01429, 0.02493] | -0.0065 [-0.04924, 0.03473] |
| Transformer + residual | Video MLP + residual | 0.0123 [-0.00702, 0.03816] | 0.0065 [-0.03734, 0.04711] |

### Interpretation

The video MLP ranked timeouts above successes in the same starting scene
with mean concordance 0.755. Its predictions therefore contain information
beyond the starting layout. Policy randomness and action noise both vary
across attempts. The paired comparison leaves their individual effects open.

The video MLP AP rose from 0.517 at 3.95 seconds to 0.834 at 4.75 seconds.
Matched concordance rose from 0.594 to 0.786 over the same interval. At
9.55 seconds AP reached 0.966 and concordance 0.971. This timing observation
is descriptive. Identifying which manipulation event accounts for the rise
would require inspecting aligned rollouts.

Every recurrent-versus-MLP interval includes zero under matched objectives.
Residual supervision lowered mean AP and concordance for each video backbone.
Only the video MLP AP decrease excludes zero among the four auxiliary AP
contrasts, before multiplicity correction. One seed limits generalization.
The DINO comparison also changes pretraining and encoder architecture.
