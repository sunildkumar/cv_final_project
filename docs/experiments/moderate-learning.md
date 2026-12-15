# Does more moderate training data improve warning?

The pooled MLP improved most before 190 training scenes. Additional scenes produced little change in its validation ranking. Timing disagreement is substantial. Trajectory-specific soft targets improved probability fit, while the apparent warning benefit depended on the scoring distribution. Prioritize independent human timing calibration and check whether richer heads still benefit before another large collection.

## Frozen before fitting

Use prior moderate V-JEPA 2 float32 mean embeddings, scene splits and provisional Gemini labels. Discard unresolved timeouts. Only train and validation payloads are opened. At 20 Hz use active complete 16-frame clips, forecasting persistent state 64 frames ahead. Train on observed targets including post-onset. Use equal class weight, then equal episode weight within class. Compare linear logistic and two-layer width-384 GELU MLP with 0.1 dropout. AdamW learning rate 0.001, weight decay 0.01, batch 256, up to 60 epochs with patience eight. Select first maximum observed validation pre-onset AP including successes. Also report all-active pre-onset AP carrying terminal state forward, and successful alarms under the observed validation 5% threshold. This is exploratory validation performance.

For seeds 2026–2028 take nested 35, 70 and 140 training scenes from a seeded permutation. Each seed changes both initialization and scene order. Validation remains fixed. If headroom warrants collection, append 50 fresh training scenes and repeat against the same validation. Consider up to 140 additional scenes after reviewing evidence. No new test evaluation or label corrections.

## Scaling evidence

Initial revision a0f6370, 190-scene fits 36734e6, 280-scene fits 313be04, CPU on Bumbershoot2. [Per-run metrics and W&B links](moderate-learning-runs.csv). The 30 fixed validation scenes include 44 successes, 101 timed failures and five unresolved timeouts. Pre-onset evaluation includes all successes. The observed support has 1,422 pre-onset windows. Including all active cutoffs gives 1,594. Values are mean pre-onset AP ± sample standard deviation across three seeds.

| Head | Train scenes | Observed validation | Active validation |
|---|---:|---:|---:|
| Linear | 35 | .545 ± .014 | .432 ± .017 |
| Linear | 70 | .564 ± .008 | .455 ± .009 |
| Linear | 140 | .568 ± .007 | .457 ± .007 |
| Linear | 190 | .595 ± .006 | .495 ± .010 |
| Linear | 280 | .601 ± .009 | .507 ± .012 |
| MLP | 35 | .619 ± .006 | .522 ± .011 |
| MLP | 70 | .645 ± .007 | .543 ± .015 |
| MLP | 140 | .662 ± .008 | .557 ± .007 |
| MLP | 190 | .669 ± .008 | .589 ± .024 |
| MLP | 280 | .668 ± .004 | .591 ± .012 |

Resampling validation scenes 2,000 times with replacement, paired across sizes and fixed training seeds (seed 781), gives a 70→140 MLP gain of .0174 with percentile interval [.0006,.0332] observed and .0136 [−.0134,.0366] active. The corresponding linear gains are .0040 [−.0045,.0131] and .0015 [−.0065,.0105]. These intervals omit training-set sampling and selection uncertainty. Validation is also used for checkpoint selection. The first seed improved on both supports and triggered the authorized +50 trial. The full seed set supports testing this increment but leaves the operational gain uncertain.

## Shortcut and annotation checks

The training-only smoothed elapsed-time lookup achieves validation AP .953 overall on observed windows, despite seeing no video. Restricting to pre-onset windows drops it to .395 (prevalence .283), or .277 (prevalence .252) with all active cutoffs. Success-dependent censoring and persistent positives make the overall task much easier.

Training has 461 resolved timeouts. Of these, 347 annotations land at whole seconds and 29 are within 0.8 s of a bowl-inside or drawer-closed predicate transition. Validation counts are 77 and eight out of 101. Five training and two validation timeouts first place the bowl inside after the proposed breakdown. Across all validation rollouts, 73/106 timeouts and 0/44 successes ever close the drawer with the bowl outside. This retrospective event could help audit failure modes. It cannot by itself identify the earliest visible error. Simulator predicates and model confidence are not independent onset ground truth.

### Blinded repeatability

Using seed 20261208, sample 40 distinct training scenes uniformly among those with a numeric onset and then one such timeout per sampled scene. Submit the original video alone to the unchanged Gemini 3.8 Flash prompt through OpenRouter. No previous answer, timing or simulator label enters the request. Keep repeats separate from the primary hard labels. The later uncertainty ablation explicitly reuses eligible training draws. Selection excludes initially unresolved calls and cannot estimate agreement on those. Repeating one model measures stability, not accuracy.

All 40 repeats returned a numeric time (zero null disagreements). Total provider cost was $0.15939375. Median absolute drift was 0.5 s, the 75th percentile was 2.625 s and the maximum was 5 s. Only 15/40 agreed within 0.4 s and 21/40 within one 0.8 s observation interval. Seven moved by more than the entire forecast horizon. Interpret precise warning lead cautiously and prioritize a blinded human timing check before investing heavily in additional weak labels.

Raw absolute paired drift distribution in seconds, with no clip identities to preserve blind review:

| Drift | 0 | .2 | .3 | .5 | 1 | 1.5 | 2 | 2.5 | 3 | 4 | 4.5 | 4.94 | 5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pairs | 13 | 1 | 1 | 6 | 5 | 2 | 1 | 1 | 3 | 4 | 1 | 1 | 1 |

The offline queue randomizes presentation order, starts at frame zero, omits model evidence and markers, and only loads the comparison after all decisions, export and explicit reveal. This is procedural blinding. Do not inspect comparison.js or repeat-only.jsonl before reviewing. No human decisions are included.

## Reproduction

Use the locked training environment with W&B credentials. Original runs and histories live in ~/cv-moderate-learning/outputs/curves. The diagnostics JSON is in ~/cv-moderate-extra/outputs on the shared home.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
m=~/cv-task3-moderate-cache/outputs/production/vjepa/manifest.jsonl
l=~/cv-task3-moderate/outputs/annotations/labels.jsonl
run() { uv run --locked --project training --env-file "$HOME/cv_final_project/.env" python -m "cv_final_project.$@"; }
run scene_curves "$m" "$l" outputs/curves
run scene_summary outputs/curves "$m" "$l"
run scene_diagnostics ~/cv-task3-moderate/outputs/production "$l" "$m"
```

On the annotation host, use the prior moderate annotation directory with its original MP4 files. Fresh calls cost money. Preserve the existing ledger on restart. Never publish the reviewer's answers into training automatically.

```sh
uv run --locked --env-file .env python -m cv_final_project.repeat_onsets outputs/moderate-annotations outputs/extra-annotations
uv run --locked python -m cv_final_project.blind_review outputs/extra-annotations outputs/extra-annotations/blind40
```

## Expansion decision recorded before +50 scoring

Keep the original validation set fixed. Append only training scenes 200–249, each with five independent unit-scale π0 attempts, unchanged moderate placement, camera and timing. The scene seed is 3000000 + 100 times the scene index. Policy seeds add one through five. No motor noise. Repeat the exact pooled recipe for all three seeds and both heads at 190 training scenes. Compare observed and all-active pre-onset AP against 140 scenes, paired by validation scene. A separate raw-head experiment uses means computed from the stored FP16 tokens for its matched pooled control. Consider a further 90 scenes only with improvement on both supports and consistent seed direction, or a clear corroborating raw-head gain. Otherwise prioritize human timing calibration. This is a resource decision, not a significance test.

Reproduce the combined figure with:

```sh
uv run --no-project --with matplotlib==3.11.2 python scripts/plot-moderate-learning.py docs/experiments/moderate-learning-runs.csv outputs/extra-annotations/repeat-only.jsonl learning.png
```

### Updated collection decision

While the +50 cache was still being built and before any +50 model score was available, Sunil prioritized measuring the larger scale directly. Proceed to +140 after verifying +50 unless a material quality or capacity problem appears. Preserve every +50 manifest and label row as an exact prefix, append scenes 250–339, and compare 190 and 280 training scenes on the same validation set. This supersedes the conditional resource rule above. No validation or test scenes are added.

## Expansion reproduction and artifacts

The shared root is ~/cv-moderate-extra/outputs. Keep the source checkout pinned separately from the output directory. The first 25 new scenes used Bumbershoot1 GPU 3 and the next 25 used GPU 0, each in a detached tmux worker. Collection revision fbaa03a. Use the same locked server environment and pinned policy assets as [moderate production](task3-moderate.md). Keep each scene on one GPU. The embedding worker uses the locked encoder-cu128 environment, both project GPU leases, and revision 36734e6 for +50. It caches FP16 tokens and computes the prior compact control with GPU float32 reduction before casting. The raw-arm matched pooled baseline separately averages the stored FP16 tokens.

```sh
root=$HOME/cv-moderate-extra/outputs
extra=50
export TORCH_COMPILE_DISABLE=1
scripts/task3-worker.sh "$GPU_UUID" --output "$root/production" --extra-training --scenes $(seq "$FIRST" "$LAST")
TOKEN_MODULE=cv_final_project.extra_cache scripts/token-worker.sh "$GPU_UUID" "$root" --extra "$extra" collect
# On the annotation host, preserving the same response ledger and budget
uv run --locked --env-file .env python -m cv_final_project.video.moderate_annotations outputs/extra-annotations --extra "$extra"
# On the shared filesystem host, using the locked training environment
run extra_cache "$root" --extra "$extra" merge \
  --base-pooled "$m" --base-tokens ~/cv-task3-tokens/outputs/production/manifest.jsonl --base-labels "$l" \
  --prior ~/cv-task3-pilot/outputs/{production,pilot,pilot-v2,gripper-qualification} \
          ~/cv-task3-diversity/outputs/{qualification,pilot} ~/cv-task3-moderate/outputs/production
run scene_curves "$root/merged-50/pooled.jsonl" "$root/merged-50/labels.jsonl" outputs/curves --sizes 190
run scene_summary outputs/curves "$m" "$l" --sizes 35 70 140 190
```

For +140, use revision 313be04 for embedding and merge, extra=140 and only fresh scenes 250–339 in collection. Pass --skip-verified 50 to embedding. Merge still rechecks all files and requires identical +50 prefixes. Use merged-140 for the 280-scene fit and include 280 in the summary. The annotation host checks both workspace and key balances before every batch, reserving $1 and accounting for unknown calls. The $100 incremental ceiling covers the repeat audit and both expansion stages together. This is a spending limit, not a target.

The merged labels are the unchanged original rows followed by new model proposals. The original manifest rows retain all fields except path, rewritten to absolute shared locations. Held-out membership and metadata are carried through without scoring, inspecting test predictions, or reading held-out video and cache payloads. The disjointness audit compares prior receipt identity fingerprints, including initial RGB where recorded. Some legacy pilot receipts lack that RGB digest. An exact match check cannot exclude similar layouts.

### First 50 new scenes

All 250 attempts passed rollout verification. There were 65 successes and 185 timeouts, with mixed outcomes in 28 scenes. The same Gemini prompt returned 178 numeric times and seven success contradictions, left unresolved. This stage cost $0.77839725 excluding the separate repeat audit. The seven cases remain available under review-50/manual.html on the annotation host. No human corrections entered the fit.

The first expansion added 6,957 complete clips. Merge checked every new file and separated the 50 scenes from the prior receipt identities. The release hashes are recorded under ~/cv-moderate-extra/outputs/merge.log.

### Full expansion

All 700 new attempts passed the audit. The 140 new scenes include 92 with mixed outcomes. Of 480 timeouts, Gemini returned 459 times and 21 success contradictions, left unresolved in review-140/manual.html. These and 220 simulator successes yield 679 additional eligible episodes. Annotation cost across both expansion stages was $1.95048150. No held-out examples were added.

The final 90 scenes ran on Bumbershoot1 GPU 3 (250–294 and 325–339) and GPU 0 (295–324). Bumbershoot2 GPU 0 began encoding under a 45-minute allocation. Bumbershoot1 GPU 3 resumed the same command and verified existing outputs. The merge reproduced every +50 prefix and added 18,859 clips relative to the original 1,000 episodes. Use merged-140/{tokens,pooled,labels}.jsonl under the shared output root, SHA-256 prefixes aa391b5962f3, ee383f66c7bf and 2d836b982df4 respectively. The original merge log mistakenly printed label inventory counts. Direct counts from both feature manifests agree, and the console bug was fixed at 69f78cf.

From 190 to 280 scenes the paired MLP change was −.0010 [−.0166,.0143] observed and +.0025 [−.0183,.0277] all active. Linear changed +.0060 [−.0015,.0167] and +.0115 [.0034,.0214]. This supports diminishing returns for this MLP under the fixed recipe. The number of optimizer updates per epoch grows with data, and these results do not establish a data ceiling for other architectures.

### Frozen-label sensitivity

Separately, rerun the identical prompt on every previously timed validation timeout. The request contains the video and fixed prompt, with no first-pass decisions. Retain the original labels and model selections. To reproduce on the annotation host with the same input layout and shared accounting ledger, run

```sh
uv run --locked --env-file .env python -m cv_final_project.validation_repeat outputs/moderate-annotations outputs/extra-annotations
```

The repeat cost $0.429. Of 101 episodes, four lost their numeric label. Among the 97 numeric pairs, median absolute drift was 0.5 s (quartiles 0 and 2 s, maximum 10 s). Only 29/97 agreed within 0.4 s and 51/97 within 0.8 s. In 13/97 the change exceeded the entire 3.2 s forecast horizon. These are repeated judgments by the same annotator on the same recordings. They measure repeatability and cannot establish accuracy. Selection on original availability excludes originally unresolved failures. Frozen validation predictions can be rescored on the intersection plus successes using ~/cv-moderate-extra/outputs/annotations/validation-repeat-v1.jsonl (SHA-256 07c9cb1567217c93d9be7ad989120bc726785ac2aecc449649e030f0221b57f2).

At 190 scenes, the three-seed MLP reached observed pre-onset AP 0.6694 (seed SD 0.0078) and all-active 0.5885 (0.0236). Relative to 140 scenes the paired scene intervals for the change are [−0.0077, 0.0274] and [0.0103, 0.0606]. The linear model reached 0.5953 (0.0063) and 0.4954 (0.0102), with change intervals [0.0068, 0.0519] and [0.0186, 0.0615]. Its earlier plateau did not persist. Extra scenes helped on the full active support even though the observed-only MLP gain remains uncertain. These intervals condition on checkpoint selection and the sampled training sets.

### Predeclared smoothing diagnostic

Use only the original 140 training scenes. Reuse their hard MLP runs and fit six matched alternatives (2026–2028 seeds × robust or SD scale). Treat the 40 training repeat pairs as independent noisy measurements of a common time within each pair. Estimate one annotation's global scale by median absolute paired difference divided by (0.67448975 × √2), or sample SD of signed differences divided by √2. The first approximation assumes zero-centered Gaussian differences and the second is sensitive to long tails. Neither estimates systematic bias. At observed training cutoffs for failures use Φ((cutoff + 64 − onset frame)/(20 × scale)). Successful targets remain zero. Preserve weights computed from hard labels and the complete optimizer, stopping and hard validation selection procedure above. Compare original pre-onset AP on observed and all active support. Separately rescore all frozen models against each set of hard timestamps on the same 97 twice-timed failures and 44 successes, rebuilding pre-onset eligibility for each label version. Report both scales without selecting by repeated scores. No test access or new requests.

### Smoothing results

Mean validation pre-onset AP across three seeds. Each pair gives observed / all active. The full comparison has 101 timed failures and 44 successes. The last two columns use the same 97 twice-timed failures and 44 successes. Windows can change when the annotation moves. See [per-seed scores and W&B](moderate-smoothing.csv).

| Training target | Full original | Common original | Common repeat |
|---|---:|---:|---:|
| Hard | .6621 / .5567 | .6605 / .5540 | .6522 / .5278 |
| Robust σ = 0.524 s | .6555 / .5474 | .6526 / .5437 | .6383 / .5090 |
| SD σ = 1.501 s | .6534 / .5524 | .6523 / .5504 | .6332 / .5134 |

Neither global smoothing scale improved mean AP in this pooled MLP. Keep hard targets for the primary comparison. The experiment does not test event-dependent uncertainty, other architectures or agreement with a human. The hard-label weights can still change abruptly around each onset even with smooth targets.

Reproduce from 306e6f3 on Bumbershoot2 CPU after the base fits. Use the same two-thread settings and W&B environment above. The script reuses the exact hard checkpoints, logs hard training and validation diagnostics for every arm, and saves smoothing.json beside the curves.

```sh
ann=$HOME/cv-moderate-extra/outputs/annotations
run scene_smoothing "$m" "$l" "$HOME/cv-moderate-learning/outputs/curves" \
  "$ann/repeat-only.jsonl" "$ann/validation-repeat-v1.jsonl"
```

### Predeclared trajectory-specific uncertainty experiment

Keep the same 461 training and 101 validation failures with an original numeric time. Include all eligible successes as constant zero. Obtain five blinded same-prompt decisions per eligible failure including prior equivalent responses. Exclude null draws from the per-trajectory mean and sample SD. A singleton or zero SD gives a point mass. Compare the untruncated Gaussian CDF with the empirical CDF of numeric decisions. This estimates annotator dispersion, conditional on an originally numeric label. It cannot measure human accuracy.

At cutoff t in seconds, evaluate squared error between predicted probability and F(t+3.2) on observed and all active windows. Report mean first-warning credit across failures, F(t+3.2)−F(t) at the first threshold crossing, zero when absent. Reuse each checkpoint's threshold from the original observed validation success budget and report actual successful trajectory alarms separately on each support. Rescore existing 140-scene linear, hard and globally smoothed MLP fits. Then fit three matched trajectory-Gaussian MLP runs using only training distributions as targets, keeping hard weights, seeds, validation selection and all controls unchanged. No selection on the new metrics and no test access.

After the frozen-controls analysis showed that applying observed thresholds across all active times exceeded the alarm budget, we added a matched all-active comparison before fitting trajectory-specific targets. Set the active threshold immediately above the third largest successful validation trajectory peak over all active times. This caps alarms at two of 44, with fewer possible under ties. Keep the frozen observed-threshold transfer as a secondary diagnostic. Neither threshold is estimated out of sample.

### Distributional reproduction

On the local annotation host keep the original moderate labels, videos and prior repeat ledger. Reuse original prompts and responses from the same pinned campaign. The five-draw collector at b8244bc uses separate receipts under five-v1/responses, ten concurrent requests, a $25 cap for this phase and live credit checks. Existing output files are immutable. Never run this against the test split. Mirror the resulting JSONL files to the shared annotations directory. On the research host, revision be36b6b adds matched all-active scoring.

```sh
# Annotation host
uv run --locked --env-file .env python -m cv_final_project.five_labels \
  outputs/moderate-annotations outputs/extra-annotations
# Shared host with the training environment, same thread limits and W&B as above
curves=$HOME/cv-moderate-learning/outputs/curves
ann=$HOME/cv-moderate-extra/outputs/annotations
run scene_uncertainty "$m" "$l" "$curves" "$ann/five-val-v1.jsonl"
run scene_uncertainty "$m" "$l" "$curves" "$ann/five-v1.jsonl" --fit
```

For hard validation metrics each cutoff is positive from the first frame at or after the original numeric timestamp shifted back 64 frames. For distributional metrics, timestamps remain continuous seconds. A point exactly at the cutoff earns zero warning credit. A point exactly at the horizon earns full credit. The squared error is against a soft probability and excludes irreducible Bernoulli variance. Class-weighted logits are passed through sigmoid without probability recalibration. Untruncated Gaussian tails can put mass outside the recording. Empirical scoring avoids that assumption but has only a few draws. The original annotation is one draw, so this diagnostic is not independent validation of its correctness.

Five-draw release SHA-256 1d30c74780636cab034f0f22860a22786a42f9006d65ba111880afc5afdec1c4. Of 2,810 slots, 562 reuse original times, 141 reuse prior blinded requests, and 2,107 are new attempts. Of these new attempts, 2,106 reported $8.665467 total and one returned an incomplete response with unknown cost. Reserve $0.05 and leave it null. Including expansion and the earlier repeats, tracked charges are $11.20434225 plus that unknown. Receipts are under annotations/{responses,five-responses} on shared storage. No primary labels changed.

| Split | Five numeric | Four | Three | Two | One | Exact zero SD with ≥2 | Median effective SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 425 | 22 | 9 | 2 | 3 | 39 | 0.631 s |
| Validation | 95 | 3 | 0 | 3 | 0 | 9 | 1.095 s |

The effective width treats the three singletons as point masses. No eligible episode lost all labels because the original time was required. The original 33 unresolved training and five unresolved validation failures remain outside this comparison. Missingness may correlate with ambiguity.

### Uncertainty results

Means over the same three seeds and original 140 training scenes. The table uses all 3,907 active validation windows. First-warning credit averages over all 101 eligible failures, including non-alerts. Each seed and model raised alarms on exactly 2/44 successes under matched calibration. Lower squared error and higher credit are better. [Per-seed evidence, operating thresholds and W&B](moderate-uncertainty.csv).

| Head and target | Hard pre-AP | Gaussian squared error | Empirical squared error | Gaussian warning | Empirical warning |
|---|---:|---:|---:|---:|---:|
| Linear hard | .457 | .0662 | .0692 | .084 | .077 |
| MLP hard | .557 | .0568 | .0595 | .128 | .137 |
| MLP robust global | .547 | .0602 | .0637 | .114 | .121 |
| MLP SD global | .552 | .0568 | .0605 | .111 | .115 |
| MLP trajectory | .565 | .0518 | .0551 | .142 | .130 |

On the 3,331 observed windows, hard versus trajectory MLP gave hard pre-AP .662 versus .661, Gaussian squared error .0463 versus .0432 and empirical squared error .0494 versus .0470. Observed Gaussian warning was .267 versus .284 and empirical warning .252 versus .275. The robust global arm appeared strongest for observed warning (.303 Gaussian), but transferring its original threshold to all active times produced 12.7 false alarms on average versus 8.0 for hard and 7.0 for trajectory, all out of 44 successful trajectories. Matched operating points remove that apparent advantage.

Trajectory targets improved mean probability fit under both distributional references. The first-warning result is inconclusive. The sign changes between Gaussian and empirical full-active scoring, and the three Gaussian scores for trajectory training span .064–.210. A 44-success calibration sample makes the alarm budget sensitive to individual trajectories. These are descriptive validation comparisons.

### Independent score reconstruction

At 934d9f6 a second implementation reproduced all 60 compact distributional rows, all nine paired smoothing comparisons and all 36 raw distributional rows from [the companion experiment](https://github.com/sunildkumar/cv_final_project/blob/85f30b1f3aa761de71db3f0fec33953ea4abd369/docs/experiments/raw-validation-soft.csv). It uses Python NormalDist, direct interval membership for point and empirical references, strict exceedance of the third-highest success peak, and independent tied-score AP. It reads saved validation scores. It does not rerun feature extraction or optimization. Save the linked CSV as raw-validation-soft.csv under the expansion output root, then run from the repository with NumPy installed and assertions enabled.

```sh
python scripts/audit-moderate-soft.py "$m" "$ann/five-v1.jsonl" "$curves" \
  docs/experiments/moderate-uncertainty.csv ~/cv-task3-token-training/outputs \
  ~/cv-moderate-extra/outputs/raw-validation-soft.csv
```

### Separate post-freeze annotation handoff

The compact studies above use validation only. Later the supervising agent explicitly released an independent held-out annotation job for the [sealed horizon comparison](https://github.com/sunildkumar/cv_final_project/blob/6ad172a/docs/experiments/raw-pooled-horizons-seal.json). Before reading held-out inputs, the agent verified SHA-256 b004325ddb2aed7529dc2333032e096b11ac3fd6821630466f23a9e1cf156329. No compact fit, threshold or model choice changed. The companion experiment owns held-out scoring.

At f512ec9, keep each originally timed held-out failure's first answer and acquire four more blinded answers under the same model, prompt and numeric filters. Cap the separate ledger at $5. Reproduction requires the sealed plan and authorized held-out access.

```sh
uv run --locked --env-file .env python -m cv_final_project.five_labels \
  outputs/moderate-annotations outputs/extra-annotations \
  --frozen-test-plan /path/to/raw-pooled-horizons-seal.json
```

All 392 additional calls returned, costing $1.58375550. Of 98 eligible failures, 94 had five numeric draws, two had four and two had three. Median within-video sample SD was 0.715 s, with eight zero SD. Shared annotations/five-test-v1.jsonl has SHA-256 4178c514f91a1d84ebbfc55d7bc1c41333f98d62c6570902436b1f6e3d0fbd8d. The sibling five-test-plan.jsonl binds the plan digest. Across all incremental phases tracked cost reached $12.78809775 plus the earlier unknown training request.
