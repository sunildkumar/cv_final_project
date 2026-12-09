# Does a predicted embedding encode the future physical state?

**[Held-out results](#sealed-physical-results).** A frozen decoder reads future positions more accurately from predicted tokens than from copied current tokens. Direct regression still beats that transfer. Training the decoder on forecasts closes the gap. The clearest matched comparison uses current and hidden features together. On held-out scenes, mean error drops from 3.014 cm with no auxiliary objective to 2.764 cm with λ=100. These are single-seed task-specific results.

## Protocol declared before fitting

Use original moderate V-JEPA 2 tokens (manifest SHA-256 6bf2ad09790f1d85409c7b5e8eb62c1fffd976e1ba46c2633ea6ecb074bac991). Original scenes 0–139 train and 140–169 validate. Include all five attempts per scene, regardless of outcome, including all unresolved annotations. Do not load held-out payloads or evaluate held-out predictions. Keep the earlier classification-selected λ=1 and λ=100 weights frozen, seed 2026. The study is conditional on that validation selection. One deterministic regression fit per specified setting, no seed search. Record the workflow, source hashes, split, scores and configuration in the cv-final-project W&B entity.

Each complete 16-frame clip ends at t=15+16i, counting the settled reset as frame zero. The target is t+64 (3.2 s at 20 Hz), inclusive of an exact terminal endpoint. Exclude unavailable futures. This yields 16,090 train and 3,471 validation pairs. Predict seven coordinates in cm, in order: bowl body world XYZ, gripper end-effector site world XYZ, signed drawer slide joint coordinate. The drawer coordinate is relative to the simulator joint reference, not a change from t. No simulator information enters the visual predictors.

Fit a current-state ridge decoder on real clip embeddings and their endpoint states, using all complete clips. Freeze it. Compare its predictions for the current real embedding (copy), the frozen auxiliary head's forecast, and the actual future embedding (oracle input). The same copy output against the current state measures decoding fidelity. The oracle input uses future observations and measures a representation/decoder reference, not a strict bound. Also fit direct ridge on real current embeddings → future state using only eligible pairs. The real-token decoders and direct regressors are shared exactly across auxiliary checkpoints.

Primary features are the mean across all 2,048 tokens. Also fit a fixed spatial alternative to diagnose lost location information, averaging each quadrant of the 16×16 grid in the last of eight tubelets, then concatenating in row-major order. This changes temporal pooling as well as spatial pooling and capacity. Cache compact features as float32 with float64 sufficient statistics. Center targets. Standardize each feature with training-only mean and population SD (constant scale becomes one). Minimize mean squared residual plus α times squared coefficient norm, unpenalized intercept. Search α in 0.001, 0.01, 0.1, 1, 10, 100 on scenes 0–119 with internal evaluation on 120–139, separately for each representation and current/direct label. Choose lowest mean of the three object errors, ties prefer larger α. Refit on 0–139. The internal split selects only the ridge penalty. Prior auxiliary training used original training scenes, but the ridge selection only reads real tokens.

Controls are mean future training state, mean future state at the same cutoff (fallback global mean), privileged exact current state and privileged linear extrapolation from the first to last observed state over 15 frame intervals without clipping. Primary validation metric is pair-weighted mean Euclidean error separately for each XYZ vector and absolute error for drawer, all in cm. Average the three errors equally for a summary. Also stratify each object separately by true endpoint displacement ≥2 cm versus less. This retrospective split does not capture motion that returns to the start. Use a paired scene bootstrap (2,000 draws, seed 20261209) for the change in overall forecast error versus copy and direct, holding models fixed. No extra model selection or test access.

## Reproduction

Use the parent project's locked training environment on shared storage. Source videos and state are under ~/cv-task3-moderate/outputs/production, aligned token files under ~/cv-task3-tokens/outputs/production. The collection receipt binds the simulator trajectory and state digest to each token manifest entry. The cache verifies manifests, token bytes, receipt and observable hashes. Only training and validation payloads are loaded. State is sampled from the settled reset at index zero and then once per environment step. A separate read-only comparison matched every one of the 19,561 current/future pairs in the end-to-end team's staging file exactly against the stored simulator arrays. The original 850 non-test episodes have finite state, matching video and timestamp counts, 20 FPS, and reset-shifted transition success equal to the conjunction of drawer predicates. No reconstruction from RGB was necessary for the labels.

Use collection-independent probe cache revision 73585f0 and corrected fit revision 54531cd or the combined PR. The first cache run used Bumbershoot2 GPU 1 under the shared lease. The deterministic closed-form solves use four CPU threads. Run each stage once with a fresh destination. Keep the first release in place for the second. The second arm reuses the exact saved decoders, verifies the base hashes, and only evaluates the changed forecast. Each comparison uses a frozen classifier checkpoint, BF16 autocast for the predictor, real cached FP16 tokens cast to FP32, and no dropout. Stored summaries are float32. The validation input to the oracle is the real clip ending at the target. It does not receive simulator state.

```sh
out=$HOME/cv-state-probes/outputs
runs=$HOME/cv-task3-token-training/outputs
mkdir -p "$out"
export PYTHONPATH="$PWD/src" UV_PROJECT_ENVIRONMENT=$HOME/cv-task3-token-training/training/.venv
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_ENTITY=cv-final-project
fit() {
  CUDA_VISIBLE_DEVICES= uv run --locked --no-sync --project training \
    --env-file "$HOME/cv_final_project/.env" python -m cv_final_project.state_probes "$out" "$1"
}
bash scripts/state-cache.sh 1 "$runs/production/aux" "$out"
fit one
# After the second checkpoint is selected, use an available leased GPU.
bash scripts/state-cache.sh 1 "$runs/followups/lambda100/aux" "$out"
fit hundred
```

Each arm records cache.json, predictions.csv and results.json. The one/decoders directory contains the frozen linear maps. Each prediction row carries current and target frame indices. control/truth is the future reference. control/current_truth is both the present reference and privileged copy baseline. The current and copy rows have identical predictions, scored against different times. The bias and elapsed-time controls use training-pair means. Velocity is an intentionally simple straight-line extrapolation from two exact states, with no contact or joint limits. Its errors need not be physically feasible.

The metric is Euclidean distance after converting coordinates to cm. Gripper position is the simulator end-effector site and bowl position is the body origin. No orientation, projected pixel position, contact or object visibility is directly scored. Treat these as world-coordinate decoding tasks with a fixed camera. Positions of occluded objects may be ambiguous. The unequal number of windows per episode gives longer trajectories greater weight. The oracle and the motion-defined strata cannot be used for deployment.

## First frozen checkpoint

[W&B probe run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/69wpvhe6), fit revision 54531cd. [λ=1 source](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/2g4o8kxt), epoch 8. The 700 training attempts yield 18,890 complete current clips and 16,090 forecast pairs. The inner split selected pooled α=.001 current and .01 direct, grid .01 current and .1 direct. The 150 validation attempts across 30 disjoint scenes yield 3,471 forecast pairs. All errors below are mean cm on those pairs. No failure label or human onset is required.

| Input or control | Bowl | Gripper | Drawer | Mean |
|---|---:|---:|---:|---:|
| Constant training mean | 12.93 | 9.97 | 6.13 | 9.67 |
| Elapsed time | 12.30 | 5.23 | 2.50 | 6.68 |
| Exact state copied | 3.76 | 9.34 | 1.96 | 5.02 |
| Exact constant velocity | 6.89 | 23.64 | 3.17 | 11.23 |
| Pooled copy | 5.08 | 9.69 | 2.37 | 5.71 |
| Pooled forecast | 5.11 | 5.06 | 1.63 | 3.93 |
| Pooled direct | 3.73 | 3.74 | 1.32 | 2.93 |
| Pooled actual future input | 2.28 | 1.71 | 0.65 | 1.55 |
| Grid copy | 5.18 | 9.69 | 2.46 | 5.77 |
| Grid forecast | 4.71 | 5.15 | 2.00 | 3.95 |
| Grid direct | 3.75 | 3.69 | 1.26 | 2.90 |
| Grid actual future input | 2.36 | 1.62 | 0.74 | 1.57 |

Against the **current** state, the pooled decoder has 2.03, 1.74 and 0.62 cm errors (mean 1.46), and grid has 2.10, 1.64 and 0.70 cm (mean 1.48). Thus the real clip exposes substantial physical position information. Applying the same decoder to predicted tokens reduces future error versus copying by 1.78 cm pooled (paired scene 95% interval 1.52–2.06) and 1.82 grid (1.60–2.08). Yet direct supervised ridge beats the forecast by 1.00 cm pooled (0.92–1.07) and 1.05 grid (0.98–1.12). These intervals are conditional on fixed models and the existing validation selection. The forecast decoder was trained to read actual embeddings, so its error can also reflect distribution shift in predicted embeddings. Direct ridge uses future coordinate supervision and bypasses that shift.

### Movement changes the interpretation

Each column uses its own displacement threshold. Moving counts are 982 bowl, 2,404 gripper and 643 drawer out of 3,471. Low displacement need not imply no intervening motion.

| Pooled method | Bowl moving / low | Gripper moving / low | Drawer moving / low |
|---|---:|---:|---:|
| Copy | 12.90 / 2.00 | 13.18 / 1.81 | 9.93 / 0.65 |
| Forecast | 7.18 / 4.30 | 5.71 / 3.60 | 3.14 / 1.29 |
| Direct | 5.86 / 2.89 | 4.43 / 2.18 | 2.40 / 1.08 |
| Actual future input | 2.91 / 2.04 | 1.77 / 1.56 | 0.76 / 0.62 |

The nearly unchanged average bowl error hides opposing effects. Forecasting helps when the bowl moves, but hurts on the more frequent low-displacement windows. In a post hoc check, the decoded future moved ≥2 cm from the decoded present on 76.0% of the 2,489 low-displacement bowl pairs. This is a statement about decoded positions. It does not isolate whether the predictor or the decoder caused the drift. Clock alone nearly matches pooled forecast on gripper, so compare across all objects and against direct supervision before interpreting the gripper improvement.

## Follow-up declared after λ=1 validation

The first comparison leaves a decoder mismatch question. Keep the same real-token decoders and direct regressors. Add two ridge fits for each frozen checkpoint and each feature option. Refit on predicted tokens → actual future coordinates, then concatenate current and predicted features in that order → actual future coordinates. Use the same training pairs, penalty grid, grouped internal split, score, tie rule and deterministic solver. Primary features remain pooled. Compare each added fit with direct and with the transferred current-state decoder applied to predicted tokens. Use the same paired scene intervals and strata, without changing the original results. No optimizer or checkpoint changes.

The frozen auxiliary predictor was trained on some of these very training episodes, including scenes in the internal penalty-selection subset. Its training predictions are in-sample upstream features. There is no cross-fitting. Improvement after refitting is compatible with decoder mismatch but also changes target supervision. A concatenation gain may reflect the nonlinear feature transform, extra dimensions or regularization. The forecast has no additional observations.

### Proposed held-out release

Before opening held-out payloads, freeze and hash both selected checkpoints, manifest, all fitted linear maps and controls, code revision, validation reports, comparison set and scoring rules. Send the digest for explicit release. No refits, exclusions by outcome, hyperparameter changes or choice of model using held-out scores. Use every original held-out scene 170–199, five attempts each, same active cutoffs and exact +64-frame availability including terminal. Score current decoding separately against current state. Score all future controls, transfer, direct, refit and concatenation against future state for both representations and weights. Report the same per-object, equal-mean, movement, and paired scene intervals. No expansion scenes, failure labels or held-out visual selection. The held-out analysis is conditional on this finalized exploratory comparison set.

### Independent checks and plots

The models agent checked all original validation rows against simulator coordinates, recomputed scores, selected penalties and bootstrap intervals, and plotted a successful attempt selected by median cumulative displacement among successes (scene 166 attempt 0). This visualization is illustrative.

```sh
uv run --locked --with matplotlib==3.11.2 python scripts/state_probe_figures.py \
  "$out/one/predictions.csv" ~/cv-task3-moderate/outputs/production "$out/one/figures" --weight 1
```

### Follow-up reproduction

Run cache extraction after the corresponding base arm. Training features use only the frozen auxiliary model and already verified real tokens. CPU refits use the same locked environment, per-object units, training split, standardized ridge and unpenalized intercept. The direct and transfer predictions use the original stored weights. There is no classifier fine-tuning.

```sh
# For hundred, use the joint hidden extraction below instead of the next cache command. Then run the same fit and check with arm=hundred.
arm=one
bash scripts/state-refit-cache.sh 1 "$arm" "$out"
CUDA_VISIBLE_DEVICES= uv run --locked --no-sync --project training \
  --env-file "$HOME/cv_final_project/.env" python -m cv_final_project.state_refit fit "$out" "$arm"
python scripts/check-state-refit.py "$out/$arm"
```

The auxiliary training objective used failure eligibility. The physical probes include all attempts. Consequently some training inputs were seen by the upstream predictor, while others were not. Neither the transferred decoder nor the new refits are independent tests of the pretrained encoder alone.

### λ=1 decoder refit results

[W&B](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/8ag73dm0), revision 2ca934e. The independent flat-file check reproduced the validation support, object errors and paired intervals.

| Future-supervised features | Bowl | Gripper | Drawer | Mean | Difference vs direct, paired scene 95% interval |
|---|---:|---:|---:|---:|---:|
| Pooled predicted | 3.57 | 3.58 | 1.19 | 2.78 | −.155 [−.176, −.136] |
| Pooled current + predicted | 3.54 | 3.54 | 1.17 | 2.75 | −.185 [−.205, −.167] |
| Grid predicted | 3.65 | 3.59 | 1.19 | 2.81 | −.091 [−.111, −.073] |
| Grid current + predicted | 3.61 | 3.62 | 1.24 | 2.82 | −.076 [−.096, −.054] |

Refitting the decoder on predicted embeddings reduces pooled error by 1.16 cm versus transferring the current-state decoder. This comparison changes both feature distribution during fitting and coordinate supervision. The gain over direct ridge is smaller. The predictor transforms all tokens nonlinearly before pooling. Its advantage over a mean-only linear baseline cannot isolate the role of auxiliary supervision.

### Matched transform diagnostic declared after λ=1 refit

Before any hidden-state extraction or held-out scoring, add the seed-2026 classification-selected no-auxiliary model and extract visual hidden states from it and both auxiliary checkpoints. Use the output of the final LayerNorm after the two transformer blocks, discarding the CLS token. Write this as Z. The actual forecast is X + WZ + b, where X denotes real current tokens. Z alone is neither the projected residual nor the forecast. Keep the original comparisons intact. For each of the three frozen checkpoints, repeat exactly the matched future-coordinate ridge protocol on pooled Z and grid Z, alone and concatenated with the corresponding X summaries. Compare to direct ridge, λ=0 hidden with the same feature option, and, where available, the corresponding actual forecast with the same concatenation choice. Use identical paired scene intervals. Include all these models and maps in the pre-test seal. This better controls architecture and input access, though different classification-selected epochs, single seeds and upstream training overlap remain limitations.

### Hidden-state reproduction

Use the same frozen release and W&B environment as above. The no-auxiliary run has no residual predictor despite its generic config's unused coefficient field. The first invocation scans the original training and validation tokens once for both λ=0 and λ=1. The second scans λ=100 and materializes its training forecasts, replacing the separate training-feature extraction step for that arm. Every hidden ridge uses the same sample support and selection rule as direct regression.

```sh
bash scripts/state-hidden-cache.sh 1 "$out"
# After the frozen hundred base extraction
bash scripts/state-hidden-cache.sh 1 "$out" --hundred
for arm in zero one hundred; do
  CUDA_VISIBLE_DEVICES= uv run --locked --no-sync --project training \
    --env-file "$HOME/cv_final_project/.env" python -m cv_final_project.state_hidden "$out" fit "$arm"
done
python -m cv_final_project.state_compare "$out" zero one hundred
python scripts/check-state-device.py "$out"
```

The λ=1 original validation forecasts used a 4090, whereas the later hidden extraction and λ=1 forecast training summaries used a 3090. A strict equality guard interrupted the first hidden pass at the first validation example. Keep the original 4090 projections unchanged. Under a separate filename, retain the 3090 replay for a device sensitivity check. On the recorded run, extraction revision 1f7a78f completed all training features and verified the auxiliary residual outputs against the same-device cache. Revision c899a5e resumed with --resume-train, validating shapes, finiteness and hashes and processing validation separately. A fresh run can omit this recovery flag.

Across 150 validation attempts, the largest relative L2 device difference in the λ=1 replay was 0.000080 pooled and 0.000306 grid. With the original transfer, refit and concatenation weights fixed, replacing forecasts with the 3090 replay shifted no mean cm metric by more than 0.000032. Mean predicted position differences stayed below 0.0043 cm.

### First matched transform results

For original validation, the pooled hidden-only probe improves from 2.942 cm without auxiliary supervision to 2.791 cm with λ=1 (difference −.151, paired interval [−.176, −.124]). Adding current tokens improves both to 2.831 and 2.717, respectively (−.114 [−.136, −.091]). Grid differences are −.054 and −.047 cm. The λ=1 pooled forecast-specific probe reaches 2.778 versus 2.791 for hidden alone, a difference of −.013 [−.039, .013].

Both summaries are linear averages. Given current features X, the corresponding forecast summary is X + WZ + b, applied independently in each quadrant for grid features. Thus [X, forecast] cannot add information beyond [X, Z]. Ridge penalties and the conditioning or rank of W can change linear prediction quality. Current plus hidden beats current plus forecast by .031 cm in the pooled case. The evidence is consistent with modestly more predictive hidden features after auxiliary supervision, conditional on the single seeds and different selected epochs. It does not show that the explicit residual output is necessary.

The no-auxiliary classifier is the matched seed-2026 production/raw checkpoint at epoch 29. Its configuration retains an unused coefficient field. No residual branch was present. The λ=1 checkpoint is epoch 8. Hidden extraction used revision 1f7a78f with the cross-device recovery above. CPU hidden fits used abcdddb.

### λ=100 transfer

The [epoch-24 λ=100 classifier](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/vxyd1wth) produces tokens that the **same** frozen current-state decoders read more accurately. The pooled forecast errors are 4.46 cm bowl, 4.26 gripper and 1.47 drawer (mean 3.40). Grid gives 4.06, 4.35 and 1.63 cm (mean 3.35). Both beat λ=1 transfer and remain worse than direct ridge. Against direct, pooled error is higher by 0.46 cm [0.40, 0.52] and grid by 0.45 [0.38, 0.51]. [W&B transfer run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/33ye2359). Reproduce its figures by replacing one with hundred and --weight 1 with --weight 100 in the earlier command.

The λ=100 extraction ran on Bumbershoot1 GPU 1 (RTX 3090). An initial guard rejected tiny real-summary differences from the 4090 base. Revision 210057b preserves the original byte-identical real summaries, verifies simulator targets exactly and checks the independent replay. Maximum relative L2 change across real summaries was 4.82 × 10⁻⁸ or less. All reported comparisons reuse the original real-token controls.

### Release procedure

At the end of validation use a clean detached checkout of da5a343014d66d73b51ad3fd3e6e6ea0be9a47ce. The seal includes absolute artifact locations on shared storage. Rebuilding elsewhere changes its digest. Recompute the validation evidence first and independently review the new digest. The scoring command checks both the exact release digest and source revision before loading any evaluation payload. The held-out comparison includes all three hidden-state transforms, both residual predictors, and all predeclared decoders and controls. The held-out scene bootstrap uses the same 2,000 paired draws and seed. No model is selected by this score.

```sh
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1
py=$HOME/cv-task3-token-training/training/.venv/bin/python
"$py" scripts/check-state-refit.py "$out/one"
"$py" scripts/check-state-refit.py "$out/hundred"
"$py" -m cv_final_project.state_compare "$out" zero one hundred
"$py" scripts/state-evidence.py "$out" "$out/evidence-final.csv" zero one hundred
"$py" -m cv_final_project.state_release seal "$out" "$out/physical-seal.json"
# Only after separate release of the printed digest
bash scripts/state-score.sh 0 "$out/physical-seal.json" "$APPROVED_SHA256" "$out/heldout"
uv run --locked --no-sync --project training --env-file "$HOME/cv_final_project/.env" \
  python scripts/log-state-release.py "$out/physical-seal.json" "$out/heldout/report.json"
```

The held-out checker separately reads the simulator arrays, reconstructs complete pairs and endpoint displacement masks, checks the truth rows and recomputes distances and intervals from flat exports. Its agreement verifies scoring consistency. These overlapping windows are not independent examples, and the intervals omit training seed and checkpoint uncertainty.

### Complete validation comparison and seal

[All component errors, penalties, revisions and W&B runs](state-validation.csv) · [Hidden contrasts](state-validation-contrasts.json) · [Frozen plan](physical-seal.json)

Mean validation cm, pooled primary features, lower is better. Direct current-only ridge scores 2.933. These rows use the same 3,471 pairs. λ=0 has no future-token branch.

| Classifier | Hidden | Current + hidden | Predicted, transferred decoder | Predicted, refit | Current + predicted |
|---|---:|---:|---:|---:|---:|
| No auxiliary | 2.942 | 2.831 | — | — | — |
| λ=1 | 2.791 | 2.717 | 3.934 | 2.778 | 2.748 |
| λ=100 | 2.713 | 2.620 | 3.396 | 2.699 | 2.645 |

With λ=100, current plus hidden improves by .211 cm [.174,.252] over the matched no-auxiliary transform. Hidden alone improves by .229 [.191,.272]. The λ=100 predicted-token refit differs from hidden alone by −.014 [−.040,.013]. The most consistent observation across representations is improved linear accessibility after auxiliary training. The explicit residual output offers little additional benefit in these comparisons.

The plan was committed before opening held-out physical payloads at 6f7c64b. SHA-256 7969d53d3910bfdd0359a6c75e5f27ccc2a7ba8b63cc4b2850deb2ab703b1457. No additional probe fitting is part of this release.

## Sealed physical results

[Complete aggregate results and paired intervals](state-heldout.json) · [W&B](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/a4ihyib0) · [Frozen plan](physical-seal.json)

After independent seal review and explicit release, the fixed comparison ran once on Bumbershoot1 GPU 0. There were 3,481 complete pairs from all 150 held-out attempts across 30 original moderate scenes. This was the first held-out physical evaluation for these probes. The broader project has used this split for other questions. No outcome-based labels, additional training or test-based selection entered the physical comparison. A second agent independently reconstructed all targets, 44 reported method entries (including shared controls repeated by arm), and all 52 intervals. Full predictions and logs are under ~/cv-state-probes/outputs/heldout. The report SHA-256 is d38c9de0c0e52e2478a14b120218ab10c78914dff6d0c2c07c6b0379e77b6628.

### What does the frozen decoder recover?

Each row gives future endpoint errors in cm using pooled features where applicable. The final column equally averages bowl Euclidean distance, gripper Euclidean distance and drawer absolute error. For comparison, decoding the **current** state from the real current clip yields 1.662 cm mean error.

| Input or control | Bowl | Gripper | Drawer | Mean |
|---|---:|---:|---:|---:|
| Constant training mean | 13.440 | 10.268 | 6.188 | 9.965 |
| Elapsed time | 12.857 | 5.568 | 2.573 | 6.999 |
| Exact state copied | 3.844 | 9.282 | 1.888 | 5.005 |
| Exact constant velocity | 7.083 | 23.482 | 2.984 | 11.183 |
| Decoded current copied | 5.463 | 9.660 | 2.357 | 5.826 |
| Predicted tokens, λ=1 | 5.365 | 5.214 | 1.736 | 4.105 |
| Predicted tokens, λ=100 | 4.792 | 4.461 | 1.551 | 3.601 |
| Direct supervised ridge | 4.092 | 3.888 | 1.451 | 3.144 |
| Actual future tokens, privileged | 2.631 | 1.869 | 0.771 | 1.757 |

The λ=100 forecast reduces error versus copying by 2.225 cm [1.920, 2.597], yet trails direct ridge by 0.458 cm [0.377, 0.530]. On the 1,061 bowl pairs with at least 2 cm displacement it reduces error from 12.59 to 6.63 cm. On the other 2,420 it increases error from 2.34 to 3.99 cm. The corresponding gripper and drawer moving counts are 2,421 and 670. Both show the same qualitative tradeoff. Exact velocity extrapolation is particularly weak over this interval, where contact and direction changes are common.

### Does auxiliary training make state easier to predict?

Use future-supervised ridge for each row below. Values are mean cm, **pooled / grid**. The direct current-only baseline is 3.144 / 3.060. The hidden comparison holds the transform architecture fixed. Concatenating the current input changes the decoder dimension.

| Upstream training | Hidden | Current + hidden | Predicted tokens | Current + predicted |
|---|---:|---:|---:|---:|
| No auxiliary | 3.142 / 3.033 | 3.014 / 2.999 | — | — |
| λ=1 | 2.995 / 2.998 | 2.878 / 2.948 | 2.963 / 2.950 | 2.920 / 3.017 |
| λ=100 | 2.887 / 2.903 | 2.764 / 2.849 | 2.857 / 2.847 | 2.790 / 2.904 |

Three observations survive the fixed comparison.

1. **The decoder matters.** Fitting on λ=100 forecasts reduces pooled error from 3.601 to 2.857 cm, a gain of 0.744 [0.669, 0.812]. It also beats direct current-only ridge by 0.287 [0.246, 0.330].
2. **The matched hidden comparison favors auxiliary training.** For pooled current plus hidden, λ=1 improves over no auxiliary by 0.136 cm [0.107, 0.167], and λ=100 by 0.250 [0.213, 0.289]. The latter errors by object are 3.527, 3.576 and 1.190 cm. Hidden alone also improves with λ=100 by 0.256 [0.209, 0.306].
3. **The explicit forecast is close to hidden-only decoding.** At λ=100 it improves pooled error by 0.030 cm [0.002, 0.057] compared with hidden alone. With the current summary included, current plus hidden instead improves over current plus forecast by 0.025 [0.013, 0.037]. This small reversal is consistent with the affine relationship and ridge regularization discussed above.

The results support improved physical forecasting with these auxiliary-trained features on this task. They do not establish that a larger auxiliary weight generally helps, that the model has learned a simulator, or that better state forecasts necessarily improve failure warnings. The paired intervals describe scene variation at fixed checkpoints and have no multiplicity adjustment. Independently trained seeds, other tasks and different cameras remain untested here.

### Figure and hardware scope

The no-auxiliary and λ=1 upstream classifiers trained on RTX 4090 hardware, while λ=100 trained on an RTX 3090. All held-out inference ran on the same RTX 3090. The inference replay check does not control training hardware variation. Interpret the three points as one seed per configuration. Their intervals resample held-out scenes only.

Recreate physical-weight-{pooled,grid}.{png,pdf} directly from the committed aggregate report without accessing episode data.

```sh
uv run --locked --with matplotlib==3.11.2 python scripts/state_weight_figure.py \
  docs/experiments/state-heldout.json outputs/state-probes/heldout
```
