# Deterministic bottle forecasting at 140 and 700 training scenes

The nested training sets, fixed validation scenes, assessment exclusion, primary
cutoff and interpretation follow [the scaling study](bottle-scaling.md). The
development cache index binds the complete scene register, native #74 parts,
plan hashes and shard manifest hashes. The original 30 assessment scenes are
excluded from both scales. The original #73–76 development-selected state files,
scalers and thresholds are reused at 140 scenes. This comparison includes the
change in fitting budget described below as well as the training-set expansion.

## Fitting protocol fixed before any scale fit

- Seed 2026. 700 training scenes and the same original 30 validation scenes.
  Each scene has five collection slots. Report realized attempts, eligible
  anchors and dense pairs by split. Development directories are separate from
  the held-out cache. The latter contains 150 new scenes and remains behind an
  assessment release binding both deterministic and both probabilistic seals.
- Frozen V-JEPA 2 from the cache manifest. The forecast target is the native
  pooled embedding 40 frames later, at 20 fps. Forecasting uses all #74 dense
  stride-20 pairs. Outcome classifiers use the five #73 eligible release
  anchors at 4, 8, 16, 32 and 40 frames before release, ordered episode-major.
  The 0.8 s cutoff is primary. Assess all methods on the exact same attempts.
- Identity, residual pooled MLP and token Transformer retain #74 capacity,
  batch 32, AdamW (betas .9/.999, epsilon 1e-8, decay .01), peak gradient
  norm 1.0 and CUDA BF16 autocast. Each rate (0.0003 and 0.001) starts from
  the seeded identity reconstruction. Complete a minimum of 12 epochs and a
  maximum of 48 per rate. After 12, stop after eight epochs without a new
  validation MSE at least 0.1% below the latest patience reference. Select
  across all observed epochs by (lowest exact validation MSE, earlier epoch,
  lower rate), including epoch zero. A changed model can win without resetting
  the patience clock. Report elapsed time, epoch and optimizer update counts,
  and the validation minima through 12 and 36 alongside the final minima.
- Pooled current, combined actual future and actual-future-only heads, plus
  combined and predicted-only heads for each learned forecast, use matching
  2D+1 parameter linear readouts. Fit the L2 grid (.01, .1, 1), with 300
  full-batch Adam steps at .03 and train-only means/std (floor 1e-6). Select by
  unweighted validation BCE, ties by larger L2 then earlier step. Original
  #73/#74 candidates had a 150-step cap. Include validation-best results
  through step 150 for each new arm.
- Direct Transformer: same #75 token readout backbone and cloned current slot.
  AdamW, batch 32, cutoff-specific class-balanced BCE, decay .01 and clip 1.0.
  Rates 0.0003 and 0.001. Staged fine-tuning starts from the sealed 700-scene
  Transformer and matching probed head. Keep train-only scalers fixed, use
  body rates .00001 and .00003 and head rate .0003. Both procedures use at
  least 12 epochs, at most 48 and patience eight without a lower validation
  BCE at each rate. Select lowest validation BCE across rates and epochs,
  ties by earlier epoch then lower rate. Record per-candidate train/validation
  losses, gradients and parameter changes. Save validation-best results through
  20 epochs. At staged epoch zero replay the frozen probe with the original
  episode-major batch (a separately logged per-lead replay can differ in
  BF16). Preserve the exact frozen result and threshold if epoch zero wins.
- Compute threshold by validation BA after checkpoint selection. The
  fixed original oracle and scale-specific oracle substitutions retain their
  original selected thresholds. Frozen first-slot input uses native #74 pooled
  encodes on new scenes. When available, exact original #73 anchor pools
  from the original development cache are used for the original rows.
- Track each fitting candidate with the project W&B team. Save curves and
  validation membership locally. No fresh assessment enters fitting.

## Shared probabilistic fitting interface

Import `load_index(path, expected_role, expected_sha256)` from
`cv_final_project.bottle_scale_data` with the reviewed SHA-256 of the raw index.
The returned object exposes `.episodes`, `.identity`, `.scene_ids` and
`.dense(split, tokens=True)`. The latter is the #74 dataset whose item is
`(current_tokens, native_current_pool, native_future_pool)`. Its `.windows`
are `(episode, window_index)` pairs. Use development only during model
selection.

`.anchors()` exposes `.rows` with episode ID, group ID, split and label,
`.episode_ids`, `.groups`, `.labels`, and `.mask(split)`. The pooled
`.current` and `.future` arrays are float32, `[attempt, lead, feature]` in
episode-major order. `.windows` uses the same flattened order, with five
consecutive windows per attempt. `.dataset(split, lead)` exposes the #75
current-only dataset. Preserve the original episode order when saving predictions.

For a sample-based oracle classifier, save each named arm's logits in a common
assessment NPZ with `episode_ids`, `groups`, `labels`, `leads` and
`arm_names`, with `logits[arm, lead, attempt]` and
`thresholds[arm, lead]`. Use the stable logit of the mean probability for
the averaged-probability arm. Preserve the original fixed cutoff in logit
units. Supply a separate arm for validation recalibration if performed.
The assessment uses a single paired PCG64 scene draw array. Additional
probabilistic outputs can keep their sample and feature axes as needed.

## Assessment

Primary paired 5x minus 1x balanced accuracy and average precision with 2,000
paired scene-bootstrap replicates and pointwise 95% percentile intervals.
Evaluate outcome probability from each uncalibrated validation-selected logit
with Brier score and binary log loss. Report fixed original and scale-specific
substitutions separately. Reuse #77 MSE and class separation diagnostics and
paired class-gap draws on the fixed oracle direction. Interval scope is group
sampling given a fixed model seed, conditional on the frozen selection; the
five cutoffs and multiple controls are descriptive.

No scale results are available yet.

## Historical checkpoint verification

The released 140-scene development index is
`bumbershoot2:/millcreek/home/sunil/cv-bottle-scale-cache/outputs/scale-v1/development-index-140.json`
(SHA-256 `8ccf47a18abf7a4d19eb3a834987a933e85a9f26c5cbabefd5f3602580150cdb`).
The original-cache replay at source `3a7ea6a` found 7,309 training and 1,485
validation dense pairs, and 321/81 eligible attempts across 109/27 scenes.
The positive counts were 218/57. All 402 anchor attempts matched the original
episode IDs, scene IDs, labels and split. The maximum independent pooled encode
difference was `3.814697265625e-06` in each slot.

The selection file for the original forecast, probe, oracle, direct and staged
checkpoints is
`bumbershoot2:/millcreek/home/sunil/cv-bottle-scale-fit/outputs/scale-v1/selection-140.json`
(SHA-256 `84390d10a5355c6cc582929cff71038cac0893d6c153c7c7b7ccf39cf50c23c3`).
The sealer verified every selected linear checkpoint, both dynamics checkpoints,
the ten classifier selections and every file hash in each classifier
selection. It read only development and model-selection artifacts. It did
not remeasure original test outcomes or fit any parameters.

The shared assessment release file binds all required artifacts using
`development_index_sha256`, `deterministic_selection_sha256`, and
`cvae_selection_sha256`, each keyed by `1x` and `5x`, and a single
`assessment_index_sha256`. The scorer verifies the release file's raw SHA-256
before opening the held-out cache.

## Reproduction commands

From the pinned normal checkout
`/millcreek/home/sunil/cv-bottle-scale-fit` on `bumbershoot2`, use the
lease launcher and the locked cu128 training runtime. `head` is the
approved fitting source, `gpu` is the approved physical index, and
`run` is the unique output directory. Set `cache` to the compound cache
root listed above. Set `oracle` to
`/millcreek/home/sunil/cv-bottle-oracle/outputs/production-f370d37.JWsvHZ`.
Verify the approved index SHA-256 before launching.

```bash
index="$cache/development-index-700.json"
launch=(bash scripts/bottle-dynamics-stage.sh "$gpu" "$head")
"${launch[@]}" "$run/admission-mlp" bottle_scale_fit dynamics \
  "$index" "$index_sha" "$run/mlp" --family mlp
"${launch[@]}" "$run/admission-transformer" bottle_scale_fit dynamics \
  "$index" "$index_sha" "$run/transformer" --family transformer
"${launch[@]}" "$run/admission-direct" bottle_scale_fit direct \
  "$index" "$index_sha" "$run/direct" --oracle "$oracle"
"${launch[@]}" "$run/admission-probes" bottle_scale_fit probes \
  "$index" "$index_sha" "$run/probes" --oracle "$oracle"
"${launch[@]}" "$run/admission-staged" bottle_scale_fit staged \
  "$index" "$index_sha" "$run/staged" --oracle "$oracle"
```

The two dynamics fits and direct fit are independent. Probes require both
dynamics outputs, and staged fitting requires the probe seal and its
Transformer. The fit wrapper also accepts explicit subsets of the five
leads for direct and staged fitting. Concurrent jobs use separate admitted
devices and unique output directories.

Use the same source and runtime with CUDA hidden to seal the development
outputs. `$uv` is the existing qualification-tools uv executable and
`UV_PROJECT_ENVIRONMENT` points to the existing locked cu128 environment.

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH="$PWD/src" "$uv" run --project training \
  --locked --no-sync python -m cv_final_project.bottle_scale_fit freeze \
  "$index" "$index_sha" "$run/selection-700.json" --fit-root "$run" --oracle "$oracle"
```

After approval of the combined deterministic and probabilistic release,
run the matched assessment command below. Each supplied hash is the
reviewed raw file SHA-256.

```bash
"${launch[@]}" "$run/admission-assessment" bottle_scale_score \
  --small-index "$cache/development-index-140.json" --small-index-sha "$index140_sha" \
  --large-index "$index" --large-index-sha "$index_sha" \
  --small-fit "$small_seal" --small-fit-sha "$small_seal_sha" \
  --large-fit "$run/selection-700.json" --large-fit-sha "$large_seal_sha" \
  --test-index "$test_index" --test-index-sha "$test_index_sha" \
  --release "$release" --release-sha "$release_sha" --output "$run/assessment"
"$uv" run --no-project --python 3.12 --with matplotlib==3.10.7 python \
  scripts/plot-bottle-scale.py "$historical_fit" "$run" "$run/figures" \
  --results "$run/assessment/results.json"
```

## Implementation checks

Twenty-one CPU tests passed for the scaling, oracle, dynamics, direct, staged
and diagnostics modules. The locked runtime at `13844f8` on bumbershoot2 also
completed a CPU synthetic integration fit with 12 attempts, 8 features and
16 input tokens, reduced to three epochs and two linear updates. It exercised
both dynamics families, all 35 probe heads, one direct lead and the matching
staged lead. The first fixture tried one epoch with only one batch. The
direct model's zero-initialized readout prevented a first-update gradient
reaching the input projection, so the parameter-update assertion stopped the
fixture. Three fixture updates exercised the intended gradient path. No
production setting changed.
