# Moderate Task 3 production and offline onset annotation

## Design

The diversity pilot motivated a single fixed placement regime. This new collection measures outcome diversity within moderate scenes under independent draws of the same native π0 policy. No model is fitted or selected here. Never combine numeric scene indices across campaigns. Keep each scene and its five attempts together. Assign indices 0–139 to train, 140–169 to val and 170–199 to test before collection. Keep test predictions out of tuning.

Use [the pilot's moderate placement rules](task3-diversity.md), pinned policy, simulator assets, camera, 20 Hz timing and 520-action cap. For scene i use seed 2000000 + 100i. Policy seeds add 1 through 5. Native Gaussian sampling is explicit scale 1, verified against the native default in qualification. There is no motor noise. Stop at success or the cap. Save the lossless initial RGB in reset.npy and frame-aligned simulator diagnostics alongside each episode. Do not feed future diagnostics to the monitor.

The primary descriptive measures are simulator successes per rollout and the fraction of scenes with both outcomes. Independent draws share the initial scene. The earlier pilot is an exploratory reference, not a paired comparison.

## Reproduction

Collection revision 667ecb6. Use the locked server environment as for the pilot. The shared root is ~/cv-task3-moderate/outputs. Run one command per available GPU. Shards 0–3 used the corresponding Bumbershoot1 GPU and shard 4 used Bumbershoot2 GPU 0.

```sh
export TORCH_COMPILE_DISABLE=1
scripts/task3-worker.sh "$GPU_UUID" --output outputs/production --moderate-production --scenes $(seq "$SHARD" 5 199)
# From the reporting revision with server Python
PYTHONPATH=src python -m cv_final_project.video.diversity_audit ~/cv-task3-moderate/outputs/production --moderate-prior \
  ~/cv-task3-pilot/outputs/{production,pilot,pilot-v2,gripper-qualification} \
  ~/cv-task3-diversity/outputs/{qualification,pilot}
```

The audit compares initial-state hashes and seeds with earlier receipts and compares raw RGB hashes where available. It checks episode identity, proposal replay, reset RGB, schedule, distinct first latent draws, file integrity, simulator predicates and action equality. Exact hashes cannot exclude visually similar scenes.

## Annotation

Use the [same retrospective Gemini prompt and validation](task3-gemini-onset.md) for every timeout. No previous responses are reused. Successful episodes receive simulator labels separately. Annotation sees the full recording and cannot establish the earliest causally knowable failure. Keep null proposals unresolved. The local launcher requires SSH access to Bumbershoot1 and an ignored OpenRouter key. Use a fresh campaign directory on first invocation and reuse it on restart. Re-running from scratch incurs charges.

```sh
uv run --locked --env-file .env python -m cv_final_project.video.moderate_annotations outputs/moderate-annotations
```

The launcher reserves $0.05 per outstanding or unknown request against a $5 allowance. Provider usage determines the actual bill. Preserve the response ledger. The local manual.html lists unresolved proposals. The shared annotations/labels.jsonl is the immutable model-only handoff. Keep reviewer corrections separate.

## Results

All 1,000 episodes passed the audit. No exact prior overlap was detected. Of 200 scenes, 130 had both outcomes, 64 always timed out and six always succeeded. Thus 65% of these scenes support within-scene comparisons. Five attempts cannot establish whether success is impossible in the remaining scenes.

| Split | Mixed scenes / scenes | Success / attempts | Capped | Numeric onset | Unresolved |
|---|---:|---:|---:|---:|---:|
| Train | 93 / 140 | 206 / 700 | 494 | 461 | 33 |
| Validation | 21 / 30 | 44 / 150 | 106 | 101 | 5 |
| Test | 16 / 30 | 44 / 150 | 106 | 98 | 8 |
| Total | 130 / 200 | 294 / 1000 | 706 | 660 | 46 |

At annotation revision df6b045, all 706 timeouts had provider costs totalling $2.90037075. The numeric onset coverage of 93.5% is not a measure of timing accuracy. No human corrections are included. The final local and server labels matched SHA-256 b454a9a3538b494919f3f64c12819e72879243115007e7ea9a1ed581f20b0711. The timeout ID and video hash mapping matched the receipts exactly. Use labels.jsonl instead of the intermediate partial.jsonl. No dataset was published.
