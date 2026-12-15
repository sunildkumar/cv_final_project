# Aligned Task 3 production embeddings

## Method

We tested whether the image and video cache paths could process the same
1,000 production rollouts and preserve the scene-grouped split. Collection
used [PR #44](https://github.com/sunildkumar/cv_final_project/pull/44), revision
0a1a358. Scene seeds range from 800000 to 819900 in steps of 100. Within each
scene the five policy seeds add 1 through 5 and the noise seeds add 11 through
15. Translation and rotation noise standard deviations were 0, 0.02, 0.02,
0.05 and 0.05 in attempt order.

At revision 3df0ab5 we used encoder-cu128/uv.lock and evaluation
mode without dropout or frame sampling. The frozen checkpoints are pinned in
[the qualification report](task3-encoder-qualification.md). Each full 16-frame
block begins at a multiple of 16 including reset frame zero. V-JEPA 2 averages
its encoder tokens. DINOv2 encodes only the last frame of that block and uses
its CLS token. The image comparison therefore changes both encoder and input.
Tail blocks shorter than 16 frames are excluded. Terminal labels and split
membership come from the same collection receipts for both paths.

## Reproduction

From the pinned checkout, acquire one idle GPU per worker. Run the first
worker command independently on Bumbershoot1 GPUs 0–3, setting index to the
physical device number and CUDA_VISIBLE_DEVICES to the assigned GPU UUID.
Run the second on Bumbershoot2 GPU 0. Both hosts share the same home directory.
The pinned weights must already be in the local Hugging Face cache when
offline mode is enabled.

```sh
uv sync --project encoder-cu128 --locked
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
episodes="$HOME/cv-task3-pilot/outputs/production"
out=outputs/production
uv run --project encoder-cu128 --locked --no-sync python -m cv_final_project.task3_cache "$episodes" "$out" vjepa --follow --expected 1000 --batch-size 4 --shards 4 --shard "$index"
uv run --project encoder-cu128 --locked --no-sync python -m cv_final_project.task3_cache "$episodes" "$out" dino --follow --expected 1000 --batch-size 4 --shards 1 --shard 0
```

Each worker stops after seeing all 1,000 receipts and verifying its assigned
cache files. Run the corresponding CPU merge after all workers for an encoder
exit successfully.

```sh
uv run --project encoder-cu128 --locked --no-sync python -m cv_final_project.task3_cache "$episodes" "$out" vjepa --merge --expected 1000
uv run --project encoder-cu128 --locked --no-sync python -m cv_final_project.task3_cache "$episodes" "$out" dino --merge --expected 1000
```

Bumbershoot1 stores manifests under
`~/cv-task3-cache/outputs/production/{vjepa,dino}/manifest.jsonl`.
Worker logs are `~/task3-cache-prod-*.log`. Merge logs are
`~/task3-merge-{vjepa,dino}.log`. Extraction runs no model fitting, checkpoint
selection or W&B tracking. Downstream training determines which cutoffs have
observable labels.

## Results

Both extraction pipelines completed. Counts below apply independently to each
encoder. Each retained clip contributes a finite width-1024 float32 vector.

| Split | Scenes | Episodes | Complete clips before masking |
|---|---:|---:|---:|
| Train | 140 | 700 | 14,303 |
| Validation | 30 | 150 | 3,054 |
| Test | 30 | 150 | 3,048 |
| Total | 200 | 1,000 | 20,405 |

The merge rechecked source video hashes, feature dimensions, finite values,
provenance and payload checksums. An independent read verified all 2,000 NPZ
file hashes and exact alignment of episode IDs, receipt hashes, frame counts,
first-success indices and split tags. Each scene had five attempts, all 200
scene hashes were distinct, and no video hash occurred in multiple splits.
These checks establish cache integrity. Forecast quality requires separate
evaluation. The image/video comparison also changes the pretrained encoder.

SHA-256 identifiers for this run

- Collection plan `9458f09a9c250b5669d1d0c0768a32df648edc6da3db7be04b333910edd36edd`
- V-JEPA manifest `d9170cb15fdead1874f2623e9bbecd325ad2169e1fd7b3a1e850e23ef3c6fdbf`
- DINO manifest `9f5bb7d33267524faa9904419640e06bbfb94d42e5eedcfb7953683d0efa9eb4`
