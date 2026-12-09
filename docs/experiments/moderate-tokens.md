# Retaining the full moderate V-JEPA 2 token grid

## Question and protocol

Can we preserve the frozen space-time representation for every clip while reproducing the existing pooled cache? This is an engineering check. No training, selection, W&B run or human label changes occur here. The [moderate pooled manifest](moderate-cache.md) fixes all 1,000 episodes, original scene splits and exact video and receipt digests.

At d8c9c34, use facebook/vjepa2-vitl-fpc64-256 revision b3c1679b7c34d3255ef3547f27c7b226aefab26f and the locked encoder-cu128 environment. Decode RGB in display order. From frame zero take disjoint complete clips of 16 frames with no temporal resampling. Drop incomplete tails. Use the checkpoint processor, frozen evaluation mode, batches of four clips within each episode, and the encoder's final hidden states without the predictor. No random augmentation. Cast float32 output to float16 for storage. Downstream code decides which observations are eligible. This cache includes complete clips ending exactly at terminal.

A manifest path points to one NumPy file, directly usable with np.load(path, mmap_mode="r", allow_pickle=False). Shape is [complete clips, 2048, 1024]. Reshape one clip to [8,16,16,1024] for time, row, column and channel. The initial projection uses two-frame tubelets and 16-pixel square patches. Its flattened index is 256t + 16r + c. These are contextualized tokens. They need not depend only on the corresponding patch. All three experimental arms can consume the same stored values. For the pooled control average the 2,048 positions in float32.

## Reproduction

Use a shared output root on Bumbershoot with the pinned weights already cached, uv on PATH and the locked GPU environment. Use an idle GPU UUID under the project leases. Qualification uses the first episode. Run five workers, assigning SHARD 0–3 to Bumbershoot1 GPUs 0–3 and SHARD 4 to Bumbershoot2 GPU 0. Allow at least 114 GB shared storage. Run verification from the reporting checkout against the same absolute paths. The original verification ran on CPU on the shared filesystem host.

```sh
uv sync --locked --project encoder-cu128
production=~/cv-task3-moderate/outputs/production
pooled=~/cv-task3-moderate-cache/outputs/production/vjepa/manifest.jsonl
out=~/cv-task3-tokens/outputs/production
scripts/token-worker.sh "$GPU_UUID" "$production" "$pooled" "$out" --qualify
scripts/token-worker.sh "$GPU_UUID" "$production" "$pooled" "$out" --shard "$SHARD" --shards 5
PYTHONPATH=src uv run --locked --project encoder-cu128 python -m cv_final_project.task3_token_audit "$production" "$pooled" "$out" --follow
PYTHONPATH=src uv run --locked --project encoder-cu128 python scripts/verify-token-order.py "$production/scene-0000/attempt-0/episode.mp4" "$out/scene-0000/attempt-0.npy" --device cuda --batch 4
```

Verification reopens each episode, checks source digests, recomputes the stored file hash, verifies shape and precision, and compares each float32 token mean against the paired pooled reference with a relative L2 threshold of 0.001. The qualification manifest contains only scenes 0–9 and was released after those 50 files passed. Its SHA-256 is b2ed33b640da42ede5688ee373794a07bcadcf7fa47a310c1d3478e6066ad557. Use manifest.jsonl for the complete run.

## Results

The first GPU batch returned [4,2048,1024] float32. The first episode had 32 clips, with maximum relative pooled discrepancy 0.00000999. Collection-wide verification is in progress.
