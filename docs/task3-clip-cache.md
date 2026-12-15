# Task 3 clip extraction

Use a shared output directory and immutable rollout receipts. Run from the
repository root. The CUDA environment is pinned in encoder-cu128/uv.lock.
Assign one idle, leased GPU per worker with CUDA_VISIBLE_DEVICES. Populate the
Hugging Face cache once on a connected worker before setting HF_HUB_OFFLINE=1.

```sh
uv sync --project encoder-cu128 --locked
uv run --project encoder-cu128 --locked --no-sync python -m cv_final_project.task3_cache "$episodes" "$out" vjepa --qualify
uv run --project encoder-cu128 --locked --no-sync python -m cv_final_project.task3_cache "$episodes" "$out" dino --qualify
```

Qualification compares batched and individual encoding on two clips of the
first rollout. DINO additionally has to reproduce its results when the first
15 frames are blacked out. Qualification writes no training features.

For each encoder (vjepa or dino), run one worker for each zero-based shard
index. Scene ID modulo shard count assigns episodes. Workers can resume on
partially collected data. Use separate directories for pilot and production.

```sh
uv run --project encoder-cu128 --locked --no-sync python -m cv_final_project.task3_cache "$episodes" "$out" "$encoder" --shard "$index" --shards "$count" --batch-size 4
```

After collection and all workers finish, run once per encoder. This final
command reads every receipt, verifies video and cache integrity, and publishes
the manifest atomically. Use the actual pilot count for a pilot merge.

```sh
uv run --project encoder-cu128 --locked --no-sync python -m cv_final_project.task3_cache "$episodes" "$out" "$encoder" --merge --expected 1000
```

Each encoder directory contains manifest.jsonl with relative NPZ paths.
The embeddings array is float32 with one 1024-dimensional vector per complete
non-overlapping 16-frame block, beginning at reset frame zero. V-JEPA 2 pools
all encoder tokens. DINOv2 uses the final frame's CLS token. The final partial
block is dropped. Labels remain in original video frame coordinates. Mask
cutoffs at or after success and incomplete negative horizons downstream.
The program rejects stale or corrupt entries. Use a fresh destination after
a source or protocol change. Only consume a manifest after a successful merge.

To overlap extraction with collection, append `--follow --expected 1000` to the
worker command. Keep the input directory fixed. Workers discover new committed
receipts every 15 seconds when caught up, reuse the loaded checkpoint and
exit if no new input arrives for 30 minutes. Restart the same command after
an interruption. Follow mode always requires a separate final merge, even
with one worker. The merge rereads all receipts together, checks scene
consistency, and verifies every cache payload before publishing the manifest.
