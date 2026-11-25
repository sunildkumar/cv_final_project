# Saved-embedding datasets and LIBERO batching

This follows the synthetic loader's pattern: a PyTorch `Dataset` retrieves one
cached example; a thin wrapper constructs standard PyTorch `DataLoader` objects.
Neither class decodes video, loads an encoder/checkpoint, constructs a simulator,
or moves data to a GPU. No event or XY targets are inferred.

## Two existing cache formats, one tensor interface

| Class | Reads | Source validation |
|---|---|---|
| `LiberoEmbeddingDataset` | The earlier `video encode` / `cache_features` cache (`windows` manifest) | Requires the exact original episode manifest; validates episode identity, frame/timestamp geometry, masks and original split |
| `CachedEmbeddingDataset` | The common `video.folder_cache` cache (`records` manifest) | Optional exact source-manifest join, without requiring synthetic XY labels or a +3 s horizon |

Both classes share the NPZ-reading and batching implementation in
`embedding_data.py`. `libero_embedding_data.py` adapts the earlier LIBERO cache
metadata. Sunil's `SyntheticEmbeddingDataset`, its factory, and the running
synthetic training pipeline are unchanged. Continue using that adapter for its
normalized `target_xy` labels; the task-neutral reader deliberately does not
interpret those labels.

The common folder embedder still expects its own video/source-manifest layout.
This addition does not turn a LeRobot BDDL/episode manifest into that layout.
For existing LIBERO recordings, use the existing `video encode` path followed
by `LiberoEmbeddingDataset`; no re-export into a video-folder dataset is needed.

## Load an existing LIBERO cache

With the optional CPU encoder dependencies installed, for example using
`uv sync --locked --dev --extra encoder-cpu`:

```python
from cv_final_project.libero_embedding_data import LiberoEmbeddingDataset
from torch.utils.data import DataLoader

dataset = LiberoEmbeddingDataset(
    source_manifest="outputs/libero-example/episodes.json",
    cache_manifests="outputs/libero-example/features/manifest.json",
    split="train",  # must exist in the source or an explicit split sidecar
)
loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)
batch = next(iter(loader))

observed = batch["observed_embeddings"]  # [B,S,D], the model input
future = batch["future_embeddings"]     # [B,K,D], auxiliary supervision
mask = batch["future_mask"]             # [B,K], bool
metadata = batch["metadata"]            # identities/times, separate from input
```

Use paths to **completed embedding caches**, not the earlier `video inspect`
reports or raw dataset directories. The initial real-data smoke only decoded
video; it did not create a pretrained feature cache locally. See
[the video runbook](video-pipeline.md) for the `encode` command on the GPU server.

The cache path may also be a list of completed manifests, such as separate
train/validation/test cache directories created from the same episode source.
All must reference the same original source bytes and compatible encoder/window
profiles. Duplicate windows, aliased archive paths, mismatched feature widths,
and mixed encoder revisions/pooling are rejected. Complete source videos are
not required after caching; retain the small original source manifest unchanged.

## Return values

| Key | Per example | Per batch |
|---|---|---|
| `observed_embeddings` | CPU float32 `[S,D]` | `[B,S,D]` |
| `future_embeddings` | CPU float32 `[K,D]`, if present | `[B,K,D]` |
| `future_mask` | CPU bool `[K]`, if present | `[B,K]` |
| `target` | Only from an explicit target sidecar: float32 scalar or fixed-shape array | `[B]` or `[B,...]` |
| `metadata` | IDs, effective split, and timing | Standard collated metadata |

S is the number of observed clips and D is read from the cache, not fixed to
1024. K follows the cache: the earlier LIBERO producer supports multiple future
offsets, while the current common folder producer has one optional future clip.
The common reader also supports observed-only/unlabeled folder caches.

LIBERO metadata includes a stable `sample_id`, `trajectory_id` (the episode ID),
`episode_id`, task, camera, window start, cutoff frame/seconds, fps, observed and
future frame times, and future start offsets. A stable sample ID is
`<episode_id>/window-<8-digit-start-frame>`. Generic folder metadata includes
sample/trajectory IDs, split, fps, clip ranges and cutoff, with optional task,
camera and episode metadata from its source manifest. The target sidecar uses
these sample IDs; NPZ filenames are not the labeling identity.

Future offsets describe the **first frame of a whole future clip**, not a point
event or its end. Missing LIBERO target clips remain zero padding with a false
mask and NaN metadata times. They are not negative event labels. All-false masks
are allowed by default; training must skip their auxiliary loss or handle a zero
valid-target count. `require_future=True` is a strict optional gate: accessing
any example without at least one valid target raises, rather than silently
dropping it. It does not require K=1 or every offset to be valid.

Contexts and feature/target shapes must be homogeneous within a split so default
PyTorch collation can stack them. No silent sequence padding is added. Metadata
arrays and strings are not model input; explicitly pass `observed_embeddings`
to the architecture and use targets/masks only in the loss.

## Explicit episode/task split sidecars

Without a sidecar, the loader respects the split assigned when the source/cache
was written. It never randomly splits windows. For a frozen cache with initial
`unassigned` or `train` membership, use a separately recorded assignment file to
define a fold without changing the source manifest or re-encoding videos.

```python
import hashlib
import json
from pathlib import Path

caches = [Path("outputs/libero-example/features/manifest.json")]
cache_hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in caches]

# Replace these with the exact task strings present in your cached source.
split_spec = {
    "schema_version": 1,
    "cache_manifest_sha256s": cache_hashes,
    "unit": "task",
    "assignments": {
        "task A": "train",
        "task B": "validation",
        "task C": "test",
    },
}
Path("outputs/fold-0.json").write_text(json.dumps(split_spec, indent=2) + "\n")
```

Use `unit: "episode"` and episode-ID keys for episode splits, or `"trajectory"`
for a generic trajectory grouping. Assignments must cover exactly the cached
groups. Task grouping requires task metadata. The loader guarantees that an
episode/trajectory cannot occur in several effective splits and rejects
overlapping intervals in the same source video across splits. Folder caches
also check available decoded-window/latest-clip fingerprints across splits.

The original cache split and payload identity are still validated before a
sidecar's reassignment is used. Sidecars bind to exact manifest hashes. Changing
the cache inventory requires an explicitly rebound sidecar. Each dataset's
`provenance` records the input hashes, split-sidecar hash and feature profile.

This supplies the mechanism for an explicit task-held-out fold, not a choice of
the experiment's split protocol or automatic k-fold generation. Define train,
validation and test membership deliberately. For held-out-task evaluation, use
task grouping; episode grouping can intentionally put different episodes of the
same task in different splits.

## Thin train/validation/test construction wrapper

```python
from cv_final_project.libero_embedding_data import make_libero_embedding_loaders

train_loader, val_loader, test_loader = make_libero_embedding_loaders(
    source_manifest="outputs/libero-example/episodes.json",
    cache_manifests=caches,
    split_manifest="outputs/fold-0.json",
    batch_size=32,
    seed=2026,
    num_workers=0,
)
```

All three splits must be nonempty. Train shuffles with a seeded CPU generator;
validation/test keep manifest order. Final partial batches are retained. Use the
same explicit cache list order across runs; sort paths discovered from a glob.
Use the single Dataset class for a one-episode check that has no held-out splits yet.
Increasing workers does not change sample construction; no video decoder,
encoder, or CUDA handle is retained in the dataset. One worker is checked against
zero workers in tests. A restricted sandbox can block PyTorch shared-memory
sockets; use zero workers there or run on a host that permits them.

For a common folder cache without synthetic-specific labels:

```python
from cv_final_project.embedding_data import make_cached_embedding_loaders

train_loader, val_loader, test_loader = make_cached_embedding_loaders(
    "outputs/folder-cache/manifest.json",
    source_manifest="datasets/paired-videos/manifest.json",  # optional exact join
    batch_size=32, seed=2026,
)
```

Providing its source manifest requires an exact full sample inventory, not a
partial benchmark cache. This reader does not need an XY label or a fixed
forecast distance. The factories share the same `embedding_loaders` helper;
all return ordinary PyTorch DataLoaders.

## Optional explicit targets

Robotics target semantics have not been decided. Without a target sidecar there
is no `target` key; the dataset supports feature access and separate future
supervision, not an automatically labeled event-classification experiment.

An annotation file can supply already-defined targets:

```json
{
  "schema_version": 1,
  "cache_manifest_sha256s": ["<exact-cache-manifest-sha256>"],
  "definition": "Describe the actual event, prediction horizon, encoding and units here",
  "records": [
    {"sample_id": "<episode-id>/window-00000000", "target": 1.0}
  ]
}
```

Pass its path as `target_manifest=` to either Dataset or factory. It must cover
every cached sample exactly once, including other splits, and have finite,
consistently shaped numeric targets. No missing labels become implicit zeroes;
there is no normalization or task-specific label transformation. Scalar binary
targets collate to `[B]`; fixed-length vectors collate to `[B,Q]`. Annotation
definition, extra specification fields and the sidecar hash are kept in dataset
provenance. The annotation process is still responsible for causality and label
correctness.

The current `synthetic_train.py` trainer specifically expects `target_xy` and
pixel-error metadata. Its runner is not automatically a robotics trainer just
because input embedding shapes match. That task-specific loss/metric integration
remains separate work.

## Verification and limits

Run `make test-encoder PYTEST_ARGS="tests/test_libero_embedding_data.py -q"`
with the CPU encoder extra to exercise the datasets. Tests write tiny CPU videos,
run the actual LIBERO/common cache-writing functions with a fake encoder, then
load their output. They cover batching, shuffling, task-held-out grouping,
timestamp/source joins, masks, target sidecars, corrupt archives, profile mixes,
path aliases, shared-video overlap, partial/multiple cache manifests, and a CPU
worker. No network, pretrained weights, simulator or GPU are used.

The completed full CPU check passed **245 tests with one optional Lightning
skip**. Core-only checks without PyTorch passed **112 tests with 11 optional
skips**. The worker check was run outside the local sandbox because it needs a
PyTorch shared-memory socket. These checks establish loader behavior, not robot
model quality or a new real/pretrained embedding qualification.

The earlier LIBERO cache format does not include decoded content fingerprints
or an NPZ-content digest. Identity/timing checks and ZIP integrity checks cannot
prove that a deliberately rewritten finite feature vector came from the declared
encoder, or detect copied video content under unrelated source paths. This reader
does not reopen videos to make that claim. Feature regeneration/qualification,
real robot labels, split protocol, server runs and training are not part of this
change. Sunil's encoder, synthetic dataset and in-progress training are unchanged.
