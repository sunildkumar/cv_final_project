"""Event-training adapter over the existing source-validated LIBERO Dataset."""

from pathlib import Path

import torch
from torch.utils.data import Dataset

from .libero_embedding_data import LiberoEmbeddingDataset
from .libero_protocol import audit_protocol, read_json
from .video.collection import digest


def verify_bundle(path):
    path = Path(path).resolve()
    bundle = read_json(path)
    if bundle.get("schema_version") != 2:
        raise ValueError("grouped bundle requires payload checksums; bind caches into a fresh directory")
    for key in ("protocol", "source", "target"):
        bundle[key] = str((path.parent / bundle[key]).resolve())
    bundle["caches"] = [str((path.parent / cache).resolve()) for cache in bundle["caches"]]
    pairs = [(bundle["protocol"], bundle["protocol_sha256"]), (bundle["source"], bundle["source_sha256"]),
             (bundle["target"], bundle["target_sha256"])] + list(zip(bundle["caches"], bundle["cache_sha256s"], strict=True))
    for file, sha in pairs:
        if digest(file) != sha:
            raise ValueError("bundle input changed: " + str(file))
    protocol = read_json(bundle["protocol"])
    audit_protocol(protocol)
    return bundle, protocol


class EventDataset(Dataset):
    """Labels on selected training groups; future supervision on all train groups.

    Source task IDs, group IDs and timestamps remain metadata, never model inputs.
    """

    def __init__(self, bundle_path, split, budget="100"):
        self.bundle, self.protocol = verify_bundle(bundle_path)
        if split not in ("train", "validation", "test") or budget not in ("10", "25", "100"):
            raise ValueError("invalid split or label budget")
        self.split, self.budget = split, budget
        self._cache = {}  # validated CPU features, loaded once per fit rather than every epoch
        payload_hashes = {sid: meta.get("payload_sha256") for sid, meta in self.bundle["samples"].items()}
        self.base = LiberoEmbeddingDataset(self.bundle["source"], self.bundle["caches"], split=split,
                                           target_manifest=self.bundle["target"], payload_hashes=payload_hashes)
        self.allowed = set(self.protocol["label_budgets"][budget])
        self.sample_ids = [r["metadata"]["sample_id"] for r in self.base._rows]
        # Membership is checked without opening test payloads during fit.
        for sid in self.sample_ids:
            if sid not in self.bundle["samples"] or self.bundle["samples"][sid]["split"] != split:
                raise ValueError("bundle membership differs from source-validated dataset")
            meta = self.bundle["samples"][sid]
            group = self.protocol["groups"].get(meta["group"], {})
            if (meta["episode_id"] not in group.get("episode_ids", []) or group.get("split") != split
                    or group.get("task_id") != meta["task_id"]):
                raise ValueError("sample group/task membership differs from frozen protocol")
        first = self.base[0]
        if (not self.protocol["fixture"] and first["observed_embeddings"].shape != (2, 1024)):
            raise ValueError("production inputs must match frozen V-JEPA [2,1024] profile")

    def verify_payloads(self):
        """Verify this split's bytes even when reusing already completed fits."""
        for row in self.base._rows:
            self.base._archive_source(row)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        if index in self._cache:
            return self._cache[index]
        item = self.base[index]
        sid = item["metadata"]["sample_id"]
        meta = self.bundle["samples"][sid]
        target = item["target"]
        if target.shape != (2,) or not torch.all((target == 0) | (target == 1)):
            raise ValueError("event targets must be binary [label, supervision_mask]")
        labelled = bool(target[1]) and (self.split != "train" or meta["group"] in self.allowed)
        result = {"observed_embeddings": item["observed_embeddings"],
                "future_embeddings": item["future_embeddings"], "future_mask": item["future_mask"],
                "label": target[0], "supervised": torch.tensor(labelled),
                "sample_id": sid, "episode_id": meta["episode_id"],
                "task_id": meta["task_id"], "group": meta["group"]}
        self._cache[index] = result
        return result
