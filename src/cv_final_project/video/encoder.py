"""Frozen V-JEPA feature extraction only; no forecasting architecture or losses."""

from dataclasses import asdict
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path

import numpy as np

from .data import VideoWindowDataset, WindowConfig

MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"
MODEL_REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"


class FrozenVJEPAEncoder:
    """Use checkpoint preprocessing and mean-pool encoder tokens per completed clip."""

    def __init__(self, model, processor, device="cpu", clip_batch_size=1, frames_per_clip=64):
        import torch
        if type(clip_batch_size) is not int or clip_batch_size < 1:
            raise ValueError("clip_batch_size must be positive")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; check the server wheel/driver")
        self.model = model.to(self.device).requires_grad_(False).eval()
        self.processor = processor
        self.clip_batch_size = clip_batch_size
        self.frames_per_clip = frames_per_clip

    @classmethod
    def from_pretrained(cls, model_id=MODEL_ID, revision=MODEL_REVISION, device="cuda", clip_batch_size=1):
        import torch
        if torch.device(device).type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; refusing to download weights before preflight succeeds")
        from huggingface_hub import HfApi
        from transformers import AutoModel, AutoVideoProcessor
        sha = HfApi().model_info(model_id, revision=revision).sha
        model = AutoModel.from_pretrained(model_id, revision=sha, trust_remote_code=False)
        processor = AutoVideoProcessor.from_pretrained(model_id, revision=sha, trust_remote_code=False)
        result = cls(model, processor, device, clip_batch_size, model.config.frames_per_clip)
        result.model_id, result.revision = model_id, sha
        return result

    def encode(self, clips, *, tokens=False):
        """uint8 [N,C,F,H,W] -> detached CPU float32 [N,D] or raw [N,T,D]."""
        outputs = []
        for features in self.token_batches(clips):
            output = features.float() if tokens else features.float().mean(dim=1)
            outputs.append(output.cpu().numpy())
        return np.concatenate(outputs)

    def token_batches(self, clips):
        """Yield detached device tensors [N,tokens,D] in native encoder order."""
        import torch
        clips = np.asarray(clips)
        if clips.ndim != 5 or clips.dtype != np.uint8 or clips.shape[1] != 3:
            raise ValueError("encoder expects uint8 RGB clips [N,3,F,H,W]")
        if min(clips.shape) < 1 or clips.shape[2] != self.frames_per_clip:
            raise ValueError(f"encoder requires {self.frames_per_clip} sampled frames per clip")
        self.model.eval()
        for start in range(0, len(clips), self.clip_batch_size):
            with torch.no_grad():
                # Processor takes [F,C,H,W] per video; time sampling stays in our loader.
                videos = [torch.from_numpy(np.ascontiguousarray(c.transpose(1, 0, 2, 3)))
                          for c in clips[start:start + self.clip_batch_size]]
                inputs = self.processor(videos=videos, return_tensors="pt", do_sample_frames=False)
                inputs = {key: value.to(self.device) for key, value in inputs.items()}
                features = self.model.get_vision_features(**inputs)
                if not isinstance(features, torch.Tensor) or features.ndim != 3 or features.shape[0] != len(videos):
                    raise ValueError("expected encoder token tensor [N,tokens,D]; checkpoint adapter needs review")
                if features.shape[1] == 0 or not torch.isfinite(features).all():
                    raise ValueError("encoder returned empty/nonfinite features")
            yield features


def cache_features(manifest, config: WindowConfig, split, encoder, output, max_windows=None, *, episode_ids=None):
    """One file/window, no video-wide pooling, exact provenance, no silent overwrites."""
    if max_windows is not None and (type(max_windows) is not int or max_windows < 1):
        raise ValueError("max_windows must be positive")
    dataset = VideoWindowDataset(manifest, config, split, episode_ids=episode_ids)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    count = len(dataset) if max_windows is None else min(max_windows, len(dataset))
    records = []
    for index in range(count):
        sample = dataset[index]
        observed = encoder.encode(sample["observed"])
        mask = sample["future_mask"]
        future = np.zeros((len(mask), observed.shape[-1]), dtype=np.float32)
        if mask.any():
            future[mask] = encoder.encode(sample["future"][mask])
        filename = f"{index:08d}.npz"
        np.savez_compressed(output / filename, observed_embeddings=observed, future_embeddings=future,
                            future_mask=mask, observed_times=sample["observed_times"],
                            future_times=sample["future_times"], cutoff_seconds=sample["cutoff_seconds"],
                            episode_id=sample["episode_id"], task=sample["task"], camera=sample["camera"],
                            window_start_frame=sample["window_start_frame"])
        records.append({"file": filename, "episode_id": sample["episode_id"],
                        "window_start_frame": sample["window_start_frame"], "observed_shape": list(observed.shape),
                        "valid_future_targets": int(mask.sum())})
        if episode_ids is not None:
            records[-1]["payload_sha256"] = hashlib.sha256((output / filename).read_bytes()).hexdigest()
    packages = {}
    for name in ("numpy", "av", "torch", "transformers", "torchvision"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    report = {
        "schema_version": 1, "manifest_sha256": hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
        "dataset_source": dataset.source, "window_config": asdict(config), "split": split,
        "model_id": getattr(encoder, "model_id", "injected-test-encoder"),
        "model_revision": getattr(encoder, "revision", None), "pooling": "encoder token mean per clip",
        "device": str(encoder.device), "packages": packages,
        "available_windows": len(dataset), "cached_windows": count, "windows": records,
        "scope": "frozen features only; no prediction head training or event labels",
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
