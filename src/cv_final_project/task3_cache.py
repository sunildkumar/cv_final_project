"""Extract aligned 16-frame video and last-frame image embeddings for Task 3."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

import av
import numpy as np

from .video.collection import digest
from .video.encoder import FrozenVJEPAEncoder, MODEL_ID, MODEL_REVISION

CLIP = 16
MODELS = {
    "vjepa": ("vjepa2", MODEL_ID, MODEL_REVISION, "mean encoder tokens"),
    "dino": ("dinov2", "facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
             "last frame CLS"),
}
MODELS["reset"] = (*MODELS["dino"][:3], "reset frame CLS")


def load_encoder(name, device, batch_size):
    import torch
    from transformers import AutoImageProcessor, AutoModel, AutoVideoProcessor

    _, model_id, revision, _ = MODELS[name]
    model = AutoModel.from_pretrained(model_id, revision=revision)
    if name == "vjepa":
        processor = AutoVideoProcessor.from_pretrained(model_id, revision=revision)
        return FrozenVJEPAEncoder(model, processor, device, batch_size, CLIP).encode

    processor = AutoImageProcessor.from_pretrained(model_id, revision=revision)
    model.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(clips):
        images = clips[:, :, -1].transpose(0, 2, 3, 1)
        inputs = processor(images=list(images), return_tensors="pt").to(device)
        return model(**inputs).last_hidden_state[:, 0].float().cpu().numpy()

    return encode


def extract(video, frames, fps, encode, batch_size):
    outputs = []
    pending = []
    count = 0
    with av.open(str(video)) as container:
        if container.streams.video[0].average_rate != fps:
            raise ValueError(f"fps mismatch in {video}")
        for frame in container.decode(video=0):
            count += 1
            pending.append(frame.to_ndarray(format="rgb24"))
            if len(pending) == batch_size * CLIP or count == frames:
                complete = len(pending) // CLIP
                if complete:
                    rgb = np.stack(pending[: complete * CLIP])
                    clips = rgb.reshape(complete, CLIP, *rgb.shape[1:])
                    outputs.append(encode(clips.transpose(0, 4, 1, 2, 3)))
                pending.clear()
    if count != frames:
        raise ValueError(f"frame count mismatch in {video}")
    if not outputs:
        return np.empty((0, 1024), dtype=np.float32)
    return np.concatenate(outputs)


def inventory(paths, name):
    encoder, model, revision, pooling = MODELS[name]
    seen = set()
    splits = {}
    for path in sorted(paths):
        receipt = json.loads(path.read_text())
        row = {key: receipt[key] for key in (
            "episode_id", "scene_id", "split", "frames", "fps", "first_success_frame",
            "video_sha256", "scene_sha256", "noise_std", "plan_sha256",
        )}
        if row["split"] == "validation":
            row["split"] = "val"
        scene = row["scene_id"]
        split = row["split"]
        if split not in {"train", "val", "test", "pilot"}:
            raise ValueError(f"unknown split in {path}")
        if splits.setdefault(scene, (split, row["scene_sha256"])) != (split, row["scene_sha256"]):
            raise ValueError(f"inconsistent scene in {path}")
        if row["episode_id"] in seen:
            raise ValueError(f"duplicate episode in {path}")
        seen.add(row["episode_id"])
        row.update(encoder=encoder, model_id=model, revision=revision, pooling=pooling,
                   clip_frames=CLIP, stride=CLIP, receipt_sha256=digest(path),
                   path=f"{path.parent.parent.name}/{path.parent.name}.npz")
        if name == "reset":
            row.update(frame_source="reset", clip_frames=1, stride=0,
                       initial_frame_sha256=receipt["initial_frame_sha256"])
            _, metadata = reset_image(path.parent.parent, row)
            row.update(metadata)
        yield path.parent / "episode.mp4", row


def reset_image(scene, row):
    """Use one shared scene input, avoiding attempt-specific codec variation."""
    raw = scene / "reset.npy"
    if raw.exists():
        image = np.load(raw, allow_pickle=False)
        source = "raw"
    elif row["episode_id"].startswith("task3/"):
        # The earlier corpus retained only the compressed video and the raw hash.
        # Use the same decoded reset for all attempts, including the independent ones.
        first = scene / "attempt-0"
        receipt = json.loads((first / "receipt.json").read_text())
        video = first / "episode.mp4"
        if (receipt["initial_frame_sha256"] != row["initial_frame_sha256"]
                or digest(video) != receipt["video_sha256"]):
            raise ValueError(f"invalid canonical video in {scene}")
        with av.open(str(video)) as container:
            image = next(container.decode(video=0)).to_ndarray(format="rgb24")
        source = "attempt-0 decoded frame 0"
    else:
        raise FileNotFoundError(raw)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"invalid reset RGB in {scene}")
    checksum = hashlib.sha256(image.tobytes()).hexdigest()
    if source == "raw" and checksum != row["initial_frame_sha256"]:
        raise ValueError(f"reset hash mismatch in {scene}")
    return image, dict(reset_source=source, reset_rgb_sha256=checksum)


def validate(features, row):
    count = 1 if row.get("frame_source") == "reset" else row["frames"] // CLIP
    if (features.dtype != np.float32 or features.shape != (count, 1024)
            or not np.isfinite(features).all()):
        raise ValueError(f"invalid embeddings for {row['episode_id']}")


def cache_episode(video, row, output, encode, batch_size):
    """Publish one immutable NPZ. Concurrent writers validate the winning file."""
    target = output / row["path"]
    if digest(video) != row["video_sha256"]:
        raise ValueError(f"video checksum mismatch for {video}")
    provenance = json.dumps(row, sort_keys=True)
    if not target.exists():
        if encode is None:
            raise FileNotFoundError(target)
        if row.get("frame_source") == "reset":
            image, metadata = reset_image(video.parent.parent, row)
            if any(row[k] != v for k, v in metadata.items()):
                raise ValueError("reset image changed during extraction")
            features = encode(image.transpose(2, 0, 1)[None, :, None])
        else:
            features = extract(video, row["frames"], row["fps"], encode, batch_size)
        validate(features, row)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as directory:
            temporary = Path(directory) / "episode.npz"
            np.savez(temporary, embeddings=features, provenance=provenance,
                     payload_sha256=hashlib.sha256(features.tobytes()).hexdigest())
            try:
                target.hardlink_to(temporary)
            except FileExistsError:
                pass
    with np.load(target, allow_pickle=False) as cached:
        features = cached["embeddings"]
        validate(features, row)
        if cached["provenance"].item() != provenance:
            raise ValueError(f"stale cache provenance in {target}")
        if cached["payload_sha256"].item() != hashlib.sha256(features.tobytes()).hexdigest():
            raise ValueError(f"corrupt embeddings in {target}")
    return dict(row, sha256=digest(target))


def qualify(video, row, args):
    """Check real checkpoint outputs and batching on the first two complete clips."""
    if digest(video) != row["video_sha256"]:
        raise ValueError(f"video checksum mismatch for {video}")
    images = []
    with av.open(str(video)) as container:
        for frame in container.decode(video=0):
            images.append(frame.to_ndarray(format="rgb24"))
            if len(images) == 2 * CLIP:
                break
    clips = np.stack(images).reshape(2, CLIP, *images[0].shape).transpose(0, 4, 1, 2, 3)
    encode = load_encoder(args.encoder, args.device, 2)
    features = encode(clips)
    validate(features, dict(row, frames=2 * CLIP))
    separate = np.concatenate([encode(clip[None]) for clip in clips])
    np.testing.assert_allclose(features, separate, rtol=5e-4, atol=5e-4)
    if np.array_equal(features[0], features[1]):
        raise ValueError("identical embeddings, qualify on a moving example")
    if args.encoder == "dino":
        clips[:, :, :-1] = 0
        np.testing.assert_allclose(features, encode(clips), rtol=1e-5, atol=1e-5)
    print(json.dumps(dict(row, max_batch_difference=float(np.abs(features - separate).max()),
                          shape=list(features.shape)), sort_keys=True))


def incoming(args, idle_timeout=1800):
    """Read only newly published receipts. Final merge revalidates the full set."""
    seen = set()
    deadline = time.monotonic() + idle_timeout
    while True:
        paths = set(args.root.glob("scene-*/attempt-*/receipt.json"))
        if not seen <= paths:
            raise ValueError("a committed receipt disappeared during collection")
        if args.expected is not None and len(paths) > args.expected:
            raise ValueError(f"unexpected receipt count {len(paths)}")
        complete = args.expected is None or len(paths) == args.expected
        if not args.follow and (not paths or not complete):
            raise ValueError(f"unexpected receipt count {len(paths)}")
        if paths != seen:
            yield from inventory(paths - seen, args.encoder)
            seen = paths
            deadline = time.monotonic() + idle_timeout
        if complete:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"collection stalled at {len(paths)} receipts, resume after recovery")
        time.sleep(15)


def run(args):
    output = args.output / args.encoder
    if args.merge and args.shards != 1:
        raise ValueError("merge reads all scenes, omit shard arguments")
    encode = None
    records = []
    plan = None
    for video, row in incoming(args):
        if plan is not None and row["plan_sha256"] != plan:
            raise ValueError("mixed collection plans")
        plan = row["plan_sha256"]
        if args.qualify:
            qualify(video, row, args)
            return
        if row["scene_id"] % args.shards != args.shard:
            continue
        if not args.merge and encode is None and not (output / row["path"]).exists():
            encode = load_encoder(args.encoder, args.device, args.batch_size)
        records.append(cache_episode(video, row, output, encode, args.batch_size))
        count = 1 if args.encoder == "reset" else row["frames"] // CLIP
        print(row["episode_id"], count, flush=True)
    if args.encoder == "reset":
        identities = {}
        for row in records:
            with np.load(output / row["path"], allow_pickle=False) as payload:
                identity = (row["reset_rgb_sha256"], payload["payload_sha256"].item())
            if identities.setdefault(row["scene_id"], identity) != identity:
                raise ValueError("reset controls differ within scene")
    if args.shards == 1 and not args.follow:
        with tempfile.TemporaryDirectory(dir=output) as directory:
            temporary = Path(directory) / "manifest.jsonl"
            temporary.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records))
            temporary.replace(output / "manifest.jsonl")
    print(f"Validated {len(records)} episodes for {args.encoder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("encoder", choices=MODELS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--expected", type=int, help="Required total input receipts across shards")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--follow", action="store_true",
                      help="Cache arrivals until --expected receipts exist, then run --merge separately")
    mode.add_argument("--qualify", action="store_true", help="Check batching on the first episode")
    mode.add_argument("--merge", action="store_true", help="Verify all cached episodes and publish manifest")
    args = parser.parse_args()
    if args.qualify and args.encoder == "reset":
        parser.error("qualify DINO using the dino encoder, then verify reset with --merge")
    if args.batch_size < 1 or not 0 <= args.shard < args.shards:
        parser.error("require positive batch size and 0 <= shard < shards")
    if args.follow and (args.expected is None or args.expected < 1):
        parser.error("--follow requires a positive --expected")
    run(args)


if __name__ == "__main__":
    main()
