"""Frozen validation only. Run in the locked training environment."""

import argparse, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .raw_tokens import TokenHead


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validation(path):
    with path.open() as f:
        return [r for r in map(json.loads, f) if r["split"] == "val"]


def changed(frames):
    require(frames.shape[1:] == (16, 256, 256, 3), "RGB geometry")
    diff = np.abs(frames[4:].astype(np.int16) - frames[:-4])
    return (
        diff.reshape(-1, 8, 2, 16, 16, 16, 16, 3)
        .mean(axis=(2, 4, 6, 7))
        .reshape(-1, 2048)
        > 10
    )


def load(row, manifest, videos):
    import av

    path = manifest.parent / row["path"]
    video = videos / row["episode_id"].split("/", 1)[1] / "episode.mp4"
    require(
        row["grid"] == [8, 16, 16]
        and row["order"] == "time,row,column"
        and row["fps"] == 20,
        "geometry",
    )
    require(digest(video) == row["video_sha256"], video)
    with av.open(str(video)) as container:
        rgb = np.stack(
            [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        )
    # Pinned V-JEPA2 processor resizes even square 256px inputs before center cropping.
    require(rgb.shape[1:] == (256, 256, 3), "source geometry")
    for batch in torch.from_numpy(rgb).split(16):
        resized = F.interpolate(
            batch.permute(0, 3, 1, 2),
            size=(292, 292),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        batch.copy_(resized[:, :, 18:274, 18:274].permute(0, 2, 3, 1))
    n = row["frames"] // 16
    require(len(rgb) == row["frames"] and n > 4, video)
    import io

    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == row["sha256"], path)
    x = np.load(io.BytesIO(raw), allow_pickle=False)
    require(x.shape == (n, 2048, 1024) and x.dtype == np.float16, "tokens")
    return torch.from_numpy(x), torch.from_numpy(
        changed(rgb[: 16 * n].reshape(n, 16, 256, 256, 3))
    )


def retrieval(scores):
    n = len(scores)
    require(n >= 2 and scores.shape == (n, n), "retrieval support")
    top = scores >= scores.max(1)[:, None] - 1e-6
    k = top.sum(1)
    return dict(
        queries=n,
        chance=1.0,
        ties=int((k > 1).sum()),
        credit=float((top.diagonal() / k).sum()),
    )


def accumulate(stats, pred, target, motion):
    p = F.normalize(pred, dim=-1)
    y = F.normalize(target, dim=-1)
    mse = (pred - target).square().mean(-1)
    cos = (p * y).sum(-1)
    for key, mask in (
        ("all", torch.ones_like(motion)),
        ("changed", motion),
        ("stable", ~motion),
    ):
        stats[key].update(
            tokens=int(mask.sum()),
            squared=float(mse[mask].double().sum()),
            cosine=float(cos[mask].double().sum()),
        )
    if len(pred) > 1:
        scores = torch.stack([(q * y).sum(-1).mean(-1) for q in p]).cpu().numpy()
        stats["retrieval"].update(retrieval(scores))


def summarize(stats):
    out = {}
    for name, c in stats.items():
        if name == "retrieval":
            n = c["queries"]
            out[name] = dict(
                queries=n, chance=c["chance"] / n, ties=c["ties"], top1=c["credit"] / n
            )
        else:
            n = c["tokens"]
            out[name] = dict(tokens=n, mse=c["squared"] / n, cosine=c["cosine"] / n)
    return out


@torch.inference_mode()
def run(fit, videos, output):
    seal = read(fit / "selection.json")
    config = read(fit / "config.json")
    require(
        digest(fit / "best.pt") == seal["checkpoint"]
        and digest(fit / "config.json") == seal["config"],
        "seal",
    )
    require(
        config["arm"] == "aux"
        and config["coefficient"] in (1, 100)
        and config["seed"] == 2026
        and config["horizon_frames"] == 64,
        "wrong fit",
    )
    manifest = Path(config["manifest"])
    labels = Path(config["labels"])
    require(
        digest(manifest) == config["manifest_sha256"]
        and digest(labels) == config["labels_sha256"],
        "source identity",
    )
    timed = {
        r["episode_id"] for r in validation(labels) if r["onset_frame"] is not None
    }
    scenes = defaultdict(list)
    for r in validation(manifest):
        if r["first_success_frame"] is not None or r["episode_id"] in timed:
            scenes[r["scene_id"]].append(r)
    require(
        len(scenes) == 30 and sum(map(len, scenes.values())) == 145, "validation cohort"
    )
    model = TokenHead(auxiliary=True)
    model.load_state_dict(
        torch.load(fit / "best.pt", map_location="cpu", weights_only=True)
    )
    model.cuda().eval()
    stats = {k: defaultdict(Counter) for k in ("copy", "forecast")}
    groups = Counter()
    for scene, rows in sorted(scenes.items()):
        clips = [load(r, manifest, videos) for r in rows]
        for i in range(max(len(x) for x, m in clips) - 4):
            group = [(x[i], x[i + 4], m[i]) for x, m in clips if i + 4 < len(x)]
            groups[len(group)] += 1
            x, y, m = [torch.stack(t).cuda() for t in zip(*group)]
            x, y = x.float(), y.float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, pred = model(x)
            accumulate(stats["copy"], x, y, m)
            accumulate(stats["forecast"], pred.float(), y, m)
        print(scene, dict(groups), flush=True)
    out = {k: summarize(v) for k, v in stats.items()}
    out.update(
        groups=dict(groups),
        epoch=seal["epoch"],
        checkpoint=seal["checkpoint"],
        coefficient=config["coefficient"],
    )
    best = read(fit / "best.json")
    require(
        sum(k * v for k, v in groups.items()) == best["val_aux_pairs"], "pair count"
    )
    for name, metric in (("copy", "val_persistence_mse"), ("forecast", "val_aux_mse")):
        require(
            np.isclose(out[name]["all"]["mse"], best[metric], rtol=1e-3),
            "training replay mismatch",
        )
    output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "videos", "output"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
