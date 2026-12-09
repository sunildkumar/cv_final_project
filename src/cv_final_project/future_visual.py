"""Extract aligned visual evidence. No test payloads, no image reconstruction."""

import argparse, hashlib, json
from pathlib import Path
import av
import numpy as np
import torch
from torch.nn import functional as F
from .future_audit import read, digest, require, validation
from .raw_tokens import TokenHead


def basis(rows, root):
    rng = np.random.default_rng(20261209)
    samples = []
    for scene in range(32):
        candidates = sorted(
            [r for r in rows if r["split"] == "train" and r["scene_id"] == scene],
            key=lambda r: r["episode_id"],
        )
        row = candidates[rng.integers(len(candidates))]
        x = np.load(root / row["path"], mmap_mode="r")
        samples.append(x[rng.integers(len(x))].astype(np.float64))
    x = np.concatenate(samples)
    mu = x.mean(0)
    x -= mu
    eigen, v = np.linalg.eigh(x.T @ x)
    w = v[:, -3:][:, ::-1].copy()
    w *= np.sign(w[np.abs(w).argmax(0), np.arange(3)])
    lo, hi = np.percentile(x @ w, [1, 99], axis=0)
    return mu, w, lo, hi, float(eigen[-3:].sum() / eigen.sum())


def project(x, mu, w, lo, hi):
    return np.rint(255 * np.clip(((x - mu) @ w - lo) / (hi - lo), 0, 1)).astype(
        np.uint8
    )


def frames(path):
    with av.open(str(path)) as c:
        raw = np.stack(
            [
                f.to_ndarray(format="rgb24")
                for i, f in enumerate(c.decode(video=0))
                if 64 <= i < 256 and i % 2
            ]
        )
    z = F.interpolate(
        torch.from_numpy(raw).permute(0, 3, 1, 2),
        size=(292, 292),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return z[:, :, 18:274, 18:274].permute(0, 2, 3, 1).numpy()


def pairs(model, row, root):
    x = (
        torch.from_numpy(np.load(root / row["path"], mmap_mode="r")[4:16].copy())
        .cuda()
        .float()
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, pred = model(x[:8])
    return x[:8], pred.float(), x[4:]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "videos", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    cfg = read(a.fit / "config.json")
    seal = read(a.fit / "selection.json")
    require(
        cfg["coefficient"] == 1
        and cfg["seed"] == 2026
        and digest(a.fit / "best.pt") == seal["checkpoint"],
        "checkpoint",
    )
    manifest = Path(cfg["manifest"])
    require(
        digest(manifest) == cfg["manifest_sha256"]
        and digest(Path(cfg["labels"])) == cfg["labels_sha256"],
        "inputs",
    )
    rows = list(map(json.loads, manifest.read_text().splitlines()))
    mu, w, lo, hi, variance = basis(rows, manifest.parent)
    print("PCA variance", variance, flush=True)
    np.savez(a.out / "basis.npz", mu=mu, w=w, lo=lo, hi=hi, variance=variance)
    timed = {
        r["episode_id"]
        for r in validation(Path(cfg["labels"]))
        if r["onset_frame"] is not None
    }
    model = TokenHead(auxiliary=True)
    model.load_state_dict(
        torch.load(a.fit / "best.pt", map_location="cpu", weights_only=True)
    )
    model.cuda().eval()
    rank = []
    for r in rows:
        if (
            r["split"] != "val"
            or r["frames"] < 256
            or (r["first_success_frame"] is None and r["episode_id"] not in timed)
        ):
            continue
        x, p, y = pairs(model, r, manifest.parent)
        skill = 1 - float((p - y).square().mean() / (x - y).square().mean())
        rank.append((skill, r["episode_id"], r))
    rank.sort()
    (a.out / "ranking.json").write_text(json.dumps([v[:2] for v in rank]))
    for name, q in (("median", 0.5), ("weak", 0.1)):
        idx = round(q * (len(rank) - 1))
        skill, e, r = rank[idx]
        video = a.videos / e.split("/", 1)[1] / "episode.mp4"
        require(
            digest(video) == r["video_sha256"]
            and digest(manifest.parent / r["path"]) == r["sha256"],
            "selected hashes",
        )
        rgb = frames(video)
        x, p, y = [
            v.reshape(64, 16, 16, 1024) for v in pairs(model, r, manifest.parent)
        ]
        z = torch.stack([x, p, y])
        mse = (z[:2] - y).square().mean(-1).cpu().numpy()
        cos = F.cosine_similarity(z[:2], y, dim=-1).cpu().numpy()
        maps = project(z.cpu().numpy(), mu, w, lo, hi)
        np.savez_compressed(
            a.out / (name + ".npz"),
            rgb=np.stack([rgb[:64], rgb[32:]]),
            maps=maps,
            mse=mse,
            cos=cos,
            skill=skill,
            episode=e,
            rank=idx + 1,
            n=len(rank),
            variance=variance,
        )
        print(name, e, idx + 1, len(rank), skill, flush=True)


if __name__ == "__main__":
    main()
