"""Hash-bound train/validation state and embedding summaries."""

import argparse, hashlib, io, json, subprocess
from pathlib import Path
import numpy as np
import torch
from .future_audit import digest, read, require
from .raw_tokens import TokenHead

MANIFEST = "6bf2ad09790f1d85409c7b5e8eb62c1fffd976e1ba46c2633ea6ecb074bac991"


def inventory(path):
    require(digest(path) == MANIFEST, "manifest")
    rows = [
        r
        for r in map(json.loads, path.read_text().splitlines())
        if r["split"] in ("train", "val")
    ]
    require(
        len(rows) == 850 and len({r["episode_id"] for r in rows}) == 850, "inventory"
    )
    for r in rows:
        require(
            r["scene_id"] in (range(140) if r["split"] == "train" else range(140, 170)),
            "split",
        )
        require(
            r["fps"] == 20
            and r["grid"] == [8, 16, 16]
            and r["order"] == "time,row,column",
            "geometry",
        )
    return rows


def state(z, n):
    y = 100 * np.column_stack([z["bowl_pos"], z["gripper_pos"], z["drawer_qpos"]])
    require(y.shape == (n, 7) and np.isfinite(y).all(), "state")
    return y[: n // 16 * 16].reshape(-1, 16, 7)[:, [0, 15]]


def compact(x):
    grid = x.reshape(-1, 8, 16, 16, 1024)[:, -1].reshape(-1, 2, 8, 2, 8, 1024)
    return dict(
        pooled=x.mean(1).cpu().numpy(), grid=grid.mean((2, 4)).flatten(1).cpu().numpy()
    )


def checked(path, sha):
    blob = path.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == sha, path)
    return np.load(io.BytesIO(blob), allow_pickle=False)


def write(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez(f, **values)
        temp.replace(path)
    with np.load(path) as z:
        require(
            set(z.files) == set(values)
            and all(
                np.array_equal(z[k], v) and np.isfinite(v).all()
                for k, v in values.items()
            ),
            path,
        )
    return digest(path)


@torch.inference_mode()
def run(fit, videos, out):
    cfg = read(fit / "config.json")
    seal = read(fit / "selection.json")
    require(
        digest(fit / "best.pt") == seal["checkpoint"]
        and digest(fit / "config.json") == seal["config"],
        "seal",
    )
    require(
        cfg["seed"] == 2026
        and cfg["horizon_frames"] == 64
        and cfg["coefficient"] in (1, 100),
        "fit",
    )
    first = cfg["coefficient"] == 1
    sub = out / ("one" if first else "hundred")
    path = Path(cfg["manifest"])
    model = TokenHead(auxiliary=True)
    model.load_state_dict(
        torch.load(fit / "best.pt", map_location="cpu", weights_only=True)
    )
    model.cuda().eval()
    hashes = {}
    prior = {} if first else read(out / "one/cache.json")["hashes"]
    max_base_drift = 0.0
    for i, r in enumerate(inventory(path)):
        e = r["episode_id"]
        val = r["split"] == "val"
        base = out / "base" / (e + ".npz")
        if not first and not val:
            hashes[e] = dict(base=digest(base))
            continue
        x = (
            torch.from_numpy(checked(path.parent / r["path"], r["sha256"]))
            .cuda()
            .float()
        )
        require(x.shape == (r["frames"] // 16, 2048, 1024), e)
        root = videos / e.split("/", 1)[1]
        require(digest(root / "receipt.json") == r["receipt_sha256"], e)
        receipt = read(root / "receipt.json")
        require(receipt["episode_id"] == e and receipt["frames"] == r["frames"], e)
        with checked(root / "observables.npz", receipt["observables_sha256"]) as z:
            y = state(z, r["frames"])
        if first:
            hashes[e] = dict(base=write(base, dict(state=y, **compact(x))))
        else:
            with checked(base, prior[e]["base"]) as saved:
                require(np.array_equal(saved["state"], y), "changed state")
                for k, v in compact(x).items():
                    drift = float(
                        np.linalg.norm(saved[k] - v) / np.linalg.norm(saved[k])
                    )
                    require(drift < 1e-4, "changed real-token summary")
                    max_base_drift = max(max_base_drift, drift)
            hashes[e] = dict(base=prior[e]["base"])
        if val:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = torch.cat([model(b)[1].float() for b in x[:-4].split(8)])
            hashes[e]["forecast"] = write(
                sub / "features" / (e + ".npz"), compact(pred)
            )
        if i % 25 == 0:
            print(i, e, flush=True)
    meta = dict(
        hashes=hashes,
        max_base_drift=max_base_drift,
        fit=str(fit),
        checkpoint=seal["checkpoint"],
        epoch=seal["epoch"],
        manifest=str(path),
        coefficient=cfg["coefficient"],
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        hardware=torch.cuda.get_device_name(),
    )
    dest = sub / "cache.json"
    if dest.exists():
        require(read(dest)["hashes"] == hashes, "changed cache")
    else:
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2))
        tmp.replace(dest)
    print(dest, digest(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("fit", "videos", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
