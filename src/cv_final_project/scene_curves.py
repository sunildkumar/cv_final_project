"""Nested scene learning curves. Only train and validation payloads are opened."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import uuid

import numpy as np
import torch
from torch import nn

from .libero_train import average_precision


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, context):
    if not ok:
        raise ValueError(context)


def permitted(path):
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] in ("train", "val"):
                yield row


def scenes(seed, n):
    base = np.random.default_rng(seed).permutation(140).tolist()
    return base[:n] + list(range(200, 200 + max(0, n - 140)))


def load(manifest, labels):
    annotations = {r["episode_id"]: r for r in permitted(labels)}
    result = []
    for r in permitted(manifest):
        e, end = r["episode_id"], r["frames"] - 1
        scene = r["scene_id"]
        require(
            r["split"] == ("val" if 140 <= scene < 170 else "train")
            and not 170 <= scene < 200
            and r["fps"] == 20,
            e,
        )
        onset = None
        if r["first_success_frame"] is None:
            a = annotations[e]
            require(
                a["video_sha256"] == r["video_sha256"] and a["scene_id"] == scene, e
            )
            onset = a["onset_frame"]
            if onset is None:
                continue
        path = manifest.parent / r["path"]
        require(digest(path) == r["sha256"], path)
        with np.load(path) as data:
            x = data["embeddings"]
        require(x.shape == (r["frames"] // 16, 1024), e)
        for i, t in enumerate(range(15, end, 16)):
            result.append(
                (
                    scene,
                    e,
                    t,
                    x[i],
                    int(onset is not None and t + 64 >= onset),
                    t + 64 <= end,
                    onset is None or t < onset,
                    onset is None,
                )
            )
    return result


def weights(ids, y):
    cells = Counter(zip(ids, y))
    episodes = Counter(k[1] for k in cells)
    return np.array(
        [len(y) / (2 * episodes[c] * cells[e, c]) for e, c in zip(ids, y)], np.float32
    )


def arrays(rows):
    _, ids, t, x, y, valid, before, good = zip(*rows)
    return (
        np.asarray(ids),
        np.asarray(t),
        torch.from_numpy(np.stack(x)).float(),
        np.array(y),
        np.array(valid),
        np.array(before),
        np.array(good),
    )


def metrics(data, logits, calibrate=False):
    ids, _, _, y, valid, before, good = data
    scores = logits.detach().numpy().astype(float)
    out = {}
    if calibrate:
        peaks = sorted(
            (scores[(ids == e) & valid].max() for e in set(ids[good])), reverse=True
        )
        threshold = float(np.nextafter(peaks[len(peaks) // 20], np.inf))
        out["threshold"] = threshold
    for prefix, mask in (("", valid), ("active_", np.ones(len(y), bool))):
        out[prefix + "ap"] = average_precision(y[mask], scores[mask])
        pre = mask & before
        out[prefix + "pre_ap"] = average_precision(y[pre], scores[pre])
        out[prefix + "bce"] = float(
            np.mean(np.logaddexp(0, scores[mask]) - y[mask] * scores[mask])
        )
        if calibrate:
            out[prefix + "false"] = len(set(ids[mask & good & (scores >= threshold)]))
    return out


def fit(data, val, arm, seed, n, args, smoothing=None):
    import wandb

    chosen = scenes(seed, n)
    train = arrays([r for r in data if r[0] in chosen])
    ids, _, x, y, valid, _, _ = train
    require(
        len(set(r[0] for r in data if r[0] in chosen)) == n, "missing training scenes"
    )
    tag = arm if smoothing is None else arm + "-" + smoothing[0]["scale_method"]
    dest = args.output / f"{tag}-{n}-{seed}"
    if (dest / "best.json").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    config = dict(
        arm=arm,
        seed=seed,
        scenes=chosen,
        n=n,
        train_episodes=len(set(ids)),
        train_windows=int(valid.sum()),
        val_windows=int(val[4].sum()),
        manifest=str(args.manifest),
        labels=str(args.labels),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        lr=0.001,
        batch=256,
        epochs=60,
        patience=8,
        horizon_frames=64,
        weight_decay=0.01,
        manifest_sha256=digest(args.manifest),
        labels_sha256=digest(args.labels),
    )
    if smoothing is not None:
        config.update(smoothing[0])
    run = wandb.init(
        entity="cv-final-project",
        project="libero-forecasting",
        config=config,
        name=f"curve-{tag}-moderate-n{n}-seed{seed}-{uuid.uuid4().hex[:8]}",
        reinit=True,
    )
    torch.manual_seed(seed)
    model = (
        nn.Linear(1024, 1)
        if arm == "linear"
        else nn.Sequential(
            nn.Linear(1024, 384),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(384, 384),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(384, 1),
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    xx, yy = x[valid], torch.tensor(y[valid], dtype=torch.float32)
    w = torch.from_numpy(weights(ids[valid], y[valid]))
    if smoothing is not None:
        yy = smoothing[1](train)[valid]
    best = None
    for epoch in range(1, 61):
        model.train()
        for batch in torch.randperm(len(xx)).split(256):
            optimizer.zero_grad()
            z = model(xx[batch]).flatten()
            loss = nn.functional.binary_cross_entropy_with_logits(
                z, yy[batch], weight=w[batch]
            )
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_scores = model(x).flatten()
            val_scores = model(val[2]).flatten()
        record = dict(
            epoch=epoch,
            **{"train_" + k: v for k, v in metrics(train, train_scores).items()},
            **{"val_" + k: v for k, v in metrics(val, val_scores, True).items()},
        )
        run.log(record)
        with (dest / "history.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
        if best is None or record["val_pre_ap"] > best["val_pre_ap"]:
            best = dict(record, config=config, url=run.url)
            torch.save(model.state_dict(), dest / "best.pt")
            np.save(dest / "validation.npy", val_scores.numpy())
        if epoch - best["epoch"] >= 8:
            break
    run.summary["selected_epoch"] = best["epoch"]
    run.finish()
    (dest / "best.json").write_text(json.dumps(best, indent=2))
    print(
        dest,
        best["epoch"],
        best["train_pre_ap"],
        best["val_pre_ap"],
        best["val_active_pre_ap"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "labels", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--sizes", nargs="+", type=int, default=[35, 70, 140])
    args = p.parse_args()
    torch.set_num_threads(2)
    data = load(args.manifest, args.labels)
    val = arrays([r for r in data if 140 <= r[0] < 170])
    require(
        (len(val[0]), int(val[4].sum()), len(set(val[0][val[6]]))) == (3907, 3331, 44),
        "validation changed",
    )
    for seed in (2026, 2027, 2028):
        for arm in ("mlp", "linear"):
            for n in args.sizes:
                fit(data, val, arm, seed, n, args)


if __name__ == "__main__":
    main()
