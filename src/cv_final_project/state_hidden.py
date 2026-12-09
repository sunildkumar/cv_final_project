"""Matched final visual hidden states before the auxiliary residual projection."""

import argparse, csv, json, subprocess
from pathlib import Path
import numpy as np
import torch
from .state_cache import (
    TokenHead,
    compact,
    write,
    inventory,
    checked,
    digest,
    read,
    require,
)
from .state_probes import cat, fit, predict, score, bootstrap, load, COORDS


def features(model, x):
    captured = []
    handle = model.norm.register_forward_hook(
        lambda module, args, out: captured.append(out[:, 1:])
    )
    try:
        _, future = model(x)
    finally:
        handle.remove()
    require(len(captured) == 1 and captured[0].shape == x.shape, "visual hidden shape")
    return captured[0], future


def source(path, arm):
    cfg = read(path / "config.json")
    seal = read(path / "selection.json")
    require(
        digest(path / "best.pt") == seal["checkpoint"]
        and digest(path / "config.json") == seal["config"],
        "seal",
    )
    require(
        cfg["seed"] == 2026
        and cfg["horizon_frames"] == 64
        and cfg["arm"] == ("raw" if arm == "zero" else "aux"),
        "fit",
    )
    if arm != "zero":
        require(cfg["coefficient"] == {"one": 1, "hundred": 100}[arm], "weight")
    model = TokenHead(auxiliary=arm != "zero")
    model.load_state_dict(
        torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    )
    return model.cuda().eval(), dict(
        fit=str(path),
        checkpoint=seal["checkpoint"],
        epoch=seal["epoch"],
        hashes={},
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        hardware=torch.cuda.get_device_name(),
    )


@torch.inference_mode()
def extract(root, runs, hundred, resume_train=False):
    arms = ["hundred"] if hundred else ["zero", "one"]
    paths = dict(
        zero="production/raw", one="production/aux", hundred="followups/lambda100/aux"
    )
    models = {a: source(runs / paths[a], a) for a in arms}
    primary = read(root / ("hundred" if hundred else "one") / "cache.json")
    manifest = Path(primary["manifest"])
    train_hashes = {}
    for i, r in enumerate(inventory(manifest)):
        e = r["episode_id"]
        if resume_train and not hundred and r["split"] == "train":
            for arm, (_, meta) in models.items():
                path = root / arm / "hidden" / (e + ".npz")
                with np.load(path) as z:
                    for k, width in (("pooled", 1024), ("grid", 4096)):
                        require(
                            z[k].shape == (r["frames"] // 16 - 4, width)
                            and np.isfinite(z[k]).all(),
                            path,
                        )
                meta["hashes"][e] = digest(path)
                meta["train_git"] = "1f7a78f"
            train_hashes[e] = digest(root / "one" / "train-features" / (e + ".npz"))
            continue
        x = (
            torch.from_numpy(checked(manifest.parent / r["path"], r["sha256"]))
            .cuda()
            .float()[:-4]
        )
        for arm, (model, meta) in models.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pairs = [features(model, b) for b in x.split(8)]
            hidden = torch.cat([v.float() for v, p in pairs])
            meta["hashes"][e] = write(
                root / arm / "hidden" / (e + ".npz"), compact(hidden)
            )
            if arm != "zero":
                require(
                    meta["checkpoint"] == primary["checkpoint"], "upstream mismatch"
                )
                pred = compact(torch.cat([p.float() for v, p in pairs]))
                folder = "features" if r["split"] == "val" else "train-features"
                path = root / arm / folder / (e + ".npz")
                if arm == "one" and r["split"] == "val":
                    with checked(path, primary["hashes"][e]["forecast"]) as previous:
                        drift = {
                            k: float(
                                np.linalg.norm(pred[k] - previous[k])
                                / np.linalg.norm(previous[k])
                            )
                            for k in pred
                        }
                    require(max(drift.values()) < 0.05, drift)
                    alt = write(root / arm / "replayed-forecast" / (e + ".npz"), pred)
                    meta.setdefault("replay", {})[e] = dict(
                        relative_l2=drift, sha256=alt
                    )
                    sha = digest(path)
                else:
                    sha = write(path, pred)
                if r["split"] == "val":
                    require(sha == primary["hashes"][e]["forecast"], "forecast changed")
                else:
                    train_hashes[e] = sha
        if i % 25 == 0:
            print(i, e, flush=True)
    if hundred:
        meta = models["hundred"][1]
        record = dict(
            hashes=train_hashes,
            cache=digest(root / "hundred/cache.json"),
            git=meta["git"],
            hardware=meta["hardware"],
        )
        (root / "hundred/train-features.json").write_text(json.dumps(record, indent=2))
    else:
        require(
            read(root / "one/train-features.json")["hashes"] == train_hashes,
            "training forecast changed",
        )
    for arm, (_, meta) in models.items():
        (root / arm / "hidden-cache.json").write_text(json.dumps(meta, indent=2))


def run(root, arm):
    import wandb

    sub = root / arm
    meta = read(sub / "hidden-cache.json")
    base = read(root / "one/results.json")
    require(not (sub / "hidden.json").exists(), "already completed")
    cfg = dict(
        base["config"],
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        checkpoint=meta["checkpoint"],
        coefficient=dict(zero=0, one=1, hundred=100)[arm],
        hidden_sha256=digest(sub / "hidden-cache.json"),
        upstream="in-sample",
        methods=["hidden", "current_hidden"],
    )
    run = wandb.init(
        entity="cv-final-project",
        project="libero-forecasting",
        name=f"probe-ridge-moderate-hidden-{arm}-seed2026-{cfg['git'][:7]}",
        config=cfg,
    )
    data = load(root, "one")
    train = [r for r in data if r["scene"][0] < 140]
    val = [r for r in data if r["scene"][0] >= 140]
    for r in data:
        e = r["eid"][0]
        with checked(sub / "hidden" / (e + ".npz"), meta["hashes"][e]) as z:
            for k in cfg["features"]:
                r[k + "_hidden"] = z[k]
    source = slice(None, -4)
    target = slice(4, None)
    y = cat(val, "state", target)[:, 1]
    now = cat(val, "state", source)[:, 1]
    future = cat(train, "state", target)[:, 1]
    t = cat(val, "t", source)
    scene = cat(val, "scene", source)
    eid = cat(val, "eid", source)
    models = sub / "hidden-models"
    models.mkdir(exist_ok=True)
    tuning, metrics, contrasts = {}, {}, {}
    with (sub / "hidden.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "episode_id",
                "scene_id",
                "cutoff_frame",
                "target_frame",
                "features",
                "method",
                *COORDS,
            ]
        )
        for k in cfg["features"]:
            v = cat(val, k + "_hidden")
            x = cat(train, k + "_hidden")
            for name in cfg["methods"]:
                if name == "current_hidden":
                    x = np.column_stack([cat(train, k, source), x])
                    v = np.column_stack([cat(val, k, source), v])
                key = k + "/" + name
                path = models / f"{k}-{name}.npz"
                model, tuning[path.stem] = fit(
                    x, future, cat(train, "scene", source), path
                )
                z = predict(model, v)
                require(z.shape == y.shape and np.isfinite(z).all(), name)
                writer.writerows(
                    (e, s, i, i + 64, k, name, *a)
                    for e, s, i, a in zip(eid, scene, t, z)
                )
                metrics[key] = score(y, z, now)
                run.log({key + "/" + a: b for a, b in metrics[key].items()})
    run.summary["tuning"] = json.loads(json.dumps(tuning))
    result = dict(
        config=cfg,
        tuning=tuning,
        metrics=metrics,
        wandb=run.url,
        predictions_sha256=digest(sub / "hidden.csv"),
    )
    run.finish()
    (sub / "hidden.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    sub = p.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("extract")
    e.add_argument("runs", type=Path)
    e.add_argument("--hundred", action="store_true")
    e.add_argument("--resume-train", action="store_true")
    f = sub.add_parser("fit")
    f.add_argument("arm", choices=["zero", "one", "hundred"])
    a = p.parse_args()
    if a.mode == "extract":
        extract(a.root, a.runs, a.hundred, a.resume_train)
    else:
        run(a.root, a.arm)
