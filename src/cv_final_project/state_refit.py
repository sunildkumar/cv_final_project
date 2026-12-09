"""Secondary decoder transfer diagnostic on the frozen predictor's in-sample features."""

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


@torch.inference_mode()
def extract(root, arm):
    sub = root / arm
    meta = read(sub / "cache.json")
    manifest = Path(meta["manifest"])
    checkpoint = Path(meta["fit"]) / "best.pt"
    require(digest(checkpoint) == meta["checkpoint"], "checkpoint")
    model = TokenHead(auxiliary=True)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.cuda().eval()
    hashes = {}
    for i, r in enumerate(inventory(manifest)):
        if r["split"] != "train":
            continue
        e = r["episode_id"]
        x = (
            torch.from_numpy(checked(manifest.parent / r["path"], r["sha256"]))
            .cuda()
            .float()
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = torch.cat([model(b)[1].float() for b in x[:-4].split(8)])
        hashes[e] = write(sub / "train-features" / (e + ".npz"), compact(pred))
        if i % 25 == 0:
            print(i, e, flush=True)
    record = dict(
        hashes=hashes,
        cache=digest(sub / "cache.json"),
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        hardware=torch.cuda.get_device_name(),
    )
    (sub / "train-features.json").write_text(json.dumps(record, indent=2))


def run(root, arm):
    import wandb

    sub = root / arm
    base = read(sub / "results.json")
    extra = read(sub / "train-features.json")
    require(
        extra["cache"] == digest(sub / "cache.json") == base["config"]["cache_sha256"],
        "cache",
    )
    require(not (sub / "refit.json").exists(), "already completed")
    cfg = dict(
        base["config"],
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        extra_sha256=digest(sub / "train-features.json"),
        upstream="in-sample",
        methods=["refit", "concat"],
    )
    run = wandb.init(
        entity="cv-final-project",
        project="libero-forecasting",
        name=f"probe-ridge-moderate-refit-{arm}-seed2026-{cfg['git'][:7]}",
        config=cfg,
    )
    data = load(root, arm)
    train = [r for r in data if r["scene"][0] < 140]
    val = [r for r in data if r["scene"][0] >= 140]
    for r in train:
        e = r["eid"][0]
        with checked(sub / "train-features" / (e + ".npz"), extra["hashes"][e]) as z:
            for k in cfg["features"]:
                r[k + "_forecast"] = z[k]
    source = slice(None, -4)
    target = slice(4, None)
    y = cat(val, "state", target)[:, 1]
    now = cat(val, "state", source)[:, 1]
    future = cat(train, "state", target)[:, 1]
    t = cat(val, "t", source)
    scene = cat(val, "scene", source)
    eid = cat(val, "eid", source)
    models = sub / "refit-models"
    models.mkdir(exist_ok=True)
    tuning, metrics, contrasts = {}, {}, {}
    with (sub / "refit.csv").open("w") as f:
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

            def original(name):
                key = f"{k}-{name}"
                return checked(
                    root / "one" / "decoders" / (key + ".npz"),
                    base["tuning"][key]["sha256"],
                )

            v = cat(val, k + "_forecast")
            x = cat(train, k + "_forecast")
            direct = predict(original("direct"), cat(val, k, source))
            transfer = predict(original("current"), v)
            for name in cfg["methods"]:
                if name == "concat":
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
                for label, ref in [("direct", direct), ("transfer", transfer)]:
                    contrasts[key + "/" + label] = bootstrap(y, z, ref, scene)
    run.summary["tuning"] = json.loads(json.dumps(tuning))
    run.summary["paired_cm"] = contrasts
    result = dict(
        config=cfg,
        tuning=tuning,
        metrics=metrics,
        contrasts=contrasts,
        wandb=run.url,
        predictions_sha256=digest(sub / "refit.csv"),
    )
    run.finish()
    (sub / "refit.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["extract", "fit"])
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=["one", "hundred"])
    a = p.parse_args()
    (extract if a.mode == "extract" else run)(a.root, a.arm)
