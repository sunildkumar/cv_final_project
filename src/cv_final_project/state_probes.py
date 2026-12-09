"""Closed-form, grouped physical state probes. No held-out evaluation path."""

import argparse, csv, json, subprocess
from pathlib import Path
import numpy as np
from .state_cache import checked, digest, inventory, read, require

ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
OBJECTS = ("bowl", "grip", "drawer")
COORDS = "bx by bz gx gy gz drawer".split()


def errors(y, z):
    d = np.asarray(y) - np.asarray(z)
    return np.column_stack(
        [
            np.linalg.norm(d[:, :3], axis=1),
            np.linalg.norm(d[:, 3:6], axis=1),
            abs(d[:, 6]),
        ]
    )


def score(y, z, current):
    err = errors(y, z)
    motion = errors(y, current) >= 2
    out = dict(mean=float(err.mean()), pairs=len(y))
    for j, k in enumerate(OBJECTS):
        out[k] = float(err[:, j].mean())
        for moving, name in ((True, "moving"), (False, "stationary")):
            mask = motion[:, j] == moving
            out[k + "_" + name] = float(err[mask, j].mean()) if mask.any() else None
            out[k + "_" + name + "_n"] = int(mask.sum())
    return out


def solve(x, y, alphas):
    x = x.astype(np.float64)
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale == 0] = 1
    x -= mean
    x /= scale
    gram = x.T @ x / len(x)
    cross = x.T @ (y - y.mean(0)) / len(x)
    for alpha in alphas:
        regular = gram.copy()
        regular.flat[:: len(gram) + 1] += alpha
        w = np.linalg.solve(regular, cross) / scale[:, None]
        yield alpha, dict(w=w, b=y.mean(0) - mean @ w)


def predict(m, x):
    return x @ m["w"] + m["b"]


def fit(x, y, scenes, root):
    inner = scenes < 120
    require(set(scenes) == set(range(140)), "probe training split")
    curve = {
        a: float(errors(y[~inner], predict(m, x[~inner])).mean())
        for a, m in solve(x[inner], y[inner], ALPHAS)
    }
    a = min(curve, key=lambda k: (curve[k], -k))
    _, m = next(solve(x, y, [a]))
    np.savez(root, **m)
    print(root, a, curve, flush=True)
    return m, dict(alpha=a, internal_cm=curve, n=len(y), sha256=digest(root))


def bootstrap(y, a, b, scenes):
    diff = (errors(y, a) - errors(y, b)).mean(1)
    groups = np.unique(scenes)
    sums = np.array([diff[scenes == s].sum() for s in groups])
    counts = np.array([(scenes == s).sum() for s in groups])
    ix = np.random.default_rng(20261209).integers(len(groups), size=(2000, len(groups)))
    return [
        float(diff.mean()),
        *np.percentile(sums[ix].sum(1) / counts[ix].sum(1), [2.5, 97.5]).tolist(),
    ]


def load(root, arm):
    sub = root / arm
    meta = read(sub / "cache.json")
    rows = inventory(Path(meta["manifest"]))
    data = []
    for r in rows:
        e = r["episode_id"]
        h = meta["hashes"][e]
        with checked(root / "base" / (e + ".npz"), h["base"]) as z:
            row = dict(z)
        n = r["frames"] // 16
        require(row["state"].shape == (n, 2, 7) and n > 4, e)
        if r["split"] == "val":
            with checked(sub / "features" / (e + ".npz"), h["forecast"]) as z:
                for k in ("pooled", "grid"):
                    require(z[k].shape == row[k][:-4].shape, e)
                    row[k + "_forecast"] = z[k]
        row.update(
            scene=np.full(n, r["scene_id"]), eid=np.full(n, e), t=15 + 16 * np.arange(n)
        )
        data.append(row)
    return data


def cat(rows, key, cut=slice(None)):
    return np.concatenate([r[key][cut] for r in rows])


def main(root, arm):
    import wandb

    sub = root / arm
    require(not (sub / "results.json").exists(), "already completed")
    meta = read(sub / "cache.json")
    cfg = dict(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        cache_sha256=digest(sub / "cache.json"),
        checkpoint=meta["checkpoint"],
        coefficient=meta["coefficient"],
        seed=2026,
        bootstrap_seed=20261209,
        bootstrap_draws=2000,
        horizon_frames=64,
        alphas=ALPHAS,
        inner_validation="120-139",
        validation="140-169",
        units="cm",
        motion_cm=2,
        features=["pooled", "grid"],
        solver="standardized ridge",
        criterion="equal mean of three object errors",
    )
    run = wandb.init(
        entity="cv-final-project",
        project="libero-forecasting",
        name=f"probe-ridge-moderate-{arm}-seed2026-{cfg['git'][:7]}",
        config=cfg,
    )
    data = load(root, arm)
    train = [r for r in data if r["scene"][0] < 140]
    val = [r for r in data if r["scene"][0] >= 140]
    source = slice(None, -4)
    target = slice(4, None)
    y = cat(val, "state", target)[:, 1]
    now = cat(val, "state", source)[:, 1]
    start = cat(val, "state", source)[:, 0]
    future = cat(train, "state", target)[:, 1]
    t = cat(val, "t", source)
    clock = cat(train, "t", source)
    scene = cat(val, "scene", source)
    eid = cat(val, "eid", source)
    require((len(future), len(y)) == (16090, 3471), "pair support")
    bias = future.mean(0)
    lookup = {k: future[clock == k].mean(0) for k in np.unique(clock)}
    preds = dict(
        control=dict(
            truth=y,
            current_truth=now,
            velocity=now + (now - start) * (64 / 15),
            bias=np.tile(bias, (len(y), 1)),
            time=np.stack([lookup.get(k, bias) for k in t]),
        )
    )
    models = root / "one" / "decoders"
    models.mkdir(exist_ok=True)
    if arm == "hundred":
        prior = read(root / "one" / "cache.json")
        require(
            all(
                v["base"] == prior["hashes"][e]["base"]
                for e, v in meta["hashes"].items()
            ),
            "base cache changed",
        )
    tuning = {}
    for k in cfg["features"]:
        weights = {}
        for name, cut, labels in (
            ("current", slice(None), cat(train, "state")[:, 1]),
            ("direct", source, future),
        ):
            path = models / f"{k}-{name}.npz"
            if arm == "one":
                weights[name], tuning[path.stem] = fit(
                    cat(train, k, cut), labels, cat(train, "scene", cut), path
                )
            else:
                tuning[path.stem] = read(root / "one" / "results.json")["tuning"][
                    path.stem
                ]
                weights[name] = checked(path, tuning[path.stem]["sha256"])
        x = cat(val, k, source)
        decode = weights["current"]
        copied = predict(decode, x)
        preds[k] = dict(
            current=copied,
            copy=copied,
            forecast=predict(decode, cat(val, k + "_forecast")),
            oracle=predict(decode, cat(val, k, target)),
            direct=predict(weights["direct"], x),
        )
    metrics = {}
    with (sub / "predictions.csv").open("w") as f:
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
        for k, methods in preds.items():
            for name, z in methods.items():
                require(z.shape == y.shape and np.isfinite(z).all(), name)
                writer.writerows(
                    (e, s, i, i + 64, k, name, *v)
                    for e, s, i, v in zip(eid, scene, t, z)
                )
                if name == "truth":
                    continue
                key = k + "/" + name
                metrics[key] = score(now if name == "current" else y, z, now)
                if name == "current":
                    metrics[key] = {
                        a: b for a, b in metrics[key].items() if "_" not in a
                    }
                run.log({key + "/" + a: b for a, b in metrics[key].items()})
    contrasts = {
        k + "/" + name: bootstrap(y, preds[k]["forecast"], preds[k][name], scene)
        for k in cfg["features"]
        for name in ("copy", "direct")
    }
    run.summary["tuning"] = json.loads(json.dumps(tuning))
    run.summary["paired_cm"] = contrasts
    result = dict(
        config=cfg,
        tuning=tuning,
        metrics=metrics,
        contrasts=contrasts,
        wandb=run.url,
        predictions_sha256=digest(sub / "predictions.csv"),
    )
    run.finish()
    (sub / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(run.url, contrasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=["one", "hundred"])
    main(**vars(p.parse_args()))
