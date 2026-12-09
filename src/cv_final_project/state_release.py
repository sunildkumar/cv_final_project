"""Seal physical-state comparisons. Scoring requires a separately approved seal digest."""

import argparse, csv, json, subprocess
from pathlib import Path
import numpy as np
import torch

from .state_cache import (
    MANIFEST,
    TokenHead,
    compact,
    state,
    checked,
    digest,
    inventory,
    read,
    require,
)
from .state_probes import COORDS, predict, errors, score, bootstrap


def revision():
    require(
        not subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"]
        ).strip(),
        "dirty tracked source",
    )
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def controls(root, manifest, hashes):
    clocks = {}
    for r in inventory(manifest):
        if r["split"] != "train":
            continue
        e = r["episode_id"]
        with checked(root / "base" / (e + ".npz"), hashes[e]["base"]) as z:
            for i, y in enumerate(z["state"][4:, 1]):
                clocks.setdefault(15 + 16 * i, []).append(y)
    require(sum(map(len, clocks.values())) == 16090, "training support")
    return dict(
        bias=np.mean([y for group in clocks.values() for y in group], axis=0).tolist(),
        time={str(t): np.mean(group, axis=0).tolist() for t, group in clocks.items()},
    )


from .state_hidden import features
from .state_compare import contrasts as hidden_contrasts


def seal(root, output):
    require(not output.exists(), "existing release")
    files = {}
    source = read(root / "one" / "cache.json")
    manifest = Path(source["manifest"])
    require(digest(manifest) == MANIFEST, "manifest")
    for arm in ("one", "hundred"):
        sub = root / arm
        meta = read(sub / "cache.json")
        upstream = Path(meta["fit"])
        files[str(upstream / "best.pt")] = meta["checkpoint"]
        require(
            read(upstream / "selection.json")["checkpoint"] == meta["checkpoint"],
            "checkpoint",
        )
        files[str(upstream / "selection.json")] = digest(upstream / "selection.json")
        files[str(sub / "cache.json")] = digest(sub / "cache.json")
        for report, folder, csvname in (
            ("results.json", root / "one" / "decoders", "predictions.csv"),
            ("refit.json", sub / "refit-models", "refit.csv"),
        ):
            result = read(sub / report)
            require(
                result["config"]["cache_sha256"] == digest(sub / "cache.json"),
                "fit cache",
            )
            files[str(sub / report)] = digest(sub / report)
            files[str(sub / csvname)] = result["predictions_sha256"]
            for name, info in result["tuning"].items():
                path = str(folder / (name + ".npz"))
                require(files.get(path, info["sha256"]) == info["sha256"], path)
                files[path] = info["sha256"]
    for arm in ("zero", "one", "hundred"):
        sub = root / arm
        meta = read(sub / "hidden-cache.json")
        upstream = Path(meta["fit"])
        checkpoint = str(upstream / "best.pt")
        require(
            files.get(checkpoint, meta["checkpoint"])
            == meta["checkpoint"]
            == read(upstream / "selection.json")["checkpoint"],
            "hidden checkpoint",
        )
        files[checkpoint] = meta["checkpoint"]
        files[str(upstream / "selection.json")] = digest(upstream / "selection.json")
        result = read(sub / "hidden.json")
        files[str(sub / "hidden-cache.json")] = result["config"]["hidden_sha256"]
        files[str(sub / "hidden.json")] = digest(sub / "hidden.json")
        files[str(sub / "hidden.csv")] = result["predictions_sha256"]
        for name, info in result["tuning"].items():
            files[str(sub / "hidden-models" / (name + ".npz"))] = info["sha256"]
    for path, sha in files.items():
        require(digest(Path(path)) == sha, path)
    plan = dict(
        git=revision(),
        manifest=str(manifest),
        manifest_sha256=MANIFEST,
        root=str(root),
        files=files,
        controls=controls(root, manifest, source["hashes"]),
        seed=2026,
        horizon_frames=64,
        test_scenes=[170, 199],
        motion_cm=2,
        features=["pooled", "grid"],
        arms=["zero", "one", "hundred"],
        hidden_methods=["hidden", "current_hidden"],
        methods=["current", "copy", "direct", "oracle", "forecast", "refit", "concat"],
        bootstrap=dict(unit="scene", draws=2000, seed=20261209),
        metric="mean Euclidean cm per object, equal object mean",
    )
    output.write_text(
        json.dumps(plan, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    print(output, digest(output))


def verify(path, approved):
    require(digest(path) == approved, "explicit released digest mismatch")
    plan = read(path)
    require(plan["git"] == revision(), "use exact sealed checkout")
    require(
        digest(Path(plan["manifest"])) == plan["manifest_sha256"] == MANIFEST,
        "manifest",
    )
    for filename, sha in plan["files"].items():
        require(digest(Path(filename)) == sha, filename)
    return plan


def baseline(control, t, now, start):
    bias = np.asarray(control["bias"])
    return dict(
        current_truth=now,
        velocity=now + (now - start) * (64 / 15),
        bias=np.tile(bias, (len(t), 1)),
        time=np.stack([control["time"].get(str(i), bias) for i in t]),
    )


def decode(models, current, actual, forecast):
    copied = predict(models["current"], current)
    return dict(
        current=copied,
        copy=copied,
        direct=predict(models["direct"], current),
        oracle=predict(models["current"], actual),
        forecast=predict(models["current"], forecast),
        refit=predict(models["refit"], forecast),
        concat=predict(models["concat"], np.column_stack([current, forecast])),
    )


@torch.inference_mode()
def evaluate(plan_path, approved, videos, out):
    plan = verify(plan_path, approved)
    require(not out.exists(), "existing evaluation")
    root = Path(plan["root"])
    manifest = Path(plan["manifest"])
    models = {}
    decoders = {}
    for arm in plan["arms"]:
        checkpoint = Path(read(root / arm / "hidden-cache.json")["fit"]) / "best.pt"
        model = TokenHead(auxiliary=arm != "zero")
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        models[arm] = model.cuda().eval()
        for k in plan["features"]:
            maps = {}
            for name in plan["hidden_methods"]:
                path = root / arm / "hidden-models" / f"{k}-{name}.npz"
                with checked(path, plan["files"][str(path)]) as z:
                    maps[name] = dict(z)
            decoders[arm, k] = maps
            if arm == "zero":
                continue
            for name in ("current", "direct", "refit", "concat"):
                folder = (
                    root / "one" / "decoders"
                    if name in ("current", "direct")
                    else root / arm / "refit-models"
                )
                path = folder / f"{k}-{name}.npz"
                with checked(path, plan["files"][str(path)]) as z:
                    maps[name] = dict(z)
            decoders[arm, k] = maps
    rows = [
        r
        for r in map(json.loads, manifest.read_text().splitlines())
        if r["split"] == "test"
    ]
    require(
        len(rows) == len({r["episode_id"] for r in rows}) == 150
        and sorted(r["scene_id"] for r in rows) == sorted(list(range(170, 200)) * 5),
        "sealed membership",
    )
    pieces = []
    for r in rows:
        e = r["episode_id"]
        d = videos / e.split("/", 1)[1]
        require(
            digest(d / "receipt.json") == r["receipt_sha256"]
            and r["fps"] == 20
            and r["grid"] == [8, 16, 16],
            "receipt",
        )
        receipt = read(d / "receipt.json")
        require(receipt["episode_id"] == e and receipt["frames"] == r["frames"], e)
        with checked(d / "observables.npz", receipt["observables_sha256"]) as z:
            states = state(z, r["frames"])
        x = (
            torch.from_numpy(checked(manifest.parent / r["path"], r["sha256"]))
            .cuda()
            .float()
        )
        require(len(x) == len(states) and len(x) > 4, e)
        real = compact(x)
        now = states[:-4, 1]
        y = states[4:, 1]
        t = 15 + 16 * np.arange(len(y))
        pred = {
            "control/" + k: v
            for k, v in baseline(plan["controls"], t, now, states[:-4, 0]).items()
        }
        for arm, model in models.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pairs = [features(model, b) for b in x[:-4].split(8)]
            hidden = compact(torch.cat([z.float() for z, p in pairs]))
            if arm != "zero":
                future = compact(torch.cat([p.float() for z, p in pairs]))
            for k in plan["features"]:
                maps = decoders[arm, k]
                values = dict(
                    hidden=predict(maps["hidden"], hidden[k]),
                    current_hidden=predict(
                        maps["current_hidden"],
                        np.column_stack([real[k][:-4], hidden[k]]),
                    ),
                )
                if arm != "zero":
                    values.update(decode(maps, real[k][:-4], real[k][4:], future[k]))
                require(
                    set(values)
                    == set(
                        plan["hidden_methods"]
                        + ([] if arm == "zero" else plan["methods"])
                    ),
                    "method set",
                )
                for name, v in values.items():
                    pred[arm + "/" + k + "/" + name] = v
        require(
            all(v.shape == y.shape and np.isfinite(v).all() for v in pred.values()),
            "prediction",
        )
        pieces.append((e, r["scene_id"], t, y, pred))
    y = np.concatenate([p[3] for p in pieces])
    scene = np.concatenate([np.full(len(t), s) for _, s, t, _, _ in pieces])
    values = {k: np.concatenate([p[4][k] for p in pieces]) for k in pieces[0][4]}
    now = values["control/current_truth"]
    metrics = {}
    contrasts = hidden_contrasts(y, scene, values)
    for k, z in values.items():
        present = k.endswith("/current")
        result = score(now if present else y, z, now)
        metrics[k] = {a: b for a, b in result.items() if not present or "_" not in a}
        if k.split("/")[-1] in ("forecast", "refit", "concat"):
            for ref in ("direct", "copy" if k.endswith("/forecast") else "forecast"):
                contrasts[k + "/" + ref] = bootstrap(
                    y, z, values[k.rsplit("/", 1)[0] + "/" + ref], scene
                )
    out.mkdir(parents=True)
    with (out / "predictions.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "episode_id",
                "scene_id",
                "cutoff_frame",
                "target_frame",
                "method",
                *COORDS,
            ]
        )
        for e, s, t, y0, pred in pieces:
            for name, z in dict(truth=y0, **pred).items():
                w.writerows((e, s, i, i + 64, name, *v) for i, v in zip(t, z))
    report = dict(
        seal=approved,
        episodes=len(rows),
        pairs=len(y),
        metrics=metrics,
        contrasts=contrasts,
        predictions_sha256=digest(out / "predictions.csv"),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(out, digest(out / "report.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("seal")
    s.add_argument("root", type=Path)
    s.add_argument("output", type=Path)
    e = sub.add_parser("score")
    e.add_argument("plan", type=Path)
    e.add_argument("approved")
    e.add_argument("videos", type=Path)
    e.add_argument("out", type=Path)
    a = p.parse_args()
    if a.mode == "seal":
        seal(a.root.resolve(), a.output)
    else:
        evaluate(a.plan, a.approved, a.videos, a.out)
