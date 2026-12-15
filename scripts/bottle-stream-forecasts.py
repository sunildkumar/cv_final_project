"""Two-second forecast and downstream pilot with the fixed development cohort."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
import wandb

from cv_final_project.bottle_stream_direct import fit_direct
from cv_final_project.bottle_stream_fit import _fit_arm, _matched_rows, _normalization, _standardize
from cv_final_project.bottle_stream_forecast_fit import fit_predictor
from cv_final_project.bottle_stream_predictors import make_predictor
from cv_final_project.bottle_stream_transfer import evaluate, load_oracle

FILES = {
    "labels.npz": "ddc860d77396267e76f31ee5fb1efac71f8a89a78974e96b9b64722362d36844",
    "D7.pt": "ea0ddf75f9dce42d98928e243ddf7285f0dbdfaddbe101149b149a6e9fc6cb66",
    "fit-validation-predictions.npz": "ce7e10c6e342ad93547a1da0274f8ae4b82623439e5aa955ab44697db07834ad",
}
INDEX = "7b95873b46fc4aa5c6acbe10a086537087fad8dd8f193c066d7b088229fae49f"


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected digest for {path}")


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def compare(reference, path):
    with np.load(path) as v:
        for key in ("row", "scene", "target"):
            np.testing.assert_array_equal(reference[key], v[key])
        scenes, ids = np.unique(v["scene"], return_inverse=True)
        draws = np.random.default_rng(2026).integers(len(scenes), size=(2000, len(scenes)))
        predictions = {k: reference[k + "_prediction"] for k in ("D4", "D6", "D7")}
        predictions.update({k: v[k] for k in ("fresh", "frozen") if k in v})
        scores = {}
        for name, pred in predictions.items():
            cm = np.zeros((len(scenes), 3, 3), dtype=int)
            np.add.at(cm, (ids, v["target"], pred), 1)
            mats = np.concatenate([cm.sum(0, keepdims=True), cm[draws].sum(1)])
            denom = mats.sum(1) + mats.sum(2)
            scores[name] = (2 * mats.diagonal(axis1=1, axis2=2) / np.maximum(1, denom)).mean(1)
        result = {}
        for arm in ("fresh", "frozen"):
            if arm in scores:
                delta = scores[arm] - scores["D4"]
                result[arm] = dict(macro_f1=float(scores[arm][0]), delta=float(delta[0]),
                                   bounds=np.percentile(delta[1:], [2.5, 97.5]).tolist(),
                                   fraction=float(delta[0] / (scores["D7"][0] - scores["D4"][0])))
        return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=["mlp", "transformer", "cvae", "guided", "grid", "current", "direct"])
    cli.add_argument("--seed", type=int, default=2026)
    for key in ("pilot", "pooled", "output"):
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True)
    for file, digest in FILES.items():
        verify(a.pilot / file, digest)
    verify(a.pooled / "index.json", INDEX)
    meta = json.loads((a.pooled / "index.json").read_text())

    def features(name):
        r = meta["representations"][name]
        path = a.pooled / r["path"]
        verify(path, r["sha256"])
        return np.load(path, mmap_mode="r")

    global_features = features("global")
    with np.load(a.pilot / "labels.npz") as f:
        arrays = dict(f)
    with np.load(a.pilot / "fit-validation-predictions.npz") as f:
        reference = dict(f)
    train, val = _matched_rows(global_features, arrays)
    rows = np.concatenate((train, val))
    n = len(train)
    np.testing.assert_array_equal(val, reference["row"])
    if (n, len(val)) != (33043, 1429):
        raise ValueError("unexpected cohort")
    cur, fut = arrays["current"][rows], arrays["future"][rows]
    np.testing.assert_array_equal(fut, cur + 4)
    norm = _normalization(global_features, cur[:n])
    x = _standardize(global_features, cur, *norm)
    regression = a.kind not in ("current", "direct", "grid")
    if regression:
        future = _standardize(global_features, fut, *norm)
        oracle = load_oracle(a.pilot / "D7.pt")
        with torch.no_grad():
            replay = oracle(x[n:], future[n:]).argmax(1).numpy()
        np.testing.assert_array_equal(replay, reference["D7_prediction"])
    grid = None
    if a.kind in ("grid", "transformer", "direct"):
        cells = features("4x4")
        grid_norm = _normalization(cells, cur[:n])
        grid = _standardize(cells, cur, *grid_norm).reshape(len(rows), 16, 1024)
    torch.manual_seed(a.seed)
    model = make_predictor(a.kind) if regression else None
    config = dict(kind=a.kind, git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  pilot=FILES, pooled=INDEX, seed=a.seed, horizon_frames=40, train=n, validation=len(val),
                  epochs=20, lr=0.0003, optimizer="AdamW", weight_decay=0.01, batch_size=256,
                  predictor="end-to-end SpatialTransformer" if a.kind == "direct" else str(model),
                  predictor_selection="minimum validation MSE" if regression else None,
                  classifier="128 GELU dropout 0.1 inverse frequency CE",
                  classifier_selection="maximum validation macro-F1", device="cpu",
                  guided_kl_weight=1., cvae_kl_weight=.01, cvae_samples=16)
    write(out / "config.json", config)
    name = f"forecast-{a.kind}-bottle-h2-seed{a.seed}-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with wandb.init(entity="cv-final-project", project="libero-forecasting", name=name,
                    config=config, dir=str(out), mode="online") as run:
        print(run.url, flush=True)
        if model is None:
            labels = torch.from_numpy(arrays["target"][rows])
            if a.kind == "direct":
                scores, prob = fit_direct(x, grid, labels, n, a.seed, out, run.log)
            else:
                counts = np.bincount(labels[:n].numpy(), minlength=3)
                weights = torch.from_numpy((n / (3 * counts)).astype(np.float32))
                flat, stats, name = x, norm, "current"
                if a.kind == "grid":
                    weights = n / (3 * labels[:n].bincount().float())
                    flat, stats, name = grid.flatten(1), grid_norm, "direct spatial grid"
                with (out / f"{a.kind}.jsonl").open("x") as log:
                    scores, prob = _fit_arm(a.kind, (flat[:n],), (flat[n:],),
                                            (labels[:n], labels[n:]), weights, stats,
                                            out, log, run.log, input_name=name, seed=a.seed)
            np.savez(out / "validation.npz", row=val, scene=arrays["scene"][val],
                     target=labels[n:].numpy(), fresh=prob.argmax(1))
            result = {"fresh": scores}
        else:
            predicted, stats = fit_predictor(model, x, future, grid, n, oracle, out, run.log, seed=a.seed)
            write(out / "forecast.json", stats)
            np.save(out / "predicted.npy", predicted.numpy())
            result = evaluate(x, predicted, arrays, oracle, out, run.log, *norm, seed=a.seed)
            result["forecast"] = stats
        # This diagnostic references the original pilot, always seed 2026.
        result["comparison"] = compare(reference, out / "validation.npz")
        for arm, metric in result["comparison"].items():
            np.testing.assert_allclose(metric["macro_f1"], result[arm]["validation"]["macro_f1"])
        result["url"] = run.url
        write(out / "results.json", result)
        run.summary["comparison"] = result["comparison"]
    print("SUCCESS")


if __name__ == "__main__":
    main()
