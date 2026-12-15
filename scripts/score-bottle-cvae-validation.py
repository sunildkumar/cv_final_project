"""Replay the original combined oracle on the archived 140-scene validation inputs."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from cv_final_project.bottle_dynamics import FAMILIES, Windows, _batches
from cv_final_project.bottle_finetune import _logits
from cv_final_project.bottle_oracle import scores
from cv_final_project.bottle_scale_cvae import common_noise, load_selection, prior_batch
from cv_final_project.bottle_scale_cvae_score import logit_of_mean_probability
from cv_final_project.bottle_scale_data import load_index, verified_json
from cv_final_project.bottle_scale_fit import original_pools
from cv_final_project.bottle_scale_score import _calibration, _load_linear_artifact
from cv_final_project.video.bottle_oracle_cache import LEADS, _sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "baseline", "selection"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha", required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cpu = torch.device("cpu")
    torch.set_num_threads(2)
    started = monotonic()
    cache = load_index(args.index, "development", args.index_sha)
    baseline = verified_json(args.baseline, args.baseline_sha)
    if baseline["development_index_sha256"] != args.index_sha or baseline["train_scenes"] != 140:
        raise ValueError("deterministic selection does not match the original development cache")
    model, fit = load_selection(args.selection, args.selection_sha, args.index_sha, 140, cpu)
    if (fit["diagnostic_oracle_sha256"] != baseline["oracle"]["sha256"]
            or Path(baseline["oracle"]["path"]).parent.resolve() != args.oracle.resolve()):
        raise ValueError("archived oracle differs from the sealed readout")
    native = cache.anchors()
    archived, drift = original_pools(native, args.oracle)
    mask = native.mask("validation")
    current, actual = archived.current[mask], archived.future[mask]
    episodes, labels = archived.episode_ids[mask], archived.labels[mask]
    windows = [w for w, keep in zip(archived.windows, np.repeat(mask, len(LEADS)), strict=True) if keep]

    probe = baseline["linear"]
    probe_directory = Path(probe["path"])
    probe_selection = verified_json(probe_directory / "selection.json", probe["sha256"])
    forecast_path = probe_directory / "development-forecasts.npz"
    if _sha256(forecast_path) != probe_selection["development_forecasts_sha256"]:
        raise ValueError("archived deterministic BF16 forecasts differ from the probe seal")
    with np.load(forecast_path, allow_pickle=False) as saved:
        lookup = {episode: i for i, episode in enumerate(saved["episode_ids"])}
        if set(lookup) != set(archived.episode_ids):
            raise ValueError("archived deterministic membership differs")
        order = [lookup[episode] for episode in episodes]
        deterministic = saved["forecasts"][FAMILIES.index("transformer"), order]
    if deterministic.shape != current.shape or not np.isfinite(deterministic).all():
        raise ValueError("archived deterministic forecasts are invalid")
    frozen = _load_linear_artifact(baseline["oracle"])
    oracle = [frozen["oracle", lead] for lead in LEADS]
    generator = common_noise()
    mean_logits = np.empty(current.shape[:2])
    sample_logits = np.empty_like(mean_logits)
    packed = current.reshape(-1, current.shape[-1])
    start = 0
    with torch.inference_mode():
        for tokens, _, _ in _batches(Windows(windows, tokens=True), cpu, 2):
            stop = start + len(tokens)
            exact_current = torch.from_numpy(packed[start:stop])
            draw_tensor, _, _ = prior_batch(model, tokens, exact_current, cpu, generator)
            draws = draw_tensor.numpy().astype(np.float64)
            for j, (_, state) in enumerate(oracle):
                batch_rows = np.flatnonzero(np.arange(start, stop) % len(LEADS) == j)
                absolute = start + batch_rows
                first = packed[absolute].astype(np.float64)
                samples = draws[batch_rows]
                context = np.broadcast_to(first[:, None], samples.shape)
                sample_features = np.concatenate((context, samples), axis=-1)
                draw_logits = _logits(sample_features.reshape(-1, sample_features.shape[-1]), state)
                draw_logits = draw_logits.reshape(samples.shape[:2])
                sample_logits[absolute // len(LEADS), j] = logit_of_mean_probability(draw_logits)
                mean_features = np.concatenate((first, samples.mean(axis=1)), axis=-1)
                point_logits = _logits(mean_features, state)
                np.testing.assert_allclose(point_logits, draw_logits.mean(axis=-1), rtol=1e-12, atol=1e-12)
                mean_logits[absolute // len(LEADS), j] = point_logits
            start = stop
    if start != len(packed):
        raise ValueError("incomplete validation forecast")
    rows, by_arm, thresholds = [], {}, []
    for j, (lead, (selection, state)) in enumerate(zip(LEADS, oracle, strict=True)):
        cut = selection["threshold_logit"]
        thresholds.append(cut)
        methods = {
            "actual": _logits(np.concatenate((current[:, j], actual[:, j]), axis=1).astype(np.float64), state),
            "identity": _logits(np.tile(current[:, j], (1, 2)).astype(np.float64), state),
            "transformer": _logits(np.concatenate((current[:, j], deterministic[:, j]), axis=1).astype(np.float64), state),
            "cvae-mean-feature": mean_logits[:, j],
            "cvae-mean-probability": sample_logits[:, j],
        }
        if scores(labels, methods["actual"], cut) != selection["validation"]:
            raise ValueError(f"archived actual-future classification did not exactly replay at lead {lead}")
        for arm, logits in methods.items():
            calibrated = _calibration(labels, logits)
            rows.append({"arm": arm, "lead_frames": lead, "threshold_logit": cut,
                         **scores(labels, logits, cut),
                         **{key: calibrated[key] for key in ("brier", "log_loss")}})
            by_arm.setdefault(arm, []).append(logits)
    args.output.mkdir(parents=True, exist_ok=False)
    predictions = args.output / "predictions.npz"
    np.savez_compressed(predictions, episode_ids=episodes, groups=archived.groups[mask], labels=labels,
                        leads=LEADS, arm_names=list(by_arm), logits=np.asarray(list(by_arm.values())),
                        thresholds=thresholds)
    write_json(args.output / "results.json", {
        "device": "CPU, float32 CVAE, archived CUDA BF16 Transformer forecasts, float64 oracle",
        "counts": archived.summary()["validation"], "development_index_sha256": args.index_sha,
        "deterministic_selection_sha256": args.baseline_sha, "cvae_selection_sha256": args.selection_sha,
        "oracle_selection_sha256": baseline["oracle"]["sha256"], "prior_draws": fit["prior_draws"],
        "evaluation_seed": fit["evaluation_seed"], "native_pool_drift": drift,
        "elapsed_seconds": monotonic() - started, "predictions_sha256": _sha256(predictions), "scores": rows,
    })
    for lead in LEADS:
        print(lead, [(r["arm"], r["balanced_accuracy"], r["average_precision"])
                     for r in rows if r["lead_frames"] == lead], flush=True)


if __name__ == "__main__":
    main()
