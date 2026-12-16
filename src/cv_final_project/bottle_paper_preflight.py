"""Audit named development artifacts for the PAPER-07 candidate checklist."""

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from .bottle_phase_diagnostics import clock_fit, clock_predict
from .bottle_stream import stream_classification_metrics
from .bottle_stream_labels import CLASSES, build_labels

ROOT = Path("/millcreek/home/sunil")
PILOT = Path("cv-bottle-stream-pilot/outputs/pilot")
POOLED = Path("cv-bottle-raw-cache/outputs/v1/pooled")
EVENTS = Path("cv-bottle-raw-events/outputs/events.json")
MATCHED = Path("cv-bottle-matched-transformers/outputs")
AUDIT = Path("cv-bottle-fit-audit/outputs")
PAPER = Path("cv-bottle-paper-analysis.9X5qm7/outputs/analysis-13e020b")
QWEN = Path("cv-bottle-paper-qwen-20261215")
CONTROLS = Path("cv-bottle-paper-controls-results-20261216")
SEEDS = (2026, 2027, 2028)
LABELS_SHA = "ddc860d77396267e76f31ee5fb1efac71f8a89a78974e96b9b64722362d36844"
INDEX_SHA = "7b95873b46fc4aa5c6acbe10a086537087fad8dd8f193c066d7b088229fae49f"
EVENT_SHA = "b1aa132168bea65c94ff803a619035cf4adb5e6d226eb1454abc28d3ae0ab85b"
QWEN_MANIFEST_SHA = "edd14c72abcbd46fb4a2e599834307653f603030de1750e043168f60328ae520"
FIT_SOURCE = "c985a2fdf16d04d9517d74b2c2ad97a330626d1c"
MATCHED_SOURCE = "715ab463a41e5648d3a9053159e1030f4454740c"
WARNING_SOURCE = "13e020b3204748589eafa0bd636516a487bf95ad"
SIZE_CEILING = 16 * 1024 * 1024


@dataclass
class DevelopmentFiles:
    root: Path
    verified: dict = field(default_factory=dict)

    def pin(self, relative, expected=None):
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"expected a relative development evidence name: {relative}")
        path = self.root
        for part in relative.parts:
            path = path / part
            if path.is_symlink():
                raise ValueError(f"symlink in development evidence path: {relative}")
        size = path.stat().st_size
        if not path.is_file() or not 0 < size <= SIZE_CEILING:
            raise ValueError(f"expected a bounded regular evidence file: {relative}")
        with path.open("rb") as stream:
            sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected is not None and sha256 != expected:
            raise ValueError(f"development identity mismatch: {relative}")
        self.verified[str(relative)] = {"sha256": sha256, "bytes": size}
        return path

    def read(self, name, expected=None):
        return json.loads(self.pin(name, expected).read_text())

    def array(self, name, expected=None):
        return np.load(self.pin(name, expected), allow_pickle=False)

    def checkpoint(self, name, epoch=None, seed=None):
        path = self.pin(name)
        info = torch.load(path, map_location="cpu", weights_only=True)
        if epoch is not None and info["epoch"] != epoch:
            raise ValueError(f"checkpoint epoch differs: {name}")
        if seed is not None and info.get("seed", info.get("cfg", {}).get("seed")) != seed:
            raise ValueError(f"checkpoint seed differs: {name}")
        return info


def cohort(files):
    # Verify known bytes before inspecting either metadata register.
    events = files.read(EVENTS, EVENT_SHA)
    index = files.read(POOLED / "index.json", INDEX_SHA)
    labels, counts = build_labels(events, index)
    with files.array(PILOT / "labels.npz", LABELS_SHA) as released:
        if set(labels) != set(released.files):
            raise ValueError("pilot label schema changed")
        for name, values in labels.items():
            np.testing.assert_array_equal(values, released[name], err_msg=name)
    eligible = (labels["target"] >= 0) & (labels["future"] >= 0)
    train = eligible & labels["train"]
    valid = eligible & ~labels["train"]
    stream = ~labels["train"]
    row = np.flatnonzero(valid)
    meta = {"row": row, **{key: labels[key][row] for key in ("scene", "target", "episode", "end")}}
    for mask, windows, scenes, expected in (
        (train, 33043, 700, [19985, 8766, 4292]), (valid, 1429, 30, [849, 352, 228]),
    ):
        if int(mask.sum()) != windows or len(np.unique(labels["scene"][mask])) != scenes:
            raise ValueError("unexpected development membership")
        np.testing.assert_array_equal(np.bincount(labels["target"][mask]), expected)
    np.testing.assert_array_equal(labels["future"][eligible], labels["current"][eligible] + 4)
    if counts["scene_counts"] != {"train": 700, "validation": 30} or stream.sum() != 1449:
        raise ValueError("development scene or streaming grid differs")
    development = dict(
        metadata_representation_digests=index["representations"],
        train_class_counts=np.bincount(labels["target"][train]).tolist(),
        validation_class_counts=np.bincount(meta["target"]).tolist(),
        train_scenes=np.unique(labels["scene"][train]).tolist(),
        validation_scenes=np.unique(meta["scene"]).tolist(),
        train_matched=int(train.sum()), validation_matched=len(row), validation_stream=int(stream.sum()),
        validation_attempts=len(np.unique(meta["episode"])),
        validation_coverage=counts["coverage_by_split"]["validation"])
    return labels, train, valid, stream, meta, index, development


def match_archive(archive, meta, target_key="target"):
    for actual, expected in (("row", "row"), ("scene", "scene"), (target_key, "target")):
        np.testing.assert_array_equal(archive[actual], meta[expected], err_msg=actual)


def verify_f1(values, target, reference):
    if values.ndim == 2:
        if values.shape != (len(target), 3) or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("invalid three-class probabilities")
        np.testing.assert_allclose(values.sum(1), 1, atol=2e-6)
        values = values.argmax(1)
    if values.shape != target.shape or not np.isin(values, (0, 1, 2)).all():
        raise ValueError("invalid archived decisions")
    metric = stream_classification_metrics(target, values)["macro_f1"]
    np.testing.assert_allclose(metric, reference, rtol=0, atol=1e-12)
    return metric


def matched_pair(files, meta):
    output = {}
    for kind in ("direct", "transformer"):
        output[kind] = {}
        for seed in SEEDS:
            folder = MATCHED / f"{kind}-{seed}"
            config = files.read(folder / "config.json")
            expected = dict(git=MATCHED_SOURCE, seed=seed, kind=kind, pooled=INDEX_SHA,
                            train=33043, validation=1429, horizon_frames=40)
            if any(config[key] != value for key, value in expected.items()):
                raise ValueError(f"matched spatial run provenance differs: {folder}")
            results = files.read(folder / "results.json")
            fresh = results["fresh"]
            expected_name = "direct.pt" if kind == "direct" else "transfer_fresh.pt"
            if fresh["checkpoint"] != expected_name:
                raise ValueError(f"unexpected selected head name: {folder}")
            model = files.checkpoint(folder / expected_name, fresh["best_epoch"],
                                     seed if kind == "direct" else None)
            with files.array(folder / "validation.npz") as archive:
                match_archive(archive, meta)
                metric = verify_f1(archive["fresh"], meta["target"], fresh["validation"]["macro_f1"])
            checkpoint = dict(head_epoch=fresh["best_epoch"], head_fields=sorted(model),
                              macro_f1=metric)
            if kind == "transformer":
                forecast = results["forecast"]
                if forecast["checkpoint"] != "checkpoint.pt":
                    raise ValueError("unexpected spatial predictor checkpoint name")
                model = files.checkpoint(folder / "checkpoint.pt", forecast["best_epoch"])
                checkpoint.update(mse_epoch=forecast["best_epoch"], predictor_fields=sorted(model),
                                  validation_mse=forecast["validation_mse"])
            output[kind][str(seed)] = checkpoint
    return output


def standard_pair(files, meta, labels, train, valid, stream):
    run = files.read(PAPER / "run.json")
    if (run["source"] != WARNING_SOURCE or run["hashes"]["labels"] != LABELS_SHA
            or run["hashes"]["events"] != EVENT_SHA or run["hashes"]["pooled"] != INDEX_SHA):
        raise ValueError("warning replay has incompatible provenance")
    fit = clock_fit(labels["end"][train], labels["target"][train])
    replay, clock, _ = clock_predict(fit, labels["end"][stream])
    result = dict(clock_fit=[arr.tolist() for arr in fit], current={}, forecast={}, oracle={})
    with files.array(PAPER / "rows.npz") as archive:
        for name in ("row", "scene", "target", "episode", "end"):
            np.testing.assert_array_equal(archive[name][archive["matched"]], meta[name])
        np.testing.assert_array_equal(archive["row"], np.flatnonzero(stream))
        np.testing.assert_array_equal(archive["matched"], valid[stream])
        np.testing.assert_allclose(archive["clock_probabilities"], replay, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(archive["clock_decisions"], clock)
        for name, method in (("current", "current"), ("forecast", "mlp")):
            folder = AUDIT / f"{method}-build"
            config = files.read(folder / "config.json")
            expected = dict(git=FIT_SOURCE, method=method, labels=LABELS_SHA, pooled=INDEX_SHA, horizon=40)
            if any(config[key] != value for key, value in expected.items()):
                raise ValueError(f"standard checkpoint config differs: {folder}")
            norm = files.checkpoint(folder / "norm.pt")
            if (any(key not in norm or not isinstance(norm[key], torch.Tensor)
                    or norm[key].dtype != torch.float32 or norm[key].shape != (1024,)
                    or not torch.isfinite(norm[key]).all() for key in ("mean", "scale"))
                    or torch.any(norm["scale"] <= 0)):
                raise ValueError(f"invalid standard normalizer: {folder}")
            for i, seed in enumerate(SEEDS):
                tag = f"s{seed}"
                recorded = files.read(folder / f"{tag}.json")
                standard = recorded["standard"]
                model = files.checkpoint(folder / f"{tag}-standard.pt", standard["fit"]["epoch"], seed)
                with files.array(folder / f"{tag}.npz") as original:
                    match_archive(original, meta, target_key="y")
                    np.testing.assert_allclose(original["standard"],
                        archive[f"{name}_probabilities"][i, archive["matched"]], rtol=1e-5, atol=1e-6)
                    f1 = verify_f1(original["standard"], meta["target"], standard["validation"]["macro_f1"])
                result[name][str(seed)] = dict(epoch=model["epoch"], macro_f1=f1)
                if method == "mlp":
                    pred = files.checkpoint(folder / f"{tag}-pred.pt", recorded["predictor"]["epoch"], seed)
                    true = files.checkpoint(folder / f"{tag}-teacher.pt", recorded["teacher"]["epoch"], seed)
                    f1 = verify_f1(archive["actual_probabilities"][i], meta["target"],
                                   recorded["oracle"]["macro_f1"])
                    result["forecast"][str(seed)]["predictor_epoch"] = pred["epoch"]
                    result["oracle"][str(seed)] = dict(epoch=true["epoch"], macro_f1=f1)
    results = files.read(PAPER / "warnings.json")
    result["candidate_primary_warning_thresholds"] = {
        name: results["arms"][name]["operating_points"]["0.1"]["threshold"]
        for name in ("current", "forecast", "clock")}
    if result["candidate_primary_warning_thresholds"] != {"current": .75, "forecast": .77, "clock": 2.}:
        raise ValueError("candidate warning thresholds differ from the documented development selection")
    return result


def optional_evidence(files, meta, index):
    qwen = files.read(QWEN / "inputs/validation.json", QWEN_MANIFEST_SHA)
    if len(qwen["rows"]) != len(meta["row"]):
        raise ValueError("Qwen development manifest count differs")
    qwen_rows = qwen["rows"]
    # RGB paths in that manifest are intentionally never followed.
    for position, row in enumerate(qwen_rows):
        cached = index["episodes"][meta["episode"][position]]
        expected_key = (cached["episode_id"], int(meta["end"][position]))
        if ((row["episode"], row["end"]) != expected_key
                or row["pilot_row"] != int(meta["row"][position])
                or row["start"] != expected_key[1] - 15
                or row["scene"] != int(meta["scene"][position])
                or row["truth"] != CLASSES[meta["target"][position]]
                or row["video_sha256"] != cached["video_sha256"]):
            raise ValueError("Qwen development key differs from the matched cohort")
    real_clip = {}
    for kind in ("current", "direct"):
        real_clip[kind] = {}
        for seed in SEEDS:
            folder = CONTROLS / f"clip-{kind}-{seed}"
            config = files.read(folder / "config.json")
            with files.array(folder / "validation.npz") as archive:
                match_archive(archive, meta)
            real_clip[kind][str(seed)] = {
                "config_source": config["git"], "membership_verified": True}
    return dict(qwen_development_manifest_windows=len(qwen_rows),
                latest_frame_real_clip_comparators=real_clip)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="new JSON result path")
    args = cli.parse_args()
    torch.set_num_threads(2)
    files = DevelopmentFiles(ROOT)
    labels, train, valid, stream, meta, index, development = cohort(files)
    report = dict(
        status="development_evidence_verified_release_withheld",
        scope="named development metadata, checkpoints and archived predictions only",
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        torch=str(torch.__version__), numpy=np.__version__,
        training_lock_sha256=hashlib.sha256(Path("training/uv.lock").read_bytes()).hexdigest(),
        development=development, matched_spatial=matched_pair(files, meta),
        standard=standard_pair(files, meta, labels, train, valid, stream),
        dependency_evidence=optional_evidence(files, meta, index), files=files.verified)
    with args.output.open("x") as dest:
        json.dump(report, dest, indent=2, allow_nan=False)
        dest.write("\n")


if __name__ == "__main__":
    main()
