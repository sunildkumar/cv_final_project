"""Score frozen bottle checkpoints with no fitting or threshold selection."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch import nn

from . import bottle_stream_fit as stream
from .bottle_horizons import annotate_rows
from .bottle_oracle_diagnostics import load_checkpoint
from .bottle_paper_metrics import SceneSummary, first_alerts, landmark_table, measure
from .bottle_paper_preflight import AUDIT, CONTROLS, MATCHED, ROOT, SEEDS, DevelopmentFiles
from .bottle_paper_receipt import write_once, read_receipt
from .bottle_paper_spatial_replay import PREFLIGHT, PREFLIGHT_SHA, selected_models
from .bottle_phase_diagnostics import clock_predict
from .bottle_stream_direct import _DirectClassifier
from .bottle_stream_labels import build_labels, _episode_map, _first_terminal
from .stream_tune import predict

CLASSES = ("continue", "fail", "complete")
NORMALIZERS = PREFLIGHT.parent / "spatial-restore/train-normalizers.npz"
FINAL = PREFLIGHT.parent / "final-validation-receipts.json"
NORMALIZERS_SHA = "d95efeb748e2159891811bfe0b4cd3e8baa4754a830f88c3cb87a7d22048de74"
FINAL_SHA = "fc448bdf1064b1b58c6f6e781b7931d7ea276317c91ac8c55de026189b9e42a3"
THRESHOLDS = {0: (.94, .91, 2.), 5: (.84, .82, 2.), 10: (.75, .77, 2.), 20: (.67, .71, 2.)}
CONTROL_NAMES = ("clip-current", "latest-current", "clip-direct", "latest-direct",
                 "direct-budget", "forecast-budget")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def evidence():
    files = DevelopmentFiles(ROOT)
    prior = files.read(PREFLIGHT.relative_to(ROOT), PREFLIGHT_SHA)
    controls = files.read(FINAL.relative_to(ROOT), FINAL_SHA)
    for relative, entry in {**prior["files"], **controls["files"]}.items():
        files.pin(Path(relative), entry["sha256"])
    files.pin(NORMALIZERS.relative_to(ROOT), NORMALIZERS_SHA)
    return files, prior, controls


def confusion_draws(draws, y, prediction, scene):
    if not np.isin(y, range(3)).all() or not np.isin(prediction, range(4)).all():
        raise ValueError("invalid truth or prediction (3 is reserved for invalid replies)")
    group = np.searchsorted(draws.scenes, scene)
    counts = np.zeros((len(draws.scenes), 3, 4), dtype=np.int64)
    np.add.at(counts, (group, y, prediction), 1)
    matrices = (draws.weights @ counts.reshape(len(counts), 12)).reshape(-1, 3, 4)
    tp = np.diagonal(matrices[:, :, :3], axis1=1, axis2=2)
    assigned = matrices.sum(1)[:, :3]
    actual = matrices.sum(2)
    precision = np.divide(tp, assigned, out=np.zeros_like(tp, dtype=float), where=assigned > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp, dtype=float), where=actual > 0)
    f1 = np.divide(2 * tp, actual + assigned, out=np.zeros_like(tp, dtype=float), where=actual + assigned > 0)
    return matrices, np.column_stack((f1.mean(1), f1, precision, recall))


def score_arms(draws, y, scene, arms):
    summaries, samples = {}, {}
    for arm, predictions in arms.items():
        matrices, metrics = zip(*(confusion_draws(draws, y, p, scene) for p in predictions))
        values = np.stack(metrics)
        mean = values.mean(0)
        samples[arm] = mean[:, 0]
        summaries[arm] = dict(
            macro_f1=measure(mean[:, 0]), class_f1=[measure(x) for x in mean[:, 1:4].T],
            precision=[measure(x) for x in mean[:, 4:7].T],
            recall=[measure(x) for x in mean[:, 7:10].T],
            seed_macro_f1=values[:, 0, 0].tolist(),
            seed_sample_sd=float(values[:, 0, 0].std(ddof=1)) if len(values) > 1 else None,
            confusion=[m[0].astype(int).tolist() for m in matrices])
    contrasts = {}
    for first, second in (("spatial_forecast", "spatial_direct"), ("oracle", "current"),
                          ("forecast", "current"), ("clip-current", "latest-current"),
                          ("clip-direct", "latest-direct"), ("forecast-budget", "direct-budget"), ("4B-video", "4B-image")):
        if first in samples and second in samples:
            contrasts[f"{first}_minus_{second}"] = measure(samples[first] - samples[second])
    return {"arms": summaries, "contrasts": contrasts,
            "class_counts": np.bincount(y, minlength=3).tolist(), "windows": len(y)}


def probs(model, *args):
    result = []
    for batch in stream._batches(torch.arange(len(args[0]), device="cpu")):
        logits = model(*(None if value is None else value[batch] for value in args))
        result.append(logits.softmax(1).cpu().numpy())
    result = np.concatenate(result)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite prediction")
    return result


def normalized(values, indices, mean, scale):
    return stream._standardize(values, indices, np.asarray(mean), np.asarray(scale))


@torch.no_grad()
def infer(files, prior, control_receipt, global_data, grid_data, repeated_global, repeated_grid, meta, matched, budget_device):
    current = meta["current_row"]
    current_matched = current[matched]
    arrays = {}
    def collect(key, value):
        arrays.setdefault(key, []).append(value)

    with np.load(NORMALIZERS) as norm:
        x = normalized(global_data, current_matched, norm["global_mean"], norm["global_scale"])
        grid = normalized(grid_data, current_matched, norm["grid_mean"], norm["grid_scale"]).reshape(-1, 16, 1024)
        for seed in SEEDS:
            direct, spatial, head = selected_models(files, prior["files"], seed,
                                                    (norm["global_mean"], norm["global_scale"]))
            collect("spatial_direct", probs(direct, x, grid))
            def combined(x, grid):
                return head(torch.cat((x, spatial.predict(x, grid)), dim=1))
            collect("spatial_forecast", probs(combined, x, grid))
    raw = torch.from_numpy(global_data[current])
    actual = torch.from_numpy(global_data[meta["future"][matched]])
    for group, arm in (("current", "current"), ("mlp", "forecast")):
        folder = ROOT / AUDIT / f"{group}-build"
        norm = torch.load(folder / "norm.pt", map_location="cpu", weights_only=True)
        x = (raw - norm["mean"]) / norm["scale"]
        for seed in SEEDS:
            tag = f"s{seed}"
            recorded = json.loads((folder / f"{tag}.json").read_text())
            standard, _ = load_checkpoint(folder, f"{tag}-standard", "current" if arm == "current" else "pair",
                                          recorded["standard"]["fit"], x.device)
            second = None
            if arm == "forecast":
                predictor, _ = load_checkpoint(folder, f"{tag}-pred", "mlp", recorded["predictor"], x.device)
                teacher, _ = load_checkpoint(folder, f"{tag}-teacher", "pair", recorded["teacher"], x.device)
                second = predict(predictor, {"x": x, "grid": None}, torch.ones(len(x), dtype=torch.bool))
                true_future = (actual - norm["mean"]) / norm["scale"]
                collect("oracle", probs(teacher, x[matched], true_future))
            collect(arm, probs(standard, x, second))
    for arm in CONTROL_NAMES:
        latest = arm.startswith("latest")
        g = repeated_global if latest else global_data
        spatial = repeated_grid if latest else grid_data
        rows = np.arange(len(current_matched)) if latest else current_matched
        for seed in SEEDS:
            folder = ROOT / CONTROLS / f"{arm}-{seed}"
            if arm.endswith("current"):
                checkpoint = torch.load(folder / "current.pt", map_location="cpu", weights_only=True)
                x = normalized(g, rows, checkpoint["mean"], checkpoint["scale"])
                model = nn.Sequential(nn.Linear(checkpoint["input_dim"], checkpoint["hidden_dim"]),
                                      nn.GELU(), nn.Dropout(checkpoint["dropout"]),
                                      nn.Linear(checkpoint["hidden_dim"], 3))
                model.load_state_dict(checkpoint["model_state_dict"])
                collect(arm, probs(model.eval(), x))
            else:
                budget = arm.endswith("budget")
                checkpoint = torch.load(folder / ("selected.pt" if budget else "direct.pt"),
                                        map_location="cpu", weights_only=True)
                with np.load(folder / "normalization.npz") as norm:
                    x = normalized(g, rows, norm["mean"], norm["scale"])
                    grid = normalized(spatial, rows, norm["grid_mean"], norm["grid_scale"]).reshape(-1, 16, 1024)
                model = _DirectClassifier(seed)
                model.load_state_dict(checkpoint["state" if budget else "model_state_dict"])
                if budget:
                    model = model.to(budget_device)
                    x, grid = x.to(budget_device), grid.to(budget_device)
                collect(arm, probs(model.eval(), x, grid))
    clock, decisions, _ = clock_predict(tuple(np.asarray(v) for v in prior["standard"]["clock_fit"]), meta["end"])
    return {k: np.stack(v) for k, v in arrays.items()}, clock, decisions


def warnings(meta, episodes, scores, draws):
    scene = np.asarray([r["scene_id"] for r in episodes])
    terminal = np.asarray([r["terminal_frame"] for r in episodes])
    types = np.asarray([r["subtype"] for r in episodes])
    success = types == "stable_upright"
    censored = types == "censored"
    failure = ~(success | censored)
    output, ledger = {}, []
    for budget, thresholds in THRESHOLDS.items():
        arms, timely_by_arm = {}, {}
        for name, threshold in zip(("current", "forecast", "clock"), thresholds, strict=True):
            issued = []
            for row in episodes:
                keep = np.flatnonzero(meta["episode"] == row["index"])
                keep = keep[np.argsort(meta["end"][keep])]
                ends = meta["end"][keep]
                bound = row["terminal_frame"] if row["terminal_frame"] >= 0 else row["native_end"] + 1
                if np.any(ends >= bound):
                    raise ValueError("post-risk warning endpoint")
                issued.append(first_alerts(ends, scores[name][keep], np.asarray([threshold]))[0])
            issued = np.asarray(issued)
            warned = issued >= 0
            lead = terminal - issued
            timely = warned & (lead >= 1) & (lead <= 40)
            timely_by_arm[name] = timely.astype(float)
            leads = lead[warned & failure] / 20
            measures = {"false_alarm": (warned, success), "censored_alert": (warned, censored),
                        "timely": (timely, failure),
                        "timely_at_least_0.5s": (timely & (lead >= 10), failure),
                        "timely_at_least_1s": (timely & (lead >= 20), failure)}
            arms[name] = dict(threshold=threshold,
                              too_early=int((failure & warned & (lead > 40)).sum()),
                              missed=int((failure & ~warned).sum()),
                              late=int((failure & warned & (lead <= 0)).sum()),
                              conditional_lead_seconds=dict(n=len(leads), quantiles=
                                  np.quantile(leads, [.25, .5, .75]).tolist() if len(leads) else None),
                              **{k: measure(draws.means(v, scene, keep)) for k, (v, keep) in measures.items()})
            for i, row in enumerate(episodes):
                ledger.append(dict(episode=row["episode_id"], budget=budget, arm=name,
                                   alert_frame=int(issued[i]), timely=bool(timely[i]),
                                   lead_seconds=float(lead[i]/20) if warned[i] and not censored[i] else None))
        output[str(budget)] = dict(arms=arms, contrasts={
            f"{a}_minus_{b}": measure(draws.means(timely_by_arm[a] - timely_by_arm[b], scene, failure))
            for a,b in (("forecast","current"),("forecast","clock"),("current","clock"))})
    return dict(support=dict(success=int(success.sum()), failure=int(failure.sum()),
                             censored=int(censored.sum())), budgets=output), ledger


def episodes_from_index(events, index):
    lookup = _episode_map(events)
    rows = []
    for i, cached in enumerate(index["episodes"]):
        row = lookup[cached["episode_id"]]
        event, _ = _first_terminal(row)
        rows.append(dict(index=i, episode_id=row["episode_id"], scene_id=row["scene_id"],
                         subtype=event.subtype if event else "censored",
                         terminal_frame=event.frame if event else -1,
                         native_end=row["native_end_frame"]))
    return rows


def verify_assessment(stage, freeze, release, index, events, labels):
    plan = json.loads((stage / "plan.json").read_text())
    if (plan["role"] != "assessment" or plan["freeze_sha256"] != digest(freeze)
            or plan["release_sha256"] != digest(release)
            or index["role"] != "assessment" or index["plan_sha256"] != digest(stage / "plan.json")):
        raise ValueError("feature plan is not tied to the released assessment")
    derived, coverage = build_labels(events, index, role="assessment")
    if set(labels) != set(derived):
        raise ValueError("assessment label schema differs")
    for key, value in derived.items():
        np.testing.assert_array_equal(labels[key], value)
    register = json.loads((stage / "roster.json").read_text())
    matched = np.flatnonzero((labels["target"] >= 0) & (labels["future"] >= 0))
    if len(register) != len(matched):
        raise ValueError("assessment roster size differs")
    for position, row in zip(matched, register, strict=True):
        episode = index["episodes"][labels["episode"][position]]
        for key in ("scene", "end", "target", "current", "future"):
            if row[key] != int(labels[key][position]):
                raise ValueError(f"roster {key} differs")
        if row["episode_id"] != episode["episode_id"] or row["video_sha256"] != episode["video_sha256"]:
            raise ValueError("roster episode identity differs")
    for directory in ("pooled", "repeated"):
        folder = stage / directory
        metadata = json.loads((folder / "index.json").read_text())
        if directory == "repeated" and metadata["roster_sha256"] != digest(stage / "roster.json"):
            raise ValueError("repeated-frame roster differs")
        for rep in metadata["representations"].values():
            path = folder / rep["path"]
            if not path.is_file() or path.is_symlink() or digest(path) != rep["sha256"]:
                raise ValueError("feature bytes differ from extraction index")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if array.shape != tuple(rep["shape"]) or array.dtype != np.float32:
                raise ValueError("feature shape or dtype differs")
    return coverage


def aggregate_qwen(output, stage, supervised, ledgers):
    register = json.loads((stage / "roster.json").read_text())
    summary = read_receipt(supervised / "summary.json")
    if summary["roster_sha256"] != digest(stage / "roster.json"):
        raise ValueError("supervised and Qwen roster identities differ")
    final = read_receipt(supervised / "final.json")
    if digest(supervised / "rows.npz") != final["rows.npz"]:
        raise ValueError("supervised rows changed")
    with np.load(supervised / "rows.npz") as data:
        mask = data["matched"]
        target, scene = (data[key][mask] for key in ("target","scene"))
        draws = SceneSummary(data["scene_ids"])
        np.testing.assert_array_equal(draws.weights, data["scene_weights"])
        arms = {name: data[name].argmax(2) for name in ("spatial_direct","spatial_forecast","oracle")}
    names = ("0.8B-video","2B-video","4B-video","9B-video","27B-video","4B-image")
    for name, path in zip(names, ledgers, strict=True):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        decisions = []
        for row, expected in zip(rows, register, strict=True):
            for key in ("scene","attempt","end","target"):
                if row[key] != expected[key]:
                    raise ValueError(f"Qwen {name} roster key differs: {key}")
            predicted = row["prediction"]
            if predicted not in (*CLASSES, None):
                raise ValueError("unknown Qwen response")
            decisions.append(CLASSES.index(predicted) if predicted is not None else 3)
        arms[name] = np.array([decisions])
    result = score_arms(draws, target, scene, arms)
    result["roster_sha256"] = summary["roster_sha256"]
    result["input_sha256"] = {name: digest(path) for name,path in zip(names,ledgers,strict=True)}
    write_once(output, result)


def freeze_plan(output, h1, h3, dev, supplement):
    _, prior, controls = evidence()
    dev_receipt = read_receipt(dev / "final.json")
    for name, expected in dev_receipt.items():
        if digest(dev / name) != expected:
            raise ValueError("development replay result differs")
    candidate = Path("docs/experiments/bottle-paper-07-candidate.json")
    document = json.loads(candidate.read_text())
    from .bottle_paper_intake import canonical_sha256
    source = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    write_once(output, dict(schema_version=1, source=source, budget_device="cuda:0", candidate_sha256=digest(candidate),
                           candidate_canonical_sha256=canonical_sha256(document),
                           training_lock_sha256=digest(Path("training/uv.lock")),
                           development_replay_sha256=digest(dev / "final.json"),
                           development_replay_source="b6cd173" ,
                           development_replay_log_sha256=digest(dev.with_suffix(".log")),
                           h3_supplement_sha256=digest(supplement) if supplement else None,
                           h3_supplement=json.loads(supplement.read_text()) if supplement else None,
                           h1_plan_sha256=digest(h1), h3_plan_sha256=digest(h3),
                           h1_plan=json.loads(h1.read_text()), h3_plan=json.loads(h3.read_text()),
                           evidence={"preflight":PREFLIGHT_SHA,"controls":FINAL_SHA,"normalizers":NORMALIZERS_SHA},
                           protocol=document, numpy=np.__version__, torch=str(torch.__version__)))


def development_inputs():
    from .bottle_paper_preflight import POOLED, EVENTS, PILOT
    from .bottle_paper_fit import repeated_features
    index = json.loads((ROOT / POOLED / "index.json").read_text())
    events = json.loads((ROOT / EVENTS).read_text())
    with np.load(ROOT / PILOT / "labels.npz") as archive:
        labels = dict(archive)
    rows = np.flatnonzero(~labels["train"])
    from .bottle_paper_cache import load_cohort
    _, _, all_matched = load_cohort(ROOT / POOLED.parent, ROOT / PILOT)
    spatial, _ = repeated_features(ROOT / CONTROLS, all_matched)
    spatial = spatial[~labels["train"][all_matched]]
    return index, events, labels, rows, ROOT / POOLED, spatial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("development", "assessment", "freeze", "qwen"))
    p.add_argument("output", type=Path)
    p.add_argument("--stage", type=Path)
    p.add_argument("--freeze", type=Path)
    p.add_argument("--release", type=Path)
    p.add_argument("--h1-plan", type=Path)
    p.add_argument("--h3-plan", type=Path)
    p.add_argument("--h3-supplement", type=Path)
    p.add_argument("--development", type=Path)
    p.add_argument("--supervised", type=Path)
    p.add_argument("--qwen-ledgers", type=Path, nargs=6)
    p.add_argument("--budget-device", choices=("cpu", "cuda:0"), default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if args.budget_device == "cuda:0":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.mode == "qwen":
        aggregate_qwen(args.output, args.stage, args.supervised, args.qwen_ledgers)
        return
    if args.mode == "freeze":
        freeze_plan(args.output, args.h1_plan, args.h3_plan, args.development, args.h3_supplement)
        return
    files, prior, controls = evidence()
    if args.mode == "development":
        index, events, labels, rows, pooled, repeat = development_inputs()
    else:
        freeze = read_receipt(args.freeze)
        release = read_receipt(args.release)
        if (freeze["source"] != subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
                or release["freeze_sha256"] != digest(args.freeze)
                or release["scenes"] != list(range(760, 910)) or not release.get("authorization")
                or freeze["budget_device"] != args.budget_device):
            raise ValueError("assessment release does not bind frozen source and fresh membership")
        args.output.mkdir()
        write_once(args.output / "started.json", dict(freeze_sha256=digest(args.freeze),
                                                        release_sha256=digest(args.release)))
        pooled = args.stage / "pooled"
        index = json.loads((pooled / "index.json").read_text())
        events = json.loads((args.stage / "events.json").read_text())
        with np.load(args.stage / "labels.npz") as archive:
            labels = dict(archive)
        coverage = verify_assessment(args.stage, args.freeze, args.release, index, events, labels)
        rows = np.arange(len(labels["target"]))
        repeat = np.load(args.stage / "repeated/spatial.npy", mmap_mode="r")
    meta = annotate_rows(labels, events, index, rows)
    matched = (meta["target"] >= 0) & (meta["future"] >= 0)
    episodes = episodes_from_index(events, index)
    if args.mode == "development":
        episodes = [e for e in episodes if e["scene_id"] in set(meta["scene"])]
    elif sorted({e["scene_id"] for e in episodes}) != list(range(760, 910)) or len(episodes) != 750:
        raise ValueError("unexpected assessment episode roster")
    g = np.load(pooled / "global.npy", mmap_mode="r")
    grid = np.load(pooled / "spatial_4x4.npy", mmap_mode="r")
    if repeat.shape != (int(matched.sum()), 16 * 1024):
        raise ValueError("repeated-frame cohort mismatch")
    arrays, clock, clock_decisions = infer(files, prior, controls, g, grid,
                                          repeat.reshape(len(repeat),16,1024).mean(1,dtype=np.float32),
                                          repeat, meta, matched, torch.device(args.budget_device))
    draws = SceneSummary([e["scene_id"] for e in episodes])
    causal = {k: arrays[k].argmax(2) for k in ("forecast","current")}
    causal["clock"] = clock_decisions[None]
    decisions = {k: v.argmax(2) for k,v in arrays.items()}
    decisions["clock"] = clock_decisions[None]
    decisions["majority"] = np.zeros((1,int(matched.sum())),dtype=int)
    for key in ("current","forecast","clock"):
        decisions[key] = decisions[key][:,matched]
    summary = score_arms(draws, meta["target"][matched], meta["scene"][matched], decisions)
    summary["support"] = dict(attempts=len(episodes), scenes=len(draws.scenes), causal=len(matched),
                              matched_attempts=len(np.unique(meta["episode"][matched])),
                              matched_scenes=len(np.unique(meta["scene"][matched])))
    if args.mode == "assessment":
        summary["coverage"] = coverage
        summary["roster_sha256"] = digest(args.stage / "roster.json")
    warning, ledger = warnings(meta, episodes, {"current": arrays["current"][:,:,1].mean(0),
                                     "forecast": arrays["forecast"][:,:,1].mean(0), "clock": clock[:,1]}, draws)
    landmarks = landmark_table(meta, episodes, causal, draws)
    if args.mode == "development":
        from .bottle_paper_preflight import PAPER
        with np.load(ROOT / PAPER / "rows.npz") as archived:
            for k in ("current","forecast"):
                np.testing.assert_allclose(archived[f"{k}_probabilities"], arrays[k], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(archived["actual_probabilities"], arrays["oracle"], rtol=1e-5, atol=1e-6)
            np.testing.assert_array_equal(archived["clock_decisions"], clock_decisions)
            np.testing.assert_allclose(archived["clock_probabilities"], clock, rtol=0, atol=1e-15)
        print("development current, MLP, oracle and clock probability replay passed", flush=True)
        for key, arm in (("spatial_direct","direct"),("spatial_forecast","transformer"),
                         *((k,k) for k in CONTROL_NAMES)):
            for seed, decision in zip(SEEDS, decisions[key], strict=True):
                parent = ROOT / (MATCHED if key.startswith("spatial") else CONTROLS)
                with np.load(parent / f"{arm}-{seed}/validation.npz") as archived:
                    np.testing.assert_array_equal(archived["target"],meta["target"][matched])
                    difference = np.flatnonzero(archived["fresh"] != decision)
                    print(f"development {key} {seed}: {len(difference)} decision differences", flush=True)
                    if not key.endswith("-budget") or args.budget_device == "cuda:0":
                        np.testing.assert_array_equal(archived["fresh"], decision, err_msg=f"{key} {seed}")
                    if "probability" in archived:
                        i = SEEDS.index(seed)
                        old = archived["probability"]
                        delta = float(np.max(np.abs(old - arrays[key][i])))
                        print(f"max absolute probability difference: {delta}", flush=True)
                        if key.endswith("-budget") and args.budget_device == "cpu":
                            # GPU archive uses CUDA kernels; bound CPU replay drift
                            # before assessment and verify ties account for disagreement.
                            if delta > .005:
                                raise ValueError("budget CPU probability drift exceeds 0.5 percentage points")
                            margins = np.sort(old[difference], axis=1)
                            if len(margins):
                                print(f"archived top-two margins: {margins[:,-1]-margins[:,-2]}", flush=True)
                                if np.any(margins[:,-1] - margins[:,-2] > 2 * delta):
                                    raise ValueError("budget decision difference exceeds numerical drift")
                        else:
                            np.testing.assert_allclose(old, arrays[key][i], rtol=2e-4, atol=2e-5,
                                                       err_msg=f"{key} {seed}")
        from .bottle_paper_preflight import PAPER
        with np.load(ROOT / PAPER / "rows.npz") as archived:
            for k in ("current","forecast"):
                np.testing.assert_allclose(archived[f"{k}_probabilities"], arrays[k], rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(archived["actual_probabilities"], arrays["oracle"], rtol=1e-5, atol=1e-6)
        args.output.mkdir()
    for name, value in (("summary",summary),("warnings",warning),("landmarks",landmarks),("alerts",ledger)):
        write_once(args.output / f"{name}.json", value)
    np.savez_compressed(args.output / "rows.npz", **meta, **arrays, matched=matched, clock=clock,
                        clock_decisions=clock_decisions, scene_ids=draws.scenes, scene_weights=draws.weights)
    write_once(args.output / "final.json", {p.name:digest(p) for p in args.output.iterdir() if p.is_file()})


if __name__ == "__main__":
    main()
