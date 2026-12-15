"""Single-video gate, fit, sealed selection and held-out LIBERO comparison.

Uses the four existing forecasting architectures and the locked training/
environment for W&B. No robot-policy or video-encoder fitting occurs here.
"""

import argparse
from datetime import datetime, timezone
import json
import math
import os
import platform
from pathlib import Path
import re
import subprocess
import time
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from .libero_capacity import capacity_root, read_capacity_plan
from .libero_event_data import EventDataset, verify_bundle
from .libero_parallel import worker_lock
from .libero_protocol import MODELS, read_json
from .models.clip_mlp import CurrentClipMLP
from .models.future_gru import FutureEmbeddingGRU
from .models.gru import CausalGRU
from .models.transformer import CausalTransformer
from .video.collection import digest, write_json


def average_precision(labels, scores):
    labels, scores = np.asarray(labels, dtype=float), np.asarray(scores, dtype=float)
    if labels.shape != scores.shape or labels.ndim != 1 or not len(labels):
        raise ValueError("AP needs aligned, nonempty vectors")
    if not np.isfinite(scores).all() or not np.isin(labels, [0, 1]).all() or labels.sum() == 0:
        raise ValueError("AP needs finite scores, binary labels, and a positive example")
    order = np.argsort(-scores, kind="stable")
    y, s = labels[order], scores[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[ends]
    precision, recall = tp / (ends + 1), tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def event_metrics(labels, logits, tasks):
    labels, logits, tasks = np.asarray(labels), np.asarray(logits), np.asarray(tasks)
    if labels.shape != logits.shape or tasks.shape != labels.shape or not np.isfinite(logits).all():
        raise ValueError("metrics need finite aligned labels/logits/tasks")
    per_task = {}
    for task in sorted(set(tasks.tolist())):
        mask = tasks == task
        y, z = labels[mask], logits[mask]
        if set(y.tolist()) != {0, 1}:
            raise ValueError("each evaluated task must have positive and negative windows")
        p = 1 / (1 + np.exp(-np.clip(z, -80, 80)))
        per_task[str(task)] = {"ap": average_precision(y, z),
                               "bce": float(np.mean(np.logaddexp(0, z) - y * z)),
                               "brier": float(np.mean((p - y) ** 2)),
                               "windows": int(mask.sum()), "positives": int(y.sum())}
    if not per_task:
        raise ValueError("no supervised evaluation windows")
    return {"macro_task_average_precision": float(np.mean([r["ap"] for r in per_task.values()])),
            "macro_task_bce": float(np.mean([r["bce"] for r in per_task.values()])),
            "macro_task_brier": float(np.mean([r["brier"] for r in per_task.values()])),
            "windows": len(labels), "positives": int(labels.sum()), "per_task": per_task}


def new_model(name, protocol, dim, offsets, *, capacity=None):
    if name not in MODELS:
        raise ValueError("unknown model")
    width, depth = (capacity or protocol)["model_sizes"][name]
    common = dict(input_dim=dim, hidden_dim=width, num_layers=depth,
                  dropout=protocol["training"]["dropout"], output_dim=1)
    if name in ("causal_gru", "future_embedding_gru"):
        model = CausalGRU(**common)
        if name == "future_embedding_gru":
            model = FutureEmbeddingGRU(model, offsets, **protocol["future_head"])
        return model
    if name == "current_clip_mlp":
        return CurrentClipMLP(**common)
    return CausalTransformer(**common, num_heads=4, feedforward_dim=2 * width, max_history=64)


def seed_all(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False


def runtime_identity(protocol, device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device != "cpu" and device != "cuda:0":
        raise ValueError("select cpu or cuda:0, exposing exactly one leased GPU")
    if device == "cuda:0" and (
        not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}",
                         os.environ.get("CUDA_VISIBLE_DEVICES", ""))
        or not torch.cuda.is_available() or torch.cuda.device_count() != 1
    ):
        raise ValueError("expose exactly one allocated physical GPU UUID")
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if not protocol["fixture"]:
        changes = subprocess.check_output(["git", "diff", "HEAD", "--name-only"], cwd=root, text=True).splitlines()
        untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "src", "configs", "training"],
                                            cwd=root, text=True).splitlines()
        if any(p != ".DS_Store" for p in changes) or untracked:
            raise ValueError("production runs require committed implementation and protocol")
    return {"git_commit": commit, "torch": str(torch.__version__), "numpy": np.__version__,
            "device": device, "cuda_runtime": torch.version.cuda,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu": torch.cuda.get_device_name(0) if device == "cuda:0" else None,
            "training_lock_sha256": digest(root / "training/uv.lock"), "fixture": protocol["fixture"]}


class Tracker:
    def __init__(self, stage, model, budget, output, protocol, identity, mode, *, capacity=None):
        if mode not in ("disabled", "offline", "online"):
            raise ValueError("invalid tracking mode")
        self.output, self.run = Path(output), None
        self.output.mkdir(parents=True, exist_ok=False)
        self.metrics_file = self.output / "metrics.jsonl"
        if mode != "disabled":
            import wandb
            if wandb.run is not None:
                raise RuntimeError("another W&B run is active")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            variant = f'-{capacity["variant"]}' if capacity else ""
            name = f'{stage}-{model.replace("_", "-")}-libero-grouped-labels{budget}{variant}-seed{protocol["training"]["seed"]}-{stamp}-{uuid4().hex[:6]}'
            config = {"protocol": protocol, "run_identity": identity}
            if capacity is not None:
                config["capacity"] = capacity
            self.run = wandb.init(entity="cv-final-project", project="libero-forecasting", name=name,
                                  dir=str(self.output), mode=mode, config=config,
                                  settings=wandb.Settings(base_url="https://api.wandb.ai"))
        self.identity = {"mode": mode, "url": self.run.url if self.run else None,
                         "id": self.run.id if self.run else None, "name": self.run.name if self.run else None}

    def log(self, values, step):
        with self.metrics_file.open("a") as stream:
            stream.write(json.dumps({"step": step, **values}, allow_nan=False) + "\n")
        if self.run:
            self.run.log(values, step=step)

    def finish(self, success=True):
        if self.run:
            self.run.finish(exit_code=0 if success else 1)


def move_batch(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def losses(model, batch, use_future):
    output = model(batch["observed_embeddings"])
    logits, future = output if use_future else (output, None)
    mask = batch["supervised"].bool()
    if logits.shape != batch["label"].shape:
        raise ValueError("event logits must match [B] labels")
    bce = nn.functional.binary_cross_entropy_with_logits(logits[mask], batch["label"][mask]) if mask.any() else logits.new_zeros(())
    fmask = batch["future_mask"].bool()
    aux = nn.functional.mse_loss(future[fmask], batch["future_embeddings"][fmask]) if use_future and fmask.any() else logits.new_zeros(())
    if not torch.isfinite(bce) or not torch.isfinite(aux):
        raise FloatingPointError("nonfinite event/future loss")
    return logits, bce, aux, int(mask.sum()), int(fmask.sum()) if use_future else 0


def loader(dataset, batch_size, seed, shuffle):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator(device="cpu").manual_seed(seed), drop_last=False)


def evaluate(model, dataset, batch_size, device, use_future):
    model.eval()
    y, z, tasks, ids, groups = [], [], [], [], []
    aux_sum, aux_count = 0.0, 0
    with torch.no_grad():
        for batch in loader(dataset, batch_size, 0, False):
            batch = move_batch(batch, device)
            logits, _, aux, _, nf = losses(model, batch, use_future)
            mask = batch["supervised"].cpu().numpy().astype(bool)
            y.extend(batch["label"].cpu().numpy()[mask].tolist())
            z.extend(logits.cpu().numpy()[mask].tolist())
            tasks.extend(batch["task_id"].cpu().numpy()[mask].tolist())
            ids.extend(sid for sid, keep in zip(batch["sample_id"], mask) if keep)
            groups.extend(g for g, keep in zip(batch["group"], mask) if keep)
            aux_sum += aux.item() * nf
            aux_count += nf
    metrics = event_metrics(y, z, tasks)
    metrics.update(future_mse=aux_sum / aux_count if aux_count else 0.0, valid_future_targets=aux_count)
    predictions = {"sample_ids": ids, "groups": groups, "labels": y, "logits": z, "tasks": tasks}
    return metrics, predictions


def _checkpoint(path, model, protocol, bundle_path, name, budget, dim, offsets, epoch, identity, *, capacity=None):
    state = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
             "protocol": protocol, "protocol_sha256": read_json(bundle_path)["protocol_sha256"],
             "bundle_sha256": digest(bundle_path), "model": name, "budget": budget,
             "input_dim": dim, "offsets": offsets, "epoch": epoch, "identity": identity}
    if capacity is not None:
        state["capacity"] = capacity
    torch.save(state, path)


def restore(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = new_model(checkpoint["model"], checkpoint["protocol"], checkpoint["input_dim"],
                      checkpoint["offsets"], capacity=checkpoint.get("capacity"))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval(), checkpoint


def single_video(bundle_path, output, *, device="cpu", tracking="online", capacity_plan=None, model=None):
    bundle, protocol = verify_bundle(bundle_path)
    capacity = read_capacity_plan(capacity_plan, protocol, bundle["protocol_sha256"])
    if model is not None and (capacity is None or model not in MODELS):
        raise ValueError("a single-model gate requires a capacity plan and a known model")
    if not bundle["gate"]:
        raise ValueError("single-video gate requires a gate-only staged cache")
    data = EventDataset(bundle_path, "train", "100")
    if {m["episode_id"] for m in bundle["samples"].values()} != {protocol["single_video_episode_id"]}:
        raise ValueError("gate does not match the frozen training video")
    all_items = [data[i] for i in range(len(data))]
    labels = [int(x["label"]) for x in all_items if x["supervised"]]
    if set(labels) != {0, 1}:
        raise ValueError("single-video gate needs positive and negative supervised windows")
    identity = runtime_identity(protocol, device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    results = []
    config = protocol["single_video"]
    report = {"passed": False, "identity": identity, "protocol_sha256": bundle["protocol_sha256"],
              "bundle_sha256": digest(bundle_path), "profile": bundle["profile"],
              "episode_id": protocol["single_video_episode_id"], "windows": len(data),
              "labelled_windows": len(labels), "results": results}
    if capacity is not None:
        report["capacity"] = capacity
    if model is not None:
        report["qualified_model"] = model

    batch = None
    for name in MODELS if model is None else (model,):
        try:
            if batch is None:
                batch = move_batch(next(iter(loader(data, len(data), config["seed"], False))), device)
            results.append(_qualify_single_video_model(
                bundle_path, output / name, name, batch, protocol, identity, device, tracking, capacity,
            ))
        except Exception as exc:
            if model is not None:
                failure = {"model": name, "passed": False,
                           "error": {"type": type(exc).__name__, "message": str(exc)}}
                results.append(failure)
                model_report = output / name / "report.json"
                model_report.parent.mkdir(exist_ok=True)
                if not model_report.exists():
                    write_json(model_report, failure)
                write_json(output / "report.json", report)
            raise
    report["passed"] = all(r["passed"] for r in results)
    write_json(output / "report.json", report)
    if not report["passed"]:
        raise RuntimeError("single-video gate failed; retain evidence and do not scale")
    return report


def _qualify_single_video_model(bundle_path, output, name, batch, protocol, identity, device, tracking, capacity):
    config = protocol["single_video"]
    dim, offsets = batch["observed_embeddings"].shape[-1], batch["future_embeddings"].shape[1]
    seed_all(config["seed"])
    model = new_model(name, protocol, dim, offsets, capacity=capacity).to(device)
    use_future = name == "future_embedding_gru"
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    tracker = Tracker("singlefit", name, "100", output, protocol, identity, tracking, capacity=capacity)
    passed, initial_aux, initial_bce, gradient_checks = False, None, None, {}
    try:
        for step in range(config["max_steps"] + 1):
            model.eval()
            with torch.no_grad():
                logits, bce, aux, _, nf = losses(model, batch, use_future)
                mask = batch["supervised"]
                error = torch.max(torch.abs(torch.sigmoid(logits[mask]) - batch["label"][mask])).item()
            if initial_aux is None:
                initial_aux = aux.item()
                initial_bce = bce.item()
            tracker.log({"train/bce": bce.item(), "train/future_mse": aux.item(),
                         "train/loss": bce.item() + (protocol["training"]["aux_weight"] * aux.item() if use_future else 0),
                         "train/max_probability_error": error}, step)
            passed = (step > 0 and bce.item() < initial_bce and bce.item() <= config["max_bce"]
                      and error <= config["max_probability_error"])
            if use_future:
                passed = passed and nf > 0 and aux.item() < initial_aux and all(gradient_checks.values())
            if passed or step == config["max_steps"]:
                break
            model.train()
            optimizer.zero_grad(set_to_none=True)
            _, primary, auxiliary, _, nf = losses(model, batch, use_future)
            if use_future and not gradient_checks:
                if nf == 0:
                    raise ValueError("single-video auxiliary gate needs real future targets")
                for key, parameters in (("backbone", model.baseline.gru.parameters()), ("future_head", model.future_head.parameters())):
                    grads = torch.autograd.grad(auxiliary, tuple(parameters), retain_graph=True)
                    gradient_checks[key] = all(torch.isfinite(g).all().item() for g in grads) and sum(g.abs().sum().item() for g in grads) > 0
            loss = primary + protocol["training"]["aux_weight"] * auxiliary if use_future else primary
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("nonfinite gradient")
            optimizer.step()
        ckpt = tracker.output / "checkpoint.pt"
        _checkpoint(ckpt, model, protocol, bundle_path, name, "100", dim, offsets, step, identity,
                    capacity=capacity)
        model.eval()
        reloaded, _ = restore(ckpt, device)
        with torch.no_grad():
            before = model(batch["observed_embeddings"])
            after = reloaded(batch["observed_embeddings"])
            before, after = (before, after) if not use_future else (torch.cat((before[0].flatten(), before[1].flatten())),
                                                                      torch.cat((after[0].flatten(), after[1].flatten())))
        exact = torch.equal(before, after)
        result = {"model": name, "passed": bool(passed and exact), "steps": step, "bce": bce.item(),
                  "initial_bce": initial_bce,
                  "max_probability_error": error, "initial_future_mse": initial_aux, "future_mse": aux.item(),
                  "auxiliary_gradient_checks": gradient_checks, "exact_reload": exact,
                  "checkpoint_sha256": digest(ckpt), "wandb": tracker.identity}
        write_json(tracker.output / "report.json", result)
        tracker.finish(result["passed"])
        return result
    except Exception:
        tracker.finish(False)
        raise


def _gate_metric(result, key):
    value = result.get(key)
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"capacity gate needs a finite nonnegative {key}")
    return value


def _verify_gate_results(gate, requested_model, protocol, capacity):
    qualified_model = gate.get("qualified_model")
    if qualified_model is not None and (capacity is None or qualified_model != requested_model):
        raise ValueError("single-video gate does not qualify the requested model")
    expected = MODELS if qualified_model is None else (requested_model,)
    results = gate["results"]
    if (len(results) != len(expected) or {r["model"] for r in results} != set(expected)
            or not all(r["passed"] and r["exact_reload"] for r in results)):
        raise ValueError("every required architecture must pass fitting and exact reload before scaling")
    if capacity is None:
        return
    if gate.get("episode_id") != protocol["single_video_episode_id"]:
        raise ValueError("capacity gate does not match the frozen training video")
    config = protocol["single_video"]
    for result in results:
        step = result.get("steps")
        bce = _gate_metric(result, "bce")
        if (result["passed"] is not True or result["exact_reload"] is not True
                or type(step) is not int or not 0 < step <= config["max_steps"]
                or bce >= _gate_metric(result, "initial_bce") or bce > config["max_bce"]
                or _gate_metric(result, "max_probability_error") > config["max_probability_error"]):
            raise ValueError("capacity gate evidence does not meet the fit and reload checks")
        if result["model"] == "future_embedding_gru" and (
            result.get("auxiliary_gradient_checks") != {"backbone": True, "future_head": True}
            or _gate_metric(result, "future_mse") >= _gate_metric(result, "initial_future_mse")
        ):
            raise ValueError("capacity gate evidence does not meet the auxiliary checks")


def fit(bundle_path, gate_report, output, name, budget, *, device="cpu", tracking="online", capacity=None):
    bundle, protocol = verify_bundle(bundle_path)
    gate = read_json(gate_report)
    if bundle["gate"] or not gate["passed"] or gate["protocol_sha256"] != bundle["protocol_sha256"] or gate["profile"] != bundle["profile"]:
        raise ValueError("full fits require the passing, matching single-video gate")
    if gate.get("capacity") != capacity:
        raise ValueError("fit capacity differs from the qualified single-video gate")
    _verify_gate_results(gate, name, protocol, capacity)
    if capacity is not None and any(row["split"] == "test" for row in bundle["samples"].values()):
        raise ValueError("capacity fits require the train/validation-only bundle")
    identity = runtime_identity(protocol, device)
    if (capacity is not None or not protocol["fixture"]) and gate["identity"]["git_commit"] != identity["git_commit"]:
        raise ValueError("code changed since qualification; requalify or use the exact revision")
    config = protocol["training"]
    seed_all(config["seed"])
    train, val = EventDataset(bundle_path, "train", budget), EventDataset(bundle_path, "validation", budget)
    first = train[0]
    dim, offsets = first["observed_embeddings"].shape[-1], first["future_embeddings"].shape[0]
    model = new_model(name, protocol, dim, offsets, capacity=capacity).to(device)
    use_future = name == "future_embedding_gru"
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    tracker = Tracker("train", name, budget, output, protocol, {**identity, "bundle_sha256": digest(bundle_path)},
                      tracking, capacity=capacity)
    best, best_epoch, steps = None, 0, 0
    train_monitor = best_train = best_validation = None
    started = time.monotonic()
    try:
        train_loader = loader(train, config["batch_size"], config["seed"], True)
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            bce_sum = aux_sum = 0.0
            n_labels = n_future = 0
            for batch in train_loader:
                batch = move_batch(batch, device)
                optimizer.zero_grad(set_to_none=True)
                _, primary, auxiliary, nl, nf = losses(model, batch, use_future)
                if nl == 0 and (not use_future or nf == 0):
                    continue
                loss = primary + config["aux_weight"] * auxiliary if use_future else primary
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError("nonfinite gradient")
                optimizer.step()
                steps += 1
                bce_sum += primary.item() * nl
                aux_sum += auxiliary.item() * nf
                n_labels += nl
                n_future += nf
            if n_labels == 0:
                raise ValueError("no labelled training windows in this budget")
            validation, _ = evaluate(model, val, config["batch_size"], device, use_future)
            metrics = {"train/bce": bce_sum / n_labels, "train/future_mse": aux_sum / max(n_future, 1),
                       "train/loss": bce_sum / n_labels + (config["aux_weight"] * aux_sum / max(n_future, 1) if use_future else 0),
                       "train/labelled_windows": n_labels, "train/valid_future_targets": n_future,
                       "validation/macro_task_ap": validation["macro_task_average_precision"],
                       "validation/bce": validation["macro_task_bce"],
                       "validation/brier": validation["macro_task_brier"],
                       "validation/future_mse": validation["future_mse"], "optimizer_steps": steps}
            selection_key = (-validation["macro_task_average_precision"], validation["macro_task_bce"])
            improved = best is None or selection_key < best
            if improved:
                best, best_epoch = selection_key, epoch
            stopped = epoch - best_epoch >= config["patience"]
            monitored = None
            if capacity is not None:
                if train_monitor is None:
                    train_monitor = Subset(train, [i for i in range(len(train)) if train[i]["supervised"]])
                if epoch % capacity["monitor_every"] == 0 or stopped or epoch == config["epochs"]:
                    monitored, _ = evaluate(model, train_monitor, config["batch_size"], device, use_future)
                    metrics.update({"train_eval/macro_task_ap": monitored["macro_task_average_precision"],
                                    "train_eval/macro_task_bce": monitored["macro_task_bce"],
                                    "train_eval/supervised_windows": monitored["windows"],
                                    "train_eval/positives": monitored["positives"]})
                metrics.update({"validation/macro_task_bce": validation["macro_task_bce"],
                                "validation/supervised_windows": validation["windows"],
                                "validation/positives": validation["positives"],
                                "selection/new_best": int(improved)})
            tracker.log(metrics, epoch)
            if improved:
                best_train, best_validation = monitored, validation
                _checkpoint(tracker.output / "best.pt", model, protocol, bundle_path, name, budget, dim, offsets,
                            epoch, identity, capacity=capacity)
            if stopped:
                break
        report = {"model": name, "budget": budget, "protocol_sha256": bundle["protocol_sha256"],
                  "bundle_sha256": digest(bundle_path), "identity": identity, "epochs": epoch,
                  "best_epoch": best_epoch, "validation_ap": -best[0], "validation_bce": best[1],
                  "optimizer_steps": steps, "elapsed_seconds": time.monotonic() - started,
                  "training_windows": len(train), "training_labelled_windows": n_labels,
                  "validation_supervised_windows": validation["windows"],
                  "stop_reason": "patience" if epoch < config["epochs"] else "epoch_budget",
                  "parameters": sum(p.numel() for p in model.parameters()), "wandb": tracker.identity,
                  "checkpoint": "best.pt",
                  "checkpoint_sha256": digest(tracker.output / "best.pt"), "gate_report_sha256": digest(gate_report)}
        if capacity is not None:
            if best_train is None:
                selected, _ = restore(tracker.output / "best.pt", device)
                best_train, _ = evaluate(selected, train_monitor, config["batch_size"], device, use_future)
            primary = model.baseline if use_future else model
            primary_parameters = sum(p.numel() for p in primary.parameters())
            report.update(
                capacity=capacity,
                primary_parameters=primary_parameters,
                auxiliary_parameters=report["parameters"] - primary_parameters,
                monitoring={"curve": tracker.metrics_file.name, "curve_sha256": digest(tracker.metrics_file),
                            "selection_rule": "max validation macro-task AP, then min validation macro-task BCE",
                            "selected": {"epoch": best_epoch, "train": best_train, "validation": best_validation},
                            "last": {"epoch": epoch, "train": monitored, "validation": validation}},
            )
        write_json(tracker.output / "report.json", report)
        tracker.finish()
        return report
    except Exception:
        tracker.finish(False)
        raise


def fit_all(bundle_path, gate_report, output, *, device="cpu", tracking="online", resume=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    lock = output / ".fit.lock"
    lock.mkdir()
    try:
        write_json(lock / "owner.json", {"pid": os.getpid(), "host": platform.node(),
                   "bundle": str(Path(bundle_path).resolve()), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")})
        return _fit_all_locked(bundle_path, gate_report, output, device=device, tracking=tracking, resume=resume)
    finally:
        (lock / "owner.json").unlink(missing_ok=True)
        lock.rmdir()


def _fit_all_locked(bundle_path, gate_report, output, *, device, tracking, resume):
    if resume and any(output.glob("labels-*/*/report.json")):
        _verify_fit_payloads(bundle_path)
    for budget in ("10", "25", "100"):
        for name in MODELS:
            _fit_one_locked(bundle_path, gate_report, output, name, budget,
                            device=device, tracking=tracking, resume=resume, verify_reuse=False)
    return seal(bundle_path, output, output / "selection.json")


def fit_one(bundle_path, gate_report, output, name, budget, *, device="cpu", tracking="online", resume=False,
            capacity_plan=None):
    """Run one independent fit in its canonical model/budget directory."""
    if name not in MODELS or budget not in ("10", "25", "100"):
        raise ValueError("unknown model or label budget")
    capacity = None
    if capacity_plan is not None:
        bundle, protocol = verify_bundle(bundle_path)
        capacity = read_capacity_plan(capacity_plan, protocol, bundle["protocol_sha256"])
    return _fit_one_locked(bundle_path, gate_report, capacity_root(output, capacity), name, budget,
                           device=device, tracking=tracking, resume=resume, verify_reuse=True, capacity=capacity)


def _verify_fit_payloads(bundle_path):
    for split in ("train", "validation"):
        EventDataset(bundle_path, split).verify_payloads()


def _fit_one_locked(bundle_path, gate_report, output, name, budget, *, device, tracking, resume, verify_reuse,
                    capacity=None):
    folder = Path(output) / f"labels-{budget}" / name
    folder.parent.mkdir(parents=True, exist_ok=True)
    with worker_lock(folder.parent / f".{name}.lock"):
        report_path = folder / "report.json"
        if resume and report_path.exists():
            _, protocol = verify_bundle(bundle_path)
            identity = runtime_identity(protocol, device)
            report = read_json(report_path)
            if (report["bundle_sha256"] != digest(bundle_path) or report["identity"] != identity
                    or report["model"] != name or report["budget"] != budget or report.get("capacity") != capacity
                    or report["gate_report_sha256"] != digest(gate_report)
                    or digest(folder / report["checkpoint"]) != report["checkpoint_sha256"]):
                raise ValueError("completed fit cannot be resumed under different inputs/code/runtime")
            if capacity is not None and digest(folder / "metrics.jsonl") != report["monitoring"]["curve_sha256"]:
                raise ValueError("completed fit monitoring curve has changed")
            if verify_reuse:
                _verify_fit_payloads(bundle_path)
            return report
        if resume and folder.exists():
            folder.rename(folder.with_name(name + f"-failed-{time.time_ns()}"))
        return fit(bundle_path, gate_report, folder, name, budget, device=device, tracking=tracking,
                   capacity=capacity)


def seal(bundle_path, fits, output):
    bundle, protocol = verify_bundle(bundle_path)
    output = Path(output)
    rows, gates = [], set()
    for budget in ("10", "25", "100"):
        for name in MODELS:
            path = Path(fits) / f"labels-{budget}" / name / "report.json"
            report = read_json(path)
            if "capacity" in report:
                raise ValueError("capacity comparison outputs are validation-only")
            checkpoint = path.parent / report["checkpoint"]
            gates.add(report["gate_report_sha256"])
            if (report["model"] != name or report["budget"] != budget
                    or report["bundle_sha256"] != digest(bundle_path)
                    or report["protocol_sha256"] != bundle["protocol_sha256"]
                    or digest(checkpoint) != report["checkpoint_sha256"]):
                raise ValueError("fit identity/checkpoint mismatch")
            rows.append({"model": name, "budget": budget, "report": os.path.relpath(path, output.parent),
                         "report_sha256": digest(path), "checkpoint": os.path.relpath(checkpoint, output.parent),
                         "checkpoint_sha256": report["checkpoint_sha256"]})
    if len(gates) != 1:
        raise ValueError("all twelve fits must share the same gate report")
    selection = {"protocol_sha256": bundle["protocol_sha256"], "bundle_sha256": digest(bundle_path),
                 "rows": rows, "rule": "validation macro-task AP; lower macro-task BCE breaks exact ties"}
    if output.exists():
        if read_json(output) != selection:
            raise ValueError("existing frozen selection differs; never overwrite it")
        return selection
    write_json(output, selection)
    return selection


def test_all(bundle_path, selection_path, output, *, device="cpu", tracking="online", fit_bundle_path=None):
    bundle, protocol = verify_bundle(bundle_path)
    fit_bundle_path = fit_bundle_path or bundle_path
    fit_bundle_sha = digest(fit_bundle_path)
    if Path(fit_bundle_path).resolve() != Path(bundle_path).resolve():
        fit_bundle, _ = verify_bundle(fit_bundle_path)
        train_validation = {sid: row for sid, row in bundle["samples"].items() if row["split"] != "test"}
        fit_targets = read_json(fit_bundle["target"])["records"]
        matching_targets = [row for row in read_json(bundle["target"])["records"]
                            if row["sample_id"] in train_validation]
        if (fit_bundle["gate"] or fit_bundle["protocol_sha256"] != bundle["protocol_sha256"]
                or fit_bundle["source_sha256"] != bundle["source_sha256"]
                or fit_bundle["profile"] != bundle["profile"]
                or fit_bundle["samples"] != train_validation
                or fit_targets != matching_targets
                or not set(fit_bundle["cache_sha256s"]) < set(bundle["cache_sha256s"])):
            raise ValueError("test bundle differs from the frozen train/validation cache")
    identity = runtime_identity(protocol, device)
    selection = read_json(selection_path)
    expected = {(name, budget) for name in MODELS for budget in ("10", "25", "100")}
    if (bundle["gate"] or selection["bundle_sha256"] != fit_bundle_sha
            or selection["protocol_sha256"] != bundle["protocol_sha256"]
            or len(selection["rows"]) != 12 or {(r["model"], r["budget"]) for r in selection["rows"]} != expected):
        raise ValueError("test requires the complete twelve-fit frozen selection")
    # Verify EVERY selection before opening ANY held-out feature payload.
    results_root = Path(selection_path).resolve().parent
    rows = [{**row, **{field: str(results_root / row[field]) for field in ("report", "checkpoint")}}
            for row in selection["rows"]]
    for row in rows:
        if digest(row["report"]) != row["report_sha256"] or digest(row["checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("selection artifacts changed after binding")
        report = read_json(row["report"])
        if "capacity" in report:
            raise ValueError("capacity comparison outputs are validation-only")
        if (report["model"] != row["model"] or report["budget"] != row["budget"]
                or report["bundle_sha256"] != fit_bundle_sha
                or report["checkpoint_sha256"] != row["checkpoint_sha256"]):
            raise ValueError("selection report identity mismatch")
        checkpoint = torch.load(row["checkpoint"], map_location="cpu", weights_only=True)
        if "capacity" in checkpoint:
            raise ValueError("capacity comparison checkpoints are validation-only")
        if (checkpoint["model"] != row["model"] or checkpoint["budget"] != row["budget"]
                or checkpoint["bundle_sha256"] != fit_bundle_sha
                or checkpoint["protocol_sha256"] != bundle["protocol_sha256"]
                or checkpoint["protocol"] != protocol or checkpoint["identity"] != report["identity"]):
            raise ValueError("selected checkpoint metadata differs from bound fit")
        if not protocol["fixture"] and report["identity"]["git_commit"] != identity["git_commit"]:
            raise ValueError("test must execute the exact qualified fitting revision")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    test = EventDataset(bundle_path, "test")
    test.verify_payloads()
    output.mkdir(parents=True, exist_ok=False)
    comparisons = []
    common_predictions = None
    for row in rows:
        name, budget = row["model"], row["budget"]
        model, checkpoint = restore(row["checkpoint"], device)
        if (checkpoint["model"] != name or checkpoint["budget"] != budget
                or checkpoint["bundle_sha256"] != fit_bundle_sha):
            raise ValueError("checkpoint identity differs from frozen selection")
        tracker = Tracker("test", name, budget, output / f"labels-{budget}" / name, protocol, identity, tracking)
        try:
            metrics, predictions = evaluate(model, test, protocol["training"]["batch_size"], device, name == "future_embedding_gru")
            comparable = {k: predictions[k] for k in ("sample_ids", "groups", "labels", "tasks")}
            if common_predictions is not None and comparable != common_predictions:
                raise ValueError("model evaluations do not cover identical ordered test windows")
            common_predictions = comparable
            tracker.log({k: v for k, v in metrics.items() if k != "per_task"}, 0)
            write_json(tracker.output / "predictions.json", predictions)
            result = {**row, "metrics": metrics, "wandb": tracker.identity,
                      "selection_sha256": digest(selection_path), "identity": identity}
            write_json(tracker.output / "report.json", result)
            comparisons.append(result)
            tracker.finish()
        except Exception:
            tracker.finish(False)
            raise
    # Priors are estimated ONLY from the matching training label budget.
    baselines = {}
    y, tasks = np.asarray(predictions["labels"]), np.asarray(predictions["tasks"])
    for budget in ("10", "25", "100"):
        training = EventDataset(bundle_path, "train", budget)
        totals = {}
        for sample in training:
            if sample["supervised"]:
                totals.setdefault(sample["task_id"], []).append(float(sample["label"]))
        prior = np.array([np.mean(totals[int(t)]) for t in tasks])
        logits = np.log(np.clip(prior, 1e-6, 1-1e-6) / np.clip(1-prior, 1e-6, 1-1e-6))
        baselines[budget] = event_metrics(y, logits, tasks)
    by_variant = {(r["model"], r["budget"]): r for r in comparisons}
    deltas = {b: by_variant[("future_embedding_gru", b)]["metrics"]["macro_task_average_precision"]
                 - by_variant[("causal_gru", b)]["metrics"]["macro_task_average_precision"] for b in ("10", "25", "100")}
    result = {"protocol_sha256": bundle["protocol_sha256"], "selection_sha256": digest(selection_path),
              "comparisons": comparisons, "task_prior_baselines": baselines,
              "paired_m3_minus_m2_ap": deltas,
              "scope": "one seed; grouped familiar-task split; no unseen-task claim"}
    write_json(output / "comparison.json", result)
    lines = ["# LIBERO grouped forecasting comparison", "",
             f'Data: `{protocol["dataset_repo"]}@{protocol["dataset_revision"]}`; task 4 excluded.',
             f'Protocol SHA-256: `{bundle["protocol_sha256"]}`. Selection SHA-256: `{digest(selection_path)}`.',
             "Single seed 2026; familiar-task grouped split; validation-selected checkpoints. Test windows are correlated within initial-state groups.",
             "AP and Brier score are unitless; BCE uses natural-log units. Budgets are nominal group fractions; actual labeled-window counts are shown.", "",
             "| Nominal budget | Labeled train windows | Model | Macro task AP | Macro task BCE | Macro task Brier | Test windows | W&B |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |"]
    for r in comparisons:
        m = r["metrics"]
        c = protocol["audit"]["label_budgets"][r["budget"]]
        labelled = c["positive"] + c["negative"]
        link = f'[run]({r["wandb"]["url"]})' if r["wandb"]["url"] else "disabled/offline"
        lines.append(f'| {r["budget"]}% | {labelled} | {r["model"]} | {m["macro_task_average_precision"]:.6f} | {m["macro_task_bce"]:.6f} | {m["macro_task_brier"]:.6f} | {m["windows"]} | {link} |')
    for budget, m in baselines.items():
        c = protocol["audit"]["label_budgets"][budget]
        labelled = c["positive"] + c["negative"]
        lines.append(f'| {budget}% | {labelled} | training task-prior baseline | {m["macro_task_average_precision"]:.6f} | {m["macro_task_bce"]:.6f} | {m["macro_task_brier"]:.6f} | {m["windows"]} | — |')
    lines.extend(["", "M3 minus M2 macro task AP (paired identical test windows; point estimates only):", ""])
    lines.extend(f'- {budget}% nominal labels: {delta:+.6f}' for budget, delta in deltas.items())
    (output / "comparison.md").write_text("\n".join(lines) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("single-video", "fit-all", "fit-one", "seal", "test"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    parser.add_argument("--tracking", default="online", choices=("online", "offline", "disabled"))
    parser.add_argument("--gate-report", type=Path)
    parser.add_argument("--capacity-plan", type=Path, help="opt-in validation-only width/depth and monitoring plan")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--fit-bundle", type=Path, help="separately frozen train/validation bundle")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--budget", choices=("10", "25", "100"))
    parser.add_argument("--fits", type=Path)
    parser.add_argument("--resume", action="store_true", help="reuse verified completed fits; preserve failed attempts")
    args = parser.parse_args(argv)
    kwargs = dict(device=args.device, tracking=args.tracking)
    if args.capacity_plan is not None and args.command not in ("single-video", "fit-one"):
        parser.error("--capacity-plan is only available for single-video and fit-one")
    if args.command == "single-video":
        if args.model is not None and args.capacity_plan is None:
            parser.error("single-video --model requires --capacity-plan")
        result = single_video(args.bundle, args.output, capacity_plan=args.capacity_plan, model=args.model, **kwargs)
    elif args.command in ("fit-all", "fit-one"):
        if args.gate_report is None:
            parser.error(args.command + " requires --gate-report")
        if args.command == "fit-all":
            result = fit_all(args.bundle, args.gate_report, args.output, resume=args.resume, **kwargs)
        else:
            if args.model is None or args.budget is None:
                parser.error("fit-one requires --model and --budget")
            result = fit_one(args.bundle, args.gate_report, args.output, args.model, args.budget,
                             resume=args.resume, capacity_plan=args.capacity_plan, **kwargs)
    elif args.command == "seal":
        if args.fits is None:
            parser.error("seal requires --fits")
        result = seal(args.bundle, args.fits, args.output)
    else:
        if args.selection is None:
            parser.error("test requires --selection")
        result = test_all(args.bundle, args.selection, args.output, fit_bundle_path=args.fit_bundle, **kwargs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
