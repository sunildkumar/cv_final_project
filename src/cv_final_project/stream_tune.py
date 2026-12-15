"""Two-second bottle development study with nested tuning and scene cross-fitting."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from .stream_tune_data import load_data, standardize, LABELS_SHA256, POOLED_INDEX_SHA256
from .stream_tune_models import Predictor, Classifier
from .stream_tune_loop import fit, score, class_weights, _score_predictor

METHODS = ("current", "direct", "transformer", "mlp", "guided", "cvae")
SEEDS = (2026, 2027, 2028)
# lr, weight decay, hidden width, dropout
PROFILES = (
    (.0003, .01, 128, .10),
    (.0001, .01, 128, .10),
    (.0010, .01, 128, .10),
    (.0003, .01, 64, .10),
    (.0003, .01, 256, .10),
    (.0003, .10, 128, .35),
    (.0003, .01, 128, .00),
    (.0001, .05, 256, .25),
    (.0003, .01, 128, .10),
    (.0003, .01, 128, .10),
)


def candidates(kind):
    choices = []
    for i, (lr, wd, width, drop) in enumerate(PROFILES):
        beta = {"guided": 1., "cvae": .01}.get(kind, 0.)
        if beta and i in (6, 7):
            # Vary only KL weight in these two trials against the anchor.
            lr, wd, width, drop = PROFILES[0]
            beta *= .01 if i == 6 else .1
        depth = (2 if i == 8 else 3 if i == 9 else 1) if kind in ("current", "pair") else (
            1 if i == 8 else 4 if i == 9 else 2)
        choices.append(dict(depth=depth, lr=lr, wd=wd, width=width, dropout=drop, seed=2026,
                            batch=256, beta=beta))
    return choices


def folds(scene, mask, seed):
    ids = torch.unique(scene[mask]).cpu().numpy()
    for chunk in np.array_split(np.random.default_rng(seed).permutation(ids), 3):
        hold = torch.isin(scene, torch.as_tensor(chunk, device=scene.device))
        yield mask & ~hold, mask & hold


def subset(data, mask, second, predictor=False):
    idx = mask.nonzero(as_tuple=True)[0]
    x = data["x"][idx]
    inputs = None if second is None else second[idx]
    y = data["y"][idx]
    return (x, inputs, data["future"][idx], y) if predictor else (x, inputs, y)


@torch.no_grad()
def predict(model, data, mask):
    model.eval()
    grid = data["grid"]
    return torch.cat([model.predict(data["x"][i], None if grid is None else grid[i])
                      for i in mask.nonzero(as_tuple=True)[0].split(1024)])


def make_model(kind, cfg, device):
    cls = Classifier if kind in ("current", "direct", "pair") else Predictor
    return cls(kind, cfg["width"], cfg["dropout"], cfg["seed"], cfg["depth"]).to(device)


def save_json(path, value):
    with path.open("x") as f:
        json.dump(value, f, allow_nan=False, indent=2)


class Study:
    def __init__(self, method, raw, out, log, budget=20):
        self.method = method
        self.forecast = method not in ("direct", "current")
        self.raw, self.out, self.log, self.budget = raw, out, log, budget
        self.device = raw["x"].device

    def train(self, tag, kind, train, val, cfg, oracle=None, fixed_epochs=None):
        model = make_model(kind, cfg, self.device)
        is_pred = isinstance(model, Predictor)
        cfg = dict(cfg)
        print(tag, cfg, flush=True)
        with (self.out / (tag + ".jsonl")).open("x") as stream:
            def record(row):
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                self.log({f"{tag}/{k}": v for k, v in row.items()})
            epoch, hist = fit(model, train, val, cfg, predictor=is_pred, oracle=oracle,
                              epochs=fixed_epochs or self.budget, fixed=fixed_epochs is not None,
                              log=record)
        model.eval().requires_grad_(False)
        result = dict(tag=tag, cfg=cfg, epoch=epoch, metrics=hist[epoch-1],
                      parameters=sum(p.numel() for p in model.parameters()))
        if fixed_epochs is not None and "fold" not in tag:
            torch.save(dict(state=model.state_dict(), **result), self.out / (tag + ".pt"))
        return model, result

    def select(self, role, kind, train, val, oracle=None):
        best = None
        trials = []
        for i, cfg in enumerate(candidates(kind)):
            model, trial = self.train(f"{role}{i}", kind, train, val, cfg, oracle)
            trials.append(trial)
            metrics = trial["metrics"]
            value = -metrics["val_mse"] if isinstance(model, Predictor) else metrics["val_macro_f1"]
            if best is None or value > best[0]:
                best = value, model, trial
        # Extend an edge only if the largest width improves both fit and tuning.
        metric = "mse" if role == "pred" else "loss"
        anchor, large = trials[0]["metrics"], trials[4]["metrics"]
        if all(large[f"{split}_{metric}"] < anchor[f"{split}_{metric}"]
               for split in ("train", "val")) and best[2]["cfg"]["width"] == 256:
            cfg = dict(best[2]["cfg"], width=384)
        else:
            cfg = dict(best[2]["cfg"], width=48 if best[2]["cfg"]["width"] <= 128 else 96,
                       dropout=max(.25, best[2]["cfg"]["dropout"]))
        model, trial = self.train(role + "10", kind, train, val, cfg, oracle)
        trials.append(trial)
        metrics = trial["metrics"]
        value = -metrics["val_mse"] if role == "pred" else metrics["val_macro_f1"]
        if value > best[0]:
            best = value, model, trial
        save_json(self.out / (role + ".json"), trials)
        return best[1], best[2]

    def tune(self):
        fit_mask = self.raw["inner"]
        hold = self.raw["train"] & ~fit_mask
        data = standardize(self.raw, fit_mask)
        def split(second, predictor=False):
            return tuple(subset(data, mask, second, predictor) for mask in (fit_mask, hold))
        selection = {}
        second = data["grid"]
        if self.forecast:
            teacher, selection["teacher"] = self.train(
                "teacher", "pair", *split(data["future"]), candidates("pair")[0])
            predictor, selection["predictor"] = self.select(
                "pred", self.method, *split(second, True), oracle=teacher)
            second = torch.zeros_like(data["x"])
            second[data["train"]] = predict(predictor, data, data["train"])
        _, selection["classifier"] = self.select(
            "head", "pair" if self.forecast else self.method, *split(second))
        save_json(self.out / "selection.json", selection)
        return selection

    def refit(self, tag, kind, train, selected, seed, oracle=None):
        cfg = dict(selected["cfg"], seed=seed)
        return self.train(tag, kind, train, None, cfg, oracle, selected["epoch"])

    def crossfit(self, data, selected, seed):
        mask = self.raw["train"]
        result = torch.zeros_like(data["x"])
        seen = torch.zeros_like(mask)
        for i, (fit_mask, hold) in enumerate(folds(data["scene"], mask, seed)):
            fold = standardize(self.raw, fit_mask)
            tag = f"s{seed}-fold{i}"
            oracle = None
            if self.method == "guided":
                oracle, _ = self.refit(tag + "-teacher", "pair", subset(fold, fit_mask, fold["future"]),
                                       selected["teacher"], seed)
            model, _ = self.refit(tag, self.method, subset(fold, fit_mask, fold["grid"], True),
                                  selected["predictor"], seed, oracle)
            raw_forecast = predict(model, fold, hold) * fold["scale"] + fold["mean"]
            result[hold] = (raw_forecast - data["mean"]) / data["scale"]
            seen[hold] = True
            del fold, model
        if not torch.equal(mask, seen):
            raise ValueError("incomplete cross-fit predictions")
        return result

    def run_seed(self, data, selection, seed):
        tag = f"s{seed}"
        train = data["train"]
        val = ~train
        weights = class_weights(data["y"][train])
        output = {}
        arrays = {k: data[k][val].cpu().numpy() for k in ("row", "scene", "y")}
        second = data["grid"]
        if self.forecast:
            teacher, output["teacher"] = self.refit(
                tag + "-teacher", "pair", subset(data, train, data["future"]), selection["teacher"], seed)
            pred, output["predictor"] = self.refit(
                tag + "-pred", self.method, subset(data, train, second, True), selection["predictor"], seed, teacher)
            output["forecast"] = _score_predictor(pred, subset(data, val, second, True),
                                                  teacher, selection["predictor"]["cfg"]["beta"])
            output["oracle"], _ = score(teacher, subset(data, val, data["future"]), weights)
            second = predict(pred, data, torch.ones_like(train))
            output["copy_mse"] = (data["x"][val] - data["future"][val]).square().mean().item()
        for strategy in (("standard", "oof") if self.forecast else ("standard",)):
            inputs = second if strategy == "standard" else self.crossfit(data, selection, seed)
            classifier, details = self.refit(
                tag + "-" + strategy, "pair" if self.forecast else self.method,
                subset(data, train, inputs), selection["classifier"], seed)
            # Both classifiers see exactly the same full-fit forecasts on validation.
            metrics, probs = score(classifier, subset(data, val, second), weights)
            output[strategy] = dict(fit=details, validation=metrics)
            arrays[strategy] = probs.cpu().numpy()
            self.log({f"{tag}/{strategy}_{k}": v for k, v in metrics.items()})
        np.savez(self.out / (tag + ".npz"), **arrays)
        save_json(self.out / (tag + ".json"), output)
        print(tag, output["standard"]["validation"], flush=True)
        return output

    def execute(self):
        selection = self.tune()
        data = standardize(self.raw, self.raw["train"])
        torch.save({k: data[k] for k in ("mean", "scale", "grid_mean", "grid_scale")},
                   self.out / "norm.pt")
        return [self.run_seed(data, selection, seed) for seed in SEEDS]


def main():
    import wandb
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    for arg in ("pilot", "pooled", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--qualify", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected one admitted GPU")
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    raw = load_data(args.pilot, args.pooled, device, spatial=args.method in ("direct", "transformer"))
    out = args.out
    config = dict(method=args.method, candidates=candidates(args.method),
                  head=candidates("pair" if args.method not in ("current","direct") else args.method),
                  extension="conditional width 384 or regularized smaller profile",
                  seed=2026, refits=SEEDS, horizon=40, epochs=20, folds=3, batch=256,
                  loss="weighted CE or MSE plus KL", optimizer="AdamW", precision="FP32",
                  selection="min inner MSE then max inner macro-F1", torch=str(torch.__version__),
                  labels=LABELS_SHA256, pooled=POOLED_INDEX_SHA256, gpu=torch.cuda.get_device_name(),
                  git=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip())
    save_json(out / "config.json", config)
    print("Loaded and verified", flush=True)
    if args.qualify:
        # Exercise the full shapes and a train/held-out pass at maximum width.
        d = standardize(raw, raw["inner"])
        cfg = dict(candidates(args.method)[0], width=384)
        kind = args.method
        pred = kind not in ("current","direct")
        oracle = make_model("pair", candidates("pair")[0], device).eval().requires_grad_(False)
        m = make_model(kind, cfg, device)
        a, b = [subset(d, mask, d["grid"], pred) for mask in
                (d["inner"], d["train"] & ~d["inner"])]
        before = [p.detach().clone() for p in m.parameters()]
        _, log = fit(m, a, b, cfg, predictor=pred, oracle=oracle, epochs=1)
        peak = torch.cuda.max_memory_allocated()
        if peak >= 18 * 2**30 or not any(not torch.equal(p, q) for p,q in zip(before,m.parameters())):
            raise RuntimeError("capacity or update check failed")
        save_json(out/"qualified.json", dict(peak=peak, log=log))
    else:
        name = f"tune-{args.method}-bottle-h2-seed2026-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        with wandb.init(entity="cv-final-project", project="libero-forecasting", name=name,
                        config=config, dir=str(out.resolve()), mode="online") as run:
            print(run.url, flush=True)
            results = Study(args.method, raw, out, run.log).execute()
            save_json(out / "results.json", dict(seeds=results, url=run.url))
    print("SUCCESS")


if __name__ == "__main__":
    main()
