"""Bounded candidate registry and validation-only selection seals for the raw campaign."""

import argparse
import json
from pathlib import Path

from .raw_compare import check, deployment_threshold, paired
from .video.collection import digest


COHORTS = {
    140: ("6bf2ad09790f1d85409c7b5e8eb62c1fffd976e1ba46c2633ea6ecb074bac991",
          "b454a9a3538b494919f3f64c12819e72879243115007e7ea9a1ed581f20b0711"),
    190: ("d94ca0ca8f1a5706ea93f2eb50e6ba9e064b159bc5077a8814edf2217096bf4a",
          "a4da3c7ecde0fc4e55257c626976febe5c3c731033412221caba372d37f9c6f3"),
    280: ("aa391b5962f3cd2d8f69d863d4af46384c2d0b58c0392461d21a2613671925ea",
          "2d836b982df402bf701f4f91cda39da1a4aaf554f7734d95a3943599038c9179"),
}


def registry():
    runs = {}

    def add(path, family, seed=2026, scenes=140, horizon=64, gpu=3090, **overrides):
        defaults = dict(arm=Path(path).name, seed=seed, horizon_frames=horizon,
                        manifest_sha256=COHORTS[scenes][0], labels_sha256=COHORTS[scenes][1],
                        hardware=f"NVIDIA GeForce RTX {gpu}", epochs=40, patience=8, batch_size=8,
                        precision="bf16-mixed", lr=.0001, weight_decay=.01, tokens=2048,
                        depth=2, hidden=4528, dropout=.1, coefficient=1.)
        runs[path] = (family, defaults | overrides)

    for seed in (2026, 2027, 2028):
        base = "production" if seed == 2026 else f"followups/seed{seed}"
        suffix = "" if seed == 2026 else f"-seed{seed}"
        for arm in ("raw", "aux"):
            add(f"{base}/{arm}", "primary", seed, gpu=4090)
        add(f"{base}/pooled", "pooled", seed)
        for size in (50, 140):
            add(f"followups/extra{size}{suffix}/pooled", "pooled_scale", seed, 140 + size)
        for h in (16, 32, 96):
            add(f"horizons/h{h}-seed{seed}/pooled", "pooled_horizons", seed, horizon=h)
    for arm in ("raw", "aux"):
        add(f"horizons/h32-seed2026/{arm}", "raw_horizon", horizon=32, gpu=4090)
    add("followups/extra50/raw", "raw_190", scenes=190, gpu=4090)
    add("followups/extra140/raw", "raw_280", scenes=280)
    add("followups/bs1match/raw", "raw_280")
    for weight in (10, 100):
        add(f"followups/lambda{weight}/aux", "weights", coefficient=weight)
    add("followups/narrow/pooled", "narrow", hidden=512)
    add("followups/shallow/raw", "shallow", depth=1, gpu=4090)
    return runs


def verify(fit, expected):
    config, _, best = check(fit)
    # Original version hard-coded these three constructor defaults.
    actual = dict(depth=2, hidden=4528, dropout=.1) | config
    mismatch = {k: actual.get(k) for k, v in expected.items() if actual.get(k) != v}
    if mismatch:
        raise ValueError(f"unexpected protocol in {fit}: {mismatch}")
    for key in ("manifest", "labels"):
        if digest(Path(config[key])) != expected[key + "_sha256"]:
            raise ValueError(f"changed {key} in {fit}")
    if fit.name == "aux":
        reference = fit.parent.parent / "bs1match/raw" if "lambda" in fit.parent.name else fit.with_name("raw")
        paired(reference, fit)
    return dict(selection=digest(fit / "selection.json"), deployment_threshold=deployment_threshold(fit),
                observed_threshold=best["val_threshold"], epoch=best["epoch"],
                validation_pre_ap=best["val_preonset_ap"], revision=config["git"], protocol=expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--families", nargs="+", default=[])
    parser.add_argument("--seal", type=Path)
    args = parser.parse_args()
    runs = registry()
    if set(args.families) - {family for family, _ in runs.values()} or bool(args.families) != bool(args.seal):
        parser.error("provide known whole families together with a new seal path")
    entries = {}
    for path, (family, expected) in runs.items():
        fit = (args.root / path).resolve()
        print(family, path, "selected" if (fit / "selection.json").exists() else "pending")
        if family in args.families:
            entries[str(fit)] = dict(family=family, **verify(fit, expected))
    if args.seal:
        with args.seal.open("x") as stream:
            json.dump(entries, stream, indent=2, sort_keys=True, allow_nan=False)
        print(digest(args.seal), args.seal)


if __name__ == "__main__":
    main()
