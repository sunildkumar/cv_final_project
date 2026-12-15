"""Apply the same fixed scene resamples to registered cross-family comparisons."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .raw_campaign import registry
from .raw_horizon_intervals import bootstrap
from .raw_train import read, write_csv


def comparisons():
    for seed in (2026, 2027, 2028):
        root = "production" if seed == 2026 else f"followups/seed{seed}"
        suffix = "" if seed == 2026 else f"-seed{seed}"
        for size in (50, 140):
            yield f"pooled_plus{size}", seed, f"followups/extra{size}{suffix}/pooled", root + "/pooled"
        yield "aux_vs_raw", seed, root + "/aux", root + "/raw"
        yield "raw_vs_pooled", seed, root + "/raw", root + "/pooled"
    for name, candidate, reference in (
        ("narrow", "followups/narrow/pooled", "production/pooled"),
        ("shallow", "followups/shallow/raw", "production/raw"),
        ("raw_plus50", "followups/extra50/raw", "production/raw"),
        ("raw_plus140", "followups/extra140/raw", "followups/bs1match/raw"),
        ("weight10", "followups/lambda10/aux", "followups/bs1match/raw"),
        ("weight100", "followups/lambda100/aux", "followups/bs1match/raw"),
        ("short_raw", "horizons/h32-seed2026/raw", "production/raw"),
        ("short_aux", "horizons/h32-seed2026/aux", "production/aux"),
        ("short_aux_vs_raw", "horizons/h32-seed2026/aux", "horizons/h32-seed2026/raw"),
    ):
        yield name, 2026, candidate, reference


def summarize(metrics):
    pairs = defaultdict(list)
    for name, seed, candidate, reference in comparisons():
        if candidate not in metrics or reference not in metrics:
            continue
        for key, values in metrics[candidate].items():
            if key == "native_observed_pre_ap" and name in ("short_raw", "short_aux"):
                continue  # Differing native horizons change both support and labels.
            pairs[name, key].append((seed, values - metrics[reference][key]))
    for (name, key), entries in pairs.items():
        groups = [[e] for e in entries] + ([entries] if len(entries) > 1 else [])
        for group in groups:
            delta = np.mean([x for _, x in group], axis=0)
            low, high = np.quantile(delta[1:], [.025, .975])
            yield dict(contrast=name, seeds="+".join(str(s) for s, _ in group), metric=key,
                       delta=delta[0], low=low, high=high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--catalog", nargs="+", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    eligible = registry()
    paths = {}
    if args.catalog:
        for catalog in args.catalog:
            for path in read(catalog):
                name = str(Path(path).relative_to(root))
                if name not in eligible or name in paths:
                    raise ValueError(f"unexpected or duplicated fit {name}")
                paths[name] = catalog
    else:
        paths = {name: None for name in eligible if (root / name / "selection.json").exists()}
    draws = np.random.default_rng(2026).multinomial(30, np.full(30, 1 / 30), size=2000)
    counts = np.vstack((np.ones(30, dtype=int), draws))
    used = {arm for _, _, a, b in comparisons() if a in paths and b in paths for arm in (a, b)}
    metrics = {name: bootstrap(root / name, args.annotations, counts, paths[name], include_observed=True)[1] for name in sorted(used)}
    write_csv(args.output, list(summarize(metrics)))


if __name__ == "__main__":
    main()
