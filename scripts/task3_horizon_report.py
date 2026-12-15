"""Tabulate sealed horizon campaigns, one row per model plus one clock per group."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def run_link(path):
    run, = (path / "wandb").glob("run-*")
    return "https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/" + run.name.split("-")[-1]


def group_rows(root, cohort, frames):
    folder = root / cohort / f"h{frames}"
    plan = read(folder / "plan.json")
    seal = read(folder / "frozen-selections.json")
    expected = {"-".join(map(str, variant)) for variant in plan["fits"]}
    if set(seal) != expected or plan["horizon_frames"] != frames:
        raise ValueError(f"incomplete selections in {folder}")
    val = {name: read(folder / name / "metrics.json") for name in seal}
    best = max(sorted(val), key=lambda name: val[name]["ap"])
    for name in ["clock", *sorted(seal)]:
        clock = name == "clock"
        source = best if clock else name
        prefix = "clock_" if clock else ""
        fit = folder / source
        test = folder / (source + "-test")
        selection = fit / "selection.json"
        if hashlib.sha256(selection.read_bytes()).hexdigest() != seal[source]:
            raise ValueError(f"selection changed in {fit}")
        selected = read(selection)
        if read(test / "config.json")["checkpoint_hash"] != selected["checkpoint_hash"]:
            raise ValueError(f"test checkpoint mismatch in {test}")
        with (fit / "history/version_0/metrics.csv").open() as stream:
            epochs = [r for r in csv.DictReader(stream) if r["val_ap"]]
        epoch = int(max(epochs, key=lambda r: float(r["val_ap"]))["epoch"]) + 1
        metrics = read(test / "metrics.json")
        row = dict(cohort=cohort, seconds=frames / 20, model=name, selected=int(name == best),
                   revision=plan["git"], epoch="" if clock else epoch, total_epochs="" if clock else len(epochs),
                   val_ap=val[source][prefix + "ap"], val_false_alarms=val[source][prefix + "false_alarms"])
        for key in ("threshold windows positives ap matched_time_ap accuracy balanced_accuracy "
                    "preonset_windows preonset_positives preonset_ap successes failures false_alarms "
                    "too_early timely late missed").split():
            row[key] = metrics.get(prefix + key, "") if key == "preonset_ap" else metrics[prefix + key]
        for key in ("pairs", "mse", "persistence_mse", "skill"):
            row["aux_" + key] = "" if clock else metrics.get(f"future_{frames // 16}_{key}", "")
        row.update(fit_url="" if clock else run_link(fit), test_url="" if clock else run_link(test))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", nargs="+", type=int, default=[0, 16, 32, 48, 64, 96])
    args = parser.parse_args()
    rows = [row for cohort in ("original", "moderate") for frames in args.frames
            for row in group_rows(args.root, cohort, frames)]
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
