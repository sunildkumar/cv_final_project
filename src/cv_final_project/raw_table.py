"""Export completed validation fits without opening any test predictions."""
import argparse
import csv
from pathlib import Path

from .raw_compare import check, deployment_threshold, summarize
from .raw_sensitivity import score, shifted
from .raw_train import read, write_csv
from .task3_data import inventory
from .task3_monitor import monitor_rows


def validation(fit):
    config, history, best = check(fit)
    rows = monitor_rows(inventory(config["manifest"]), config["labels"])
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    onsets, _ = shifted(val, 0.)
    with (fit / "predictions.csv").open() as stream:
        predictions = list(csv.DictReader(stream))
    threshold = deployment_threshold(fit)
    active = score(predictions, onsets, threshold, config["horizon_frames"])
    result = summarize(fit)
    result.update(revision=config["git"], hardware=config["hardware"], arm=config["arm"],
                  depth=config.get("depth", 2), hidden=config.get("hidden", 4528) if config["arm"] == "pooled" else "",
                  parameters=config["parameters"], coefficient=config["coefficient"] if config["arm"] == "aux" else 0,
                  train_episodes=len(train), train_scenes=len({r["scene_id"] for r in train}),
                  updates=best["step"], best_train_ap=best["train_ap"], best_train_bce=best["train_bce"],
                  best_val_bce=best["val_bce"], best_val_preonset_bce=best["val_preonset_bce"],
                  initial_ratio=read(fit / "initial.json").get("probe_ratio", ""),
                  seconds=sum(r["epoch_seconds"] for r in history), wandb=read(fit / "wandb.json")["url"])
    result.update({"deployment_" + k: v for k, v in active.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("fits", nargs="+", type=Path)
    args = parser.parse_args()
    write_csv(args.output, [validation(fit) for fit in args.fits])


if __name__ == "__main__":
    main()
