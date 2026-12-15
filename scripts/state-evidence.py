"""Publish compact validation metrics, fitted penalties and W&B lineage."""

import argparse, csv, json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)
p.add_argument("out", type=Path)
p.add_argument("arms", nargs="+")
a = p.parse_args()
rows = []
for arm in a.arms:
    for report in ["hidden"] if arm == "zero" else ["results", "refit", "hidden"]:
        obj = json.loads((a.root / arm / (report + ".json")).read_text())
        for k, r in obj["metrics"].items():
            if arm == "hundred" and report == "results" and not k.endswith("/forecast"):
                continue
            feature, method = k.split("/")
            decoder = {
                "copy": "current",
                "forecast": "current",
                "oracle": "current",
            }.get(method, method)
            fit = obj["tuning"].get(feature + "-" + decoder, {})
            rows.append(
                dict(
                    arm=arm,
                    method=k,
                    alpha=fit.get("alpha"),
                    train_examples=fit.get("n"),
                    git=obj["config"]["git"],
                    wandb=obj["wandb"],
                    **r,
                )
            )
with a.out.open("w") as f:
    writer = csv.DictWriter(
        f, sorted(set().union(*(r.keys() for r in rows))), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
