"""Export aggregate validation evidence and a post hoc endpoint drift check."""

import argparse, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from cv_final_project.state_probes import errors, OBJECTS, digest

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)
p.add_argument("out", type=Path)
p.add_argument("arms", nargs="+")
a = p.parse_args()
rows = []
for arm in a.arms:
    sub = a.root / arm
    report = json.loads((sub / "results.json").read_text())
    path = sub / "predictions.csv"
    if digest(path) != report["predictions_sha256"]:
        raise ValueError(path)
    values = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            values[r["features"] + "/" + r["method"]].append(
                [float(r[k]) for k in ("bx", "by", "bz", "gx", "gy", "gz", "drawer")]
            )
    actual = errors(values["control/truth"], values["control/current_truth"])
    for key, metrics in report["metrics"].items():
        if arm != "one" and not key.endswith("/forecast"):
            continue
        rows.append(dict(arm=arm, method=key, **metrics))
        if key.endswith("/forecast"):
            drift = errors(values[key], values[key.replace("/forecast", "/copy")])
            for j, obj in enumerate(OBJECTS):
                stable = actual[:, j] < 2
                print(
                    arm,
                    key,
                    obj,
                    int(stable.sum()),
                    float((drift[stable, j] >= 2).mean()),
                )
with a.out.open("w") as f:
    w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
