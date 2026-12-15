"""Measure cross-device forecast changes without replacing the frozen evidence."""

import argparse, json
from pathlib import Path
import numpy as np
from cv_final_project.state_cache import read, checked
from cv_final_project.state_probes import load, cat, predict, errors

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)
root = p.parse_args().root
sub = root / "one"
replay = read(sub / "hidden-cache.json")["replay"]
val = [r for r in load(root, "one") if r["scene"][0] >= 140]
for r in val:
    e = r["eid"][0]
    with checked(sub / "replayed-forecast" / (e + ".npz"), replay[e]["sha256"]) as z:
        for k in z.files:
            r[k + "_alt"] = z[k]
y = cat(val, "state", slice(4, None))[:, 1]
for k in ("pooled", "grid"):
    print(k, "max relative L2", max(r["relative_l2"][k] for r in replay.values()))
    for name in ("current", "refit", "concat"):
        folder = sub / ("decoders" if name == "current" else "refit-models")
        with np.load(folder / f"{k}-{name}.npz") as m:
            zs = []
            for suffix in ("_forecast", "_alt"):
                x = cat(val, k + suffix)
                if name == "concat":
                    x = np.column_stack([cat(val, k, slice(None, -4)), x])
                zs.append(predict(m, x))
        print(
            k,
            name,
            "MAE change cm",
            errors(y, zs[1]).mean() - errors(y, zs[0]).mean(),
            "mean prediction distance cm",
            errors(*zs).mean(),
        )
