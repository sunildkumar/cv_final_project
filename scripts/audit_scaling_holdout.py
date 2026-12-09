"""Reconstruct only the released seven pooled or eight scaling test fits."""

import argparse, csv, json, math
from pathlib import Path
from audit_pooled_holdout import ap, cohort, digest, reconstruct

SEAL = "0d406a734ce444cff184802b377c49b4f1a43b4f0dbcb8053ec409e99829c4eb"


def audit(root, manifest, labels, five, table, include_raw=False):
    seal = root / "seals/scaling-narrow.json"
    if digest(seal) != SEAL:
        raise ValueError("wrong release")
    m, onsets, repeats, keys = cohort(manifest, labels, five)
    with table.open() as stream:
        ref = {str(Path(r["fit"]).resolve()): r for r in csv.DictReader(stream)}
    seen = 0
    for name, entry in json.loads(seal.read_text()).items():
        d = Path(name)
        if d.name == "raw" and not include_raw:
            continue
        test = d.with_name(d.name + "-test")
        if digest(d / "selection.json") != entry["selection"]:
            raise ValueError("changed selection")
        if json.loads((test / "config.json").read_text())["catalog_sha256"] != SEAL:
            raise ValueError("changed catalog")
        with (test / "predictions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        scores = {
            (r["episode_id"], int(r["cutoff_frame"])): float(r["score"]) for r in rows
        }
        if scores.keys() != keys or len(rows) != len(keys):
            raise ValueError("wrong test support")
        r = reconstruct(scores, onsets, repeats, entry["deployment_threshold"], 64)
        for pre in (False, True):
            pairs = []
            for (e, f), p in scores.items():
                o = onsets[e]
                if f + 64 >= m[e]["frames"] or (pre and o is not None and o <= f / 20):
                    continue
                pairs.append((p, o is not None and o <= (f + 64) / 20))
            r["test_observed_native_pre_ap" if pre else "test_observed_native_ap"] = ap(
                pairs
            )
        for k, v in r.items():
            if not math.isclose(v, float(ref[str(d.resolve())][k]), abs_tol=1e-10):
                raise ValueError((name, k, v))
        seen += 1
    if seen != 7 + include_raw:
        raise ValueError("incomplete catalog")
    print("Verified", seen, "scaling fits")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "manifest", "labels", "five", "table"):
        p.add_argument(key, type=Path)
    p.add_argument("--include-raw", action="store_true")
    audit(**vars(p.parse_args()))
