"""Independent read-only reconstruction for the sealed pooled horizon tests."""

import argparse, csv, hashlib, json, math, statistics
from collections import defaultdict
from pathlib import Path

SEAL = "b004325ddb2aed7529dc2333032e096b11ac3fd6821630466f23a9e1cf156329"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def indexed(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    d = {r["episode_id"]: r for r in rows}
    if len(d) != len(rows):
        raise ValueError("duplicate episode")
    return d


def ap(pairs):
    counts = defaultdict(lambda: [0, 0])
    for score, y in pairs:
        counts[score][0] += int(y)
        counts[score][1] += 1
    tp = n = 0
    total = 0.0
    for p in sorted(counts, reverse=True):
        pos, k = counts[p]
        tp += pos
        n += k
        total += pos * tp / n
    return total / tp


def credit(values, frame, horizon, minimum, gaussian):
    if frame is None:
        return 0.0
    lo = (frame + minimum) / 20
    hi = (frame + horizon) / 20
    if not gaussian or min(values) == max(values):
        return statistics.mean(
            (lo <= v if minimum else lo < v) and v <= hi for v in values
        )
    mu = statistics.mean(values)
    scale = statistics.stdev(values) * math.sqrt(2)
    return 0.5 * (math.erf((hi - mu) / scale) - math.erf((lo - mu) / scale))


def reconstruct(scores, onsets, repeats, t, h):
    first = {}
    all_rows = []
    before = []
    for (e, f), p in scores.items():
        if not 0 <= p <= 1:
            raise ValueError("invalid probability")
        o = onsets[e]
        pair = (p, o is not None and o <= (f + h) / 20)
        all_rows.append(pair)
        if o is None or f / 20 < o:
            before.append(pair)
        if p >= t:
            first[e] = min(f, first.get(e, f))
    failed = [e for e, v in onsets.items() if v is not None]
    r = dict(
        ap=ap(all_rows),
        preonset_ap=ap(before),
        windows=len(all_rows),
        preonset_windows=len(before),
        failures=len(failed),
        successes=len(onsets) - len(failed),
        false_alarms=sum(onsets[e] is None for e in first),
    )
    for mode in ["hard", "empirical", "gaussian"]:
        es = failed if mode == "hard" else [e for e in failed if repeats[e]]
        for minimum in [0, 16]:
            vals = [
                credit(
                    [onsets[e]] if mode == "hard" else repeats[e],
                    first.get(e),
                    h,
                    minimum,
                    mode == "gaussian",
                )
                for e in es
            ]
            if mode == "hard":
                r["timely_ge_16_frames" if minimum else "timely"] = sum(vals)
            else:
                r[mode + ("_timely_ge_08_credit" if minimum else "_timely_credit")] = (
                    statistics.mean(vals)
                )
    return r


def cohort(manifest, labels, five):
    m, l, v = map(indexed, [manifest, labels, five])
    onsets = {}
    repeats = {}
    keys = set()
    for e, r in m.items():
        if r["split"] != "test":
            continue
        if int(r["scene_id"]) < 170:
            raise ValueError("unexpected test scene")
        if r["first_success_frame"] is None:
            if l[e]["onset"] is None:
                continue
            if (
                any(x[e]["video_sha256"] != r["video_sha256"] for x in [l, v])
                or len(v[e]["seconds"]) != 5
            ):
                raise ValueError("wrong labels")
            onsets[e] = l[e]["onset"]
            repeats[e] = [x for x in v[e]["seconds"] if x is not None]
        else:
            onsets[e] = None
        keys.update((e, f) for f in range(15, r["frames"] - 1, 16))
    return m, onsets, repeats, keys


def audit(root, manifest, labels, five, table, intervals):
    seal = root / "seals/pooled-horizons.json"
    if digest(seal) != SEAL:
        raise ValueError("unreleased catalog")
    m, onsets, repeats, keys = cohort(manifest, labels, five)
    with table.open() as stream:
        ref = {
            (int(r["seed"]), float(r["train_seconds"]), float(r["score_seconds"])): r
            for r in csv.DictReader(stream)
            if r["arm"] == "pooled"
        }
    results = {}
    for name, entry in json.loads(seal.read_text()).items():
        d = Path(name)
        test = d.with_name("pooled-test")
        if digest(d / "selection.json") != entry["selection"]:
            raise ValueError("selection changed")
        config = json.loads((test / "config.json").read_text())
        if config["catalog_sha256"] != SEAL:
            raise ValueError("wrong scoring catalog")
        with (test / "predictions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        scores = {
            (r["episode_id"], int(r["cutoff_frame"])): float(r["score"]) for r in rows
        }
        if scores.keys() != keys or len(rows) != len(keys):
            raise ValueError("wrong test support")
        native = entry["protocol"]["horizon_frames"]
        for h in {native, 64}:
            k = (entry["protocol"]["seed"], native / 20, h / 20)
            r = reconstruct(scores, onsets, repeats, entry["deployment_threshold"], h)
            for key, value in r.items():
                if not math.isclose(value, float(ref[k][key]), abs_tol=1e-10):
                    raise ValueError((k, key, value, ref[k][key]))
            results[k] = r
    if len(results) != 21:
        raise ValueError("incomplete horizon matrix")
    with intervals.open() as stream:
        paired = {
            r["metric"]: float(r["delta"])
            for r in csv.DictReader(stream)
            if r["arm"] == "pooled"
            and float(r["train_seconds"]) == 4.8
            and r["seeds"] == "2026+2027+2028"
        }
    for metric, key, denom in [
        ("pre_ap", "preonset_ap", None),
        ("timely", "timely", "failures"),
        ("gaussian_credit", "gaussian_timely_credit", None),
        ("success_alarms", "false_alarms", "successes"),
    ]:

        def value(seed, h):
            r = results[seed, h, 3.2]
            return r[key] / (r[denom] if denom else 1)

        delta = statistics.mean(
            value(s, 4.8) - value(s, 3.2) for s in range(2026, 2029)
        )
        if not math.isclose(delta, paired[metric], abs_tol=1e-10):
            raise ValueError((metric, delta))
        print(metric, delta)
    print("Verified 21 native/common rows across 12 sealed fits")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "manifest", "labels", "five", "table", "intervals"):
        p.add_argument(key, type=Path)
    audit(**vars(p.parse_args()))
