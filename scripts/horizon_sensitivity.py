"""Independent frame-level audit and support sensitivity for both collections."""
import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import json
import math
import struct
from pathlib import Path

HORIZONS = (0, 16, 32, 48, 64, 96)


def check(condition, context):
    if not condition:
        raise ValueError(context)


def load(path):
    return json.loads(path.read_text())


def inventory(manifest, labels):
    rows = list(map(json.loads, manifest.read_text().splitlines()))
    annotations = list(map(json.loads, labels.read_text().splitlines()))
    by_id = {r["episode_id"]: r for r in annotations}
    check(len(by_id) == len(annotations), "duplicate label")
    result = defaultdict(dict)
    check(len(rows) == len({r["episode_id"] for r in rows}) == 1000, "episode inventory")
    for r in rows:
        e, end = r["episode_id"], r["frames"] - 1
        scene = r["scene_id"]
        split = "train" if scene < 140 else "val" if scene < 170 else "test"
        check(r["split"] == split and r["fps"] == 20 and r["clip_frames"] == r["stride"] == 16, e)
        onset = None
        if r["first_success_frame"] is None:
            a = by_id.pop(e)
            check(end == 520 and a["scene_id"] == scene and a["video_sha256"] == r["video_sha256"]
                  and a["split"].replace("validation", "val") == split, e)
            onset = a["onset"]
            if onset is None:
                check(a["onset_frame"] is None, e)
                continue
            check(a["outcome"] == "failure" and 0 <= onset <= 26
                  and a["onset_frame"] == math.ceil(Decimal(str(onset))*20), e)
        else:
            check(r["first_success_frame"] == end, e)
        result[split][e] = end, onset
    check(not by_id, "orphan labels")
    return result


def support(episodes, h, mode):
    rows = {}
    for e, (end, onset) in episodes.items():
        for t in range(15, end, 16):
            if mode != "active" and t + (96 if mode == "fixed" else h) > end:
                continue
            rows[e, t] = int(onset is not None and onset <= min(t+h, end)/20)
    return rows


def pre(episodes, key):
    e, t = key
    onset = episodes[e][1]
    return onset is None or t/20 < onset


def counts(episodes, labels):
    before = [y for k, y in labels.items() if pre(episodes, k)]
    return dict(n=len(labels), positive=sum(labels.values()), pre_n=len(before), pre_positive=sum(before),
                success_n=sum(episodes[e][1] is None for e, _ in labels))


def ap(pairs):
    groups = defaultdict(Counter)
    total = 0
    for score, y in pairs:
        groups[score][y] += 1
        total += y
    if not total:
        return None
    tp = n = area = 0
    for score in sorted(groups, reverse=True):
        hits = groups[score][1]
        tp += hits
        n += hits + groups[score][0]
        area += hits * tp / n
    return area / total


def clock(train):
    n, pos = Counter(), Counter()
    for (_, t), y in train.items():
        n[t] += 1
        pos[t] += y
    return {t: (pos[t]+1)/(n[t]+2) for t in n}


def scores(path, labels, lookup):
    result = {"model": {}, "clock": {}}
    with path.open() as f:
        for r in csv.DictReader(f):
            k = r["episode_id"], int(r["cutoff_frame"])
            check(k not in result["model"] and labels[k] == int(r["label"]), (path, k))
            for source, field in (("model", "score"), ("clock", "clock_score")):
                value = float(r[field])
                check(math.isfinite(value), (path, k))
                # Recover the exact training float32 even for shortest-decimal CSV exports.
                result[source][k] = struct.unpack("f", struct.pack("f", value))[0] if source == "clock" else value
            check(abs(result["clock"][k]-lookup.get(k[1], .5)) < 1e-7, (path, k))
    check(result["model"].keys() == labels.keys(), path)
    return result


def summary(episodes, h, labels, values, threshold):
    first = {}
    peaks = {}
    for k in labels:
        e, t = k
        peaks[e] = max(peaks.get(e, -math.inf), values[k])
        if values[k] >= threshold:
            first[e] = min(first.get(e, math.inf), t)
    check(peaks.keys() == episodes.keys(), "episode entirely censored")
    good = sorted((peaks[e] for e, (_, o) in episodes.items() if o is None), reverse=True)
    leads = [Decimal(str(o))*20-first[e] if e in first else None
             for e, (_, o) in episodes.items() if o is not None]
    available = [v for v in leads if v is not None]
    out = dict(**counts(episodes, labels), ap=ap((values[k], y) for k, y in labels.items()),
               pre_ap=ap((values[k], y) for k, y in labels.items() if pre(episodes, k)),
               successes=len(good), false=sum(x >= threshold for x in good), failures=len(leads),
               missed=leads.count(None), late=sum(v <= 0 for v in available),
               timely=sum(0 < v <= h for v in available), too_early=sum(v > h for v in available))
    possible = defaultdict(list)
    bins, hits = Counter(), Counter()
    for e, t in labels:
        onset = episodes[e][1]
        if onset is not None:
            delta = Decimal(str(onset))*20-t
            possible[e].append(delta)
            if 0 < delta <= h:
                upper = 16 * math.ceil(delta / 16)
                bins[upper] += 1
                hits[upper] += int(values[e,t] >= threshold)
    for lead in range(16, 97, 16):
        out[f"windows_{lead}"] = bins[lead]
        out[f"hits_{lead}"] = hits[lead]
        out[f"early_{lead}"] = sum(v >= lead for v in available)
        out[f"timely_{lead}"] = sum(lead <= v <= h for v in available)
        out[f"eligible_{lead}"] = sum(any(lead <= v <= h for v in seq) for seq in possible.values())
    return out, math.nextafter(good[len(good)//20], math.inf)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "labels", "destination"):
        p.add_argument(arg, type=Path)
    p.add_argument("--runs", type=Path)
    p.add_argument("--horizons", type=int, choices=HORIZONS, nargs="+", default=HORIZONS)
    args = p.parse_args()
    data = inventory(args.manifest, args.labels)
    args.destination.mkdir(parents=True, exist_ok=True)
    support_rows, results = [], []
    for h in args.horizons:
        for split, episodes in data.items():
            for mode in ("observed", "fixed", "active"):
                support_rows.append(dict(h=h, split=split, mode=mode,
                                         **counts(episodes, support(episodes, h, mode))))
        if args.runs:
            results.extend(audit(args.runs/f"h{h}", data, h))
    write(args.destination/"support.csv", support_rows)
    if results:
        write(args.destination/"sensitivity.csv", results)


def audit(root, data, h):
    lookup = clock(support(data["train"], h, "observed"))
    for name, digest in load(root/"frozen-selections.json").items():
        path = root/name/"selection.json"
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, path)
        selected = load(path)
        check(selected["config"]["horizon_frames"] == h, path)
        thresholds = selected["thresholds"]
        for split in ("val", "test"):
            episodes = data[split]
            folder = root/(name if split == "val" else name+"-test")
            observed = support(episodes, h, "observed")
            active = support(episodes, h, "active")
            original = scores(folder/"predictions.csv", observed, lookup)
            full = scores(folder/"active_predictions.csv", active, lookup)
            for source, threshold in thresholds.items():
                # A second CPU forward pass can drift numerically. Preserve exact
                # primary predictions and use replay only on newly included rows.
                drift = max(abs(original[source][k]-full[source][k]) for k in observed)
                flips = sum((original[source][k] >= threshold) != (full[source][k] >= threshold)
                            for k in observed)
                check(drift < 1e-4, (folder, drift))
                def replay_ap(values):
                    return ap((values[k], y) for k, y in observed.items())
                ap_delta = abs(replay_ap(full[source]) - replay_ap(original[source]))
                full[source].update(original[source])
                for mode in ("observed", "fixed", "active"):
                    labels = support(episodes, h, mode)
                    row, boundary = summary(episodes, h, labels, full[source], threshold)
                    row.update(static_ap_delta=0., static_flips=0)
                    if name.startswith("reset-") and source == "model":
                        canonical = {k: full[source][k[0],15] for k in labels}
                        check(max(abs(canonical[k]-full[source][k]) for k in labels) <= 1.2e-7, folder)
                        row["static_ap_delta"] = abs(row["ap"]-ap((canonical[k], y) for k,y in labels.items()))
                        row["static_flips"] = sum((canonical[k]>=threshold) != (full[source][k]>=threshold)
                                                  for k in labels)
                    if mode == "observed":
                        if split == "val":
                            check(boundary == threshold, folder)
                        prefix = "" if source == "model" else "clock_"
                        metrics = load(folder/"metrics.json")
                        for field in ("ap", "pre_ap", "pre_n", "pre_positive", "false",
                                      "successes", "failures", "too_early", "timely", "late", "missed"):
                            key = prefix + dict(pre_ap="preonset_ap", pre_n="preonset_windows",
                                                pre_positive="preonset_positives",
                                                false="false_alarms").get(field, field)
                            if row[field] is None:
                                check(key not in metrics, key)
                            else:
                                check(abs(metrics[key]-row[field]) < 1e-8, (folder, key))
                        events = load(folder/"alerts.json")[source]
                        first = {}
                        for (e, t), score in original[source].items():
                            if score >= threshold:
                                first[e] = min(first.get(e, math.inf), t)
                        for e, (_, onset) in episodes.items():
                            alert = first[e]/20 if e in first else None
                            lead = None if onset is None or alert is None else float(
                                Decimal(str(onset))-Decimal(str(alert)))
                            check(events[e] == dict(onset=onset, first_alert=alert, lead=lead), e)
                    yield dict(h=h, split=split, name=name, source=source, mode=mode,
                               replay_max_delta=drift, replay_ap_delta=ap_delta, replay_crossing_changes=flips, **row)


if __name__ == "__main__":
    main()
