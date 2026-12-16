"""Select and render predeclared validation cases and a blinded review packet."""

import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .bottle_horizons import EVENTS_SHA256
from .bottle_physical import PLAN_SHA256, digest, read_json
from .bottle_stream_labels import _first_terminal
from .stream_tune import save_json
from .stream_tune_data import _verify

REVIEW_SHA256 = "316b0106649462a54239fe19c0d013e10e08b01a45eff0c6e69504f0d4ae7212"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
CLASSES = ("continue", "fail", "complete")


def choose(candidates, scene_of, used_scenes, used_rows, count, rng):
    """Prefer unused global scenes, then enforce distinct scenes within a stratum."""
    shuffled = rng.permutation(candidates).tolist()
    enrolled = []
    strata_scenes = set()
    for reuse in (False, True):
        for candidate in shuffled:
            scene = scene_of(candidate)
            if candidate in used_rows or scene in strata_scenes or (scene in used_scenes and not reuse):
                continue
            enrolled.append(candidate)
            strata_scenes.add(scene)
            used_scenes.add(scene)
            used_rows.add(candidate)
            if len(enrolled) == count:
                return enrolled
    return enrolled


def metadata(events, plan):
    _verify(events, EVENTS_SHA256)
    _verify(plan, PLAN_SHA256)
    rows = {row["episode_id"]: row for row in read_json(events)["episodes"]
            if row["split"] == "validation"}
    videos = {row["episode_id"]: row for row in read_json(plan)["episodes"]
              if row["split"] == "validation"}
    if len(rows) != 150 or rows.keys() != videos.keys():
        raise ValueError("unexpected validation source video coverage")
    return rows, videos


def footage(video):
    path = Path(video["video_path"])
    _verify(path, video["video_sha256"])
    return path


def package_blind_packet(review, case_ids):
    filenames = sorted(["instructions.md", "return-instructions.md", "review-a.csv", "review-b.csv"]
                       + [f"{case_id}.mp4" for case_id in case_ids])
    archive = review.parent / "blinded-onset-review.zip"
    with ZipFile(archive, "x") as packet:
        for name in filenames:
            info = ZipInfo(f"reviewer-packet/{name}")
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            packet.writestr(info, (review / name).read_bytes())
    (review.parent / "blinded-onset-review.sha256").write_text(f"{digest(archive)}  {archive.name}\n")


def blind_packet(args):
    rows, videos = metadata(args.events, args.plan)
    _verify(args.grasp_review, REVIEW_SHA256)
    with args.grasp_review.open() as handle:
        ambiguous = {row["episode_id"] for row in csv.DictReader(handle) if row["split"] == "validation"}
    if not ambiguous <= videos.keys():
        raise ValueError("grasp review membership differs")
    subtypes, recoveries = {}, set()
    events = {}
    for key, row in rows.items():
        terminal, _ = _first_terminal(row)
        events[key] = terminal
        subtype = terminal.subtype if terminal else "censored"
        subtypes.setdefault(subtype, []).append(key)
        if subtype == "stable_upright" and row["candidates"]["miss_recoveries"]:
            recoveries.add(key)
    candidates = {name: subtypes.get(name, []) for name in (
        "unrecovered_miss", "tip", "off_target_drop", "unstable_placement")}
    candidates.update(successful_recovery=recoveries, grasp_review=ambiguous)
    rng = np.random.default_rng(2026)
    used_scenes, used_rows = set(), set()
    mapping = []
    for stratum, ids in candidates.items():
        for key in choose(sorted(ids), lambda key: rows[key]["scene_id"], used_scenes, used_rows, 3, rng):
            terminal = events[key]
            mapping.append(dict(episode_id=key, scene_id=rows[key]["scene_id"], stratum=stratum,
                                terminal_subtype=terminal.subtype if terminal else "censored",
                                terminal_frame=terminal.frame if terminal else None,
                                source_video_sha256=videos[key]["video_sha256"],
                                frames_total=videos[key]["frames_total"]))
    mapping = [mapping[i] for i in rng.permutation(len(mapping))]
    for i, item in enumerate(mapping, 1):
        item["case_id"] = f"onset-{i:02}"
    args.output.mkdir(parents=True, exist_ok=False)
    review = args.output / "reviewer-packet"
    review.mkdir()
    save_json(args.output / "analyst-unblinding.json", dict(seed=2026, mapping=mapping,
        candidate_counts={key: len(ids) for key, ids in candidates.items()}))
    template = ("case_id", "visible_subtype", "onset_first_frame", "onset_last_frame", "unavailable",
                "occluded_or_ambiguous", "later_recovery_frame", "visual_evidence", "notes")
    for name in ("review-a", "review-b"):
        with (review / f"{name}.csv").open("w", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=template)
            writer.writeheader()
            writer.writerows({"case_id": item["case_id"]} for item in mapping)
    (review / "instructions.md").write_text(
        "Watch each clip with absolute frame indices at 20 Hz. Work independently. "
        "Enter the earliest defensible evidence for a visible subtype as an inclusive frame "
        "interval, using identical bounds for an exact frame. Mark unavailable if visually "
        "undetermined. Record occlusion, evidence and any later recovery. A failed grasp "
        "requires failed lift or withdrawal without the bottle following. A tip requires a "
        "visible progressive or sustained rotation. An off-target drop requires separation "
        "and visible landing away from target. Unstable placement requires visible "
        "post-release motion or loss of support. Record unsuccessful pickup and later "
        "successful lift separately when visible.\n")
    (review / "return-instructions.md").write_text(
        "# Return your review\n\n"
        "Complete only your assigned CSV (review-a.csv or review-b.csv). Keep the anonymized "
        "case IDs unchanged. Return only the completed CSV privately to the analysis coordinator. "
        "Preserve your original file for later adjudication. Do not open the score-based case "
        "sheet or exchange annotations with the other reviewer before submitting.\n")
    for item in mapping:
        path = review / f'{item["case_id"]}.mp4'
        source = footage(videos[item["episode_id"]])
        overlay = f"drawtext=fontfile={FONT}:text=Frame %{{n}}:x=8:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black"
        subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-i", str(source), "-an",
                        "-map_metadata", "-1", "-filter_threads", "1", "-vf", overlay,
                        "-c:v", "libx264", "-threads", "1", "-preset", "ultrafast",
                        "-pix_fmt", "yuv420p", str(path)], check=True)
        count = subprocess.check_output(
            ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
             "-show_entries", "stream=nb_read_frames,r_frame_rate", "-of", "json", str(path)],
            text=True)
        stream = json.loads(count)["streams"][0]
        if int(stream["nb_read_frames"]) != item["frames_total"] or stream["r_frame_rate"] != "20/1":
            raise ValueError(f"frame count or rate changed for {path}")
    package_blind_packet(review, [item["case_id"] for item in mapping])


def contact_sheet(items, videos, path):
    cell_width, cell_height, header = 245, 190, 76
    page = Image.new("RGB", (cell_width * 5, (cell_height + header) * len(items)), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(FONT, 15)
    for i, item in enumerate(items):
        offset = i * (cell_height + header)
        episode = item["episode_id"]
        title = f'{item["stratum"].replace("_", " ").title()} | {episode} | target {item["target"]}'
        predictions = item["predictions"]
        readouts = (f'Current {predictions["current"]} | Forecast {predictions["forecast"]} | '
                    f'Fixed head, predicted {predictions["fixed"]}, actual {predictions["actual"]}')
        draw.text((4, offset + 4), title, font=font, fill="black")
        draw.text((4, offset + 24), readouts, font=font, fill="black")
        source = footage(videos[episode])
        t = item["endpoint"]
        frames = [t - 15, t, t + 25, t + 40, item["terminal_frame"]]
        labels = ("Current start", "Current end", "Future start", "Future end", "Logged confirmation")
        for j, (frame, label) in enumerate(zip(frames, labels, strict=True)):
            horizontal = j * cell_width
            draw.text((horizontal + 4, offset + 49), f"{label} | {frame if frame >= 0 else 'n/a'}",
                      font=font, fill="black")
            if frame < 0:
                continue
            data = subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "1",
                "-i", str(source), "-filter_threads", "1", "-vf", f"select=eq(n\\,{frame})",
                "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"])
            with Image.open(io.BytesIO(data)) as image:
                image.thumbnail((cell_width - 12, cell_height - 5))
                page.paste(image, (horizontal + (cell_width - image.width) // 2, offset + header))
    page.save(path)


def cases(args):
    rows, videos = metadata(args.events, args.plan)
    register = {row["index"]: row for row in read_json(args.analysis / "episodes.json")}
    with np.load(args.analysis / "rows.npz", allow_pickle=False) as archive:
        keep = archive["matched"]
        y, scene, episode, end, terminal = (archive[k][keep] for k in (
            "target", "scene", "episode", "end", "terminal_frame"))
        probs = {key: archive[f"{key}_probabilities"][0] for key in ("current", "forecast", "fixed", "actual")}
        for key in ("current", "forecast"):
            probs[key] = probs[key][keep]
    current, forecast, fixed, actual = (probs[k].argmax(1) for k in ("current", "forecast", "fixed", "actual"))
    groups = {
        "correct_causal_fail": (y == 1) & (forecast == 1),
        "causal_miss_oracle_rescue": (y == 1) & (forecast != y) & (fixed != y) & (actual == y),
        "persistent_error": (current != y) & (forecast != y) & (fixed != y) & (actual != y),
        "causal_false_fail": (y != 1) & (forecast == 1),
        "forecast_degradation": (current == y) & (forecast != y),
        "actual_future_degradation": (fixed == y) & (actual != y),
    }
    ledger = [json.loads(line) for line in (args.analysis / "alerts.jsonl").read_text().splitlines()]
    for kind in ("streaming_miss", "streaming_false_alarm"):
        selected = np.zeros(len(y), dtype=bool)
        for row in ledger:
            if row["arm"] != "forecast" or row["budget"] != .10:
                continue
            mask = episode == row["index"]
            if kind == "streaming_false_alarm":
                if row["subtype"] != "stable_upright" or row["status"] != "alert":
                    continue
                mask &= end == row["alert_frame"]
            else:
                if row["subtype"] in ("stable_upright", "censored") or row["status"] != "missed":
                    continue
                mask &= y == 1
            eligible = np.flatnonzero(mask)
            if len(eligible):
                selected[eligible[-1]] = True
        groups[kind] = selected
    rng = np.random.default_rng(2026)
    used_scenes, used_rows = set(), set()
    items, counts = [], {}
    for stratum, mask in groups.items():
        selected = choose(np.flatnonzero(mask), lambda j: int(scene[j]), used_scenes, used_rows, 2, rng)
        counts[stratum] = dict(windows=int(mask.sum()), attempts=len(np.unique(episode[mask])),
                               scenes=len(np.unique(scene[mask])), selected=len(selected))
        for j in selected:
            record = register[int(episode[j])]
            key = record["episode_id"]
            if key not in rows or int(scene[j]) != rows[key]["scene_id"]:
                raise ValueError("qualitative archive scene differs")
            items.append(dict(stratum=stratum, episode_id=key, target=CLASSES[y[j]],
                              source_video_sha256=videos[key]["video_sha256"],
                              endpoint=int(end[j]), current_frames=[int(end[j] - 15), int(end[j])],
                              future_frames=[int(end[j] + 25), int(end[j] + 40)],
                              terminal_frame=int(terminal[j]), terminal_subtype=record["subtype"],
                              probabilities={k: v[j].tolist() for k, v in probs.items()},
                              predictions={k: CLASSES[v[j].argmax()] for k, v in probs.items()},
                              reviewer_notes=None))
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "cases.json", dict(seed=2026, model_seed=2026, class_order=CLASSES,
                                               candidate_counts=counts, items=items))
    contact_sheet(items, videos, args.output / "case-sheet.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("plan", type=Path)
    modes = parser.add_subparsers(required=True)
    blind = modes.add_parser("blind")
    blind.add_argument("grasp_review", type=Path)
    blind.add_argument("output", type=Path)
    blind.set_defaults(run=blind_packet)
    scored = modes.add_parser("cases")
    scored.add_argument("analysis", type=Path)
    scored.add_argument("output", type=Path)
    scored.set_defaults(run=cases)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
