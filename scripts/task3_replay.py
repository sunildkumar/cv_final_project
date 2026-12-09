"""Replay a frozen horizon model one cached clip at a time and render causal overlays."""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from cv_final_project.task3_train import Forecaster
from cv_final_project.video.collection import digest

INK, MUTED = "#f4f8ff", "#a9bbcf"
CYAN, GOLD, PINK = "#64ddd7", "#ffcb66", "#ff889e"
BG, GRID = "#101c2b", "#304359"


def read(path):
    return json.loads(path.read_text())


def select(root):
    """Select on validation AP alone. Require the sealed file for every candidate."""
    scores = {}
    for name, sha in read(root / "frozen-selections.json").items():
        if digest(root / name / "selection.json") != sha:
            raise ValueError("changed selection")
        scores[name] = read(root / name / "metrics.json")["ap"]
    return max(sorted(scores), key=scores.get)


@torch.inference_mode()
def stream(model, x, frames):
    state = None
    scores = {}
    for i, clip in enumerate(x):
        frame = 15 + 16 * i
        if frame >= frames - 1:
            break
        logit, _, state = model(clip.unsqueeze(0), state)
        scores[frame] = float(logit.sigmoid().item())
    return scores


def visible(frame, scores, threshold, onset):
    history = [(f, s) for f, s in sorted(scores.items()) if f <= frame]
    first = next((f / 20 for f, s in history if s >= threshold), None)
    return history, first, onset if onset is not None and frame / 20 >= onset else None


@lru_cache(maxsize=32)
def font(size, bold):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def overlay(image, frame, frames, scores, threshold, onset, name, horizon, scene, attempt, success):
    history, first, seen = visible(frame, scores, threshold, onset)
    canvas = Image.new("RGB", (1600, 900), BG)
    canvas.paste(image.resize((800, 800), Image.Resampling.LANCZOS), (24, 24))
    d = ImageDraw.Draw(canvas)

    def text(x, y, value, size=28, color=INK, bold=False, anchor="lt"):
        d.text((x, y), value, font=font(size, bold), fill=color, anchor=anchor)

    text(28, 850, f"LIBERO    /    Scene {scene:03d}    ·    Attempt {attempt + 1}", 23, MUTED)
    text(820, 845, f"{frame / 20:05.2f} s", 30, INK, True, "rt")
    text(876, 49, f"{name}    /    {horizon:g} s LOOKAHEAD", 24, CYAN, True)
    text(874, 105, "Will failure have occurred", 45, INK, True)
    text(874, 166, f"by {horizon:g} seconds from now?", 45, INK, True)
    current = history[-1][1] if history else None
    text(875, 259, "FAILURE SCORE", 21, MUTED, True)
    text(875, 295, "—" if current is None else f"{current:.3f}", 56, CYAN, True)
    text(1190, 259, "FIRST ALERT", 21, MUTED, True)
    text(1190, 295, "None yet" if first is None else f"{first:.2f} s",
         48, MUTED if first is None else GOLD, True)
    left, right, top, bottom = 929, 1546, 420, 640
    x = lambda t: round(left + t / 26 * (right - left))
    y = lambda s: round(bottom - s * (bottom - top))
    for s in (0, .5, 1):
        d.line((left, y(s), right, y(s)), GRID, 2)
        text(left - 14, y(s), f"{s:g}", 21, MUTED, anchor="rm")
    for t in (0, 5, 10, 15, 20, 25):
        text(x(t), bottom + 15, f"{t}s", 21, MUTED, anchor="mt")
    for px in range(left, right, 18):
        d.line((px, y(threshold), px + 10, y(threshold)), GOLD, 3)
    text(right, top - 37, f"Alert threshold  {threshold:.3f}", 22, GOLD, anchor="rt")
    now = x(frame / 20)
    d.line((now, top, now, bottom), MUTED, 2)
    if first is not None:
        d.line((x(first), top, x(first), bottom), GOLD, 3)
    if seen is not None:
        d.line((x(seen), top, x(seen), bottom), PINK, 4)
    for i, (f, s) in enumerate(history):
        a = x(f / 20)
        b = x(history[i + 1][0] / 20) if i + 1 < len(history) else now
        d.line((a, y(s), b, y(s)), CYAN, 5)
        if i:
            d.line((a, y(history[i - 1][1]), a, y(s)), CYAN, 4)
    if current is not None:
        d.ellipse((now - 8, y(current) - 8, now + 8, y(current) + 8), fill=CYAN)
    if seen is not None:
        text(875, 713, f"Provisional onset at {seen:.2f} s", 32, PINK, True)
        if first is not None:
            delta = seen - first
            message = ("Alert at onset" if delta == 0 else
                       f"Alert {abs(delta):.2f} s {'before' if delta > 0 else 'after'} onset")
            text(875, 765, message, 30, INK, True)
    elif frame == frames - 1 and success:
        text(875, 713, "Task completed", 32, CYAN, True)
        text(875, 765, "False alarm" if first is not None else "No alert", 30)
    else:
        text(875, 713, "One score every 0.8 seconds", 29, MUTED)
    text(875, 850, "Reference onset estimated by Gemini from full video", 21, MUTED)
    return canvas


def render(source, target, **kwargs):
    count = 0
    with av.open(str(source)) as video, av.open(str(target), "w", options={"movflags": "+faststart"}) as out:
        track = out.add_stream("libx264", rate=20, options={"crf": "17", "preset": "fast", "threads": "2"})
        track.width, track.height, track.pix_fmt = 1600, 900, "yuv420p"
        for frame in video.decode(video=0):
            image = overlay(frame.to_image(), count, **kwargs)
            # Hold the completed panel for two seconds so the final outcome is readable.
            repeats = 41 if count == kwargs["frames"] - 1 else 1
            for _ in range(repeats):
                out.mux(track.encode(av.VideoFrame.from_image(image)))
            count += 1
        out.mux(track.encode())
    if count != kwargs["frames"]:
        raise ValueError("decoded length mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("videos", type=Path)
    parser.add_argument("episode")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    name = select(args.root)
    fit = args.root / name
    test = args.root / (name + "-test")
    selected = read(fit / "selection.json")
    config = selected["config"]
    manifest = Path(config["manifest"])
    checkpoint = fit / selected["checkpoint"]
    if digest(manifest) != config["manifest_hash"] or digest(checkpoint) != selected["checkpoint_hash"]:
        raise ValueError("changed checkpoint or manifest")
    row = next(r for r in map(json.loads, manifest.read_text().splitlines()) if r["episode_id"] == args.episode)
    scene, attempt = args.episode.split("/")[-2:]
    source = args.videos / scene / attempt / "episode.mp4"
    cache = manifest.parent / row["path"]
    if row["split"] != "test" or digest(source) != row["video_sha256"] or digest(cache) != row["sha256"]:
        raise ValueError("expected matching held-out video and cache")
    model = Forecaster.load_from_checkpoint(checkpoint, map_location="cpu", weights_only=True).eval().model
    with np.load(cache) as stored:
        x = torch.from_numpy(stored["embeddings"].astype(np.float32))
    if config["static"]:
        x = x.expand(row["frames"] // 16, -1)
    scores = stream(model, x, row["frames"])
    with (test / "active_predictions.csv").open() as file:
        reference = {int(r["cutoff_frame"]): float(r["score"]) for r in csv.DictReader(file)
                     if r["episode_id"] == args.episode}
    threshold = selected["thresholds"]["model"]
    if scores.keys() != reference.keys():
        raise ValueError("cutoff mismatch")
    error = max(abs(scores[f] - reference[f]) for f in scores)
    if error > 1e-5 or any((scores[f] >= threshold) != (reference[f] >= threshold) for f in scores):
        raise ValueError(f"streaming mismatch {error}")
    onset = read(test / "alerts.json")["model"][args.episode]["onset"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    label = ("Reset DINO" if config["static"] else "DINO" if name.startswith("dino") else
             "V-JEPA 2  +  " + config["backbone"].upper())
    if config["weight"]:
        label += "  +  AUX"
    render(source, args.output, frames=row["frames"], scores=scores, threshold=threshold, onset=onset,
           name=label, horizon=config["horizon_seconds"], scene=row["scene_id"],
           attempt=int(attempt.split("-")[-1]), success=row["first_success_frame"] is not None)
    evidence = dict(episode=args.episode, model=name, checkpoint_sha256=selected["checkpoint_hash"],
                    threshold=threshold, onset=onset, max_abs_error=error, scores=scores)
    args.output.with_suffix(".json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(args.output, name, len(scores), error)


if __name__ == "__main__":
    main()
