"""Render saved four-model rolling forecasts on a reproduced held-out trajectory."""

import argparse
from fractions import Fraction
from itertools import chain
import json
import math
from pathlib import Path
import re

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .synthetic import MotionDataset, positions_at, render_frames
from .synthetic_pilot_playback import _PANELS, _PREDICTION, _TRUE, _marker
from .synthetic_video import (
    CUTOFF_FRAME, FPS, FUTURE_FRAMES, OBSERVED_FRAMES, TARGET_OFFSET,
    _trajectory_id, paired_motion_config,
)


_FRAME_COUNT = OBSERVED_FRAMES + FUTURE_FRAMES
_LAST_CUTOFF = _FRAME_COUNT - TARGET_OFFSET - 1
_HOLD_FRAMES = 4
_SCALE = 4
_BG, _CARD, _INK, _MUTED = "#101722", "#1b2737", "#eff5ff", "#a9b9d0"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _close(actual, expected, message):
    _require(actual.shape == expected.shape and np.allclose(actual, expected, rtol=0, atol=1e-12),
             message)


def _read_forecasts(path):
    payload = json.loads(Path(path).read_bytes())
    _require(payload.get("schema_version") == 1 and payload["fps"] == FPS, "unexpected forecast schema or fps")
    _require(payload["model_ids"] == list(_PANELS), "forecasts must list all four S5 models in order")
    _require(bool(re.fullmatch("[0-9a-f]{64}", payload["source_manifest_sha256"])),
             "missing source manifest digest")
    sample_id = payload["sample_id"]
    _require(isinstance(sample_id, str) and re.fullmatch(r"test/[0-9]{6}", sample_id) is not None,
             "expected one held-out test sample ID")
    config = paired_motion_config(payload["source_config"])
    _require((config.width, config.height) == (payload["width"], payload["height"]),
             "source config geometry differs")
    dataset = MotionDataset(config, "test")
    index = int(sample_id.split("/")[1])
    _require(index < len(dataset), "sample index lies outside held-out split")
    sample = dataset[index]
    record = payload["source_record"]
    _require(
        payload["split"] == record["split"] == "test"
        and sample.sample_id == sample_id == record["sample_id"]
        and _trajectory_id(sample) == payload["trajectory_id"] == record["trajectory_id"],
        "reproduced trajectory differs from the source record",
    )
    all_positions = positions_at(
        np.arange(_FRAME_COUNT) * config.dt,
        sample.initial_position, sample.initial_velocity, sample.acceleration,
    )
    _close(np.asarray(payload["frames_xy"], dtype=np.float64), all_positions,
           "forecast trajectory differs from the locally reproduced positions")
    _close(np.asarray(record["target_xy"], dtype=np.float64), sample.target_positions[0],
           "recorded original target differs from the locally reproduced trajectory")
    rows = payload["predictions"]
    stride = payload.get("stride", 1)
    _require(type(stride) is int and stride > 0, "forecast stride must be a positive integer")
    expected_cutoffs = list(range(CUTOFF_FRAME, _LAST_CUTOFF + 1, stride))
    _require(isinstance(rows, list), "expected a list of forecasts")
    cutoffs = [row["cutoff_frame"] for row in rows]
    if expected_cutoffs[-1] != _LAST_CUTOFF and cutoffs and cutoffs[-1] == _LAST_CUTOFF:
        expected_cutoffs.append(_LAST_CUTOFF)
    _require(cutoffs == expected_cutoffs, f"expected every forecast cutoff for frame stride {stride}")
    for row in rows:
        cutoff, target = row["cutoff_frame"], row["target_frame"]
        _require(
            type(cutoff) is int and type(target) is int and target == cutoff + TARGET_OFFSET,
            "cutoffs must have a frame-aligned +3 s target",
        )
        _require(row["observed_clip_ranges"] == [[cutoff - 72, cutoff - 9], [cutoff - 63, cutoff]],
                 "observed clips must follow the approved two-window profile")
        _close(np.asarray(row["target_xy"], dtype=np.float64), all_positions[target],
               f"forecast ground truth differs at target frame {target}")
        _require(set(row["predicted_xy"]) == set(_PANELS), "missing or extra model forecasts")
        for model, xy in row["predicted_xy"].items():
            _require(
                isinstance(xy, list) and len(xy) == 2
                and all(type(value) in (int, float) and math.isfinite(value) for value in xy),
                f"{model} prediction at {cutoff} must be a finite pixel pair",
            )
    return payload, all_positions, render_frames(all_positions, config, sample.radius, sample.shape)[:, 0]


def _timeline(draw, width, height, font, index, row):
    start, end = 104, width - 24
    position = lambda frame: start + (end - start) * frame / (_FRAME_COUNT - 1)
    y = height - 58
    draw.line((start, y, end, y), fill="#58718d", width=2)
    draw.text((19, y - 7), "Timeline", font=font, fill=_INK)
    draw.text((start, y + 11), "0 s", font=font, fill=_MUTED)
    draw.text((end, y + 11), f"{(_FRAME_COUNT - 1) / FPS:.1f} s", font=font, fill=_MUTED, anchor="rt")
    now = position(index)
    draw.line((now, y - 13, now, y + 11), fill="#ffffff", width=3)
    if row is not None:
        for offset, (a, b) in enumerate(row["observed_clip_ranges"]):
            lane = y - 11 - 8 * offset
            draw.line((position(a), lane, position(b), lane), fill=("#93b5eb", "#adb2f1")[offset], width=4)
        goal = position(row["target_frame"])
        draw.line((now, y + 6, goal, y + 6), fill=_TRUE, width=2)
        draw.line((goal, y - 9, goal, y + 11), fill=_TRUE, width=3)


def _cards(payload, positions, pixels, hold_frames):
    height, width = pixels.shape[1:3]
    side = (width * _SCALE, height * _SCALE)
    panel_width, panel_height = side[0] + 26, side[1] + 57
    size = (panel_width * 2 + 48, panel_height * 2 + 194)
    size = tuple(value + value % 2 for value in size)
    headline, title, body = (ImageFont.load_default(size=points) for points in (24, 18, 15))
    stride = payload.get("stride", 1)
    cadence = "Every frame" if stride == 1 else f"Stride {stride}"
    legend = (
        ("White shape: current observation", "#ffffff"),
        ("Cyan ring: true +3 s position", _TRUE),
        ("Orange dot: predicted +3 s position", _PREDICTION),
    )

    def render(index, row, count):
        canvas = Image.new("RGB", size, _BG)
        draw = ImageDraw.Draw(canvas)
        draw.text((20, 14), "Sliding 3-second forecast", font=headline, fill=_INK)
        draw.text((size[0] - 20, 24), payload["sample_id"], font=title, fill=_MUTED, anchor="rt")
        phase = "Context" if row is None else "Cutoff"
        draw.text((20, 52), f"{phase} {index / FPS:0.2f} s   |   Source frame {index:03d}",
                  font=body, fill=_INK)
        if row is not None:
            goal = row["target_frame"]
            draw.text((size[0] - 20, 52), f"Target {goal / FPS:0.2f} s   |   Forecast {count:02d}/{len(payload['predictions'])}",
                      font=body, fill=_TRUE, anchor="rt")
            draw.text((size[0] // 2, 53), f"{cadence} · Hold {hold_frames}", font=body,
                      fill=_MUTED, anchor="mt")
        for item, (label, color) in enumerate(legend):
            draw.text((20 + item * ((size[0] - 38) // 3), 80), text=label,
                      font=body, fill=color)

        current = Image.fromarray(pixels[index]).convert("RGB").resize(side, Image.Resampling.NEAREST)
        for panel, (model, name) in enumerate(_PANELS.items()):
            left = 20 + (panel % 2) * (panel_width + 8)
            top = 108 + (panel // 2) * panel_height
            draw.rounded_rectangle((left, top, left + panel_width, top + panel_height - 6),
                                   radius=11, fill=_CARD)
            draw.text((left + 13, top + 8), name, font=title, fill=_INK)
            x, y = left + 13, top + 37
            canvas.paste(current, (x, y))
            trail = positions[max(0, index - 13):index]
            if len(trail) >= 2:
                draw.line([(x + (u + 0.5) * _SCALE, y + (v + 0.5) * _SCALE) for u, v in trail],
                          fill="#627b97", width=2)
            if row is not None:
                target, predicted = row["target_xy"], row["predicted_xy"][model]
                distance = math.dist(target, predicted)
                on_canvas = 0 <= predicted[0] <= width - 1 and 0 <= predicted[1] <= height - 1
                error_text = f"{distance:.2f} px" + ("" if on_canvas else "  off frame")
                draw.text((left + panel_width - 13, top + 9), error_text, font=body, fill=_PREDICTION, anchor="rt")
                _marker(draw, target, left=x, top=y, scale=_SCALE, radius=9, color=_TRUE, outline=True)
                if on_canvas:
                    _marker(draw, predicted, left=x, top=y, scale=_SCALE, radius=4, color=_PREDICTION)
        _timeline(draw, *size, body, index, row)
        return np.asarray(canvas)

    for frame in range(CUTOFF_FRAME - FPS, CUTOFF_FRAME):
        yield render(frame, None, 0)
    for count, row in enumerate(payload["predictions"], start=1):
        feature = render(row["cutoff_frame"], row, count)
        for _ in range(hold_frames):
            yield feature


def render_video(forecasts, output, *, hold_frames=_HOLD_FRAMES):
    """Render an MP4 from immutable user-selected predictions, on CPU only."""
    output = Path(output)
    _require(output.suffix.lower() == ".mp4" and not output.exists(), "output must be a fresh MP4 path")
    _require(type(hold_frames) is int and hold_frames > 0, "hold frames must be a positive integer")
    payload, positions, pixels = _read_forecasts(forecasts)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = iter(_cards(payload, positions, pixels, hold_frames))
    first = next(frames)
    with output.open("xb") as handle, av.open(handle, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height = first.shape[1], first.shape[0]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}
        for index, rgb in enumerate(chain((first,), frames)):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, FPS)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hold-frames", type=int, default=_HOLD_FRAMES,
                        help="video frames to display each forecast for (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        print(render_video(args.forecasts, args.output, hold_frames=args.hold_frames))
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(2, f"sliding playback: {exc}\n")


if __name__ == "__main__":
    main()
