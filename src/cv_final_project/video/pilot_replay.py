"""Join native video and optional continuation with synchronized simulator readouts."""

import argparse, json
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .pilot_event_report import finger_contacts


def render(src, dest, row, font, legacy):
    title, body, small = [ImageFont.truetype(str(font), size) for size in (32, 24, 19)]
    native = row["frames"]
    parts = [src]
    if row["followup"]:
        parts.append(src / "continuation")
    with av.open(str(dest), "w") as out:
        stream = out.add_stream("libx264", rate=20)
        stream.width = 1000
        stream.height = 544
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "17"}
        for part in parts:
            extra = part != src
            with np.load(part / "observables.npz") as raw:
                a = finger_contacts(raw, legacy)
            with av.open(str(part / "episode.mp4")) as video:
                count = 0
                for j, frame in enumerate(video.decode(video=0)):
                    count += 1
                    if extra and j == 0:
                        continue
                    i = j + native - 1 if extra else j
                    canvas = Image.new("RGB", (1000, 544), "#101c2b")
                    canvas.paste(frame.to_image().resize((512, 512)), (16, 16))
                    draw = ImageDraw.Draw(canvas)

                    def label(y, text, f=body, color="white"):
                        draw.text((558, y), text, font=f, fill=color)

                    label(
                        32,
                        {
                            "bowl": "Bowl on plate",
                            "bottle": "Bottle on cabinet",
                            "book": "Book in caddy",
                        }[row["task"]],
                        title,
                    )
                    label(81, "Simulator measurements", small, "#b9cadb")
                    label(
                        131,
                        "Policy continuation" if extra else "Native rollout",
                        body,
                        "#f4bb65" if extra else "#8dc9ff",
                    )
                    label(
                        169,
                        f"+{j / 20:.2f} s after native success"
                        if extra
                        else f"{i / 20:.2f} s elapsed",
                        small,
                    )
                    label(234, "Goal predicate")
                    label(
                        271,
                        "Satisfied" if a["success"][j] else "Unsatisfied",
                        title,
                        "#5cdec2" if a["success"][j] else "#d8e2ee",
                    )
                    label(347, "Finger contact with object")
                    code = int(a["left_contact"][j]) + 2 * int(a["right_contact"][j])
                    label(
                        384, ["Neither", "Left only", "Right only", "Both"][code], title
                    )
                    label(484, row["episode_id"], small, "#b9cadb")
                    for packet in stream.encode(av.VideoFrame.from_image(canvas)):
                        out.mux(packet)
                if count != (41 if extra else native):
                    raise ValueError("frame count mismatch")
        for packet in stream.encode():
            out.mux(packet)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--font",
        type=Path,
        default=Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    )
    p.add_argument("--legacy-missing-tips", action="store_true")
    args = p.parse_args()
    dest = args.out / "examples"
    for row in map(json.loads, (args.out / "events.jsonl").read_text().splitlines()):
        name = row["episode_id"]
        if (dest / (name + ".mp4")).is_file():
            render(
                args.root / row["relative_path"],
                dest / (name + "-annotated.mp4"),
                row,
                args.font,
                args.legacy_missing_tips,
            )


if __name__ == "__main__":
    main()
