"""Align two attempts by first native success. No interpolated frames."""

import argparse
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from cv_final_project.video.pilot_event_report import finger_contacts


def load(d):
    rows = []
    for root in (d, d / "continuation"):
        with np.load(root / "observables.npz") as raw:
            a = finger_contacts(raw)
        if root == d:
            up = a["object_rot"][0, :, 2]
        with av.open(str(root / "episode.mp4")) as v:
            for i, f in enumerate(v.decode(video=0)):
                if root != d and i == 0:
                    continue
                tilt = np.degrees(
                    np.arccos(np.clip(a["object_rot"][i, :, 2] @ up, -1, 1))
                )
                rows.append(
                    (
                        f.to_image(),
                        tilt,
                        bool(a["success"][i]),
                        bool(a["left_contact"][i] or a["right_contact"][i]),
                    )
                )
    if not rows[-41][2] or any(x[2] for x in rows[:-41]):
        raise ValueError("expected 40 continuation frames")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--attempts", type=int, nargs=2, default=(0, 1))
    args = p.parse_args()
    a, b = [load(args.scene / f"attempt-{i}") for i in args.attempts]
    title, body, small = [
        ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", k)
        for k in (37, 27, 21)
    ]
    with av.open(str(args.output), "w") as out:
        stream = out.add_stream("libx264", rate=20)
        stream.width, stream.height = 1120, 780
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "17"}
        for t in range(41 - min(len(a), len(b)), 41):
            canvas = Image.new("RGB", (1120, 780), "#101c2b")
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (32, 16), "Same initial scene, two attempts", font=title, fill="white"
            )
            phase = (
                "First native success"
                if t == 0
                else f"{-t / 20:.2f} s before first native success"
                if t < 0
                else f"Policy continuation     +{t / 20:.2f} s after first native success"
            )
            draw.text(
                (32, 70), phase, font=body, fill="#8dc9ff" if t < 0 else "#f4bb65"
            )
            for x, rows, j in zip((32, 576), (a, b), args.attempts):
                im, tilt, goal, touch = rows[-41 + t]
                canvas.paste(im.resize((512, 512)), (x, 121))
                draw.text(
                    (x, 646),
                    f"Bottle tilt   {tilt:.0f}°",
                    font=title,
                    fill="#f4bb65" if tilt >= 60 else "white",
                )
                draw.text(
                    (x, 699),
                    ("Goal met" if goal else "Goal unmet")
                    + "     •     "
                    + ("Finger contact" if touch else "No finger contact"),
                    font=body,
                    fill="#d3e5f1",
                )
                draw.text(
                    (x, 743),
                    f"{args.scene.name}     /     attempt {j}     /     simulator measurements",
                    font=small,
                    fill="#a4bfd2",
                )
            for packet in stream.encode(av.VideoFrame.from_image(canvas)):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


if __name__ == "__main__":
    main()
