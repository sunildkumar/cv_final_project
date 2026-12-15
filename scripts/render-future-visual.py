"""Render slide and animation from future_visual output using Pillow and ffmpeg."""

import argparse, subprocess
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)
p.add_argument("--fonts", type=Path, default=Path("/System/Library/Fonts/Supplemental"))
a = p.parse_args()
data = [dict(np.load(a.root / (k + ".npz"))) for k in ("median", "weak")]
ink = "#122738"
muted = "#496174"
green = "#007D70"
orange = "#AD451C"


@lru_cache(None)
def font(size, b):
    path = a.fonts / ("Arial Bold.ttf" if b else "Arial.ttf")
    if not path.exists():
        path = a.fonts / ("DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf")
    return ImageFont.truetype(str(path), size)


def heat(d):
    z = np.clip(d / 8, -1, 1)[..., None]
    neutral = np.array([243, 243, 240])
    return np.uint8(
        neutral + abs(z) * (np.where(z >= 0, [0, 135, 120], [207, 75, 22]) - neutral)
    )


def render(i):
    im = Image.new("RGB", (1920, 1080), "#FAFBFC")
    g = ImageDraw.Draw(im)

    def text(x, y, s, n=25, c=ink, b=False, anchor="lt"):
        g.text((x, y), s, font=font(n, b), fill=c, anchor=anchor)

    text(58, 34, "V-JEPA 2    /    LIBERO TASK 3    /    VALIDATION", 22, green, True)
    text(58, 75, "How closely do predicted tokens match the future?", 53, ink, True)
    text(1862, 45, "+3.2 s", 45, green, True, "rt")
    text(1862, 100, "forecast horizon", 23, muted, False, "rt")
    cols = [58 + j * 304 for j in range(6)]
    for x, s in zip(
        cols,
        [
            "Current frame",
            "Current tokens",
            "Predicted tokens",
            "True future tokens",
            "Future frame",
            "Error reduction",
        ],
    ):
        text(x, 157, s, 29, green if s == "Predicted tokens" else ink, True)
    t = (65 + 2 * i) / 20
    for j, d in enumerate(data):
        y = 207 + j * 383
        err = d["mse"][:, i]
        delta = err[0] - err[1]
        panels = [d["rgb"][0, i], *d["maps"][:, i], d["rgb"][1, i], heat(delta)]
        tag = ["Median", "Lower decile"][j]
        ep = str(d["episode"]).split("/", 1)[1].replace("/", "  /  ")
        text(58, y, f"{tag}    ·    {ep}", 23, ink, True)
        text(
            1862,
            y,
            f"Eight-clip MSE reduction   {100 * float(d['skill']):+.1f}%",
            23,
            green if d["skill"] >= 0 else orange,
            True,
            "rt",
        )
        y += 34
        for x, arr in zip(cols, panels):
            im.paste(
                Image.fromarray(arr).resize((276, 276), Image.Resampling.NEAREST),
                (x, y),
            )
            g.rectangle((x, y, x + 275, y + 275), outline="#BBC8CF")
        y += 289
        text(cols[0], y, f"{t:.2f} s", 24, muted)
        for k in range(2):
            text(
                cols[1 + k],
                y,
                f"MSE {err[k].mean():.2f}   ·   cos {d['cos'][k, i].mean():.3f}",
                22,
                green if k else muted,
                k == 1,
            )
        text(cols[3], y, "Reference", 23, muted)
        text(cols[4], y, f"{t + 3.2:.2f} s", 24, muted)
        gain = 100 * delta.mean() / err[0].mean()
        text(
            cols[5],
            y,
            f"{gain:+.1f}% this time slice",
            23,
            green if gain >= 0 else orange,
            True,
        )
    g.line((58, 956, 1862, 956), fill="#BCCAD1", width=2)
    text(
        58,
        978,
        f"Same PCA colors throughout   ·   3 components show {100 * float(data[0]['variance']):.1f}% of training variance",
        23,
        ink,
        True,
    )
    text(
        58,
        1018,
        f"Errors and cosine use all 1,024 features. Rows ranked by improvement over copying across {int(data[0]['n'])} attempts.",
        22,
        muted,
    )
    x = 1290
    ramp = np.linspace(-8, 8, 400)[None, :]
    im.paste(Image.fromarray(heat(ramp)).resize((572, 17)), (x, 978))
    text(x, 1010, "Worse (−8)", 21, orange, True)
    text(x + 286, 1010, "ΔMSE  0", 21, muted, False, "mt")
    text(1862, 1010, "Better (+8)", 21, green, True, "rt")
    return im


# Optional contrast panel deliberately shows the weakest lower-decile slice.
errors = data[1]["mse"].mean((2, 3))
weakest = int(np.argmin(1 - errors[1] / errors[0]))
render(weakest).save(a.root / "lowest-slice.png")
still = render(39)
still.save(a.root / "future.png")
still.save(a.root / "future.pdf", resolution=144, quality=98, subsampling=0)
with subprocess.Popen(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        "5",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(a.root / "future.mp4"),
    ],
    stdin=subprocess.PIPE,
) as proc:
    for i in range(64):
        proc.stdin.write(render(i).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg failed")
