"""Render the original moderate validation comparison and one illustrative warning."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, TEAL, BLUE, RED = "#16283d", "#536577", "#008575", "#2463b5", "#bd4436"


def label(fig, x, y, text, size=15, color=INK, bold=False, **kw):
    fig.text(
        x,
        y,
        text,
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        **kw,
    )


def finish(fig, out, stem):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


def contrast(summary, out):
    pre = summary["validation"]["pre"]
    best = summary["arms"]["aux"]["best"]
    gain = pre["differences"]["aux_minus_raw"]
    lo, hi = np.array(gain["interval"]) * 100
    point = gain["value"] * 100
    skill = best["val_skill"]
    fig = plt.figure(figsize=(14, 6.4))
    label(
        fig,
        0.05,
        0.90,
        "Better feature forecasts, no clear gain in early warnings",
        25,
        INK,
        True,
    )
    label(
        fig,
        0.05,
        0.825,
        "LIBERO task 3   /   Original moderate validation set   /   3.2 s horizon   /   Seed 2026",
        15,
        MUTED,
    )
    label(fig, 0.05, 0.69, "Future embedding error", 20, INK, True)
    label(fig, 0.55, 0.69, "Failure forecasting before onset", 20, INK, True)
    label(fig, 0.05, 0.57, f"{skill:.1%} lower MSE", 28, TEAL, True)
    label(fig, 0.55, 0.57, f"{point:+.2f} AP points", 28, BLUE, True)
    ax = fig.add_axes([0.05, 0.23, 0.39, 0.26])
    ax.set(xlim=(0, 1.22), ylim=(-0.5, 1.5))
    for y, v, name, c in [
        (1, 1, "Copy current features", MUTED),
        (0, 1 - skill, "Predict future features", TEAL),
    ]:
        ax.barh(y, v, height=0.32, color=c)
        ax.text(0, y + 0.24, name, fontsize=15, color=INK)
        ax.text(
            v + 0.025, y, f"{v:.3f}", va="center", fontsize=15, color=c, weight="bold"
        )
    ax.axis("off")
    label(
        fig,
        0.55,
        0.475,
        f"AP with auxiliary loss   {pre['ap']['aux']['value']:.3f}     /     Without   {pre['ap']['raw']['value']:.3f}",
        15,
    )
    ax = fig.add_axes([0.56, 0.28, 0.38, 0.14])
    ax.set(xlim=(-5, 5), ylim=(-1, 1), yticks=[], xticks=[-4, -2, 0, 2, 4])
    ax.axvline(0, color=MUTED, ls="--")
    ax.errorbar(
        point,
        0,
        xerr=[[point - lo], [hi - point]],
        fmt="o",
        color=BLUE,
        lw=4,
        ms=12,
        capsize=8,
    )
    ax.tick_params(labelsize=14, colors=MUTED)
    ax.spines[:].set_visible(False)
    label(
        fig,
        0.05,
        0.16,
        "Relative error, with copying set to 1. Lower is better.",
        13,
        MUTED,
    )
    label(
        fig,
        0.55,
        0.16,
        f"Paired 95% interval   [{lo:+.2f}, {hi:+.2f}] AP points",
        14,
        MUTED,
    )
    label(
        fig,
        0.05,
        0.055,
        "Checkpoints selected on validation AP. The interval resamples 30 scenes and excludes seed variation. Early-warning AP uses 1,422 windows.",
        12,
        MUTED,
    )
    finish(fig, out, "future-vs-warning")


def frame(video, index):
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-vf",
            f"select=eq(n\\,{index})",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-",
        ]
    )
    return plt.imread(io.BytesIO(data), format="png")


def timeline(folder, labels, video, out):
    episode = "task3-moderate/scene-0147/attempt-0"
    row = next(
        r
        for r in map(json.loads, labels.read_text().splitlines())
        if r["episode_id"] == episode
    )
    if hashlib.sha256(video.read_bytes()).hexdigest() != row["video_sha256"]:
        raise ValueError("unexpected example video")
    onset = row["onset"]
    failures = {
        r["episode_id"] for r in map(json.loads, labels.read_text().splitlines())
    }
    peaks = {}
    with (folder / "predictions.csv").open() as stream:
        for r in csv.DictReader(stream):
            e = r["episode_id"]
            if e not in failures:
                peaks[e] = max(peaks.get(e, 0), float(r["score"]))
    if len(peaks) != 44:
        raise ValueError("unexpected successful validation cohort")
    threshold = np.nextafter(
        sorted(peaks.values(), reverse=True)[len(peaks) // 20], np.inf
    )
    with (folder / "predictions.csv").open() as stream:
        samples = [r for r in csv.DictReader(stream) if r["episode_id"] == episode]
    t = np.array([int(r["cutoff_frame"]) / 20 for r in samples])
    score = np.array([float(r["score"]) for r in samples])
    alarm = t[score >= threshold][0]
    fig = plt.figure(figsize=(14, 7.7))
    label(
        fig,
        0.05,
        0.92,
        f"One warning came {onset - alarm:.2f} seconds before the annotated breakdown",
        23,
        INK,
        True,
    )
    label(
        fig,
        0.05,
        0.86,
        "The robot closes the drawer while the bowl remains on the counter.",
        17,
        MUTED,
    )
    for x, sec, name, c in [
        (0.17, 4, "Approach", INK),
        (0.5, alarm, "First warning", BLUE),
        (0.83, onset, "Annotated onset", RED),
    ]:
        ax = fig.add_axes([x - 0.15, 0.505, 0.30, 0.315])
        ax.imshow(frame(video, round(sec * 20)))
        ax.axis("off")
        label(fig, x, 0.465, f"{name}   {sec:.2f} s", 15, c, True, ha="center")
    ax = fig.add_axes([0.105, 0.18, 0.84, 0.235])
    ax.set(
        xlim=(0, 14),
        ylim=(-0.06, 1.13),
        yticks=[0, 0.5, 1],
        ylabel="Failure score",
        xlabel="Elapsed time (s)",
    )
    ax.axvspan(onset - 3.2, onset, color="#e2f3ee")
    ax.axhline(threshold, color=MUTED, ls="--", lw=1.5)
    ax.step(t, score, where="post", color=INK, lw=2.5)
    ax.scatter(t, score, color=INK, s=26)
    for sec, c in [(alarm, BLUE), (onset, RED)]:
        ax.axvline(sec, color=c, lw=2)
    ax.scatter([alarm], score[t == alarm], s=110, color=BLUE, zorder=5)
    ax.text(
        0.3,
        0.89,
        f"5% budget threshold {threshold:.4f}",
        color=MUTED,
        fontsize=13,
        va="top",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=13)
    label(
        fig,
        0.05,
        0.038,
        "Selected timely warning   /   Validation scene 147, attempt 0   /   Auxiliary model, seed 2026   /   Shading marks the 3.2 s warning window",
        13,
        MUTED,
    )
    finish(fig, out, "warning-example")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("summary", "aux", "labels", "video", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"axes.labelsize": 14, "axes.labelcolor": INK, "pdf.fonttype": 42}
    )
    contrast(json.loads(a.summary.read_text()), a.output)
    timeline(a.aux, a.labels, a.video, a.output)
