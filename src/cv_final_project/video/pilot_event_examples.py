"""Copy original examples and render contact sheets without altering source video."""

import argparse, csv, json, shutil
from pathlib import Path
import av
from PIL import Image, ImageDraw


def examples(group):
    selected = {}
    for r in sorted(group, key=lambda x: x["episode_id"]):
        events = r["events"]
        success = events["native"]["status"] == "observed"
        categories = ["native" if success else "timeout"]
        if r["held_at_success"]:
            categories.append("terminal_finger_contact")
        if events["lift"]["status"] == "observed" and not success:
            categories.append("lift_timeout")
        if events.get("tip", {}).get("status") == "observed":
            categories.append("tip")
        if events["settle"]["status"] == "censored":
            categories.append("settle_censored")
        if events["target_rest"]["status"] == "observed":
            categories.append("target_rest")
        if r["regrasps"]:
            categories.append("regrasp")
        if r["followup"]:
            categories.append(
                "stable_end" if r["followup"]["stable_end"] else "unstable_end"
            )
            if not r["followup"]["retained_always"]:
                categories.append("predicate_loss")
        for c in categories:
            selected.setdefault(c, r)
    return selected


def sheet(src, dest, row):
    with av.open(str(src)) as container:
        frames = [f.to_image() for f in container.decode(video=0)]
    if len(frames) != row["frames"]:
        raise ValueError("video length mismatch")
    events = row["events"]
    lines = [("episode", [0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1])]
    for name in ("grasp", "lift", "release", "tip", "target_rest", "native"):
        e = events.get(name)
        if not e or e["onset"] is None:
            continue
        t = e["onset"]
        cutoff = 15 + 16 * ((t - 16) // 16)
        lines.append(
            (
                name,
                [cutoff, t, e["confirmed"], min(len(frames) - 1, e["confirmed"] + 10)],
            )
        )
    canvas = Image.new("RGB", (4 * 256, 32 + len(lines) * 280), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 8),
        row["episode_id"]
        + "   |   20 fps   |   overview, then last clip end / onset / confirmation / follow-up",
        fill="black",
    )
    for i, (name, indices) in enumerate(lines):
        for j, t in enumerate(indices):
            if t < 0:
                continue
            x, y = j * 256, 32 + i * 280
            canvas.paste(frames[t].resize((256, 256)), (x, y))
            draw.text(
                (x + 4, y + 259), f"{name}   frame {t}   {t / 20:.2f} s", fill="black"
            )
    canvas.save(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = list(map(json.loads, (args.out / "events.jsonl").read_text().splitlines()))
    dest = args.out / "examples"
    dest.mkdir(exist_ok=True)
    with (dest / "index.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["task", "stratum", "episode"])
        for task in sorted({r["task"] for r in rows}):
            done = set()
            for category, row in examples(
                [r for r in rows if r["task"] == task]
            ).items():
                name = row["episode_id"]
                if Path(name).name != name:
                    raise ValueError("unsafe episode id")
                w.writerow([task, category, name])
                if name in done:
                    continue
                src = args.root / row["relative_path"] / "episode.mp4"
                shutil.copyfile(src, dest / (name + ".mp4"))
                sheet(src, dest / (name + ".png"), row)
                if row["followup"]:
                    follow = src.parent / "continuation" / "episode.mp4"
                    shutil.copyfile(follow, dest / (name + "-followup.mp4"))
                    sheet(
                        follow,
                        dest / (name + "-followup.png"),
                        dict(episode_id=name + "   continuation", events={}, frames=41),
                    )
                done.add(name)


if __name__ == "__main__":
    main()
