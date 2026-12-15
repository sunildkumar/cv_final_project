"""Check decoder reordering at active cutoffs. Reordering is not proof of score impact."""
import argparse
from collections import Counter
from pathlib import Path

from horizon_sensitivity import inventory


def main():
    import av

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "labels", "production"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    for split, episodes in inventory(args.manifest, args.labels).items():
        totals = Counter()
        for episode, (end, _) in episodes.items():
            path = args.production / episode.split("/", 1)[1] / "episode.mp4"
            with av.open(str(path)) as video:
                packets = [p.pts for p in video.demux(video=0) if p.pts is not None]
            if len(packets) != end+1 or len(set(packets)) != len(packets):
                raise ValueError(path)
            order = {pts: i for i, pts in enumerate(packets)}
            highest = -1
            for t, pts in enumerate(sorted(packets)):
                highest = max(highest, order[pts])
                if t < end and t % 16 == 15:
                    totals["active"] += 1
                    # At least one later display frame appears before the prefix is complete.
                    totals["reordered"] += int(highest > t)
        print(split, dict(totals), flush=True)


if __name__ == "__main__":
    main()
