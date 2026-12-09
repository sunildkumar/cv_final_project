"""Re-read completed token episodes as shards arrive and publish verified manifests."""
import argparse
import json
from pathlib import Path
import time

from .task3_tokens import digest, episode, inventory, require


def publish(path, rows):
    content = "".join(json.dumps(r, sort_keys=True)+"\n" for r in rows)
    if path.exists():
        require(path.read_text() == content, path)
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("production", "pooled", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--follow", action="store_true")
    a = p.parse_args()
    rows = inventory(a.pooled)
    checked = {}
    published = False
    while len(checked) < len(rows):
        for r in rows:
            e = r["episode_id"]
            if e in checked:
                continue
            if a.follow and not (a.output/r["path"]).with_suffix(".json").exists():
                continue
            checked[e] = episode(r, a, None)
            print(len(checked), e, flush=True)
        if not published:
            sample = [r for r in checked.values() if r["scene_id"] < 10]
            if len(sample) == 50:
                publish(a.output/"qualification.jsonl", sorted(sample, key=lambda r:r["episode_id"]))
                published = True
        if len(checked) < len(rows):
            time.sleep(5)
    ordered = [checked[r["episode_id"]] for r in rows]
    require(sum(r["shape"][0] for r in ordered) == 27042, "clip count")
    publish(a.output/"manifest.jsonl", ordered)
    print("manifest", digest(a.output/"manifest.jsonl"),
          "max relative error", max(r["max_relative_l2"] for r in ordered))


if __name__ == "__main__":
    main()
