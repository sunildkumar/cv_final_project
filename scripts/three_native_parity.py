"""Compare independent native-only and extension qualification reruns."""

import argparse
import json
from pathlib import Path
import numpy as np


def compare(original, extended):
    for task in ("bowl", "bottle", "book"):
        suffix = Path(task) / "scene-0000/attempt-0"
        left, right = original / suffix, extended / suffix
        a, b = [json.loads((d / "receipt.json").read_text()) for d in (left, right)]
        for key in (
            "seed",
            "init_state",
            "sampling_noise_sha256",
            "initial_state_sha256",
            "initial_frame_sha256",
            "video_sha256",
            "steps",
            "stop_reason",
        ):
            if a[key] != b[key]:
                raise ValueError((task, key))
        for name in ("trajectory.npz", "observables.npz"):
            with np.load(left / name) as x, np.load(right / name) as y:
                if set(x.files) != set(y.files):
                    raise ValueError(name)
                for key in x.files:
                    if not np.array_equal(x[key], y[key]):
                        raise ValueError((task, name, key))
        if b["ever_success"] != (right / "continuation/extension.json").exists():
            raise ValueError(task)
        print(task, a["steps"], "identical native video and arrays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("extended", type=Path)
    args = parser.parse_args()
    compare(args.original, args.extended)
