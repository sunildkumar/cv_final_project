"""Frozen scene membership for the Scale3 development expansion."""

from hashlib import sha256

PROTOCOL = "goal2-bottle-scale3-v1"


def membership():
    scenes = range(1000, 3570)
    ranked = sorted(scenes, key=lambda scene: sha256(
        f"{PROTOCOL}:goal2-scene-{scene:04d}".encode("ascii")
    ).digest())
    validation = set(ranked[:270])
    return {scene: "validation" if scene in validation else "train" for scene in scenes}
