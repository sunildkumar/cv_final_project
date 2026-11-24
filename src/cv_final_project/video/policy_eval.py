"""Bind the pinned LIBERO asset snapshot, then delegate to LeRobot's evaluator.

Private subprocess entry point for video.server; not a new policy implementation.
"""

import os
from pathlib import Path


def bind_assets(libero, path):
    if not path or not Path(path).is_dir():
        raise RuntimeError("run via video.server rollout so asset provenance is resolved first")
    if not hasattr(libero, "_assets_path_cache"):
        raise RuntimeError("hf-libero asset interface changed")
    libero._assets_path_cache = str(Path(path).resolve())


def main():
    import libero.libero as libero
    bind_assets(libero, os.environ.get("CV_LIBERO_ASSETS_PATH"))
    from lerobot.scripts.lerobot_eval import eval_main
    eval_main()


if __name__ == "__main__":
    main()
