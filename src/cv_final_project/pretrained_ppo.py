"""Pinned ActionShift PushCube PPO checkpoint and CPU inference adapter."""

import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

MODEL_REPOSITORY = "kattri15/actionshift-baselines"
MODEL_REVISION = "6bdeb28810330ab5425ccd629bb561c58a56ff85"
MODEL_FILENAME = "ppo/push_cube_final_ckpt.pt"
MODEL_SHA256 = "a4a02198b309e73cb877959079023d967d5f63ec78380de9703a10c9efafc0cf"
MODEL_URL = f"https://huggingface.co/{MODEL_REPOSITORY}/resolve/{MODEL_REVISION}/{MODEL_FILENAME}"
DEFAULT_CHECKPOINT = Path("checkpoints/push_cube_final_ckpt.pt")


def verify_checkpoint(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        raise ValueError(f"Checkpoint SHA-256 mismatch at {path}; expected the pinned PushCube PPO model")
    return digest


def ensure_checkpoint(path):
    """Fetch once, check the pinned digest, and atomically cache the weights."""
    if path.is_file():
        verify_checkpoint(path)
        return path
    from tqdm import tqdm

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            total = int(response.headers.get("Content-Length", "0")) or None
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
                temporary = Path(file.name)
                with tqdm(total=total, desc="PPO checkpoint", unit="B", unit_scale=True) as bar:
                    while chunk := response.read(65536):
                        file.write(chunk)
                        bar.update(len(chunk))
        verify_checkpoint(temporary)
        os.replace(temporary, path)
        temporary = None
        return path
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_policy(path, observation_shape, action_shape):
    """Load the trained actor only; no critic, action sampling, or training."""
    verify_checkpoint(path)
    if tuple(observation_shape) != (1, 35) or tuple(action_shape) not in ((7,), (1, 7)):
        raise ValueError(
            f"PPO expects state shape (1, 35) and seven action channels; "
            f"got {tuple(observation_shape)} and {tuple(action_shape)}"
        )
    import torch
    from torch import nn

    # Architecture follows the published ManiSkill PPO actor: three 256-wide
    # tanh hidden layers. The inference weights all come from the checkpoint.
    actor = nn.Sequential(
        nn.Linear(35, 256), nn.Tanh(),
        nn.Linear(256, 256), nn.Tanh(),
        nn.Linear(256, 256), nn.Tanh(),
        nn.Linear(256, 7),
    ).to("cpu")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    weights = {
        key.removeprefix("actor_mean."): value
        for key, value in payload.items() if key.startswith("actor_mean.")
    }
    actor.load_state_dict(weights, strict=True)
    actor.eval()
    actor.requires_grad_(False)
    return actor
