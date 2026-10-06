"""Checkpoint integrity checks need neither native libraries nor downloads."""

import pytest

from cv_final_project.pretrained_ppo import ensure_checkpoint, load_policy
from cv_final_project.sim_video import parse_args


def test_tampered_cached_weights_are_rejected_without_fetching(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"corrupt or unrelated weights")

    def unexpected_download(*args, **kwargs):
        pytest.fail("A mismatched cache must fail, not download replacement weights")

    monkeypatch.setattr("urllib.request.urlopen", unexpected_download)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ensure_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_policy(checkpoint, (1, 35), (7,))
    assert checkpoint.read_bytes() == b"corrupt or unrelated weights"


def test_ppo_defaults_preserve_scripted_video_and_use_checkpoint_horizon():
    scripted = parse_args([])
    ppo = parse_args(["--policy", "ppo"])
    assert ppo.output != scripted.output
    assert ppo.output.name == "push_cube_ppo.mp4"
    assert ppo.steps == 50
