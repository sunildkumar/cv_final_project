import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cv_final_project.bottle_dynamics import FAMILIES, build_model, metrics
from cv_final_project.bottle_dynamics_probe import _arm_features, _ordered_windows
from cv_final_project.video.bottle_oracle_cache import LEADS, clip_ranges


@pytest.mark.parametrize("family", FAMILIES)
def test_dynamics_starts_at_persistence_and_learns_residual(family):
    torch.manual_seed(2026)
    model = build_model(family, 4).to("cpu")
    current = torch.ones(2, 4, device="cpu")
    inputs = current if family == "mlp" else torch.ones(2, 12, 4, device="cpu")
    target = current + 0.25
    assert torch.equal(model(inputs, current), current)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss, cosine = metrics(model(inputs, current), target)
    assert torch.equal(loss, torch.full((2,), 0.0625, device="cpu"))
    assert torch.allclose(cosine, torch.ones(2, device="cpu"))
    loss.mean().backward()
    assert model.readout.weight.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(model(inputs, current), current)


def test_probe_uses_oracle_current_slot_and_binds_clip_order():
    class Episode:
        row = {}

    planned = {"episode_id": "sample", "group_id": "scene", "split": "train", "label": True}
    ranges = clip_ranges(60).tolist()
    episode = Episode()
    current, future = [[end for _, end in arm] for arm in ranges]
    all_ends = sorted(set(current + future))
    episode.row = {
        **planned, "current_ends": current, "future_ends": future,
        "evaluation_indices": list(range(len(LEADS))),
        "clip_ends": all_ends, "clip_sha256": [str(end) for end in all_ends],
    }
    receipt = {"clip_sha256": [str(end) for end in current + future]}
    rows = [{**planned, "ranges": ranges}]
    assert len(_ordered_windows([episode], rows, [receipt])) == len(LEADS)
    episode.row["evaluation_indices"].reverse()
    with pytest.raises(ValueError, match="decoded evaluation clips differ"):
        _ordered_windows([episode], rows, [receipt])
    obs = np.ones((2, len(LEADS), 4))
    pred = 3 * obs
    np.testing.assert_array_equal(_arm_features(obs, pred, "mlp-combined", 0)[0], [1] * 4 + [3] * 4)
    np.testing.assert_array_equal(_arm_features(obs, pred, "mlp-predicted", 0)[0], [3] * 8)
