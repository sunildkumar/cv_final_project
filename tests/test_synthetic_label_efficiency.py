import numpy as np
import pytest


torch = pytest.importorskip("torch")

from cv_final_project.synthetic_label_efficiency import (
    cycled_batches,
    label_prefixes,
    labeled_training,
    training_epoch,
    xy_batches,
)
from cv_final_project.synthetic_single_clip_fit import build_model


def test_nested_labels_and_equal_sized_batches():
    prefixes = label_prefixes(20, (3, 7, 20), 2026)
    np.testing.assert_array_equal(prefixes[3], prefixes[20][:3])
    np.testing.assert_array_equal(prefixes[7], prefixes[20][:7])
    assert len(np.unique(prefixes[20])) == 20
    assert not np.array_equal(prefixes[20], label_prefixes(20, (20,), 2027)[20])
    observed = torch.arange(20, device="cpu").split(6)
    xy = xy_batches(observed, cycled_batches(3, torch.Generator(device="cpu").manual_seed(17)))
    assert [len(batch) for batch in xy] == [6, 6, 6, 2]
    for cycle in torch.cat(xy).split(3)[:-1]:
        assert sorted(cycle.tolist()) == [0, 1, 2]
    assert xy_batches(observed, None) is observed


@pytest.mark.parametrize("variant", ["direct", "joint"])
def test_corrupted_unlabeled_xy_does_not_change_metrics_or_update(variant):
    random = np.random.default_rng(2026)
    data = {"observed": random.normal(size=(6, 1024)).astype(np.float32),
            "future": random.normal(size=(6, 1024)).astype(np.float32),
            "pixel_xy": random.uniform(0, 79, size=(6, 2)).astype(np.float32)}
    changed = {**data, "pixel_xy": data["pixel_xy"].copy()}
    changed["pixel_xy"][[1, 3, 4, 5]] = np.nan
    label_rows = np.array([0, 2])
    orders = ((torch.tensor([1, 0, 0, 1], device="cpu"),), (torch.tensor([1, 2, 3, 4], device="cpu"),))
    outcomes = []
    for tables in (data, changed):
        torch.manual_seed(2026)
        model = build_model(variant, pretrained=False).to("cpu")
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        auxiliary = None
        if variant == "joint":
            auxiliary = (torch.as_tensor(tables["observed"], device="cpu"),
                         torch.as_tensor(tables["future"], device="cpu"), False)
        inputs, xy = labeled_training(tables, label_rows, "cpu")
        metrics = training_epoch(model, optimizer, inputs, xy, orders, auxiliary, weight=.1)
        outcomes.append((metrics, model.state_dict()))
    assert outcomes[0][0] == outcomes[1][0]
    for parameter in outcomes[0][1]:
        torch.testing.assert_close(outcomes[0][1][parameter], outcomes[1][1][parameter], rtol=0, atol=0)
