import numpy as np
import pytest

from cv_final_project.libero_parallel import aggregate_split, encode_shard, make_plan
from cv_final_project.libero_protocol import MODELS, bind, read_json, stage
from cv_final_project.video.collection import digest, write_json


class FakeEncoder:
    device, model_id, revision = "cpu", "fixture-encoder", "fixture"
    calls = 0

    def encode(self, clips):
        self.calls += 1
        return np.repeat(clips.astype(np.float32).mean((1, 2, 3, 4))[:, None], 8, axis=1)


def test_shards_consolidate_verified_payloads_and_preserve_split_coverage(release_protocol, tmp_path):
    release, protocol, _ = release_protocol
    staging = tmp_path / "stage"
    stage(release, protocol, staging)
    plan_path = tmp_path / "plan.json"
    plan = make_plan(staging, plan_path, 2)
    all_episodes = [episode for shard in plan["shards"].values() for episode in shard["episodes"]]
    annotations = read_json(staging / "annotations.json")
    assert len(all_episodes) == len(set(all_episodes)) == len(annotations)
    assert set(all_episodes) == {row["episode_id"] for row in annotations}
    gate = tmp_path / "gate.json"
    profile = {"model_id": FakeEncoder.model_id, "model_revision": FakeEncoder.revision,
               "pooling": "encoder token mean per clip"}
    write_json(gate, {"passed": True, "protocol_sha256": digest(protocol), "profile": profile,
                      "results": [{"model": model, "passed": True, "exact_reload": True} for model in MODELS]})
    shards = tmp_path / "shards"
    with pytest.raises(FileNotFoundError):
        aggregate_split(staging, plan_path, "train", gate, shards, tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()
    encoder = FakeEncoder()
    for shard in plan["shards"]:
        first = encode_shard(staging, plan_path, shard, gate, shards, encoder)
        calls = encoder.calls
        assert encode_shard(staging, plan_path, shard, gate, shards, encoder) == first
        assert encoder.calls == calls
    for split in ("train", "validation", "test"):
        count = sum(s["windows"] for s in plan["shards"].values() if s["split"] == split)
        result = aggregate_split(staging, plan_path, split, gate, shards, tmp_path / split)
        assert result["windows"] == count

    train = tmp_path / "train/manifest.json"
    validation = tmp_path / "validation/manifest.json"
    cache = read_json(train)
    payload = train.parent / cache["windows"][0]["file"]
    payload.write_bytes(b"changed after aggregation")
    with pytest.raises(ValueError, match="differs from encoder receipt"):
        bind(staging, [train, validation], tmp_path / "unverified", fit_only=True)

    manifest = shards / "train-000/episode-0000/manifest.json"
    receipt = manifest.parent.parent / "shard.json"
    origin = read_json(manifest)
    origin["manifest_sha256"] = "wrong-stage"
    write_json(manifest, origin)
    shard = read_json(receipt)
    shard["manifests"][0] = digest(manifest)
    write_json(receipt, shard)
    with pytest.raises(ValueError, match="incorrect episode manifest"):
        aggregate_split(staging, plan_path, "train", gate, shards, tmp_path / "wrong-source")
