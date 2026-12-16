import hashlib
import json

import numpy as np
import pytest

pytest.importorskip("torch")

from cv_final_project.video.bottle_raw_queue import approved, read_plan


def test_hardware_gate_requires_all_checks():
    result = dict(all_finite=True, clips=[{}] * 4, min_cosine=1.,
                  max_relative_l2=0., cuda_peak_allocated_bytes=2**30)
    assert approved(result)
    for field, invalid in (("clips", []), ("max_relative_l2", .07), ("min_cosine", .998),
                           ("all_finite", False), ("cuda_peak_allocated_bytes", 24 * 2**30)):
        assert not approved({**result, field: invalid})


def test_plan_digest_checked_before_loading(tmp_path):
    (tmp_path / "plan.json").write_text("corrupt")
    with pytest.raises(ValueError, match="digest"):
        read_plan(tmp_path, "0" * 64)


def test_publish_load_and_derive(tmp_path, capsys):
    from cv_final_project.bottle_raw_derive import derive_cache
    from cv_final_project.bottle_raw_loader import RawTokenCache
    from cv_final_project.video.bottle_raw_queue import publish

    folder = tmp_path / "episodes" / "sample"
    folder.mkdir(parents=True)
    row = dict(episode_id="sample", group_id="scene", split="train", frames_total=26,
               ends=[15, 25], video_sha256="b" * 64, reuse={})
    plan = dict(schema_version=1, episodes=[row])
    digest = "a" * 64
    path = folder / "tokens.npy"
    np.save(path, np.ones((2, 2048, 1024), dtype=np.float16))
    receipt = dict(episode_id="sample", plan_sha256=digest, decoded_video_sha256="b" * 64,
                   reused=0, encoded=2, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   gpu="fixture", source="fixture")
    (folder / "receipt.json").write_text(json.dumps(receipt))
    publish(tmp_path, digest, plan)
    index = tmp_path / "index.json"
    checksum = capsys.readouterr().out.strip()
    assert checksum == hashlib.sha256(index.read_bytes()).hexdigest()
    cache = RawTokenCache(index, expected_plan_sha256=digest)
    assert next(cache.iter_pairs(10)).future_end == 25
    derive_cache(index, checksum, tmp_path / "pooled")
    assert np.all(np.load(tmp_path / "pooled/global.npy") == 1)
    with pytest.raises(FileExistsError):
        publish(tmp_path, digest, plan)
