import json
from pathlib import Path
import runpy

import numpy as np
import pytest

pytest.importorskip("torch")


def _write(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def cache(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "audit-bottle-raw-cache.py"
    namespace = runpy.run_path(str(script))
    audit = namespace["audit"]
    monkeypatch.setitem(audit.__globals__, "TOKEN_SHAPE", (2, 3))
    digest_file = namespace["_sha256"]
    rows = []
    expected = {}
    for scene, split in ((1, "train"), (2, "validation")):
        group = f"goal2-scene-{scene:04d}"
        name = f"{group}-attempt-0"
        path = tmp_path / f"{group}.npy"
        tokens = np.arange(54, dtype=np.float16).reshape(9, 2, 3)
        tokens[0, 0, 0] = -0.0
        expected[name] = tokens
        np.save(path, tokens[[2, 0, 6, 4]])
        rows.append({
            "episode_id": name, "group_id": group, "split": split,
            "frames_total": 96, "ends": list(range(15, 96, 10)), "video_sha256": "a" * 64,
            "reuse": {"15": 1, "35": 0, "55": 3, "75": 2}, "tokens_path": str(path),
            "tokens_sha256": digest_file(path),
        })
    each = {"episodes": 1, "clips": 9, "reused_clips": 4, "new_clips": 5}
    plan = {
        "schema_version": 1, "role": "development", "index_sha256": namespace["DEVELOPMENT_INDEX_SHA256"],
        "encoder": namespace["MODEL_ID"], "encoder_revision": namespace["MODEL_REVISION"],
        "fps": 20, "frames_per_clip": 16, "stride_frames": 10,
        "token_dtype": "float16", "token_shape": [2, 3], "episodes": rows,
        "counts": {"train": each, "validation": each, "total": {key: 2 * value for key, value in each.items()}},
        "bytes": {"token_payload": 216, "reused_payload": 96, "new_payload": 120},
    }
    _write(tmp_path / "plan.json", plan)
    digest, source = digest_file(tmp_path / "plan.json"), "b" * 40
    for index, row in enumerate(rows):
        uuid = f"GPU-{index}-abcd"
        host = "floodcity"
        worker = tmp_path / f"{host}-{index}-build.XYZ"
        proof = tmp_path / f"{host}-{index}-qualify.XYZ"
        for folder, mode in ((worker, "build"), (proof, "qualify")):
            folder.mkdir()
            (folder / "start").write_text(
                f"host={host}\nindex={index}\nuuid={uuid}\nsource={source}\nplan={digest}\nmode={mode}\n"
            )
            (folder / "finish").write_text("exit=0 utc=2026-12-15T00:00:00Z\n")
        identity = {
            "source": source, "plan_sha256": digest, "gpu": uuid,
            "host": host, "runtime": {"numpy": "2.5.5"},
        }
        clips = [{"end": int(end), "source_row": old, "finite": True, "cosine": 1.0, "relative_l2": 0.0}
                 for end, old in rows[0]["reuse"].items()]
        metrics = {
            "episode_id": rows[0]["episode_id"], "clips": clips, "all_finite": True,
            "min_cosine": 1.0, "max_relative_l2": 0.0, "cuda_peak_allocated_bytes": 1,
        }
        qualification = proof / "qualification.json"
        _write(qualification, {"identity": identity, "metrics": metrics})
        _write(tmp_path / f"{uuid}.approved.json", {"run": proof.name, "sha256": digest_file(qualification)})
        name = row["episode_id"]
        claim = tmp_path / "episodes" / name
        claim.mkdir(parents=True)
        path = claim / "tokens.npy"
        np.save(path, expected[name])
        owner = {"run": worker.name, **identity}
        _write(claim / "owner.json", owner)
        _write(claim / "receipt.json", {
            **owner, "episode_id": name, "decoded_video_sha256": row["video_sha256"],
            "reused": 4, "encoded": 5, "shape": [9, 2, 3], "dtype": "float16", "sha256": digest_file(path),
        })
    return audit, digest, source


def test_audit_full_counts_and_independent_samples(cache, tmp_path):
    audit, digest, source = cache
    result = audit(tmp_path, digest, source)
    assert result["counts"]["total"] == {"episodes": 2, "clips": 18, "reused_clips": 8, "new_clips": 10}
    assert result["horizon_pairs_frames"]["total"] == {10: 16, 20: 14, 40: 10, 60: 6, 80: 2}
    assert len(result["workers"]) == 2
    assert all(worker["reuse_sample"]["rows"] == 4 for worker in result["workers"].values())


def test_audit_early_allows_incomplete_running_worker(cache, tmp_path):
    audit, digest, source = cache
    name = "goal2-scene-0002-attempt-0"
    (tmp_path / "episodes" / name / "receipt.json").unlink()
    (tmp_path / "floodcity-1-build.XYZ" / "finish").unlink()
    result = audit(tmp_path, digest, source, early=True)
    assert result["pending_episodes"] == [name]
    assert result["unsampled_workers"] == ["floodcity-1-build.XYZ"]
    assert result["horizon_pairs_frames"]["total"][80] == 1
    with pytest.raises(ValueError, match="run did not finish successfully"):
        audit(tmp_path, digest, source)


def test_requires_exact_reuse_including_signed_zero(cache, tmp_path):
    audit, digest, source = cache
    payload = tmp_path / "episodes" / "goal2-scene-0002-attempt-0" / "tokens.npy"
    tokens = np.load(payload, mmap_mode="r+")
    tokens[0, 0, 0] = 0.0
    tokens.flush()
    with pytest.raises(ValueError, match="reused token bytes differ"):
        audit(tmp_path, digest, source)


def test_rejects_mismatched_qualification_digest(cache, tmp_path):
    audit, digest, source = cache
    path = tmp_path / "floodcity-1-qualify.XYZ" / "qualification.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="qualification digest mismatch"):
        audit(tmp_path, digest, source)


def test_rejects_mismatched_original_digest(cache, tmp_path):
    audit, digest, source = cache
    path = tmp_path / "goal2-scene-0002.npy"
    with path.open("ab") as payload:
        payload.write(b"extra")
    with pytest.raises(ValueError, match="original token SHA-256 mismatch"):
        audit(tmp_path, digest, source)
