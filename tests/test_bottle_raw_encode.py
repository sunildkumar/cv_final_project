import json

import numpy as np
import pytest
torch = pytest.importorskip("torch")

from cv_final_project.video import bottle_raw_encode as raw


def _tokens(end):
    return (np.arange(6, dtype=np.float16) + end).reshape(2, 3)


class Encoder:
    device = torch.device("cpu")

    def __init__(self):
        self.batches = []

    def token_batches(self, clips):
        assert torch.is_inference_mode_enabled()
        ends = clips[:, 0, 0, 0, 0].tolist()
        self.batches.append(ends)
        yield torch.tensor(np.stack([_tokens(end) for end in ends]), device=self.device)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"footage")
    tokens_path = tmp_path / "old.npy"
    np.save(tokens_path, np.stack([_tokens(end) for end in (45, 15, 75, 25)]))
    row = {
        "episode_id": "episode",
        "video_path": str(video_path),
        "video_sha256": raw._sha256(video_path),
        "frames_total": 92,
        "ends": list(range(15, 92, 10)),
        "reuse": {"15": 1, "25": 3, "45": 0, "75": 2},
        "tokens_path": str(tokens_path),
        "tokens_sha256": raw._sha256(tokens_path),
    }
    decoded = []

    def read(video, ranges, frames_per_clip, *, intra_only):
        assert video.path == video_path and video.frame_count == 92
        assert video.fps == 20 and video.width == video.height == 256
        assert frames_per_clip == 16 and intra_only
        ends = [end for start, end in ranges if end - start == 15]
        assert len(ends) == len(ranges)
        decoded.append(ends)
        return np.asarray(ends, dtype=np.uint8).reshape(-1, 1, 1, 1, 1), raw._sha256(video_path)

    monkeypatch.setattr(raw, "_read_clips", read)
    monkeypatch.setattr(raw, "TOKEN_COUNT", 2)
    monkeypatch.setattr(raw, "WIDTH", 3)
    return row, decoded, tmp_path / "output.npy"


def test_merge_raw_rows_in_order_and_refuse_overwrite(inputs):
    row, decoded, output = inputs
    encoder = Encoder()
    record = raw.encode_episode(row, encoder, output)
    assert decoded == [[35, 55, 65, 85]]
    assert encoder.batches == decoded
    tokens = np.load(output, allow_pickle=False)
    assert tokens.dtype == np.float16
    np.testing.assert_array_equal(tokens, np.stack([_tokens(end) for end in row["ends"]]))
    assert record == {
        "episode_id": "episode", "sha256": raw._sha256(output),
        "decoded_video_sha256": row["video_sha256"], "shape": [8, 2, 3],
        "dtype": "float16", "reused": 4, "encoded": 4,
    }
    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        raw.encode_episode(row, encoder, output)
    assert output.read_bytes() == before


def test_pad_last_batch_without_persisting_padding(inputs):
    row, decoded, output = inputs
    row["reuse"].pop("45")
    encoder = Encoder()
    raw.encode_episode(row, encoder, output)
    assert decoded == [[35, 45, 55, 65, 85]]
    assert encoder.batches == [[35, 45, 55, 65], [85, 85, 85, 85]]
    np.testing.assert_array_equal(np.load(output), np.stack([_tokens(end) for end in row["ends"]]))


def test_qualification_encodes_four_existing_clips_without_writing(inputs):
    row, decoded, output = inputs
    encoder = Encoder()
    result = raw.qualify(row, encoder)
    assert decoded == encoder.batches == [[15, 25, 45, 75]]
    assert [clip["source_row"] for clip in result["clips"]] == [1, 3, 0, 2]
    assert result["all_finite"]
    assert result["min_cosine"] == pytest.approx(1)
    assert result["max_relative_l2"] == 0
    assert result["cuda_peak_allocated_bytes"] is None
    assert not output.exists()
    json.dumps(result, allow_nan=False)


def test_all_reuse_checks_footage_hash_without_decoding(inputs):
    row, decoded, output = inputs
    row["ends"] = sorted(map(int, row["reuse"]))
    encoder = Encoder()
    raw.encode_episode(row, encoder, output)
    assert decoded == encoder.batches == []
    output.unlink()
    row["video_sha256"] = "wrong"
    with pytest.raises(ValueError, match="video sha256 mismatch"):
        raw.encode_episode(row, encoder, output)
    assert not output.exists()


def test_rejects_wrong_source_identity(inputs):
    row, decoded, output = inputs
    row["tokens_sha256"] = "wrong"
    with pytest.raises(ValueError, match="source token payload identity mismatch"):
        raw.encode_episode(row, Encoder(), output)
    assert decoded == []
    assert not output.exists()

def test_repeated_latest_reads_only_inclusive_end_and_repeats_frames(inputs, monkeypatch):
    row, _, _ = inputs
    video, _, _, _ = raw._inputs(row)
    ends = [15, 35, 75]

    def read(_, ranges, frames_per_clip, *, intra_only):
        assert intra_only and frames_per_clip == 1
        assert ranges == [(end, end) for end in ends]
        return np.asarray(ends, dtype=np.uint8).reshape(-1, 1, 1, 1, 1), row["video_sha256"]

    class RepeatedEncoder(Encoder):
        def token_batches(self, clips):
            assert clips.shape == (raw.BATCH_SIZE, 1, raw.FRAMES, 1, 1)
            np.testing.assert_array_equal(clips, np.repeat(clips[:, :, :1], raw.FRAMES, axis=2))
            yield from super().token_batches(clips)

    monkeypatch.setattr(raw, "_read_clips", read)
    encoder = RepeatedEncoder()
    tokens = np.stack(list(raw._encoded_tokens(video, ends, encoder, latest=True)))
    assert encoder.batches == [[15, 35, 75, 75]]
    np.testing.assert_array_equal(tokens, np.stack([_tokens(end) for end in ends]))
