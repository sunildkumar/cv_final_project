"""Optional encoder checks, all CPU and random weights; no checkpoint downloads."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn
from cv_final_project.video.encoder import FrozenVJEPAEncoder


class TestProcessor:
    __test__ = False
    def __call__(self, videos, return_tensors, do_sample_frames):
        assert return_tensors == "pt" and do_sample_frames is False
        return {"pixel_values_videos": torch.stack(videos).float() / 255}


class SmallEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 4)
        self.dropout = nn.Dropout(0.9)
    def get_vision_features(self, pixel_values_videos):
        values = self.linear(self.dropout(pixel_values_videos.mean(dim=(1, 3, 4))))
        return torch.stack([values, values + 1], dim=1)


def test_frozen_encoder_chunking_pooling_dtype_and_no_grad():
    torch.manual_seed(23)
    model = SmallEncoder().to("cpu")
    encoder = FrozenVJEPAEncoder(model, TestProcessor(), device="cpu", clip_batch_size=1, frames_per_clip=2)
    clips = np.full((3, 3, 2, 8, 8), 100, dtype=np.uint8)
    result = encoder.encode(clips)
    tokens = encoder.encode(clips, tokens=True)
    assert tokens.shape == (3, 2, 4)
    np.testing.assert_allclose(tokens[:, 1]-tokens[:, 0], 1, atol=1e-6)
    np.testing.assert_array_equal(tokens.mean(1), result)
    assert result.shape == (3, 4) and result.dtype == np.float32
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    assert all(p.grad is None for p in model.parameters())
    np.testing.assert_array_equal(result, encoder.encode(clips))
    values = torch.full((3, 3), 100 / 255, device="cpu")
    np.testing.assert_allclose(result, (model.linear(values) + 0.5).detach().numpy(), atol=1e-7)


@pytest.mark.parametrize("clips", [
    np.zeros((2, 3, 8, 8), dtype=np.uint8), np.zeros((1, 1, 2, 8, 8), dtype=np.uint8),
    np.zeros((1, 3, 3, 8, 8), dtype=np.uint8), np.zeros((1, 3, 2, 8, 8), dtype=np.float32),
])
def test_bad_encoder_inputs(clips):
    encoder = FrozenVJEPAEncoder(SmallEncoder().to("cpu"), TestProcessor(), device="cpu", frames_per_clip=2)
    with pytest.raises(ValueError):
        encoder.encode(clips)


def test_real_transformers_vjepa_processor_and_encoder_without_download():
    transformers = pytest.importorskip("transformers")
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(23)
        config = transformers.VJEPA2Config(
            crop_size=16, patch_size=8, frames_per_clip=2, tubelet_size=2,
            hidden_size=16, num_attention_heads=2, num_hidden_layers=1,
            pred_hidden_size=16, pred_num_attention_heads=2, pred_num_hidden_layers=1,
        )
        model = transformers.VJEPA2Model(config).to("cpu")
        processor = transformers.VJEPA2VideoProcessor(
            size={"shortest_edge": 16}, crop_size={"height": 16, "width": 16},
            do_sample_frames=False,
        )
        encoder = FrozenVJEPAEncoder(model, processor, device="cpu", frames_per_clip=2)
        result = encoder.encode(np.full((1, 3, 2, 16, 16), 127, dtype=np.uint8))
        assert result.shape == (1, 16) and np.isfinite(result).all()
    finally:
        torch.set_num_threads(previous_threads)


def test_cuda_preflight_fails_before_checkpoint_download(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="refusing to download"):
        FrozenVJEPAEncoder.from_pretrained(device="cuda")
