import numpy as np
import pytest
torch = pytest.importorskip("torch")

from torch import nn

from cv_final_project.bottle_jepa import PooledPredictor, check_native_parity, fit_predictor, native_factory, pooled_positions


def test_native_factory_rejects_a_modified_config_before_loading_weights(tmp_path):
    (tmp_path / "config.json").write_text('{"initializer_range": 0.3}')
    with pytest.raises(ValueError, match=r"unexpected SHA-256 for .*config\.json"):
        native_factory(tmp_path)


def test_native_positions_follow_cell_order_and_two_second_tubelet_offset():
    current, future = pooled_positions()
    native_row = lambda pos: (pos % 256) // 16
    native_col = lambda pos: pos % 16
    coordinates = np.array([(row, col) for row in (1, 5, 9, 13) for col in (1, 5, 9, 13)])
    np.testing.assert_array_equal(np.column_stack((native_row(current), native_col(current))), coordinates)
    np.testing.assert_array_equal(current // 256, np.full(16, 3))
    np.testing.assert_array_equal(future // 256, np.full(16, 23))
    np.testing.assert_array_equal(future - current, np.full(16, 20 * 256))


class FakeEmbeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.predictor_embeddings = nn.Linear(1024, 4, device="cpu")
        self.mask_tokens = nn.Parameter(torch.zeros(2, 1, 1, 4, device="cpu"))


class ContextMean(nn.Module):
    def forward(self, tokens, positions):
        assert torch.all(positions[:, 1:] > positions[:, :-1])
        return (tokens + tokens.mean(dim=1, keepdim=True),)


class FakeCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = FakeEmbeddings()
        self.layer = nn.ModuleList([ContextMean()])
        self.layernorm = nn.Identity()
        self.proj = nn.Linear(4, 1024, device="cpu")


@pytest.mark.parametrize("frozen", [True, False])
def test_forecast_fit_updates_affine_and_respects_predictor_freeze(frozen):
    generator = torch.Generator(device="cpu").manual_seed(11)
    x = torch.randn(6, 16, 1024, generator=generator, device="cpu")
    future = x + 1
    scale = torch.ones(16, 1024, device="cpu")
    model = PooledPredictor(FakeCore(), frozen=frozen)
    fitted = fit_predictor(model, (x[:4], future[:4]), (x[4:], future[4:]), scale, 1, lambda _: None)
    assert (fitted["core_before"] == fitted["core_after"]) is frozen
    assert torch.any(model.output_bias != 0)
    assert fitted["history"][0]["epoch"] == 1
    assert np.isfinite(fitted["history"][0]["val_mse"])
    assert model(x[4:]).shape == future[4:].shape
    with pytest.raises(ValueError, match="16 native-order"):
        model(x[4:, :4])


def test_sparse_path_matches_optional_native_predictor():
    pytest.importorskip("transformers")
    from transformers import VJEPA2Config
    from transformers.models.vjepa2.modeling_vjepa2 import VJEPA2Predictor

    config = VJEPA2Config(
        hidden_size=1024, pred_hidden_size=24, pred_num_attention_heads=2,
        pred_num_hidden_layers=1, pred_num_mask_tokens=10,
        crop_size=256, patch_size=16, frames_per_clip=64, tubelet_size=2,
    )
    config._attn_implementation = "sdpa"
    model = PooledPredictor(VJEPA2Predictor(config).to("cpu"), frozen=True)
    generator = torch.Generator(device="cpu").manual_seed(23)
    current = torch.randn(2, 16, 1024, generator=generator, device="cpu")
    # Different slots make a parity check using the default slot fail.
    with torch.no_grad():
        model.core.embeddings.mask_tokens[0].fill_(0.7)
        model.core.embeddings.mask_tokens[1].fill_(-0.8)
    mask_before = model.core.embeddings.mask_tokens.detach().clone()
    assert check_native_parity(model, current) < 1e-5
    torch.testing.assert_close(model.core.embeddings.mask_tokens, mask_before, rtol=0, atol=0)
    assert not model.core.embeddings._forward_pre_hooks
