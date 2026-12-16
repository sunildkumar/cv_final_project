"""Transfer the pinned vision-only V-JEPA 2 predictor to a pooled bottle grid."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bottle_spatial import SpatialClassifier, fit_component, initialized, load_grids
from .bottle_stream_predictors import FEATURE_DIM, GRID_SIZE
from .stream_tune import save_json
from .stream_tune_data import LABELS_SHA256, POOLED_INDEX_SHA256, SCENE_COUNTS, WINDOW_COUNTS, _fit_normalization, _verify
from .stream_tune_loop import class_weights, score
from .video.bottle_oracle_cache import FUTURE_OFFSET
from .video.encoder import MODEL_ID, MODEL_REVISION

MODEL_SHA = "25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b"
CONFIG_SHA = "3dec96fe962e94e569182d3a7b9ef0dd74b6b8c89c337a428e43e10d593e70c9"
TRANSFORMERS_VERSION = "5.22.2"
SEED = 2026
ACTIVE_MASK = 0
BATCH = 128
PREDICTOR_EPOCHS = 15
HEAD_EPOCHS = 8
LR = 0.0003
WEIGHT_DECAY = 0.1
MAX_BYTES = 20 * 2**30
MODES = ("frozen", "fine_tuned", "random")


def pooled_positions(device="cpu"):
    """Anchor each pooled cell at a representative native rotary position."""
    axis = torch.arange(1, 16, 4, dtype=torch.long, device=device)
    patches = (axis[:, None] * 16 + axis).flatten()
    current = 3 * 16**2 + patches
    return current, current + (FUTURE_OFFSET // 2) * 16**2


class PooledPredictor(nn.Module):
    """Invoke the native predictor on sparse, already pooled encoder features."""

    def __init__(self, predictor, *, frozen):
        super().__init__()
        self.core = predictor.requires_grad_(not frozen)
        self.frozen = frozen
        current, future = pooled_positions()
        self.register_buffer("current_positions", current, persistent=False)
        self.register_buffer("future_positions", future, persistent=False)
        self.output_scale = nn.Parameter(torch.ones(FEATURE_DIM))
        self.output_bias = nn.Parameter(torch.zeros(FEATURE_DIM))

    def raw_prediction(self, current):
        if current.ndim != 3 or current.shape[1:] != (GRID_SIZE, FEATURE_DIM):
            raise ValueError("expected 16 native-order pooled encoder cells per example")
        embeddings = self.core.embeddings
        context = embeddings.predictor_embeddings(current)
        targets = embeddings.mask_tokens[ACTIVE_MASK].expand(len(current), GRID_SIZE, -1)
        tokens = torch.cat((context, targets), dim=1)
        positions = torch.cat((self.current_positions, self.future_positions))
        positions = positions[None, :].expand(len(current), -1)
        # Context then target is already the sorted order of the native indices.
        for layer in self.core.layer:
            tokens = layer(tokens, positions)[0]
        return self.core.proj(self.core.layernorm(tokens[:, GRID_SIZE:]))

    def forward(self, current):
        if self.frozen:
            with torch.no_grad():
                prediction = self.raw_prediction(current)
        else:
            prediction = self.raw_prediction(current)
        return prediction.float() * self.output_scale + self.output_bias


@torch.no_grad()
def check_native_parity(model, current):
    """Compare with the unmodified HF masked API on the same sparse positions."""
    model.eval()
    context = model.current_positions.expand(len(current), -1)
    target = model.future_positions.expand(len(current), -1)
    dense = current.new_zeros((len(current), model.current_positions[-1].item() + 1, FEATURE_DIM))
    dense[:, model.current_positions] = current
    # The released slot is 0, while the native API defaults to slot 1.
    def select_released_slot(_module, args, kwargs):
        return args, dict(kwargs, mask_index=ACTIVE_MASK)

    hook = model.core.embeddings.register_forward_pre_hook(select_released_slot, with_kwargs=True)
    try:
        expected = model.core(dense, [context], [target]).last_hidden_state
    finally:
        hook.remove()
    actual = model.raw_prediction(current)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    return (actual - expected).abs().max().item()


def native_factory(path):
    config_path = path / "config.json"
    _verify(config_path, CONFIG_SHA)

    from safetensors import safe_open
    from transformers import VJEPA2Config
    from transformers.models.vjepa2.modeling_vjepa2 import VJEPA2Predictor

    if version("transformers") != TRANSFORMERS_VERSION:
        raise ValueError(f"expected Transformers {TRANSFORMERS_VERSION}")
    config = VJEPA2Config.from_json_file(config_path)
    if (config.hidden_size, config.pred_hidden_size, config.pred_num_hidden_layers,
            config.pred_num_attention_heads, config.frames_per_clip, config.crop_size,
            config.patch_size, config.tubelet_size, config.pred_num_mask_tokens) != (
            1024, 384, 12, 12, 64, 256, 16, 2, 10):
        raise ValueError("unexpected pinned V-JEPA 2 geometry")
    config._attn_implementation = "sdpa"
    model_path = path / "model.safetensors"
    _verify(model_path, MODEL_SHA)
    prefix = "predictor."
    with safe_open(model_path, framework="pt", device="cpu") as weights:
        state = {name.removeprefix(prefix): weights.get_tensor(name)
                 for name in weights.keys() if name.startswith(prefix)}
    if not state:
        raise ValueError("pinned checkpoint contains no predictor tensors")

    def create(arm):
        with torch.random.fork_rng(devices=[]), torch.device("cpu"), torch.no_grad():
            torch.random.default_generator.manual_seed(SEED)
            core = VJEPA2Predictor(config)
            if arm == "random":
                # Match the pinned HF initialization for predictor linear/norm/mask parameters.
                for module in core.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.trunc_normal_(module.weight, std=config.initializer_range)
                        if module.bias is not None:
                            nn.init.zeros_(module.bias)
            else:
                core.load_state_dict(state, strict=True)
            return PooledPredictor(core, frozen=arm == "frozen")

    return create


def fingerprint(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def mixed_precision(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


@torch.no_grad()
def forecast_mse(model, current, future, scale):
    model.eval()
    total = current.new_zeros(())
    for x, truth in zip(current.split(BATCH), future.split(BATCH), strict=True):
        with mixed_precision(current.device):
            forecast = model(x)
        total += ((forecast - truth) / scale).square().sum()
    return (total / current.numel()).item()


def fit_predictor(model, train, val, scale, epochs, log):
    current, future = train
    device = current.device
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY,
    )
    generator = torch.Generator(device=device).manual_seed(SEED)
    before_core = fingerprint(model.core)
    before_calibration = (model.output_scale.detach().clone(), model.output_bias.detach().clone())
    initial = forecast_mse(model, *val, scale)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        if model.frozen:
            model.core.eval()
        order = torch.randperm(len(current), generator=generator, device=device)
        total = current.new_zeros(())
        for rows in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            with mixed_precision(device):
                forecast = model(current[rows])
            loss = ((forecast - future[rows]) / scale).square().mean()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(rows)
        train_mse = (total / len(current)).item()
        val_mse = forecast_mse(model, *val, scale)
        if not np.isfinite([train_mse, val_mse]).all():
            raise ValueError(f"nonfinite V-JEPA 2 transfer at epoch {epoch}")
        row = dict(epoch=epoch, train_mse=train_mse, val_mse=val_mse)
        history.append(row)
        log(row)
    after_core = fingerprint(model.core)
    after_calibration = (model.output_scale, model.output_bias)
    if model.frozen != (before_core == after_core):
        raise ValueError("pretrained core freezing or parameter update check failed")
    if (all(torch.equal(before, after) for before, after in zip(before_calibration, after_calibration, strict=True))
            or not all(parameter.isfinite().all() for parameter in model.parameters())):
        raise ValueError("invalid affine calibration fit")
    model.eval().requires_grad_(False)
    return dict(initial_val_mse=initial, history=history,
                core_before=before_core, core_after=after_core,
                trainable_parameters=sum(p.numel() for group in optimizer.param_groups for p in group["params"]))


@torch.no_grad()
def materialize(model, current):
    output = torch.empty_like(current)
    for source, target in zip(current.split(BATCH), output.split(BATCH), strict=True):
        with mixed_precision(current.device):
            target.copy_(model(source))
        if not target.isfinite().all():
            raise ValueError("nonfinite V-JEPA 2 forecast")
    return output


class NormalizedHead(SpatialClassifier):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("grid_mean", mean)
        self.register_buffer("grid_scale", scale)

    def forward(self, current, second):
        return super().forward((current - self.grid_mean) / self.grid_scale,
                               (second - self.grid_mean) / self.grid_scale)


def run(pilot, pooled, snapshot, out, qualify, log, device):
    current, future, y, n_train, rows = load_grids(pilot, pooled, device)
    print("Verified matched 4x4 features", flush=True)
    mean, scale = _fit_normalization(current, torch.arange(n_train, device=device))
    fitting = slice(0, n_train)
    validation = slice(n_train, None)
    weights = class_weights(y[fitting])
    cfg = dict(batch=256, lr=LR, wd=WEIGHT_DECAY, seed=SEED)
    create = native_factory(snapshot)
    probabilities = dict(rows)
    evidence = dict(predictors={}, arms={})
    initial = {}

    def logger(arm):
        def record(metrics):
            print(arm, metrics, flush=True)
            log({f"{arm}/{key}": value for key, value in metrics.items()})
        return record

    def fit_head(name, second):
        head = initialized(lambda: NormalizedHead(mean, scale), SEED, device)
        train = current[fitting], second[fitting], y[fitting]
        val = current[validation], second[validation], y[validation]
        details = fit_component(head, train, val, cfg, 1 if qualify else HEAD_EPOCHS, logger(name))
        metrics, probs = score(head, val, weights)
        if not probs.isfinite().all() or not torch.allclose(probs.sum(dim=1), torch.ones_like(probs[:, 0])):
            raise ValueError(f"invalid validation probabilities for {name}")
        probabilities[name] = probs.cpu().numpy()
        evidence["arms"][name] = dict(details, validation=metrics)
        torch.save(head.state_dict(), out / f"head-{name}.pt")

    fit_head("current", current)
    fit_head("true", future)
    for arm in MODES:
        model = create(arm).to(device)
        core_hash = fingerprint(model.core)
        initial[arm] = core_hash
        if arm == "frozen":
            evidence["native_api_max_absolute_delta"] = check_native_parity(model, current[:1])
            evidence["released_active_mask_nonzero"] = int(
                torch.count_nonzero(model.core.embeddings.mask_tokens[ACTIVE_MASK]).item()
            )
        elif (core_hash == initial["frozen"]) != (arm == "fine_tuned"):
            raise ValueError("unexpected pretrained or random initialization identity")
        details = fit_predictor(model, (current[fitting], future[fitting]),
                                (current[validation], future[validation]), scale,
                                1 if qualify else PREDICTOR_EPOCHS, logger(f"predictor/{arm}"))
        evidence["predictors"][arm] = details
        torch.save(model.state_dict(), out / f"predictor-{arm}.pt")
        fit_head(arm, materialize(model, current))
        del model

    np.savez_compressed(out / f"s{SEED}.npz", **probabilities)
    with torch.no_grad():
        copy_total = current.new_zeros(())
        for x, t in zip(current[validation].split(BATCH), future[validation].split(BATCH), strict=True):
            copy_total += ((x - t) / scale).square().sum()
        evidence["copy_validation_mse"] = (copy_total / current[validation].numel()).item()
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "pooled", "snapshot", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("mode", choices=("qualify", "build"))
    parser.add_argument("--wandb-site", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    if not args.cpu and torch.cuda.device_count() != 1:
        raise RuntimeError("expected one admitted GPU")
    device = torch.device("cpu" if args.cpu else "cuda:0")
    torch.set_float32_matmul_precision("highest")
    if not args.cpu:
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    qualify = args.mode == "qualify"
    config = dict(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seed=SEED, mode=args.mode, model_id=MODEL_ID, revision=MODEL_REVISION, model_sha256=MODEL_SHA,
        model_config_sha256=CONFIG_SHA,
        transformers=TRANSFORMERS_VERSION, torch=str(torch.__version__), cuda=torch.version.cuda,
        device="cpu" if args.cpu else torch.cuda.get_device_name(device), horizon_frames=FUTURE_OFFSET,
        labels_sha256=LABELS_SHA256, pooled_index_sha256=POOLED_INDEX_SHA256,
        windows=WINDOW_COUNTS, scenes=SCENE_COUNTS, snapshot=str(args.snapshot.resolve()),
        predictor_batch=BATCH, head_batch=256, lr=LR, weight_decay=WEIGHT_DECAY,
        predictor_epochs=1 if qualify else PREDICTOR_EPOCHS, head_epochs=1 if qualify else HEAD_EPOCHS,
        precision="FP32" if args.cpu else "BF16 predictor autocast with FP32 parameters; FP32 classifier",
        predictor_control="shared channelwise affine calibration, identity initialization",
        selection="fixed final epoch",
    )
    save_json(args.out / "config.json", config)

    def execute(log):
        results = run(args.pilot, args.pooled, args.snapshot, args.out, qualify, log, device)
        if args.cpu:
            return dict(results, config=config)
        allocated = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
        if max(allocated, reserved) >= MAX_BYTES:
            raise RuntimeError(f"V-JEPA 2 memory gate exceeded: {allocated} allocated, {reserved} reserved")
        return dict(results, config=config, peak_allocated_bytes=allocated, peak_reserved_bytes=reserved)

    if qualify:
        save_json(args.out / "proof.json", execute(lambda _: None))
    else:
        if args.wandb_site:
            sys.path.append(str(args.wandb_site.resolve(strict=True)))
        import wandb

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        with wandb.init(entity="cv-final-project", project="libero-forecasting",
                        name=f"fit-vjepa2-bottle-pooled-h2-seed{SEED}-{timestamp}",
                        config=config, dir=str(args.out.resolve()), mode="online") as tracker:
            print(tracker.url, flush=True)
            save_json(args.out / "results.json", dict(execute(tracker.log), wandb_url=tracker.url))
    print("SUCCESS", flush=True)


if __name__ == "__main__":
    main()
