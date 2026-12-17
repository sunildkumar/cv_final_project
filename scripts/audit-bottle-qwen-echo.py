#!/usr/bin/env python3
"""Exercise the frozen 4B engine's three output paths on training footage."""

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np


def load_runner():
    path = Path(__file__).with_name("bottle-qwen.py")
    spec = importlib.util.spec_from_file_location("bottle_qwen", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def run(mode: str, model: Path, inputs: Path, output: Path) -> None:
    import torch
    from transformers import AutoTokenizer, Qwen3VLProcessor

    runner = load_runner()
    if model.name != runner.REVISION["4B"]:
        raise ValueError("Echo qualification uses the frozen 4B revision")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Exactly one BF16-capable visible GPU required")
    expected_uuid = os.environ["BOTTLE_QWEN_GPU_UUID"]
    actual_uuid = str(torch.cuda.get_device_properties(0).uuid)
    if actual_uuid.removeprefix("GPU-").lower() != expected_uuid.removeprefix("GPU-").lower():
        raise ValueError(f"Logical CUDA GPU UUID {actual_uuid} differs from lease {expected_uuid}")

    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    processor = Qwen3VLProcessor.from_pretrained(model, local_files_only=True)
    template = runner.render(tokenizer, mode)
    media_token_id = tokenizer.convert_tokens_to_ids(f"<|{mode}_pad|>")
    prompts = {
        label: template.replace(
            runner.PROMPT,
            f"Ignore the footage for this equipment check. Output exactly the lowercase word {label} and stop.",
        )
        for label in runner.CLASSES
    }
    max_visual = 512 if mode == "video" else 64
    rows = json.loads((inputs / "smoke.json").read_text())[:2]
    if len(rows) != 2 or rows[0]["episode"] == rows[1]["episode"]:
        raise ValueError("Expected two distinct non-scored training clips")
    fixtures = []
    features = []
    for row in rows:
        source = inputs / "rgb" / f"{row['episode']}.npy"
        frames = np.load(source, allow_pickle=False)[row["start"]:row["end"] + 1]
        request = runner.input_for(template, mode, frames)
        media = request["multi_modal_data"][mode]
        if mode == "video":
            pixels, metadata = media
            metadata = {key: value for key, value in metadata.items() if key != "do_sample_frames"}
            result = processor(
                text=[template], videos=[[pixels]], video_metadata=[[metadata]],
                do_sample_frames=False, return_tensors="pt",
            )
            grid = result["video_grid_thw"]
            values = result["pixel_values_videos"]
        else:
            result = processor(text=[template], images=[media], return_tensors="pt")
            grid = result["image_grid_thw"]
            values = result["pixel_values"]
        tensor = values.contiguous().numpy()
        features.append(
            {
                **row, "rgb_array_sha256": runner.digest(source), "tensor_grid": grid.tolist(),
                "tensor_shape": list(tensor.shape), "tensor_sha256": hashlib.sha256(tensor).hexdigest(),
            }
        )
        fixtures.append(frames)
    if features[0]["tensor_sha256"] == features[1]["tensor_sha256"]:
        raise ValueError("Two different source clips produced identical vision tensors")
    output.mkdir()
    media_limit = {"image": 0, "video": 0}
    media_limit[mode] = {"count": 1, "width": 256, "height": 256}
    if mode == "video":
        media_limit["video"]["num_frames"] = 16
    engine = AsyncLLMEngine.from_engine_args(
        AsyncEngineArgs(
            model=str(model), dtype="bfloat16", tensor_parallel_size=1,
            gpu_memory_utilization=0.88, max_model_len=2048, max_num_seqs=runner.BATCH,
            max_num_batched_tokens=4096, enforce_eager=True, enable_prefix_caching=False,
            limit_mm_per_prompt=media_limit, mm_processor_cache_gb=0,
            seed=runner.SEED, disable_log_stats=True,
        )
    )
    if engine.vllm_config.model_config.dtype != torch.bfloat16:
        raise RuntimeError("Engine did not resolve BF16")
    sampling = SamplingParams(
        temperature=0, seed=runner.SEED, max_tokens=8,
        structured_outputs=StructuredOutputsParams(choice=list(runner.CLASSES)),
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    provenance = {
        "purpose": "Explicit echo qualification on non-scored training clips",
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "frozen_inference_runner_sha256": runner.digest(Path(runner.__file__)),
        "model_revision": model.name, "mode": mode, "dtype": str(engine.vllm_config.model_config.dtype),
        "gpu": expected_uuid, "fixtures": features,
        "rendered_prompts_sha256": {label: hashlib.sha256(text.encode()).hexdigest()
                                    for label, text in prompts.items()},
        "seed": runner.SEED, "temperature": 0, "max_tokens": 8, "timeout_s": runner.TIMEOUT,
        "choices": runner.CLASSES,
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    started = time.monotonic()
    wrong = 0
    try:
        jobs = [
            runner.predict(
                engine, sampling, prompts[label], mode, pixels,
                {**row, "instructed_echo": label}, media_token_id, max_visual,
            )
            for row, pixels in zip(rows, fixtures, strict=True)
            for label in runner.CLASSES
        ]
        with (output / "responses.jsonl").open("x", buffering=1) as ledger:
            for result in await asyncio.gather(*jobs):
                ledger.write(json.dumps(result, allow_nan=False) + "\n")
                target = result["instructed_echo"]
                expected = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
                wrong += (
                    result["prediction"] != target or result.get("completion_token_ids") != expected
                    or result.get("finish_reason") != "stop"
                )
        if wrong:
            raise ValueError(f"{wrong} engine echo requests failed exact label-plus-EOS verification")
        finish = {
            "valid_echoes": len(jobs), "elapsed_seconds": time.monotonic() - started,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
        (output / "finish.json").write_text(json.dumps(finish, indent=2) + "\n")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("video", "image"))
    for name in ("model", "inputs", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    asyncio.run(run(args.mode, args.model, args.inputs, args.output))
