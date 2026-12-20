#!/usr/bin/env python3
"""Qualification and fixed validation inference for the Qwen bottle baseline."""

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from uuid import uuid4

import numpy as np

CLASSES = ("continue", "fail", "complete")
PROMPT = (
    "You are observing a fixed camera during a robot task to place a bottle upright "
    "in the target cabinet. Predict the first terminal event in the next two seconds "
    "after the current observation. Answer complete if the bottle will be placed stably "
    "upright in the target cabinet. Answer fail if a grasp will miss without recovery, "
    "the bottle will tip, or placement will fail. Answer continue if neither terminal "
    "event will occur in the next two seconds. Reply with exactly one label: "
    "continue, fail, or complete."
)
BATCH = 8
TIMEOUT = 180
SEED = 2026
REVISION = {
    "0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    "2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "27B": "81a287ca484a5e71148f5beb7f367bb5286d70f9",
}


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def render(tokenizer, mode: str) -> str:
    text = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": [{"type": mode}, {"type": "text", "text": PROMPT}],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if "<think>\n\n</think>" not in text or "<tools>" in text:
        raise ValueError("Chat template did not disable thinking or introduced tools")
    token = "<|video_pad|>" if mode == "video" else "<|image_pad|>"
    if text.count(token) != 1 or text.count(PROMPT) != 1:
        raise ValueError("Chat template media/text mismatch")
    return text


def input_for(prompt: str, mode: str, frames: np.ndarray) -> dict:
    if frames.shape != (16, 256, 256, 3) or frames.dtype != np.uint8:
        raise ValueError(f"Expected 16 exact 256×256 RGB frames: {frames.shape}, {frames.dtype}")
    if mode == "image":
        data = {"image": np.ascontiguousarray(frames[-1])}
    else:
        data = {
            "video": (
                np.ascontiguousarray(frames),
                {
                    "total_num_frames": 16, "fps": 20.0, "duration": 0.8,
                    "frames_indices": list(range(16)), "video_backend": "numpy",
                    "do_sample_frames": False,
                },
            )
        }
    return {"prompt": prompt, "multi_modal_data": data}


def parse(text: str) -> str | None:
    return text if text in CLASSES else None


def gpu_memory() -> dict:
    used, total = subprocess.check_output(
        [
            "nvidia-smi", "-i", os.environ["BOTTLE_QWEN_GPU_UUID"],
            "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip().split(",")
    return {"used_mib": int(used), "total_mib": int(total)}


def processor_proof(model: Path, tokenizer, mode: str, prompt: str) -> dict:
    from transformers import Qwen3VLProcessor

    processor = Qwen3VLProcessor.from_pretrained(model, local_files_only=True)
    markers = (8 + 14 * np.arange(16)).astype(np.uint8)
    fixture = np.broadcast_to(markers[:, None, None, None], (16, 256, 256, 3)).copy()
    if mode == "video":
        request = input_for(prompt, mode, fixture)
        frames, metadata = request["multi_modal_data"]["video"]
        features = processor(
            text=[prompt],
            videos=[[frames]],
            video_metadata=[[{key: val for key, val in metadata.items() if key != "do_sample_frames"}]],
            do_sample_frames=False,
            return_tensors="pt",
        )
        grid = features["video_grid_thw"][0].tolist()
        if grid != [8, 16, 16]:
            raise ValueError(f"Unexpected video grid: {grid}")
        pixels = features["pixel_values_videos"].numpy().reshape(8, 16 * 16, 3, 2, -1)
        values = pixels[:, 0, 0, :, 0]
        expected = (markers.reshape(8, 2) / 255.0 - processor.video_processor.image_mean[0])
        expected /= processor.video_processor.image_std[0]
        np.testing.assert_allclose(values, expected, rtol=0, atol=2e-6)
        prompt_ids = features["input_ids"][0].tolist()
        text = tokenizer.decode(prompt_ids)
        timestamps = re.findall(r"<([0-9.]+) seconds>", text)
        expected_timestamps = [f"{(start / 20 + (start + 1) / 20) / 2:.1f}" for start in range(0, 16, 2)]
        if timestamps != expected_timestamps:
            raise ValueError(f"Unexpected relative video timestamps: {timestamps}")
        media_tokens = prompt_ids.count(tokenizer.convert_tokens_to_ids("<|video_pad|>"))
    else:
        features = processor(text=[prompt], images=[fixture[-1]], return_tensors="pt")
        grid = features["image_grid_thw"][0].tolist()
        if grid != [1, 16, 16]:
            raise ValueError(f"Unexpected image grid: {grid}")
        pixels = features["pixel_values"].numpy()
        expected = (markers[-1] / 255.0 - processor.image_processor.image_mean[0])
        expected /= processor.image_processor.image_std[0]
        np.testing.assert_allclose(pixels[:, 0], expected, rtol=0, atol=2e-6)
        prompt_ids = features["input_ids"][0].tolist()
        media_tokens = prompt_ids.count(tokenizer.convert_tokens_to_ids("<|image_pad|>"))
        timestamps = []
    return {
        "visual_grid": grid, "relative_timestamps_seconds": timestamps,
        "visual_tokens": media_tokens, "all_prompt_tokens": len(prompt_ids),
        "ordered_uint8_marker_levels": markers.tolist() if mode == "video" else [int(markers[-1])],
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }


async def predict(engine, sampling, prompt, mode, frames, row, media_token_id, expected_media_tokens):
    request = input_for(prompt, mode, frames)
    frame_digest = hashlib.sha256(memoryview(frames[-1])).hexdigest()
    started = time.monotonic()
    last = None

    async def generate():
        nonlocal last
        async for response in engine.generate(request, sampling, request_id=uuid4().hex):
            last = response

    try:
        await asyncio.wait_for(generate(), timeout=TIMEOUT)
    except TimeoutError:
        return {**row, "status": "timeout", "raw": None, "prediction": None,
                "latency_seconds": time.monotonic() - started, "latest_frame_sha256": frame_digest}
    elapsed = time.monotonic() - started
    if last is None or not last.finished or len(last.outputs) != 1:
        raise RuntimeError("vLLM did not return a finished single-candidate response")
    completion = last.outputs[0]
    visual_tokens = last.prompt_token_ids.count(media_token_id)
    if visual_tokens != expected_media_tokens:
        raise RuntimeError(f"Inference visual tokens {visual_tokens} != qualified {expected_media_tokens}")
    label = parse(completion.text)
    return {
        **row, "status": "valid" if label is not None else "invalid",
        "raw": completion.text, "prediction": label, "latency_seconds": elapsed,
        "finish_reason": completion.finish_reason, "prompt_tokens": len(last.prompt_token_ids),
        "visual_tokens": visual_tokens, "completion_token_ids": list(completion.token_ids),
        "latest_frame_sha256": frame_digest,
        "media_sha256": hashlib.sha256(memoryview(request["multi_modal_data"][mode][0] if mode == "video"
                                                   else request["multi_modal_data"][mode])).hexdigest(),
    }


async def run(args):
    import torch
    from transformers import AutoTokenizer
    if args.model.name != REVISION[args.size]:
        raise ValueError("Snapshot path does not identify the frozen model revision")
    if args.mode == "image" and args.size != "4B":
        raise ValueError("The latest frame control is frozen at Qwen3.5-4B")
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Exactly one BF16-capable visible GPU required")
    expected_uuid = os.environ["BOTTLE_QWEN_GPU_UUID"]
    actual_uuid = str(torch.cuda.get_device_properties(0).uuid)
    if actual_uuid.removeprefix("GPU-").lower() != expected_uuid.removeprefix("GPU-").lower():
        raise ValueError(f"Logical CUDA GPU UUID {actual_uuid} differs from lease {expected_uuid}")
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams

    config = json.loads((args.model / "config.json").read_text())
    vision_config = config["vision_config"]
    text_config = config["text_config"]
    if vision_config["patch_size"] != 16 or vision_config["temporal_patch_size"] != 2:
        raise ValueError("Unexpected checkpoint visual geometry")
    model_dtype = text_config.get("dtype", text_config.get("torch_dtype"))
    if model_dtype != "bfloat16":
        raise ValueError(f"Checkpoint configuration dtype {model_dtype!r} is not BF16")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt = render(tokenizer, args.mode)
    media_token_id = tokenizer.convert_tokens_to_ids(f"<|{args.mode}_pad|>")
    proof = processor_proof(args.model, tokenizer, args.mode, prompt)
    args.output.mkdir()
    if args.phase == "smoke":
        rows = json.loads((args.inputs / "smoke.json").read_text())
        media_hashes = None
    else:
        manifest = args.inputs / f"{args.phase}.json"
        if digest(manifest) != args.manifest_hash:
            raise ValueError("Validation manifest hash mismatch")
        membership = json.loads(manifest.read_text())
        rows, media_hashes = membership["rows"], membership["video_arrays"]
        if args.phase == "validation" and len(rows) != 1429:
            raise ValueError("Validation cohort size mismatch")
        if args.phase == "assessment" and (membership["data"] != "continuous-v1-assessment" or not rows):
            raise ValueError("Invalid assessment manifest")
    media_limit = {"image": 0, "video": 0}
    media_limit[args.mode] = {"count": 1, "width": 256, "height": 256}
    if args.mode == "video":
        media_limit["video"]["num_frames"] = 16
    engine = AsyncLLMEngine.from_engine_args(
        AsyncEngineArgs(
            model=str(args.model), dtype="bfloat16", tensor_parallel_size=1,
            gpu_memory_utilization=0.88, max_model_len=2048, max_num_seqs=BATCH,
            max_num_batched_tokens=4096, enforce_eager=True, enable_prefix_caching=False,
            limit_mm_per_prompt=media_limit, mm_processor_cache_gb=0,
            seed=SEED, disable_log_stats=True,
        )
    )
    config = engine.vllm_config
    if config.model_config.dtype != torch.bfloat16:
        raise RuntimeError(f"vLLM resolved unexpected dtype: {config.model_config.dtype}")
    engine_source = Path(__import__("vllm").__file__).parent
    provenance = {
        "checkpoint": f"Qwen/Qwen3.5-{args.size}", "revision": REVISION[args.size], "mode": args.mode,
        "dtype": str(config.model_config.dtype), "tp": 1, "batch_concurrency": BATCH, "timeout_s": TIMEOUT,
        "seed": SEED, "temperature": 0, "max_tokens": 8, "retried_requests": 0,
        "processor_proof": proof, "gpu": os.environ["BOTTLE_QWEN_GPU_UUID"],
        "vllm_video_processor_sha256": digest(engine_source / "model_executor/models/qwen3_vl.py"),
        "artifact_sha256": {path.name: digest(path) for path in args.model.iterdir()
                            if path.suffix in {".json", ".jinja"}},
        "cuda": torch.version.cuda, "torch": torch.__version__,
        "gpu_after_engine_init": gpu_memory(), "phase": args.phase, "profile_media": media_limit,
        "manifest_sha256": args.manifest_hash,
        "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "source": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    wandb_run = None
    if args.phase in ("validation", "assessment"):
        import wandb

        wandb_run = wandb.init(
            entity="cv-final-project", project="libero-forecasting",
            name=f"eval-qwen35-{args.size.lower()}-bottle-v1-{args.phase}-{args.mode}-seed{SEED}-{args.output.parent.name}",
            config=provenance, dir=str(args.output),
        )
    sampling = SamplingParams(
        temperature=0, seed=SEED, max_tokens=8,
        structured_outputs=StructuredOutputsParams(choice=list(CLASSES)),
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    arrays = {}
    counts = {"valid": 0, "invalid": 0, "timeout": 0}
    started = time.monotonic()
    try:
        with (args.output / "responses.jsonl").open("x", buffering=1) as ledger:
            for index in range(0, len(rows), BATCH):
                jobs = []
                for row in rows[index:index + BATCH]:
                    episode = row["episode"]
                    if episode not in arrays:
                        path = args.inputs / "rgb" / f"{episode}.npy"
                        if media_hashes is not None and digest(path) != media_hashes[episode]:
                            raise ValueError(f"RGB array digest mismatch: {episode}")
                        arrays[episode] = np.load(path, mmap_mode="r", allow_pickle=False)
                    frames = arrays[episode][row["start"]:row["end"] + 1]
                    jobs.append(predict(engine, sampling, prompt, args.mode, frames, row,
                                        media_token_id, proof["visual_tokens"]))
                for response in await asyncio.gather(*jobs):
                    ledger.write(json.dumps(response, allow_nan=False) + "\n")
                    counts[response["status"]] += 1
                if wandb_run and (index % 128 == 0 or sum(counts.values()) == len(rows)):
                    wandb_run.log({**counts, "processed": sum(counts.values()),
                                   "inference_wall_seconds": time.monotonic() - started})
        if args.phase == "smoke" and counts["valid"] != len(rows):
            raise ValueError(f"Non-scored smoke did not produce valid constrained labels: {counts}")
        info = {
            **counts, "elapsed_seconds": time.monotonic() - started,
            "gpu_at_completion": gpu_memory(), "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
        (args.output / "finish.json").write_text(json.dumps(info, indent=2) + "\n")
        if wandb_run:
            wandb_run.summary.update(info)
            (args.output / "wandb-url").write_text(wandb_run.url + "\n")
    finally:
        if wandb_run:
            wandb_run.finish()
        engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "validation", "assessment"))
    parser.add_argument("size", choices=REVISION)
    parser.add_argument("mode", choices=("video", "image"))
    parser.add_argument("model", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest-hash")
    asyncio.run(run(parser.parse_args()))
