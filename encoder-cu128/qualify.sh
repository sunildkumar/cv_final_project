#!/usr/bin/env bash
# Run from the reviewed repository checkout with its encoder runtime already synced.
set -euo pipefail

fail() { printf 'qualification: %s\n' "$*" >&2; exit 1; }
[[ $# == 2 ]] || fail 'usage: encoder-cu128/qualify.sh APPROVED_GPU_UUID EMPTY_OUTPUT_DIR'
gpu_uuid=$1
[[ $gpu_uuid =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] || fail 'expected a physical GPU UUID'
[[ $(hostname -s) == floodcity ]] || fail 'this qualification is restricted to floodcity'
[[ -n ${UV_PROJECT_ENVIRONMENT:-} ]] || fail 'set UV_PROJECT_ENVIRONMENT to the prepared encoder venv'
[[ -x $UV_PROJECT_ENVIRONMENT/bin/python ]] || fail 'prepared encoder Python does not exist'
[[ -d $2 ]] || fail 'output directory must already exist'
output=$(realpath -e -- "$2")
[[ -z $(find "$output" -mindepth 1 -maxdepth 1 -print -quit) ]] || fail 'output directory must be empty'
[[ $(git rev-parse --show-toplevel) == "$PWD" && -f encoder-cu128/uv.lock ]] || fail 'run from the repository root'
[[ -z $(git status --porcelain) ]] || fail 'checkout must be clean'

lock="/run/lock/cv-final-project-${gpu_uuid}.lock"
exec 9>>"$lock"
flock --nonblock 9 || fail "GPU reservation is held: $gpu_uuid"

# Admission checks are inside the lease. Require physical GPU 0 and fail closed
# if there are compute processes or there is unexplained device activity.
device=$(nvidia-smi -i "$gpu_uuid" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
IFS=, read -r index actual_uuid memory_used utilization <<<"${device//[[:space:]]/}"
[[ $index == 0 && $actual_uuid == "$gpu_uuid" ]] || fail 'approved UUID is not physical GPU 0'
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits)
if awk -F, -v gpu="$gpu_uuid" '$1 == gpu {found=1} END {exit !found}' <<<"$apps"; then
    fail 'approved GPU already has compute processes'
fi
[[ $memory_used =~ ^[0-9]+$ && $utilization =~ ^[0-9]+$ ]] || fail 'GPU occupancy readings unavailable'
(( memory_used <= 64 && utilization == 0 )) || fail 'approved GPU shows residual memory use or activity'

export CUDA_VISIBLE_DEVICES="$gpu_uuid"
CV_QUAL_COMMIT=$(git rev-parse HEAD)
CV_QUAL_BOOT_ID=$(cat /proc/sys/kernel/random/boot_id)
CV_QUAL_HOST=$(hostname)
CV_QUAL_GPU_UUID=$gpu_uuid
CV_QUAL_DRIVER=$(nvidia-smi -i "$gpu_uuid" --query-gpu=driver_version --format=csv,noheader)
CV_QUAL_UV=$(uv --version)
export CV_QUAL_COMMIT CV_QUAL_BOOT_ID CV_QUAL_HOST CV_QUAL_GPU_UUID CV_QUAL_DRIVER CV_QUAL_UV
printf '%s\n' "commit=$CV_QUAL_COMMIT" "boot_id=$CV_QUAL_BOOT_ID" "host=$CV_QUAL_HOST" \
    "gpu_uuid=$CV_QUAL_GPU_UUID" "driver=$CV_QUAL_DRIVER" "uv=$CV_QUAL_UV" \
    "memory_used_mib=$memory_used" "utilization_percent=$utilization" >"$output/admission.txt"
runtime=(uv run --project encoder-cu128 --locked --no-sync python)

"${runtime[@]}" -m cv_final_project.generate_motion --format paired-video \
    --config encoder-cu128/qualification-motion.json --output "$output/videos" \
    2>&1 | tee "$output/generate.log"

"${runtime[@]}" - "$output" 2>&1 <<'PY' | tee "$output/encode.log"
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from cv_final_project.video.folder_cache import main

root = Path(sys.argv[1])
checkpoint = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"
video_root = root / "videos"
source_manifest = video_root / "manifest.json"
expected = {"train", "validation", "test"}
source_records = json.loads(source_manifest.read_text())["records"]
if len(source_records) != 3 or {row["split"] for row in source_records} != expected:
    raise RuntimeError("qualification must use exactly one example per split")
if (torch.__version__ != "2.11.0+cu128" or version("torchvision") != "0.26.0+cu128"
        or version("transformers") != "5.22.2" or torch.version.cuda != "12.8"
        or torch.cuda.device_count() != 1):
    raise RuntimeError("runtime or GPU visibility does not match the qualification profile")
_ = torch.ones(1, device="cuda:0").item()
torch.cuda.synchronize(0)
torch.cuda.reset_peak_memory_stats(0)
start = time.monotonic()
main([
    "--observed-folder", str(video_root), "--source-manifest", str(source_manifest),
    "--include-future", "--clip-batch-size", "1", "--device", "cuda:0",
    "--model-revision", checkpoint, "--output", str(root / "embeddings"),
])
torch.cuda.synchronize(0)
encode_seconds = time.monotonic() - start

cache_manifest = root / "embeddings/manifest.json"
cache = json.loads(cache_manifest.read_text())
source_hash = hashlib.sha256(source_manifest.read_bytes()).hexdigest()
if (cache["source_manifest_sha256"] != source_hash or cache["model_revision"] != checkpoint
        or len(cache["records"]) != 3 or {row["split"] for row in cache["records"]} != expected):
    raise RuntimeError("cache provenance or split counts did not match qualification")
for row in cache["records"]:
    with np.load(cache_manifest.parent / row["file"], allow_pickle=False) as data:
        for key, shape in (("observed_embeddings", (2, 1024)), ("future_embeddings", (1, 1024))):
            value = data[key]
            if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                raise RuntimeError(f"invalid {key} in {row['file']}")
        mask = data["future_mask"]
        if mask.dtype != np.bool_ or mask.tolist() != [True]:
            raise RuntimeError(f"invalid future mask in {row['file']}")

report = {
    "source_commit": os.environ["CV_QUAL_COMMIT"],
    "source_manifest_sha256": source_hash,
    "cache_manifest_sha256": hashlib.sha256(cache_manifest.read_bytes()).hexdigest(),
    "encoder_lock_sha256": hashlib.sha256(Path("encoder-cu128/uv.lock").read_bytes()).hexdigest(),
    "model_revision": checkpoint,
    "examples": {split: 1 for split in sorted(expected)},
    "host": os.environ["CV_QUAL_HOST"],
    "boot_id": os.environ["CV_QUAL_BOOT_ID"],
    "gpu_uuid": os.environ["CV_QUAL_GPU_UUID"],
    "gpu_name": torch.cuda.get_device_name(0),
    "nvidia_driver": os.environ["CV_QUAL_DRIVER"],
    "uv": os.environ["CV_QUAL_UV"],
    "python": platform.python_version(),
    "python_executable": sys.executable,
    "torch": torch.__version__,
    "torchvision": version("torchvision"),
    "transformers": version("transformers"),
    "cuda_runtime": torch.version.cuda,
    "encode_seconds_including_model_resolution_and_load": encode_seconds,
    "torch_cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
    "torch_cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
}
(root / "qualification.tmp").write_text(json.dumps(report, indent=2) + "\n")
(root / "qualification.tmp").replace(root / "qualification.json")
print(json.dumps(report, indent=2))
PY
