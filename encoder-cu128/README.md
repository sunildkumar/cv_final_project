# CUDA 12.8 V-JEPA encoder environment

This Linux x86-64 uv project installs the repository and frozen V-JEPA encoder
dependencies without the LeRobot simulator. It pins PyTorch 2.11.0 and torchvision
0.26.0 from the CUDA 12.8 index, plus Transformers 5.22.2. The root and robotics
server environments remain separate. The observed floodcity prerequisites are
glibc 2.35, driver 575.57.08, and uv-managed CPython 3.12.9. The CUDA 12.8 pins
are compatible with that driver on paper. GPU inference remains to be verified.
See the [PyTorch release matrix](https://pytorch.org/get-started/previous-versions/#v2110)
and [NVIDIA driver requirements](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html#cuda-driver).

## Prepare in a user-owned checkout

Pull the reviewed GitHub revision into a clean dedicated checkout. The example
assumes the revision has landed on `main`. Set `APPROVED_SHA` to the reviewed
commit before running these commands from the repository root:

```sh
git switch main && git pull --ff-only &&
  test -z "$(git status --porcelain)" &&
  test "$(git rev-parse HEAD)" = "$APPROVED_SHA"
```

Use uv 0.11.17, the repository's pinned version. The existing uv on floodcity is
0.9.22 under `~/.local/bin`. Install the [versioned standalone binary](https://docs.astral.sh/uv/getting-started/installation/)
in a separate user-owned path if the pinned version is unavailable. Activate it
through `PATH` or invoke it by absolute path. Use the existing managed Python
3.12.9. Build `encoder-cu128/.venv` in the dedicated checkout and keep the checkout
and environment unchanged during the run. This uses uv's default project-local
environment, so clear `UV_PROJECT_ENVIRONMENT` in the shell if it points elsewhere.
Neither system Python nor system CUDA needs to change.

```sh
uv --version
uv sync --locked --project encoder-cu128 --managed-python --python 3.12.9
```

## Bounded GPU qualification

Generate one trajectory per split on CPU. The fixture uses the pilot timing and
produces six videos. This command writes a new local output directory.

```sh
mkdir -p outputs
qualification_root=$(mktemp -d outputs/encoder-cu128-qualification.XXXXXX)
uv run --project encoder-cu128 --locked --no-sync python \
  -m cv_final_project.generate_motion --format paired-video \
  --config encoder-cu128/qualification-motion.json \
  --output "$qualification_root/videos"
```

Coordinate with the host owner and other users for an approved physical GPU UUID
and a shared reservation. Hold the reservation while checking occupancy and running
both commands below. If the host uses a cooperative `flock`, every participating
launcher needs to use the same lock path per UUID. Bind only the approved device.

```sh
nvidia-smi --query-gpu=index,uuid,driver_version,memory.used --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
export CUDA_VISIBLE_DEVICES="$APPROVED_GPU_UUID"
uv run --project encoder-cu128 --locked --no-sync python -c \
  'import torch, torchvision; assert torch.version.cuda == "12.8"; assert torch.cuda.device_count() == 1; print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.ones(1, device="cuda:0").item())'
uv run --project encoder-cu128 --locked --no-sync python \
  -m cv_final_project.video.folder_cache \
  --observed-folder "$qualification_root/videos" \
  --source-manifest "$qualification_root/videos/manifest.json" \
  --include-future --clip-batch-size 1 --device cuda:0 \
  --model-revision b3c1679b7c34d3255ef3547f27c7b226aefab26f \
  --output "$qualification_root/embeddings"
```

The observed-folder argument covers the three split folders. The manifest's
observed paths govern decoding, and future files supply auxiliary targets only.
Check the cache manifest and all three archives for finite float32 arrays of
shapes `[2,1024]` observed and `[1,1024]` future, with a valid future mask per
example. Record the source commit, cache manifest, runtime versions, GPU UUID,
elapsed time and measured peak VRAM before deciding on a full encode.
