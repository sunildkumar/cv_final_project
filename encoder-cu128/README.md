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

On floodcity, use the shared host-local lock path for the assigned physical GPU
UUID. All cooperating project launchers must honor that lock. The wrapper
checks that the UUID maps to physical GPU 0, checks occupancy while holding the
lock, and refuses an occupied device or a nonempty output directory.

```sh
mkdir -p outputs
qualification_root=$(mktemp -d outputs/encoder-cu128-qualification.XXXXXX)
encoder-cu128/qualify.sh "$APPROVED_GPU_UUID" "$qualification_root"
```

This generates one trajectory per split (six videos), encodes its two observed
clips and one optional future target per trajectory, and verifies the source and
cache manifests, finite float32 arrays, and future masks. See `admission.txt` and
the generation and encoding logs for the attempt, and `qualification.json` for
runtime, pinned provenance, and peak CUDA memory if it succeeds. The reported
wall time includes checkpoint resolution and loading.
