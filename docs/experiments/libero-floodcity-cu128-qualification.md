# LIBERO CUDA 12.8 qualification on floodcity

## Question

Can the locked LIBERO environment run CUDA and headless rendering on floodcity
with NVIDIA driver `575.57.08`? The previous server lock selected CUDA 13.2.
The candidate selects CUDA 12.8 while retaining the pinned LeRobot commit,
hf-libero version, and collection code.

## Inputs and controls

- Candidate source `c9ca81e115f9b28faf7bbe73e2fd06bbfa1d8fd3`, server lock SHA-256
  `213c96482edd8416986a445f6a25c7fb4c19b295c3c379640057b86f7db9e8e9`.
- Linux x86-64, Python 3.12.9, uv 0.11.17, A100 80 GB PCIe at physical index 0
  (`GPU-99a8056a-a202-2247-a469-58244896e077`). The exclusive GPU lock was
  acquired before running the probes. CUDA exposed only that device.
- PyTorch `2.11.0+cu128`, torchvision `0.26.0+cu128`, TorchCodec
  `0.17.0+cpu`, MuJoCo 3.8.1, LeRobot
  `e5be0c16be1df4ae004abb4167842a7456c4cd54`, hf-libero 0.1.5.
- Fixed synthetic tensors and one minimal MuJoCo scene for runtime checks.
  The neutral simulator command uses LIBERO-10 task 0, seed 0, one action,
  and scene assets pinned to `0b3ea86be5fe169d0fd036ae63d1070ec09e90f6`.
  There is no training or evaluation split for these infrastructure probes.

## Reproduce

Check out the candidate commit in an isolated checkout on the assigned host.
Use a newly created output directory. Hold the GPU lease during the following
preflight and probes.

```bash
uv sync --project server --locked
uv lock --project server --check --offline
export CUDA_VISIBLE_DEVICES="$GPU_UUID" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0 OMP_NUM_THREADS=2
export LIBERO_CONFIG_PATH="$OUT/tasks/libero-config"
run=(uv run --project server --locked --offline --no-sync python)
timeout 90s "${run[@]}" -m cv_final_project.video.server preflight --output "$OUT/preflight"
timeout 90s "${run[@]}" - <<'PY'
import mujoco
import torch
import torchvision
from OpenGL.GL import GL_RENDERER, glGetString
from lerobot.policies.pi0.modeling_pi0 import PI0Policy
from torchcodec.decoders import VideoDecoder

assert torch.__version__ == "2.11.0+cu128"
assert torchvision.__version__ == "0.26.0+cu128"
assert torch.version.cuda == "12.8" and torch.cuda.device_count() == 1
x = torch.eye(32, device="cuda", dtype=torch.bfloat16)
assert torch.equal(x @ x, x)
y = torch.nn.functional.conv2d(
    torch.ones((1, 1, 5, 5), device="cuda"), torch.ones((1, 1, 3, 3), device="cuda")
)
assert y.shape == (1, 1, 3, 3) and torch.all(y == 9).item()
boxes = torch.tensor([[0., 0., 2., 2.], [0., 0., 2., 2.]], device="cuda")
scores = torch.tensor([0.9, 0.8], device="cuda")
assert torchvision.ops.nms(boxes, scores, 0.5).tolist() == [0]
torch.cuda.synchronize()

model = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><light pos="0 0 1"/>'
    '<geom type="sphere" size=".1" rgba="1 0 0 1"/></worldbody></mujoco>'
)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
with mujoco.Renderer(model, height=32, width=32) as renderer:
    renderer.update_scene(data)
    rgb = renderer.render()
    assert rgb.shape == (32, 32, 3) and rgb.max() > rgb.min()
    assert "NVIDIA" in glGetString(GL_RENDERER).decode()
PY
timeout 90s "${run[@]}" -m cv_final_project.video.server tasks --output "$OUT/tasks"
LIBERO_CONFIG_PATH="$OUT/neutral-smoke/libero-config" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
  timeout 240s "${run[@]}" -m cv_final_project.video.server smoke \
    --suite libero_10 --task-query 'alphabet soup and the tomato sauce' \
    --steps 1 --seed 0 --assets-revision 0b3ea86be5fe169d0fd036ae63d1070ec09e90f6 \
    --output "$OUT/neutral-smoke"
```

Inspect the neutral video with
`ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames -of json "$OUT/neutral-smoke/episode.mp4"`
and decode it with
`ffmpeg -v error -i "$OUT/neutral-smoke/episode.mp4" -f null -`.

## Results

| Check | Observed result |
| --- | --- |
| Fresh locked Linux installation and CUDA preflight | Passed. Torch reported CUDA 12.8 and one A100. The installed LeRobot revision matched. |
| Device kernels | A BF16 matrix multiply, a CUDA convolution, and torchvision CUDA NMS passed. |
| Headless MuJoCo and imports | NVIDIA EGL rendered one nonuniform 32 × 32 RGB frame. The pi0 policy and TorchCodec decoder classes imported. |
| LIBERO-10 inventory | All 10 tasks were listed. |
| Simulator reset and step | Task 0 executed one neutral action and wrote a 256 × 256 H.264 video with two decodable frames. |

Raw artifacts are in
`/millcreek/home/sunil/cv_final_project/outputs/libero-cu128-qualification.ozO9fu`
on floodcity. See `admission.txt`, `preflight/environment.json`,
`runtime.json`, `tasks/tasks.json`, and `neutral-smoke/`. The video SHA-256 is
`67ea067ae1ea935079d0c0691f822291631f3cbd61004defca2227202a5bea1c`.
The GPU lease was released and the device returned to 4 MiB used, 0% utilization.

The probes covered Linux x86-64. They loaded no pretrained weights and produced
no policy actions. The six-video pi0 pilot, ARM64, collection quotas, real video
embedding, and Hub publication remain unverified. There were no W&B runs.
