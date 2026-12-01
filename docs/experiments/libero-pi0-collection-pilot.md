# LIBERO-10 pi0 collection pilot on floodcity

## Question and method

Can the locked pi0 collector record a bounded set of usable successes and
unsuccessful rollouts on the target GPU server? Run LIBERO-10 task 0 (put the
alphabet soup and tomato sauce in the basket) on one leased NVIDIA A100 80 GB
PCIe on floodcity. The [pilot plan](../../configs/video/libero-collection-pilot.json)
targets six videos, including at least one success and one unsuccessful
rollout, with four initial natural attempts, at most 12 attempts, and up to
600 steps each at 20 Hz. Base seed is 1002026, with each attempt advancing the
benchmark initial state and seed. The simulator success flag defines the
outcome. An unsuccessful rollout has no observed success within the budget.
These episodes are qualification data with experimental split unassigned.

Execution revision `077e5d260ad132ed2b799ab9307d2b219cc45096` uses server lock
SHA-256 `213c96482edd8416986a445f6a25c7fb4c19b295c3c379640057b86f7db9e8e9`.
The pilot plan's file SHA-256 is
`a2793df78dfb43d3d8bb6f415b8822c433842ec46c1d5dc3086f3fe54bb55651`.
The pi0 weights are `lerobot/pi0_libero_finetuned@45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f`.
The scene assets are `lerobot/libero-assets@0b3ea86be5fe169d0fd036ae63d1070ec09e90f6`.
The tokenizer check resolved `google/paligemma-3b-pt-224@35e4f46485b4d07967e7e9935bc3786aad50687c`.
See the [server qualification](libero-floodcity-cu128-qualification.md) for
the isolated Linux runtime, driver and GPU identity.

## Reproduce

Fetch and check out the execution revision in an isolated checkout. Install
using `uv sync --project server --locked` and provision a Hugging Face read
login with access to the gated PaliGemma tokenizer. Acquire the physical GPU 0
lease before setting its CUDA visibility. Use a new output directory for each
independent attempt.

```bash
export CUDA_VISIBLE_DEVICES="$GPU_UUID" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0 OMP_NUM_THREADS=2
unset LIBERO_CONFIG_PATH CV_LIBERO_ASSETS_PATH HF_HUB_DISABLE_IMPLICIT_TOKEN
plan=configs/video/libero-collection-pilot.json
timeout --kill-after=30s 2h scripts/libero-collect.sh "$plan" "$OUT/collection"
```

GPU memory and utilization were sampled every two seconds via `nvidia-smi`.
Launcher wall time includes runtime initialization and recording. Individual
rollout times exclude video encoding, validation, and writing.

## Initial attempt

In `~/cv_final_project/outputs/libero-pi0-pilot.ZQaT7K`, the runner loaded the
6.6 GiB public pi0 checkpoint, but the PaliGemma tokenizer request failed
during LeRobot processor initialization. The first run used anonymous Hub
requests. The saved read login also received HTTP 403 until Sunil requested
gated repository access. After access was granted, the existing login loaded
the tokenizer, and an independent retry used the same plan and code with
authenticated Hub requests. The first attempt exited after 225 seconds with
zero recorded episodes and a sampled peak of 9,171 MiB. The GPU lease was
released before relaunch.

## Retry results

The retry finished in **695 s (11 min 35 s)**. Six attempts produced six
valid selected videos, with **two natural successes and four natural
timeouts**. No interventions fired and no collection errors were recorded on
the retry. The successful episodes ended at the first success flag. The
other four reached the environment's 520-step time limit.

| Attempt / initial state index | Seed | Executed steps | Outcome | Rollout time (s) | Observed windows | Projected 3 s positive / negative / censored |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 0 | 1002026 | 240 | Success | 446.85 | 11 | 4 / 7 / 0 |
| 1 | 1002027 | 256 | Success | 11.64 | 12 | 4 / 8 / 0 |
| 2 | 1002028 | 520 | Time limit | 17.97 | 28 | 0 / 24 / 4 |
| 3 | 1002029 | 520 | Time limit | 19.00 | 28 | 0 / 24 / 4 |
| 4 | 1002030 | 520 | Time limit | 16.63 | 28 | 0 / 24 / 4 |
| 5 | 1002031 | 520 | Time limit | 16.46 | 28 | 0 / 24 / 4 |

The checkpoint enables TorchInductor `max-autotune` with BF16 inference.
The first rollout includes compilation and autotuning. The subsequent five
averaged **16.34 s per rollout**, excluding video encoding, validation, and
writing. Sampled GPU memory peaked at **11,953 MiB (11.67 GiB)**.
A one-task extrapolation at the warm mean gives roughly **4.5–6.8 A100-hours**
for 1,000–1,500 attempts, before task initialization, compilation, packaging or
other overhead. Other LIBERO tasks and concurrent throughput remain unmeasured.

The six videos plus trajectory files total **2,383,398 bytes**. The local sealed
release is **2,442,099 bytes**. These figures exclude model weights, logs, and
feature caches. The planned release was built locally and Hugging Face
`VideoFolder` loaded all six rows with `Video(decode=False)`. Each video was
fully decoded and its frame count matched the recorded control steps plus one.
Five sampled frames per video, including the terminal frame, showed upright
external-camera imagery and active manipulation. The two successful videos
showed both objects moved into the basket. The saved transition arrays record
the first success at video frames 240 and 256.

## Local packaging and window audit

Prepare and check the release in a separate CPU environment with the root
`hub` extra. The storage partition loaded as `train` is an unsplit inventory.

```bash
export CUDA_VISIBLE_DEVICES='' HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
run=(uv run --locked --offline --no-sync --extra hub python)
"${run[@]}" -m cv_final_project.video.collection prepare \
  --plan "$plan" --collection "$OUT/collection" --output "$OUT/release"
"${run[@]}" -m cv_final_project.video.collection validate-hf \
  --plan "$plan" --output "$OUT/release"
"${run[@]}" -m cv_final_project.video inspect \
  --manifest "$OUT/release/episodes.json" --config configs/video/libero-vjepa.json \
  --split unassigned --output "$OUT/inspection"
"${run[@]}" "$OUT/audit.py" "$OUT" configs/video/libero-vjepa.json
```

With the current clip configuration, all six episodes contributed windows
(**135 total**). The three future clip offsets (0.1, 1.0 and 2.0 s) had 111, 103
and 97 full targets respectively. Projecting the three-second success rule
directly from timestamps and simulator flags gives **8 positive, 111 negative,
and 16 censored windows**. Windows overlap within each episode. This is a count
of potential targets. The pilot generated no pretrained V-JEPA cache or
cache-bound label sidecar.

Artifacts are under
`/millcreek/home/sunil/cv_final_project/outputs/libero-pi0-pilot.BscuxM`
on floodcity. The run includes the task report and receipts, a GPU sampling
CSV, the local release, and the offline audit script, window counts and contact
sheet. The episode manifest SHA-256 is
`0030a82f0b3965cf89dfc146f32ea661530978f6df3ebd312694eea121654378`.
The sealed inventory SHA-256 is
`f1d40bbb22aaab4a2cf65eaf09c515c3c0c6b84b6d82364d5742da77abd1cb1d`.
The audit script SHA-256 is
`5c46a4e31f6c16f974105bac33b142a1fad0c996729e4eb3eb672cbce597a400`.
GPU 0 was released and returned to 4 MiB used at 0% utilization.

The pilot met the planned collection and local verification gates. The
results describe one task and one seed schedule. They do not establish
per-task quotas or a policy success rate across LIBERO-10. Intervention
behavior, the full collection, encoding and Hub publication remain untested.
No W&B run was created.
