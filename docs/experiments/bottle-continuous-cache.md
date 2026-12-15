# Continuous raw bottle embeddings

## Purpose and membership

Retain the unpooled representation so the same footage can support different
pooling strategies and forecast horizons. This is a development data build.
The original and new assessment scenes stay sealed. The source is the
[expanded cache](bottle-scale-cache.md) at SHA-256
`9c109c52c064aa16ca05526790c35be3660be8220c091f4cf748db173d53bad2`.
The enrollment plan SHA-256 is
`7f65a8a6b5df112d098ecb777cd06b5776863d6d54be7465d4fcf64fdc05dc60`.

| Partition | Scenes | Rollouts | Windows | Reused | New |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 700 | 3,500 | 85,105 | 37,328 | 47,777 |
| Validation | 30 | 150 | 3,458 | 1,506 | 1,952 |
| Total | 730 | 3,650 | 88,563 | 38,834 | 49,729 |

Start at frame zero, take 16 contiguous Agentview frames at 20 Hz and
advance by 10 frames until another complete window would exceed the recording.
Clip ends are inclusive. Include late windows and attempts lacking a release.
No success, release or future observation is needed to sample a current clip.
For a 0.5 s horizon current and future clips overlap by six frames. Longer
planned horizons (1, 2, 3 and 4 s) have no overlap. Missing future endpoints
stay missing. The raw payload is 371,460,145,152 bytes plus headers and receipts.

Each rollout has a chronological, memory-mappable FP16 NPY of shape
`[windows, 2048, 1024]`. Tokens are time-major (8 × 16 × 16). Original
current-token rows are reusable only for exactly matching endpoints, video
identity, model and geometry. An existing future mean cannot reconstruct
its tokens. Hash source payloads before copying. Encode missing clips with
frozen facebook/vjepa2-vitl-fpc64-256 revision
`b3c1679b7c34d3255ef3547f27c7b226aefab26f`, SDPA and BF16 autocast.
Pad partial batches to four by repeating the last clip and remove padding
before writing. A four-clip hardware replay is additional qualification work.

## Reproduction

Use a clean clone at `5025b14c04b7cfbb971771ed1b017be9c8562f3d`.
On the shared servers the checkout is `~/cv-bottle-raw-cache`. Use a fresh
stage for reproduction. The run used `outputs/v1`. No model fitting, random
sampling, training checkpoints or W&B fits are part of cache extraction.

```bash
cd ~/cv-bottle-raw-cache
head=$(git rev-parse HEAD)
stage="$PWD/outputs/v1"
mkdir -p "$stage"
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/s5-encoder-parallel-cu128"
uv="$HOME/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
run() { "$uv" run --project encoder-cu128 --locked --no-sync python -u "$@"; }
run -m cv_final_project.video.bottle_raw_plan --index ~/cv-bottle-scale-cache/outputs/scale-v1/development-index-700.json --sha256 9c109c52c064aa16ca05526790c35be3660be8220c091f4cf748db173d53bad2 --original ~/cv-bottle-data/outputs/production --producer ~/cv-bottle-scale-data/outputs/scale-v1 --output outputs/v1/plan.json
digest=$(sha256sum "$stage/plan.json" | cut -d' ' -f1)
```

Run the following individually on each authorized free board. Set `gpu` to its
physical index and `uuid` to its independently verified GPU UUID. The launcher
checks both locks, live occupancy and source. Each worker runs in its own
remote tmux session. The stable uv runtime used PyTorch 2.11.0+cu128,
Transformers 5.22.2, PyAV 15.1.0 and NumPy 2.5.5.

```bash
bash scripts/bottle-raw-worker.sh "$stage" "$digest" "$head" "$gpu" "$uuid" qualify
```

Read the qualification receipt before admission. Require a clean exit, matching
plan, host, runtime, source and UUID, four finite clips, minimum cosine 0.999,
maximum relative L2 error 0.04 and peak allocated memory below 22 GiB.
All ten boards had zero relative error compared with the archived FP16 rows
and peak allocation of 1,583,724,032 bytes on this fixture. This bounded check
does not establish equivalence across every clip or precision profile.
Set `proof` to the approved qualification directory printed by the wrapper.

```bash
test ! -e "$stage/$uuid.approved.json"
printf '{"run":"%s","sha256":"%s"}\n' "$(basename "$proof")" \
  "$(sha256sum "$proof/qualification.json" | cut -d' ' -f1)" > "$stage/$uuid.approved.json"
bash scripts/bottle-raw-worker.sh "$stage" "$digest" "$head" "$gpu" "$uuid" build
```

The run used four A100s on Floodcity, four 3090s on Bumbershoot1 and two
4090s on Bumbershoot2. Board assignment follows queue availability. Each
receipt preserves the source, host, device and input plan. Only a complete
receipt marks an episode ready. A worker exits after scanning all claims,
which does not establish that other workers have completed. Preserve failed
claims. After verifying owner exit and lock release, move only the affected
incomplete folder outside the episode directory for diagnosis before a retry.
