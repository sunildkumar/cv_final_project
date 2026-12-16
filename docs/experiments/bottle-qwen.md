# Qwen3.5 zero-shot bottle forecasting

Qwen3.5-9B had the highest zero-shot video macro-F1 at 36.51%, compared with
50.17% for the elapsed-time control. All six Qwen arms returned valid labels
for every window and recalled zero of 352 failures. The predeclared 4B
video arm gained 1.89 macro-F1 points over its latest-frame control
(95% paired scene interval 0.53 to 3.33 points).

## Protocol frozen before qualification

PAPER-01 evaluates zero-shot prediction of the first terminal event in the next
two seconds on the continuous v1 development validation cohort. PAPER-01a pairs
the Qwen3.5-4B video arm with a separate request using only the latest frame.
The cohort is 1,429 matched windows across 150 attempts and 30 scenes, with
849 continue, 352 fail and 228 complete. Twenty unknown targets and no missing
exact future endpoints are excluded following the pilot. Check the archived
pilot label indices and predictions together with the development plan and
pooled index before inference. Join by scene, attempt and inclusive endpoint.
The clips are contiguous RGB Agentview frames from t−15 through t at 20 Hz,
with t on the pilot's 10-frame stride. The static arm uses the exact same
decoded frame t, retaining 256 × 256 geometry. Three disjoint training attempts
supply the non-scored smoke clips. No weights are fitted or selected.

| Checkpoint | Hugging Face revision |
| --- | --- |
| Qwen/Qwen3.5-0.8B | `2fc06364715b967f1860aea9cf38778875588b17` |
| Qwen/Qwen3.5-2B | `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| Qwen/Qwen3.5-4B | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Qwen/Qwen3.5-9B | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Qwen/Qwen3.5-27B | `81a287ca484a5e71148f5beb7f367bb5286d70f9` |

Use vLLM 0.17.1 on Floodcity with BF16 weights and execution, one A100 PCIe
80 GB per arm, tensor parallel size 1, eager mode, max context 2,048, up to eight
concurrent requests, no prefix cache and a 4,096-token scheduler budget. Request
temperature zero and seed 2026, an eight-token generation cap and a three-choice
structured output. The in-process API runs on the GPU server without an HTTP
media layer. Render the checkpoint's frozen chat template with thinking
disabled, no tools, and one image or video placeholder. The task text is the
same across every arm. The video representation carries only window-relative
time from 0 at 20 FPS and explicit frame indices with sampling disabled. The
inference request carries no label, event time, scene or attempt identifier,
past predictions, or future frames. Accept only the three exact label strings.
The per-request timeout is 180 active seconds, with zero transport retries
because the engine is local to the process. Record invalid and timed-out
responses as errors in the primary denominator. Preserve and report fatal
engine failures and incomplete ledgers with their coverage.

Qualify each model and modality on the training fixtures before releasing its
validation queue. Verify sixteen unique synthetic markers packed in order in
eight temporal cells, relative time and expected visual token count through
the actual vLLM engine. The image control verifies the last synthetic marker.
Require valid constrained output, the matching BF16 engine configuration,
single-device placement and memory headroom. Record per-request prompt and
visual tokens, latency, and scoped response ledger. Keep the largest
checkpoint's capacity and projected inference time explicit.

Use three-class window macro-F1 as the primary metric, plus per-class precision
and recall, coverage, and latency separate from accuracy. Compare to the pilot
training-majority and elapsed-time predictions, fit-audit standard current and
MLP forecast pipelines across seeds 2026–2028, and the pilot actual-future
oracle as a noncausal diagnostic. The supervised fit-audit pipelines used 700
training scenes. [Pilot controls](bottle-stream-pilot.md) ·
[Fit audit](bottle-fit-audit.md)

For paired F1 differences, draw 2,000 bootstrap
replicates of the 30 scenes with replacement at seed 2026. Resample the same
scene indices across arms and baselines. Average baseline F1 across fitted seeds
within each draw and report their seed variation separately. The reused
validation cohort makes these comparisons exploratory.

## Reproduction

Use a new Floodcity output directory and pinned checkout. The overnight
authorization expires at 06:55 America/New_York on December 16, 2026. The
worker checks both pre-existing GPU locks and the physical UUID under the
locks, and stops its process group before the authorization cutoff. Any
future reproduction needs an authorized host and allocation.

```bash
python scripts/bottle-qwen-manifest.py \
    ~/cv-bottle-raw-cache/outputs/v1/plan.json \
    ~/cv-bottle-raw-cache/outputs/v1/pooled/index.json \
    ~/cv-bottle-stream-pilot/outputs/pilot \
    ~/cv-bottle-fit-audit/outputs "$stage/inputs"
sha256sum "$stage/inputs/validation.json" | cut -d' ' -f1 > "$stage/validation.sha256"
bash scripts/bottle-qwen-worker.sh smoke "$gpu" "$size" "$mode" "$stage" "$source" "$smoke" none
bash scripts/bottle-qwen-worker.sh validation "$gpu" "$size" "$mode" "$stage" "$source" "$output" "$smoke"
```

Fetch each model using Hugging Face `snapshot_download` with its revision
from the table and store its returned path in `$stage/snapshot-<size>`.
Use the archived `runtime-freeze.txt` to build the isolated environment with
`uv venv --python 3.12 "$stage/runtime"` and
`uv pip install --python "$stage/runtime/bin/python" -r "$stage/runtime-freeze.txt"`.
Create the `$stage/runtime-ready` marker after dependency verification. Load
the team credential privately from the server's ignored project `.env` for
validation. Log configuration and progress scalars to the W&B team. Retain
request content and response ledgers on the server.

Run the final CPU scorer from `f75fca934b10486dc49c33bc1eecc4fe9b837c81`.
The inference source must be `ed838052b5150bd60444fe44c5135cecbfff84de` for
these archived ledgers. Substitute a fresh output name on replay.

```bash
python scripts/summarize-bottle-qwen.py \
    --manifest-sha256 "$(cat "$stage/validation.sha256")" \
    --inference-source ed838052b5150bd60444fe44c5135cecbfff84de \
    --runtime-sha256 "$(sha256sum "$stage/runtime-freeze.txt" | cut -d' ' -f1)" \
    "$stage/inputs" "$stage/summary-replay" \
    0.8B-video="$stage/gpu3-0.8B-video-val-01/result" \
    2B-video="$stage/gpu3-2B-video-val-01/result" \
    4B-video="$stage/gpu1-4B-video-val-02/result" \
    9B-video="$stage/gpu3-9B-video-val-01/result" \
    27B-video="$stage/gpu3-27B-video-val-01/result" \
    4B-image="$stage/gpu1-4B-image-val-01/result"
```

The scorer verifies digest-pinned archives and independently reconstructs
their control predictions. It verifies per-arm checkpoint, modality,
template, settings, manifest, source, runtime and device provenance against
the worker admission and successful process exit. It rejects mismatched
arm names, altered archive membership, and invalid combinations of status,
label, prompt token counts and completion tokens.

## Evidence

Floodcity artifact root is `~/cv-bottle-paper-qwen-20261215`. The development
manifest is `inputs/validation.json` with SHA-256
`edd14c72abcbd46fb4a2e599834307653f603030de1750e043168f60328ae520`.
The materializer ran at `c0255c3caa9b583ebbad3b927f671b68f5520d43`.
It joined every eligible label row to the same prediction row and verified all
150 validation and three training RGB file hashes, frame counts, geometry
and frame rate. Baseline ledgers matched the pilot row, scene and truth arrays.
The source and RGB-array hashes are in the manifest.

| Archived control on 1,429 validation windows | Window macro-F1 |
| --- | ---: |
| Training majority | 24.85% |
| Elapsed time | 50.17% |
| Fit-audit current, seeds 2026–2028 | 78.91% |
| Fit-audit MLP forecast, seeds 2026–2028 | 79.49% |
| Pilot actual-future oracle, noncausal | 94.03% |

On CPU, the 4B processor packed all 16 ordered marker levels into a video
grid of 8 × 16 × 16 and produced 512 visual tokens. The timestamps rendered
as 0.0 through 0.7 seconds at 0.1-second resolution. The image grid was
1 × 16 × 16 and produced 64 visual tokens. Its pixels matched marker 218,
the final input frame. CPU processor evidence used Transformers 4.57.6,
torch 2.11.0+cu128 and torchvision 0.26.0+cu128 in separate read-only
environments. The proof is archived as `cpu-proof.log`. GPU qualification
used the same pinned vLLM source and runtime on both admitted physical UUIDs.
The isolated runtime package manifest has SHA-256
`a72e23125ada084e0efcc06072ddd9f0b2b05618e978361727a42c5ca13278c6`.
The downloadable HF shard identities and sizes are in
`weights-inventory.json` with SHA-256
`149017c93a590079b32c5dd4ad2aba00f512ab772f4b3359e97661af7b7547c8`.
All five pinned tokenizers encode the exact labels as one token each. The
token IDs are 9252 for continue, 17854 for fail and 14311 for complete.

| BF16 smoke on training clips | GPU index | Valid / requested | Visual / prompt tokens | VRAM used / total (MiB) | Cold batch wall time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B video | 3 | 3 / 3 | 512 / 686 | 72,451 / 81,920 | 16.77 |
| 2B video | 3 | 3 / 3 | 512 / 686 | 72,489 / 81,920 | 16.38 |
| 4B video | 1 | 3 / 3 | 512 / 686 | 72,663 / 81,920 | 80.59 |
| 9B video | 3 | 3 / 3 | 512 / 686 | 72,299 / 81,920 | 17.33 |
| 27B video | 3 | 3 / 3 | 512 / 686 | 72,371 / 81,920 | 78.11 |
| 4B latest frame | 1 | 3 / 3 | 64 / 176 | 72,383 / 81,920 | 16.45 |

All listed smoke workers exited zero. The cold batch timing includes first-request
initialization in the restarted engine. The vLLM dummy profiling path warned
that its geometry budget limited its synthetic video to two frames. The real
qualification calls used the full 16-frame input and each generated 512 visual
tokens. The VRAM figures are completion snapshots.

The first two smoke attempts failed before weight loading because vLLM 0.17.1
attempted to parse the visibility UUID as a numeric device ordinal. The
corrected worker uses the admitted PCI-ordered ordinal and checks the resolved
logical CUDA device UUID against the lease before model initialization. A 4B
validation startup then failed CUDA driver initialization before generating
requests. A fresh attempt with the same source, runtime, device and manifest
completed. Both 2B validation starts and a later 0.8B smoke on GPU 1 also
failed during CUDA initialization without issuing requests. The remaining
two sizes moved to the already authorized GPU 3 and required a new
device-specific training smoke. No GPU reset was used.

### End-to-end label echo audit

After examining the completed 4B video ledger's class distribution, an isolated
audit used two pre-existing training clips and an explicit instruction to echo
each label. No validation prompts, settings, or scores changed. The video
audit emitted each exact label and EOS on each clip, six successes in six
requests with 512 visual tokens per request. The two actual processed video
tensors had shape `[2048, 1536]` and distinct SHA-256 hashes beginning
`474935d4` and `b54a6001`. The token grammar also allowed each label in the
independent CPU check and rejected empty output and an unrelated word.

The image audit also emitted all three label-plus-EOS sequences on both
clips, six successes in six requests with 64 visual tokens per request.
The processed image tensors had shape `[256, 1536]` with distinct SHA-256
prefixes `63708812` and `b474575d`. Both sets of runner evidence, training
fixture keys and input, processed tensor and rendered prompt hashes are in
`gpu3-4B-video-qa-01/result/` and `gpu3-4B-image-qa-01/result/` with QA source
`67b48eb04bcd0ab9cdf6a787a0adb5f61ce41e67`. Replay the audit on an authorized
device with the worker's `qa` phase, size `4B`, and the desired modality.

## Matched validation results

All arms use the 1,429-window, 30-scene continuous v1 development validation
cohort. Values are percentages. Precision and recall are shown in continue,
fail and complete order. The current and forecast entries average fixed
seed-level scores. The actual-future oracle is a noncausal diagnostic.

| Arm | Macro-F1 | Continue P / R | Fail P / R | Complete P / R | W&B |
| --- | ---: | ---: | ---: | ---: | --- |
| 0.8B video | 24.85 | 59.41 / 100.00 | 0.00 / 0.00 | 0.00 / 0.00 | [Run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ajz1s7b2) |
| 2B video | 9.17 | 0.00 / 0.00 | 0.00 / 0.00 | 15.96 / 100.00 | [Run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ibriv0ok) |
| 4B video | 26.72 | 59.77 / 99.06 | 0.00 / 0.00 | 31.82 / 3.07 | [Run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/fdbmx2a4) |
| 9B video | 36.51 | 62.45 / 94.82 | 0.00 / 0.00 | 45.00 / 27.63 | [Run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/2g3gm1l8) |
| 27B video | 25.45 | 59.50 / 100.00 | 0.00 / 0.00 | 100.00 / 0.88 | [Run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ykvp2rvq) |
| 4B latest frame | 24.83 | 59.38 / 99.88 | 0.00 / 0.00 | 0.00 / 0.00 | [Run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/m7d5h8gr) |
| Training majority | 24.85 | 59.41 / 100.00 | 0.00 / 0.00 | 0.00 / 0.00 | — |
| Elapsed time | 50.17 | 81.90 / 21.32 | 31.64 / 74.15 | 57.70 / 96.93 | — |
| Fit-audit current | 78.91 | 87.45 / 82.06 | 59.90 / 65.34 | 85.91 / 93.57 | — |
| Fit-audit MLP forecast | 79.49 | 88.88 / 79.15 | 58.67 / 69.79 | 86.57 / 96.05 | — |
| Actual-future oracle | 94.03 | 96.86 / 94.58 | 90.20 / 91.48 | 92.59 / 98.68 | — |

Fit-audit current had seed 2026–2028 macro-F1 of 78.66, 79.14, 78.94% (sample SD 0.24 points).
Fit-audit MLP forecast had seed 2026–2028 macro-F1 of 77.80, 79.74, 80.93% (sample SD 1.58 points).

Differences below are Qwen minus the named reference in macro-F1 percentage
points. Brackets give 95% paired scene bootstrap intervals from the shared
2,000 draws.

| Qwen arm | Majority | Elapsed | Current | MLP forecast | Actual-future oracle |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B video | +0.00 [+0.00, +0.00] | -25.33 [-30.94, -19.81] | -54.07 [-58.36, -49.40] | -54.64 [-58.82, -50.33] | -69.18 [-71.76, -66.80] |
| 2B video | -15.67 [-18.21, -13.39] | -41.00 [-45.60, -36.41] | -69.74 [-74.28, -65.18] | -70.32 [-74.85, -65.63] | -84.85 [-87.21, -82.76] |
| 4B video | +1.87 [+0.53, +3.32] | -23.46 [-29.24, -17.84] | -52.19 [-56.64, -47.62] | -52.77 [-57.30, -48.46] | -67.31 [-70.23, -64.52] |
| 9B video | +11.67 [+8.70, +14.42] | -13.66 [-19.86, -7.92] | -42.40 [-47.70, -37.18] | -42.98 [-48.70, -37.73] | -57.51 [-61.74, -53.55] |
| 27B video | +0.60 [+0.00, +1.44] | -24.73 [-30.33, -19.16] | -53.46 [-57.66, -48.80] | -54.04 [-58.39, -49.66] | -68.58 [-71.33, -66.07] |
| 4B latest frame | -0.02 [-0.06, +0.00] | -25.35 [-30.94, -19.83] | -54.08 [-58.38, -49.40] | -54.66 [-58.85, -50.35] | -69.20 [-71.76, -66.81] |

The prespecified 4B video minus latest-frame contrast was **+1.89 [+0.53, +3.33]** macro-F1 points.
The two arms agreed on 1,406 windows and the final RGB frame hashes matched
on all 1,429 windows. Both arms had zero failure recall. Their native wrappers
and visual packing differ.

## Coverage and runtime

The latency distribution includes queue and engine processing for each
request. Wall time begins at the first batch and includes cold decode
setup, CPU input preparation, and tracker scalar logging, with model loading
and engine initialization timed separately in worker logs.

| Arm | Valid / invalid / timeout | Continue / fail / complete calls | Visual / prompt tokens | Median / p95 latency (s) | Wall (s) | Windows/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B video | 1429 / 0 / 0 | 1429 / 0 / 0 | 512/686 | 0.238 / 0.267 | 92.90 | 15.38 |
| 2B video | 1429 / 0 / 0 | 0 / 0 / 1429 | 512/686 | 0.323 / 0.353 | 128.29 | 11.14 |
| 4B video | 1429 / 0 / 0 | 1407 / 0 / 22 | 512/686 | 0.440 / 0.487 | 170.68 | 8.37 |
| 9B video | 1429 / 0 / 0 | 1289 / 0 / 140 | 512/686 | 0.619 / 0.659 | 184.38 | 7.75 |
| 27B video | 1429 / 0 / 0 | 1427 / 0 / 2 | 512/686 | 1.597 / 1.645 | 364.48 | 3.92 |
| 4B latest frame | 1429 / 0 / 0 | 1428 / 0 / 1 | 64/176 | 0.273 / 0.288 | 85.25 | 16.76 |

The archived output audit recorded exact label-token-plus-EOS completion for
every valid response. The independent pinned choice grammar accepted all
three labels and rejected an empty response and an out-of-choice response.
The shared validation data was also used earlier for model development.
Inference uses frozen pretrained checkpoints, so these results describe
the five checkpoints on this cohort under the common prompt and settings.

## Output locations

The final CPU scorer wrote `summary-all/summary.json`, `summary-all/scene-draws.npz`
and `summary-all/4B-video-image.jsonl` under `floodcity-p:~/cv-bottle-paper-qwen-20261215`.
Each worker folder has `worker.start`, `worker.finish` and `worker.log`. A worker's
`result/` holds the response ledger, provenance, finish statistics and W&B URL.

| Arm | Worker folder |
| --- | --- |
| 0.8B video | `gpu3-0.8B-video-val-01` |
| 2B video | `gpu3-2B-video-val-01` |
| 4B video | `gpu1-4B-video-val-02` |
| 9B video | `gpu3-9B-video-val-01` |
| 27B video | `gpu3-27B-video-val-01` |
| 4B latest frame | `gpu1-4B-image-val-01` |

The final summary SHA-256 is
`5aff3642887678f1f5c65fc5b7027af10762c6e830e17eb9383fdaa92d3b3acd`.
The paired ledger SHA-256 is
`9450fc2906d990a5b4218aa6c965907641faddcbba9b4b72fb143d7040a94fdc`.
The scene draw archive SHA-256 is
`20891274d2668d06e340fd21645861a4cbee75deefc77dae44f97281c5e8a64d`.
The controls SHA-256 is
`b4cc06f9078d669a50834ca55fe876e9f257699332e4f3792956411e0b569dff`.
Per-window response ledgers and processed tensor hashes stayed on the server.
Six W&B runs hold the final validation scalars, with their write receipt
in `summary-all/wandb-scalar-receipt.json`.

The last worker released GPU 3 at 04:30:06 UTC on December 16. At
04:31:02 UTC both authorized GPUs reported 0 MiB used and 0% utilization
and there were no remaining Qwen tmux sessions. The held-out manifests
were outside the run inputs.
