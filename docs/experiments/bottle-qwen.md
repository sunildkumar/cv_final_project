# Qwen3.5 zero-shot bottle forecasting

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
oracle as a noncausal diagnostic. For paired F1 differences, draw 2,000 bootstrap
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
| 4B video | 1 | 3 / 3 | 512 / 686 | 72,663 / 81,920 | 80.59 |
| 27B video | 3 | 3 / 3 | 512 / 686 | 72,371 / 81,920 | 78.11 |

Both smoke workers exited zero. The cold batch timing includes first-request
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

Image echo QA and the all-arm summary are pending. The video runner evidence,
training fixture keys and input/processor/prompt hashes are in
`gpu3-4B-video-qa-01/result/` with QA source
`67b48eb04bcd0ab9cdf6a787a0adb5f61ce41e67`. Replay the audit on an authorized
device with the worker's `qa` phase, size `4B`, and the desired modality.
