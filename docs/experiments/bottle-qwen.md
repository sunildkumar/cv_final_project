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

Store a `snapshot-<size>` text file with the resolved local snapshot path for
each checkpoint, the isolated runtime at `$stage/runtime`, the installed package
manifest in `$stage/runtime-freeze.txt` and a `$stage/runtime-ready` marker. Load
the team credential privately from the server's ignored project `.env` for
validation. Log configuration and progress scalars to the W&B team. Retain
request content and response ledgers on the server.

## Evidence

Qualification and validation results are pending.
