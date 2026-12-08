# Task 3 visual failure onset proposals

## Question and data

Can a video model propose when an execution breakdown first becomes visible?
Use all 326 simulator timeouts from the [production collection](task3-production.md)
at `0a1a358`. Keep original scene splits and episode IDs. Successful rollouts
already have simulator outcomes and do not enter this queue. Gemini views
the entire 521-frame, 20 Hz camera recording offline. Its proposal is a
retrospective weak label. A causal monitor must receive only observations
through its current cutoff. A timeout alone cannot identify an onset.

## Method

One OpenRouter chat request per newly attempted video, model
`google/gemini-3.8-flash`, original H.264 MP4 inline, JSON object response,
maximum 1,800 output tokens, provider defaults for remaining options including
sampling. The exact prompt is in
[annotations.py](../../src/cv_final_project/video/annotations.py). It describes
the goal and requests the earliest visible breakdown leading to failure,
excluding recovered mistakes and allowing uncertainty. It gives no simulator
outcome. Reuse 57 existing training responses with matching source hashes.
Process remaining videos in test, validation, train order. Keep all splits
fixed. No model fitting, checkpoint selection, W&B run or baseline comparison
is involved in this annotation pass.

An explicit numeric onset must accompany a failure response and fall within
0–26 seconds inclusive. Convert to the first frame at or after it using
`ceil(20 * seconds)`. Leave missing, contradictory, failed or invalid responses
unresolved. A success prediction on a timed-out video also requires review.
Manual corrections use zero-based frames. Preserve original labels and
generate a new reviewed file, retaining each overridden model response and
the reviewer decision. A manual ambiguity or no visible breakdown leaves
timing unresolved. Never backfill a failure time from the final frame.

## Reproduction

Run inventory on a host with the production receipts. Copy its sample.json
and files.txt to the same relative working directory on the annotation host
when using separate machines. Keep raw videos, credentials, provider responses,
and exported reviews outside Git. Load the OpenRouter key from the ignored
local environment file. The initial campaign used a local launcher. The
checked-in CLI consolidates its request, validation and review steps using
the same prompt and request settings. New API responses may differ.

```sh
root=outputs/gemini326
uv run --locked python -m cv_final_project.video.annotations "$root" inventory ~/cv-task3-pilot/outputs/production
rsync -a --files-from="$root/files.txt" floodcity-p:cv-task3-pilot/outputs/production/ "$root/raw/"
uv run --locked python -m cv_final_project.video.annotations "$root" reuse outputs/gemini100
uv run --locked --env-file .env python -m cv_final_project.video.annotations "$root" annotate --budget 2
uv run --locked python -m cv_final_project.video.annotations "$root" export
uv run --locked python -m cv_final_project.video.annotations "$root" review /path/to/export.json --output "$root/reviewed.jsonl"
```

Reuse is optional for a fresh campaign and requires the original videos and
results directories. Confirm current provider pricing before fresh requests.
The runner reserves $0.05 per outstanding call, limits concurrency to five,
and subtracts recorded response costs from the additional campaign allowance.
Unknown outcomes retain a reservation and are routed to review. Never delete
the response ledger or pending markers when resuming. The reserve estimates
an upper bound at campaign pricing. Provider billing controls enforce hard
account limits.

Open `index.html` for the full queue or `manual.html` for unresolved cases.
Each page loads sibling JavaScript and the original media from `raw/`. Export
reviews from the browser and pass one or more files to the review command.
The importer uses stable episode IDs across gallery locations and refuses
conflicting decisions. Exported `labels.jsonl` is immutable. Freeze a separate
reviewed dataset before using manual corrections. Report model-only and
human-reviewed evaluations separately. A reviewer who sees model evidence
is providing assisted review.

## Interpretation limits

A full-video observer has hindsight and the provider may subsample frames.
Frame conversion gives a consistent training boundary without establishing
frame-level annotation accuracy. Timing quality requires independent human
assessment. Excluding unresolved cases can introduce selection bias. In
particular, apparently completed tasks that fail the simulator predicate may
have little visible evidence of the underlying discrepancy.

## Measured results

| Production split | Simulator timeouts | Proposed onset | Gemini success | Failure without onset |
|---|---:|---:|---:|---:|
| Train | 227 | 198 | 28 | 1 |
| Validation | 49 | 42 | 7 | 0 |
| Test | 50 | 46 | 4 | 0 |
| Total | 326 | 286 | 39 | 1 |

Gemini supplied a usable numeric proposal on 87.7% of the recordings. This
measures coverage. The manual queue contains all 40 unresolved episodes, test
first. Every proposed onset occurred by frame 511, the last complete clip
cutoff. Two success responses omitted evidence. The export preserves these
nulls and the original success calls. No API attempts failed in the completed
expanded pass.

The original 57 training responses cost $0.22450950, including 53 numeric
proposals. The 269 additional responses cost $1.13848200. Total reported
OpenRouter usage was $1.36299150. Responses identified Google as provider
324 times and Google AI Studio twice. All 326 response IDs were distinct.
The data agent checked all exported values against raw JSON, checked all video
hashes and stream geometry, and verified that all 57 original result files
were reused byte-for-byte. The expansion reused the original prompt verbatim.

The local working directories are `outputs/gemini100` (original) and
`outputs/gemini326` (expanded). They contain raw videos, response records,
the executed local launchers and review pages. The model-only training handoff
is `~/cv-task3-pilot/outputs/gemini326/labels.jsonl` on both Bumbershoot
machines and Floodcity. All three copies matched local SHA-256
`5b968373b4ec9ca08701ff96ef267f6a84c11525325ffe2feed3be28a85d002b`.
This file includes all 326 episodes, preserving unresolved timestamps as null.
The review queue and browser export contain no new human judgments at the
time of this report.
