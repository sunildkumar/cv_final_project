# S5 OpenRouter video pilot

## Question

Can a hosted vision-language model predict the center of the synthetic shape
3 seconds after the last observed frame using one video and native reasoning?
The pilot compares the two explicitly free OpenRouter endpoints on the same
10 S5 test examples. The primary metric is mean Euclidean XY error in native
pixels at 3 seconds, as in S5. Report completion coverage alongside error.

## Method and reproduction

- The run used Python 3.12.8, NumPy 2.5.3, and FFmpeg 7.1.1 on the local Mac.
- S5 acceleration configuration from source revision
  `27c099b41b6bb51166df0143f8ba5f86c338533a`, data seed 2026. The source
  export was inaccessible over SSH. The sample generator ran locally, and
  the resolved config, trajectory IDs, target coordinates, and observed pixel
  arrays matched regeneration with the pinned revision for all 10 IDs.
- Sample 10 distinct indices from 2,500 test trajectories using
  `sorted(random.Random(42).sample(range(2500), 10))`.
- Encode the 73 observed frames as 80×80 H.264 MP4 at 9 fps. Verify dimensions,
  cadence, and frame count with ffprobe. The cutoff is frame 72 at t=8 s.
  The target is frame 99 at t=11 s. Supply the observed MP4 as native video in
  a single request. Labels, future frames, and trajectory metadata stay local.
- Use the exact model IDs `nvidia/nemotron-3.5-super-vl:free` and
  `google/gemma-4-31b-it:free`. Enable native reasoning, pass no tools, disable
  provider fallback, and cap completion at 8,192 tokens. Ask for a JSON object
  containing continuous pixel coordinates `x` and `y`. Score the final JSON
  with `hypot(x - x_gt, y - y_gt)`. Missing or invalid JSON has no numerical
  error and counts against coverage.
- Local artifacts are in `outputs/openrouter-pilot.VaUV0U/` in the worktree.
  The directory contains the runner, the resolved config and exact prompt in
  `protocol.json`, all submitted clips, SHA-256 hashes, per-request responses,
  and preflight attempts. To replay from the project root with its populated
  `.venv`, a Git-ignored `.env` with the OpenRouter key, ffmpeg and ffprobe,
  copy the runner to a fresh ignored directory and execute:

  ```sh
  run_dir=$(mktemp -d "$PWD/outputs/openrouter-replay.XXXXXX")
  cp outputs/openrouter-pilot.VaUV0U/pilot.py "$run_dir/pilot.py"
  PYTHONPATH=src .venv/bin/python "$run_dir/pilot.py" nemotron
  PYTHONPATH=src .venv/bin/python "$run_dir/pilot.py" gemma
  PYTHONPATH=src .venv/bin/python "$run_dir/pilot.py" gemma-rest
  ```

The 2,048-token preflight completion cap was exhausted by Nemotron reasoning
before it emitted a final answer on the first sample. That preflight attempt is excluded from the
scored run. The subsequent 8,192-token cap applies to both models. The providers'
internal video sampling and model serving settings were not independently
measured.


## Results

| Model | Test clips submitted | Scored predictions | Mean error (px) |
| --- | ---: | ---: | ---: |
| Nemotron 3.5 Super VL | 10 | 8 | 26.12 |
| Gemma 4 31B | 10 | 0 | — |

Nemotron's median error was 26.58 px, with a range of
1.68–48.22 px. The two missing predictions reached the
8,192-token cap before outputting a final coordinate. Google AI Studio returned
HTTP 429 for every Gemma sample and both extra attempts on the first sample.
OpenRouter attributed those failures to the provider's shared quota.
The key reported $0.00 spent and
$1.00 remaining after the run.

| Test sample | Ground truth (x, y) | Nemotron prediction (x, y) | Error (px) |
| --- | --- | --- | ---: |
| `test/000102` | (28.72, 40.90) | (51.50, 54.75) | 26.66 |
| `test/000356` | (54.08, 40.87) | (16.00, 25.50) | 41.06 |
| `test/000419` | (46.61, 66.10) | Token cap reached | — |
| `test/000456` | (38.99, 41.35) | (40.00, 40.00) | 1.68 |
| `test/000571` | (44.72, 67.86) | (44.25, 41.38) | 26.49 |
| `test/000914` | (23.89, 74.53) | (22.50, 45.50) | 29.06 |
| `test/001003` | (35.09, 14.98) | (47.75, 61.50) | 48.22 |
| `test/001126` | (37.84, 50.75) | (63.50, 51.25) | 25.66 |
| `test/002233` | (10.72, 21.93) | (2.00, 16.75) | 10.14 |
| `test/002418` | (26.13, 14.20) | Token cap reached | — |

Nemotron’s error summarizes only the eight scored responses. The small sample
and missing predictions limit generalization to the full test split. The failed
Gemma requests prevent a paired model comparison.

## Free endpoint follow-up

Gemma 4 31B and Gemma 4 26B A4B each returned HTTP 429 from the Google AI
Studio shared quota on a probe using `test/000102`. The additional free
video endpoint `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` served all
10 requests. It used the same inputs, prompt, settings, and scorer as the
original pilot. The submitted videos matched the original SHA-256 hashes.

| Additional model | Test clips submitted | Scored predictions | Mean error (px) |
| --- | ---: | ---: | ---: |
| Nemotron 3 Nano Omni 30B-A3B | 10 | 4 | 10.87 |

6 of 10 Nano Omni requests reached the 8,192-token cap.
Only 2 examples were scored by both Nano Omni and Super VL.
The scored-only means summarize different example subsets.

| Test sample | Nano Omni prediction (x, y) | Error (px) |
| --- | --- | ---: |
| `test/000102` | Token cap reached | — |
| `test/000356` | Token cap reached | — |
| `test/000419` | (65.00, 65.00) | 18.42 |
| `test/000456` | (45.00, 45.00) | 7.03 |
| `test/000571` | Token cap reached | — |
| `test/000914` | Token cap reached | — |
| `test/001003` | Token cap reached | — |
| `test/001126` | Token cap reached | — |
| `test/002233` | (16.00, 16.00) | 7.94 |
| `test/002418` | (32.00, 6.00) | 10.09 |

Local artifacts are in `outputs/openrouter-free-followup.kW2CIo/`. The captured request data,
responses, and runner are available there. Replay the run from the project root
with the same setup described above:

```sh
run_dir=$(mktemp -d "$PWD/outputs/openrouter-free-replay.XXXXXX")
cp outputs/openrouter-free-followup.kW2CIo/pilot.py "$run_dir/"
cp outputs/openrouter-free-followup.kW2CIo/protocol.json outputs/openrouter-free-followup.kW2CIo/*.mp4 "$run_dir/"
.venv/bin/python "$run_dir/pilot.py" probe
.venv/bin/python "$run_dir/pilot.py" 2
```

The key reported $0.00 spent and $1.00
remaining after the follow-up.

## Reasoning token cap check

Repeat the observed-video request on two previously inspected test clips,
`test/000102` and `test/000419`, with both NVIDIA models. Preserve the original
8,192 combined completion cap and set `reasoning.max_tokens` to 4,096. Each
request returned valid coordinates and reported no more than 4,096 reasoning
tokens, with zero spend. This check verifies endpoint behavior on the two
clips and does not estimate full-split completion coverage or accuracy.

| Sample | Route | Reasoning tokens | Completion tokens | Error (px) |
| --- | --- | ---: | ---: | ---: |
| test/000102 | nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free | 4,095 | 4,116 | 43.62 |
| test/000102 | nvidia/nemotron-3.5-super-vl:free | 3,113 | 3,134 | 37.23 |
| test/000419 | nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free | 4,095 | 4,117 | 40.08 |
| test/000419 | nvidia/nemotron-3.5-super-vl:free | 4,095 | 4,111 | 11.03 |

Run `.venv/bin/python outputs/openrouter-reasoning-cap.BpryNn/check.py` from the project root to replay using the retained protocol and videos. The directory also contains the raw responses.

## Full held-out sweep

The sweep uses the 2,500 test IDs from the same S5 acceleration configuration,
with one terminal result per model and sample. It repeats the pilot IDs with the
same settings as the rest of the split. Both free routes receive the same
observed MP4 and original prompt, with 4,096 reasoning tokens and an 8,192-token
total cap. Report coverage and mean +3 s Euclidean XY error for each model,
and identify the subset with predictions from both models for paired analysis.

The local run directory is `outputs/openrouter-s5-test.3knqe1/`. It records the
fixed protocol, verified clips, raw inference responses, transient attempts,
and worker log. The worker polls live quota and waits across resets. Successful
requests are checkpointed after each response. From the original project
checkout, a stopped worker can be resumed with the snapshot:

```sh
run_dir="$PWD/outputs/openrouter-s5-test.3knqe1"
uv run --locked --no-sync python "$run_dir/runner.py" "$run_dir"
```

For a fresh sweep from this revision, install the locked project dependencies
with `make setup`, make `ffmpeg` and `ffprobe` available on PATH, and add
`OPENROUTER_API_KEY` to the Git-ignored project-root `.env`. Run from the
project root:

```sh
uv run --locked python scripts/run_openrouter_s5.py outputs/openrouter-s5-test
```

The same command resumes that directory. Use `--prepare-only` to encode and
inspect test clip `test/000102` without sending a request. The first launch
used a detached worker on the Mac. The sweep remains pending.

A quota lookup later stopped the worker with `RemoteDisconnected`. The run
resumed from 662 saved results after broadening transient quota-check recovery
to cover connection errors. The original runner and protocol remain in the run
directory. Request settings, dataset, and scorer stayed the same.

### Paid Super VL cost probe

Once the free request counter reached zero, submit one paid request to
`nvidia/nemotron-3.5-super-vl` using `test/000419`. The request reused the
original video, prompt, 4,096-token requested reasoning cap, and the 8,192-token
total cap. OpenRouter selected Darkbloom and reported
1,382 input, 7,843 completion, and 7,827 reasoning tokens. The paid route
exceeded the requested reasoning cap. It charged $0.00282797 for that request. The paid probe is excluded from
the free sweep. Raw result: `outputs/openrouter-s5-test.3knqe1/cost-probe/000419.json`.

### In-progress results snapshot

At December 1, 2026 at 6:01 PM EST, the free sweep had saved **1,980 of 5,000**
responses. The snapshot preserves completed outcomes on the S5 test split.
The paired column uses the 938 clips with valid predictions from both models.
The earlier paid probe is excluded.

| Model | Saved responses | Valid predictions | Mean +3 s error (px) | Paired mean (px) |
| --- | ---: | ---: | ---: | ---: |
| Super VL | 990 | 988 | 27.24 | 26.61 |
| Nano Omni | 990 | 941 | 25.91 | 25.88 |

[Per-clip results snapshot](artifacts/s5-openrouter-interim-2026-12-01.csv)
contains the target, returned coordinates, error, response status, and usage
fields. Empty prediction and error fields mark missing or invalid answers.
The results come from the local run protocol above with 4,096 reasoning
tokens, 8,192 total completion tokens, data seed 2026, and order seed 42.
The snapshot SHA-256 is `06b78f9e6ac38353c969f824832b1bf7278f98689a9b4e944757de82a3e4ccc0`. Raw provider responses
and videos remain in the local run directory.
