# S5 sliding forecast on a fast held-out trajectory

## Method

Select the trajectory with the highest instantaneous speed at frame 72 across
the 2,500-example test split. The rule uses generator motion parameters and
breaks ties by source order. It selects the circle `test/002019` at 3.06 native
pixels per second. Forecast at every cutoff from frame 72 through frame 109
using the four S5 validation-selected checkpoints. At cutoff `t`, frozen V-JEPA
encodes the two inclusive observed ranges `[t-72,t-9]` and `[t-63,t]`. All
models forecast frame `t+27` at 9 frames per second.

The replay shows the observed dot in white. At each cutoff it overlays the
ground-truth position at the target frame in cyan and the prediction in orange.
Each marker pair stays visible for four playback frames. The screenshots show
native coordinate error per model. The forecast observes only frames available
at the cutoff.

## Reproduce

Use execution revision `c4a5e13cc444d17e6d9044a4b9e178c101047ddc`, the pinned
encoder environment on floodcity, and the S5 source and run roots recorded in
[PR #19](https://github.com/sunildkumar/cv_final_project/pull/19). Acquire the
existing GPU 0 lease and expose its UUID as `CUDA_VISIBLE_DEVICES`.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 uv run --project encoder-cu128 --locked --offline --no-sync \
  python -m cv_final_project.synthetic_sliding_forecast --source-manifest "$SOURCE_MANIFEST" \
  --run-root "$S5_RUNS" --output "$FORECASTS_JSON" --device cuda:0
```

The numeric artifact is at
`~/cv_final_project/outputs/s5-sliding-forecast-cuda.IVDpTr/forecasts.json` on
floodcity. Transfer that JSON to the CPU rendering environment. The renderer
recreates the source pixels locally from the recorded config and trajectory.

```bash
uv run --locked --offline --no-sync --extra encoder-cpu \
  python -m cv_final_project.synthetic_sliding_playback \
  --forecasts "$FORECASTS_JSON" --output "$PLAYBACK_MP4"
```

## Results

All four initial cutoff predictions exactly reproduced their saved S5 test
values in native pixels. The 17.9-second replay shows 38 forecasts per model.

| Model | Mean error (px) | Minimum (px) | Maximum (px) |
| --- | ---: | ---: | ---: |
| Current-clip MLP | 3.171 | 1.264 | 4.937 |
| Causal GRU | 2.569 | 1.777 | 3.816 |
| GRU with future loss | 2.505 | 1.440 | 3.617 |
| Causal transformer | 6.659 | 4.689 | 8.300 |

The errors summarize overlapping windows on one motion-selected trajectory.
Full held-out comparison metrics are in the S5 report.
