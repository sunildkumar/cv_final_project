# Sliding replay of the 240-epoch synthetic models

## Method

Replay the same fast held-out circle (`test/002019`, 3.06 native pixels per
second at frame 72) used in the [original S5 replay](s5-sliding-forecast.md).
Use the four validation-selected checkpoints from the
[240-epoch campaign](https://github.com/sunildkumar/cv_final_project/pull/26).
At each cutoff `t`, encode the observed frame ranges `[t-72,t-9]` and
`[t-63,t]` with the campaign's frozen V-JEPA encoder. Predict the center
at frame `t+27`, three seconds ahead. The white shape is the current
observation, the cyan ring is the true future center, and the orange dot is the
predicted future center.

## Reproduce

Inference used commit `e9839decd11ca643611f9c629077279036d79574` on
`floodcity-p`, A100 GPU 0, and the locked encoder-cu128 environment with
Torch 2.11.0+cu128. Run from a checkout with the replay script, activate the
prepared encoder environment, and acquire the assigned GPU lease before
running inference.

```bash
data="$HOME/cv_final_project/outputs"
campaign="$data/s5-longer-240.rwe1C5"
run_dir=$(mktemp -d "$data/s5-configurable-replay.XXXXXX")

scripts/s5-replay.sh forecast \
  --source-manifest "$data/s5-acceleration.dzDskd/videos/manifest.json" \
  --cache-manifest "$data/s5a-parallel-cache.tZTdk0/cache/embeddings/manifest.json" \
  --selection "$campaign/pretest/selection.json" \
  --selection-sha256 9033ecb60b5f01c07478fe9197d62b702e66501257d5d1970441da6a230159f3 \
  --fit-root "$campaign/fits" --test-root "$campaign/tests" \
  --sample-id test/002019 --stride 1 \
  --output "$run_dir/forecasts.json" --device cuda:0
```

The completed inference JSON is at
`~/cv_final_project/outputs/s5-configurable-replay.junjQP/forecasts.json`
on floodcity. Its SHA-256 is
`0154ecba22ee7c3096a8fb7d457e4bbefdbead3a529c61873c5aa061dc102a66`.
Copy the JSON to a machine with the locked encoder-cpu environment and render
there. The renderer recreates the underlying video from the recorded generator
config. Change `--sample-id` or `--stride` when running inference. Change
`--hold-frames` when rerendering the same forecasts to adjust their playback
speed.

```bash
scripts/s5-replay.sh render --forecasts forecasts.json \
  --output sliding-forecast.mp4 --hold-frames 4
```

## Results

The replay contains 38 forecasts per model, spanning cutoff frames 72–109.
The first freshly encoded inputs exactly matched the cached embeddings, and
all four first-cutoff coordinates exactly matched the saved test predictions.
The 17.9-second MP4 was decoded at a mid-replay frame to verify the four panels
and markers.

| Model | Mean error (px) | Minimum (px) | Maximum (px) |
| --- | ---: | ---: | ---: |
| Current-clip MLP | 1.116 | 0.480 | 2.017 |
| Causal GRU | 1.331 | 0.897 | 2.220 |
| GRU with future loss | 1.485 | 0.141 | 2.621 |
| Causal transformer | 2.208 | 0.541 | 4.493 |

The table summarizes overlapping windows of one trajectory. The
[240-epoch campaign report](https://github.com/sunildkumar/cv_final_project/pull/26)
covers the full held-out split.
