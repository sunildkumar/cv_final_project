# One scene, three streaming forecasts

Can a recurrent monitor give a useful warning and still raise a false alarm
from the same initial scene? These examples illustrate both cases. They were
chosen after evaluation for presentation. Use the [full cohort results](task3-horizons.md)
for rates. No model or threshold was tuned on these examples.

The validation-selected moderate 3.2 s V-JEPA 2 GRU with auxiliary prediction
uses threshold 0.5524550676345826. At each complete active clip, pass one
cached embedding and the preceding hidden state. Reset state at episode start.
The display holds the latest score between 0.8 s updates. The first alert
stays visible even if the score falls. The pink reference appears only after
its provisional Gemini timestamp. The weighted classifier score is not a
calibrated probability. This measures replay agreement on decoded observations,
without timing a live encoder or establishing raw camera equivalence.

| File | Attempt ID | Active scores | First alert | Outcome |
|---|---:|---:|---:|---|
| warning.mp4 | 4 | 32 | 10.35 s | Provisional onset 13.00 s, lead 2.65 s |
| success.mp4 | 0 | 14 | None | Simulator success at 11.65 s |
| false-alarm.mp4 | 1 | 14 | 10.35 s | Simulator success at 11.45 s |

Attempt IDs are zero-based on disk and displayed starting at one. The false
alarm illustrates why observed-only evaluation is optimistic. Its 13.55 s
target lies beyond termination, so the primary metric omits that alert.
Replay includes every active cutoff, as an online monitor would.

## Reproduce

On Bumbershoot 1, use revision 165573e, the locked training environment,
DejaVu Sans regular and bold, and PyAV with libx264. The existing source
videos, caches, selected weights and W&B links are documented in the
[forecast report](task3-horizons.md). No training is performed here.
Run from a checkout of this script, selecting a fresh output directory.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 PYTHONPATH=src
for pair in 4:warning 0:success 1:false-alarm; do
  ~/cv-task3-horizons/training/.venv/bin/python scripts/task3_replay.py \
    ~/cv-task3-horizons/outputs/moderate/h64 \
    ~/cv-task3-moderate/outputs/production \
    "task3-moderate/scene-0180/attempt-${pair%:*}" "outputs/${pair#*:}.mp4"
done
```

The script checks the selection seal, input and checkpoint digests, score
agreement within 1e-5 and exact threshold decisions against the frozen active
export. Across 60 scores the maximum absolute difference was 1.79e-7 and
all decisions agreed. Videos and JSON evidence are under
`~/cv-task3-replay/outputs` on BS1 and `outputs/forecast-demo` locally.
H.264 output is 1600 × 900 at 20 fps, with an extra two-second final hold.
