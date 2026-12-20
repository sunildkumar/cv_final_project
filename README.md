# Does Predicting Future Visual Representations Help Anticipate Robot Task Failures?

Sunil Kumar and Aditya Jain · NYU Computer Vision · Fall 2026 · Agent Track

**[Read the paper (PDF)](paper/main.pdf)**

We tested whether predicting future video embeddings helps a robot anticipate failure.
Across two simulated manipulation tasks, predicted embeddings helped estimate where
objects would move but did little to improve failure prediction.

## Experiments

- [Synthetic motion](docs/synthetic-motion.md) — Predict an object's future position from video.
- [Drawer manipulation](docs/experiments/task3-gemini-onset.md) — Predict failure as a robot places a bowl in a drawer.
- [Bottle placement](docs/experiments/bottle-paper-07-assessment.md) — Compare current, predicted, and true future embeddings on 7,201 held-out examples.

See the [experiment reports](docs/experiments/) for methods, commands, and results.
The [agent logs](docs/agent-logs/) document our workflow and verification.

## Run the CPU tests

Install [uv](https://docs.astral.sh/uv/) and run the following from the repository root.

```sh
make setup
make test
make test-encoder
```

The tests use small local fixtures. Full experiments require additional data and
model weights. See the [simulation setup](server/README.md) and [video pipeline](docs/video-pipeline.md).
