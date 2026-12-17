# Computer Vision Final Project

Sunil Kumar and Aditya Jain's final project for NYU Computer Vision, Fall 2026.
We are on the **Agent Track**. The working proposal explores sparse-event
forecasting from streaming video. The domain and application/demo versus research
format remain undecided.

[Course project requirements](https://www.sainingxie.com/cv-fall2026/project/)
and [agent instructions](AGENTS.md).

The [paper results guide](docs/paper-results/README.md) links experiment results,
protocols, and source reports across the project.

See the [continuous bottle forecasting backlog](docs/bottle-forecasting-backlog.md) for proposed experiments and evaluation criteria.

For research planning and approved GPU coordination, invoke
`$research-gpu-orchestration` in Codex from this repository. The
[project-local skill](.agents/skills/research-gpu-orchestration/SKILL.md)
comes from [research-gpu-orchestration at `d384eaf`](https://github.com/sunildkumar/research-gpu-orchestration/tree/d384eaf2c415901cd948ef702becab68e38ecafb).
Use the project's current GPU access and allocation details when planning runs.

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```sh
make setup
make test
```

Python 3.12 is pinned in `.python-version`. uv creates `.venv` and installs the
project from `src/cv_final_project/`. CI currently uses uv 0.11.17.

Run `make` or `make help` to list commands. `make sync` installs locked development
dependencies; `make lock` regenerates the lockfile after dependency changes.
Pass pytest options with `make test PYTEST_ARGS="-q"` or
`make test PYTEST_ARGS="tests/test_package.py -v"`. The Makefile uses uv for all
Python commands; override its executable with `make UV=/path/to/uv test` if needed.

Manage dependencies with uv and commit both `pyproject.toml` and `uv.lock`:

```sh
uv add <runtime-package>
uv add --dev <development-package>
```

## Tests and CI

Put pytest unit tests in `tests/`. The initial smoke test checks that the installed
package can be imported outside the repository. Add tests for actual project
behavior as it is implemented.

GitHub Actions runs `make sync` and `make test` on every
pull request and every push to `main`, including merges. It can also be run
manually. Actions use Ubuntu CPU runners; CUDA devices are hidden. Tests must
explicitly use CPU and run without datasets, pretrained-weight downloads, network
access, credentials, or accelerator hardware. Use tiny synthetic inputs and
temporary directories for fixtures. Add separate jobs later for GPU or full
experiment validation.

## Repository layout

- `src/cv_final_project/`: reusable Python code.
- `tests/`: CPU unit tests.
- `Makefile`: uv setup, dependency sync, testing, and lockfile commands.
- `.github/workflows/tests.yml`: PR and main-branch test workflow.
- `docs/agent-logs/`: one dated Agent Log per PR for the required final appendix.

Every PR must add a new log named `YYYY-MM-DD-topic-one-topic-two.md` with the
title `# YYYY-MM-DD — Topic one; Topic two`, and link it in the PR description.
See the [Agent Log instructions and template](docs/agent-logs/README.md).

Keep datasets, checkpoints, experiment outputs, and secrets out of Git. Document
data sources, environment, seeds, commands, and evaluation results as experiments
are added. Keep incremental commits and record each teammate's contributions.

## Synthetic motion forecasting

The first controlled testbed renders a moving circle or square and labels its
center at configurable future horizons. It supports constant velocity and
acceleration, deterministic generation, and in-range plus slow/fast speed
holdouts. No models or data downloads are required.

```sh
uv run --locked python -m cv_final_project.generate_motion \
  --config configs/motion-velocity.json --output outputs/motion-velocity --baselines
```

See [the dataset guide](docs/synthetic-motion.md) for the input/label contract,
acceleration config, Python API, split caveats, and measured baseline results.
The command refuses existing output directories; choose a new path for reruns.

## LIBERO video loading and V-JEPA features

The video pipeline reads published or recorded LeRobot v3 episodes, samples
causal RGB clip histories and separate masked future targets, and can cache
frozen V-JEPA embeddings. It includes a Linux server handoff for BDDL environment
smoke tests and pretrained-policy trajectory recording; it adds no prediction
architectures or training loops.

See the [video pipeline runbook](docs/video-pipeline.md) for commands, exact
tensor/timestamp conventions, locally completed checks, and pending GPU checks.
The [server environment](server/README.md) isolates Linux simulator/policy
dependencies from the normal CPU project. `make test-encoder` runs optional
CPU encoder checks using random weights, without downloading pretrained models.

Saved LIBERO features can be loaded through `LiberoEmbeddingDataset` and
`make_libero_embedding_loaders`, following the synthetic PyTorch dataset/loader
pattern. The [saved-embedding guide](docs/libero-embedding-data.md) covers the
common tensor interface, explicit episode/task splits, masks, and optional
robotics targets. A task-neutral reader also supports the common folder
embedder's cache format; the existing synthetic training path is unchanged.

For generated LIBERO trajectories including measured unsuccessful outcomes,
see the [collection and Hugging Face handoff](docs/libero-collection.md). It
provides a bounded pilot, a 1,000-video collection plan, resume/verification,
native Hugging Face video-dataset packaging, explicit censored event labels and
upload instructions for Sunil's GPU agent. Local checks use CPU fixtures;
the [published dataset](https://huggingface.co/datasets/sunildkumar/libero-event-forecasting)
now contains all 1,073 production rollouts, including task 4. See the
[publication report](docs/experiments/libero-all-attempts-release.md) for the
verified Hub revision and recorded server evidence. Downstream experiments may
filter task 4 as agreed: that leaves 923 videos, distinct from the earlier
900-video quota-selected subset. Experimental splits remain unassigned.

The [grouped forecasting protocol](docs/libero-grouped-forecasting.md) freezes
647 training, 137 validation and 139 test trajectories across the nine eligible
tasks, keeping repeated initial states together. It provides a single-video
fitting gate, all four architectures at 10/25/100% label budgets, W&B tracking
and a separate validation-selected test comparison. These assignments apply
downstream; the published dataset remains unchanged. Real pretrained-feature
training results still require Sunil's GPU execution.
