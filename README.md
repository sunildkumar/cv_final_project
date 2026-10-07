# Computer Vision Final Project

Sunil Kumar and Aditya Jain's final project for NYU Computer Vision, Fall 2026.
We are on the **Agent Track**. Our proposal is
[Predicting Sparse Events from Streaming Video](docs/project-proposal.md).
The application/demo versus research format, primary domain, and dataset remain
undecided; the proposal records the planned architecture, experiments, and open
decisions.

[Course project requirements](https://www.sainingxie.com/cv-fall2026/project/)
and [agent instructions](AGENTS.md).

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

## One robot attempt on macOS

The optional ManiSkill demo uses **PushCube-v1**: one Panda arm pushes a cube
across a table toward a circular target. A small state-based waypoint policy
approaches, lowers, and pushes; no learned policy or model weights are needed.
Physics runs on CPU, while Vulkan/MoltenVK renders with the Mac's graphics
hardware. The demo uses one 256×256 RGB camera and the minimal raster shader.

On a Mac with Homebrew, install the graphics runtime once:

```sh
brew install molten-vk vulkan-loader
```

Then, from this repository, run:

```sh
uv run --locked --extra sim python -m cv_final_project.sim_video
```

uv installs the locked optional simulation dependencies, including Pinocchio
for Mac arm kinematics. The script finds the standard Apple Silicon or Intel
Homebrew graphics libraries automatically; it does not edit your shell profile.
For a separately installed Vulkan SDK, configure `VULKAN_SDK`,
`VK_ICD_FILENAMES`, and `DYLD_LIBRARY_PATH` following the
[ManiSkill Mac instructions](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/macos_install.html).

A `tqdm` bar reports control steps, policy phase, and task success after scene
loading. The scripted attempt runs for at most 180 control steps and stops on
termination or the time limit; there are no automatic retries. Video playback
uses the environment's control frequency, independently of rendering wall time.
The command saves `outputs/push_cube.mp4` and `outputs/push_cube.json` (seed,
versions, dimensions, timing, and reported success). Repeating the same command
replaces these two generated files. Outputs are ignored by Git.

For a larger video or a different seeded attempt:

```sh
uv run --locked --extra sim python -m cv_final_project.sim_video \
  --seed 1 --size 512 --steps 240 --output outputs/push_cube_seed1.mp4
```

This is a simulator exploration demo, not an evaluation of the proposed video
predictor. The policy reads simulator state; any future video predictor must
use only observed video. Default tests and CI do not install the `sim` extra
or initialize a renderer.

## Pretrained learned policy

Run the same environment with the published
[ActionShift PushCube PPO checkpoint](https://huggingface.co/kattri15/actionshift-baselines):

```sh
uv run --locked --extra sim python -m cv_final_project.sim_video --policy ppo
```

The model is a trained state-based neural policy, not a waypoint script or a
vision policy. Its deterministic actor chooses all seven action channels
(translation, rotation, and gripper), clipped to the environment's action
bounds. Inference runs on CPU, in eval/inference mode, with no training or
scripted fallback. It requires 35 state inputs and `pd_ee_delta_pose` control.
The actor has three 256-unit tanh hidden layers; `pretrained_ppo.py` implements
its inference adapter and loads every actor weight from the published file.
Architecture/input compatibility was checked against the author's
[pinned evaluation implementation](https://github.com/Archerkattri/actionshift/blob/ba72819027d138edd180b5f26d7c44e4da50c037/src/actionshift/benchmarking/ppo_parity.py).

On first use, the script downloads approximately 1.14 MB to the ignored
`checkpoints/push_cube_final_ckpt.pt`. It pins model revision
`6bdeb28810330ab5425ccd629bb561c58a56ff85`, verifies the pinned SHA-256
`a4a02198b309e73cb877959079023d967d5f63ec78380de9703a10c9efafc0cf`,
and uses PyTorch's `weights_only=True` loader. Subsequent runs reuse and verify
the cache; a mismatched cached file fails rather than being silently replaced.
The weights are MIT-licensed according to the model card.

The PPO mode runs one complete 50-step episode, continuing after first success
with ManiSkill's evaluation wrapper and automatic resets disabled. `tqdm`
reports all 50 steps. It saves `outputs/push_cube_ppo.mp4` and a JSON file
recording provenance, first-success step, final/ever success, and timing.
`--seed`, `--size`, `--steps`, and `--output` work in both policy modes. The
scripted video's filename remains separate.

Verified here on this M1 Pro Mac with seed 0: first success at step 7, success
at the end of the 50-step episode, 51 frames at 20 fps (2.55 seconds), and
0.788 seconds for policy inference, simulation, rendering, and encoding after
scene setup. This is a single integration run, not a policy success-rate or
performance benchmark.

## PPO evaluation across starting seeds

Run a 100-seed sweep with tqdm progress and keep only unsuccessful videos:

```sh
uv run --locked --extra sim python -m cv_final_project.evaluate_ppo --count 100
```

Default seeds are 0–99; `--start-seed` and `--count` select another consecutive
range. Each episode uses the same unmodified PushCube task and deterministic
CPU actor for 50 control steps. Frames are buffered for one episode in memory.
A video is written only if the episode **never meets the task's success
condition**; reaching the goal once counts as success, matching normal
success-triggered task termination. No failed videos are saved for episodes
that reached the goal and subsequently left it, but that distinction is
recorded in the metrics.

The default output directory is timestamped in America/New_York under
`outputs/ppo-seed-sweep-*`. It contains `episodes.jsonl`, `summary.json`, and
`failed_seed_NNN.mp4` for each failed episode. A custom `--output-dir` must not
already exist, so earlier runs are preserved. Checkpoint provenance, package
versions, and both ever-success and final-success rates are recorded.

On this M1 Pro Mac, seeds 0–99 gave **93/100 success at least once** and
**45/100 success at the final step**. Seven never-success seeds were
**3, 30, 39, 42, 47, 51, 56**; only their videos remain in
`outputs/ppo-seeds-0-99/`. Forty-eight episodes reached the goal but left the
success condition by step 50. These are observations under this local CPU
physics/version configuration, not a reproduction of the author's GPU benchmark
or a guarantee of performance on new tasks.

### Longer episode limit

```sh
uv run --locked --extra sim python -m cv_final_project.evaluate_ppo --count 100 --steps 200
```

A second local sweep of seeds 0–99 with a 200-step / 10-second limit gave
**92/100 success at least once** and **42/100 success at the final step**.
Eight failure videos (201 frames, 10.05-second playback) are retained in
`outputs/ppo-seeds-0-99-200-steps/`. The original seven failing seeds still
failed; seed 65 also failed in this run. No episode first succeeded after
step 50, so the extra time did not rescue a timeout failure in this sweep.

All recorded initial cube/goal positions match across the two sweeps, but
seeds 32, 65, and 86 have different first-success behavior before step 50.
In particular, seed 65 previously succeeded at step 10 and never succeeded
in the extended run. Thus the one-episode rate drop cannot be attributed to
the longer horizon alone; exact trajectory repeatability remains unverified.
The JSON comparison explicitly records this limitation.


## Next rollout study: frozen VLAs and longer tasks

[Robotics rollout study notes](docs/robotics-rollout-study.md) record the
pretrained-only policy constraint, single-3090/4090 candidates, longer LIBERO
manipulation tasks with published duration evidence, event-labeling requirements,
and the optional continuous-conveyor idea. PushCube verified the recording stack,
but seed 0 reached its success condition in 0.35 simulated seconds, giving little
context for multi-second forecasting. The next candidates have expert-demo means
of roughly 12–21 seconds; their VLA rollout timing and usable event lead-up still
need measurement. These are research findings and proposed checks, not an
implemented VLA collector or a final domain/dataset decision.
