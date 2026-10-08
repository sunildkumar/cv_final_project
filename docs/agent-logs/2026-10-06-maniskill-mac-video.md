# 2026-10-06 — ManiSkill; Mac video

PR: [#3 — Add robot rollout demos and VLA forecasting study notes](https://github.com/sunildkumar/cv_final_project/pull/3).
Working branch: `codex/pr2-agent-readiness`, based on PR #2's
head `66b5864eeedea8d991d97b510cff837c3a953b8a`.

## Work and tooling

The user requested a lightweight robotics task, one rendered attempt on this
Mac, a CLI command, and tqdm progress. Codex selected PushCube-v1 and wrote
a state-based approach/lower/push policy with streaming MP4 recording and run
metadata. Used shell, uv, Homebrew, and the official ManiSkill documentation
and source; no subagents were used. Added simulation packages as an optional
extra so ordinary CPU tests do not require robotics or graphics libraries.
Homebrew installed MoltenVK, vulkan-loader, and its vulkan-headers dependency.
The script discovers these libraries without changing the user's shell profile.

At the user's subsequent request, added a pretrained PPO mode using ActionShift's
published PushCube checkpoint, a pinned revision and SHA-256, CPU-only actor
inference, and the author's 35-input / 7-action interface. Retrieved the author's
source for inspection into ignored outputs; no source package was installed.
The adapter loads actor weights with `weights_only=True` and strict state-dict
matching. There is no scripted fallback in PPO mode. Weights and videos stay
outside Git. The default PPO output is separate from the scripted output.

## Agent failures and corrections

- The first native graphics check found Apple M1 Pro via MoltenVK but failed
  creating the Cartesian arm controller: Pinocchio was missing. Added the
  `pin` distribution to the optional simulation extra for macOS.
- The first full script run supplied `ignore_terminations`, which the installed
  ManiSkill BaseEnv does not accept. Removed that argument and respect the
  episode's termination/time-limit signals.

- The first PPO integration check assumed the environment's action-space shape
  was batched `(1, 7)`. The installed single-env API exposes `(7,)` while
  observations are `(1, 35)`. Corrected validation to accept both representations.
- The first valid PPO video stopped at first task success after 7 steps, producing
  only 8 frames. Switched PPO evaluation to the supported `ManiSkillVectorEnv`
  with `ignore_terminations=True` and `auto_reset=False`, so one complete
  50-step episode is visible, matching the checkpoint author's horizon.

## Human diagnosis and implementation

The user specified the requested deliverable and confirmed that video rendering
is necessary. No manual implementation or human review is recorded yet.

## Verification and evidence

- On October 6, 2026, the exact documented CLI completed with Python 3.12.8
  on this Apple M1 Pro Mac. It ran one seeded attempt (`seed=0`) with CPU
  PhysX and Metal rendering via MoltenVK 1.4.2 / Vulkan loader 1.4.363.0.
- The environment reported success after 124 control steps. The output video
  has 125 frames, H.264 encoding, 256×256 resolution, 20 fps, and a 6.25-second
  duration. Rollout plus encoding took 2.977 seconds, excluding imports, scene
  construction, reset, and dependency installation; this is one run, not a
  general performance benchmark. `outputs/push_cube.json` records the seed,
  package versions, configuration, reported success, and measured duration.
- ffprobe independently confirmed codec, resolution, frame count, frame rate,
  and duration. ffmpeg decoded frames 0, 50, 90, and 124 into a contact sheet;
  Codex visually inspected approach, descent, contact, and cube displacement
  into the target region. This is agent inspection, not human verification.
- Created a separate minimal environment with
  `UV_PROJECT_ENVIRONMENT=/private/tmp/cv-mac-video-ci-venv UV_OFFLINE=1 uv sync --locked --dev`.
  Only the package and five pytest dependencies were installed, without the
  optional simulator stack. With that environment, `make test PYTEST_ARGS="-q"`
  passed: **3 tests in 0.13 seconds**. The new checks cover CLI help without
  native imports and early rejection of unsupported odd video dimensions.
- `UV_OFFLINE=1 uv lock --check` and `git diff --check` passed.
- SAPIEN emitted a message about an unavailable optional Vulkan validation
  layer and continued; the rendered video was decoded and inspected successfully.

### Pretrained PPO integration

- Downloaded the published 1,141,173-byte checkpoint from model revision
  `6bdeb28810330ab5425ccd629bb561c58a56ff85`; SHA-256 matched
  `a4a02198b309e73cb877959079023d967d5f63ec78380de9703a10c9efafc0cf`.
  Inspected its tensor shapes and the author's source at commit
  `ba72819027d138edd180b5f26d7c44e4da50c037`.
- The documented `--policy ppo` command ran one 50-step episode with seed 0
  on CPU physics/inference and Mac Metal rendering. First reported success was
  at step 7, and final success was true. The MP4 has 51 frames at 20 fps
  (2.55 seconds), with 0.788 seconds for rollout and encoding after setup.
- ffprobe confirmed H.264, 256×256, 20 fps, 51 frames, and 2.55 seconds.
  Decoded and visually inspected frames 0, 7, 25, and 50: the arm pushes the
  cube into the goal region and the cube remains within its broad success
  radius through the end. This is agent inspection, not human review.
- The minimal CPU environment (no simulation extra or downloaded weights)
  passed `make test PYTEST_ARGS="-q"`: **5 tests in 0.13 seconds**. Added
  checks for rejecting corrupt cached weights before native loading/network
  access, and separate PPO output/default horizon. `git diff --check` passed.

## Remaining limitations

These are synthetic robot rollouts with simulator-state policies. It does not
train/evaluate a video predictor, validate an event-generation protocol, or
establish reliability/generalization. Mac rendering uses Metal via MoltenVK;
physics is CPU-only.

## 100-seed PPO study

At the user's request, added `evaluate_ppo.py` and ran seeds 0–99 with the
same checkpoint, task, camera, and 50-step horizon. The actor and scene are
reused; each episode explicitly resets to its seed. The script buffers only
one episode's frames and writes video only for episodes that never succeed.
Results and videos are ignored local artifacts.

### Failures and corrections

- Initially interpreted failure as final-state failure and wrote 55 clips.
  This was stricter than the task's usual success-once criterion. Corrected
  video retention to never-success within the horizon, retained all 100
  per-seed metrics, and removed only the 48 clips generated in this run for
  episodes that had succeeded. The summary records this correction.
- The one-off retention correction initially used system Python, where the
  editable project was not installed, and failed importing the package before
  removing any videos. Retried using the project's `.venv/bin/python`.

### Completed verification

- The 100 episodes completed in 32.782 seconds for rollout, rendering, and
  initial video encoding, excluding setup. That timing includes encoding the
  48 subsequently removed clips, so it does not benchmark the corrected
  failure-only encoding implementation.
- **93/100** episodes met success at least once; **45/100** met success at
  the last step. **48** reached success but later lost it. **7** never met it:
  seeds **3, 30, 39, 42, 47, 51, 56**. The source's near-perfect performance
  claim is not asserted for this local CPU/version configuration.
- Verified 100 unique consecutive seed rows, exactly 50 steps each, and
  exact agreement between failure records and the 7 remaining MP4 filenames.
  Successful episodes have no video path in `episodes.jsonl`.
- Before the retention correction, ffprobe verified every one of the 55
  generated videos: H.264, 256×256, 20 fps, 51 frames, 2.55 seconds. All 7
  retained clips were included in that check. Agent-inspected decoded frames
  from seed 3 (never-success) and seed 1 (lost-success); seed 3 visibly lifts
  the cube and moves it away from the goal. Seed 1's video was then removed
  because it had met task success earlier. No human review is recorded.
- CPU-only `make test PYTEST_ARGS="-q"` passed **6 tests in 0.14 seconds**,
  with no optional simulation packages or downloaded weights in the test
  environment. The new metric test distinguishes never-success, lost-success,
  and final success and verifies failure-only video selection in the report.
- No training or environment perturbations were performed. Metrics use the
  task's broad goal-region criterion and retain both success definitions.

## 200-step horizon study

At the user's request to scale the episode duration, ran the existing
evaluator for seeds 0–99 with `--steps 200` and a new output directory.
No policy, task dynamics, camera configuration, or default CLI settings were
changed. The exact command was:

```sh
uv run --locked --extra sim python -m cv_final_project.evaluate_ppo --count 100 --start-seed 0 --steps 200 --output-dir outputs/ppo-seeds-0-99-200-steps
```

Completed all 100 episodes at 200 steps each. **92** reached success at least
once, **42** were successful at the final step, and **8** never succeeded:
**3, 30, 39, 42, 47, 51, 56, 65**. Only those eight videos were saved.
Rollout, rendering, and failure encoding took **123.426 seconds**, excluding
scene setup. No episode first succeeded after step 50; the original seven
failing seeds were not rescued by the longer limit.

Verification: checked 100 unique consecutive seeds, exactly 200 steps per
episode, no video paths for successful episodes, and exact agreement between
failure records and all eight saved MP4 files. ffprobe confirmed every saved
clip is H.264, 256×256, 20 fps, 201 frames, and 10.05 seconds. Agent-inspected
frames 0, 50, 100, and 200 from seed 3; the cube remains away from the goal
while the robot continues acting. This is agent inspection, not human review.

The comparison found identical recorded initial cube/goal positions for all
100 seeds, but three episodes differed before the first run's step-50 limit:
seed 32 first succeeded at step 6 vs 10; seed 86 at step 6 vs 7; seed 65
at step 10 vs never. The cause was not diagnosed; full initial robot/solver
state was not recorded. Therefore the 93→92 success-count difference is not
claimed as a causal effect of extending the horizon. A stricter paired
reproducibility protocol would be required for that conclusion.
`comparison.json` records this limitation alongside both horizons' metrics.

No code changes or new tests were required for the horizon override; the
evaluator's six CPU tests passed in the prior request. All comparison/media
checks above were performed on the completed longer run.


## PR publication checks

The user requested publishing the existing simulation work before exploring
ACT. Codex reviewed the scripts, tests, dependency declarations, README, and
this log. No ACT implementation or policy training is included. Generated
videos, weights, source-inspection downloads, and local `.DS_Store` stay out
of the commit.

- Re-ran `UV_PROJECT_ENVIRONMENT=/private/tmp/cv-mac-video-ci-venv UV_OFFLINE=1
  make test PYTEST_ARGS="-q"`: **6 passed in 0.14 seconds**. This environment
  excludes the optional simulator and weights; no renderer/network is required.
- `UV_OFFLINE=1 uv lock --check` resolved 122 packages successfully;
  `git diff --check` passed.
- Rechecked both saved experiment manifests: 100 consecutive seeds each,
  exact 50/200-step horizons, matching success counts, no video paths for
  ever-successful episodes, and exact 7/8 failure-video filename sets.
- Corrected wording from "published" to "pinned" SHA-256; the hash is the
  locally verified checkpoint digest, not a claim of an independently
  published checksum.
- A PR-head lookup used `gh pr view --json headRefOid`, unsupported by the
  installed GitHub CLI. Retried with the supported REST API; this read-only
  error did not change files or PRs.
- GitHub CI has not yet run for this branch. Earlier native rollouts and
  media checks are recorded above; they were not repeated for publication.


Published commit `3d42642` to `codex/pr2-agent-readiness` and opened PR #3
against `codex/import-project-proposal` (PR #2), whose verified head remains
`66b5864eeedea8d991d97b510cff837c3a953b8a`. Attached the PR to this Codex chat.
At creation, GitGuardian completed successfully and GitHub's CPU test job was
queued: [Tests run](https://github.com/sunildkumar/cv_final_project/actions/runs/37536828542).
The publication CLI warned about one uncommitted item: local `.DS_Store`,
which was deliberately excluded and left untouched. No human code review,
merge, ACT implementation, or policy training was performed.


## October 7, 2026 — VLA and forecasting task research

At the user's request, updated this same PR with
[rollout study notes](../robotics-rollout-study.md) and a README pointer. Used
web search/open on primary model, benchmark, dataset, and simulator sources;
used the GitHub API to read RoboDyna's source after browser fetches failed.
No subagents, policy training, new dependencies, GPU rollouts, or new simulation
code were introduced. The original proposal's domain/dataset choices remain open.

### Human steering and corrections

- The user explicitly clarified that the policy will not be trained, that enough
  competence is sufficient (high task success is not the objective), and that
  collection can assume real GPUs. Recorded frozen adapted checkpoints and
  camera/language/robot-state interfaces rather than policy-training plans.
- Early suggestions emphasized the small Mac ACT/ALOHA demo and task complexity.
  The user pointed out the limited task variety and lack of repeated factory
  operation, proposed a stochastic conveyor, and then identified PushCube's short
  rollout as the forecasting concern. Corrected the selection criterion to
  measured pre-event context, event quality, and meaningful attempts, not just
  complexity or a longer recording cap.
- Clarified that `gym-aloha`'s two-task catalog does not limit ACT or ALOHA robots,
  and that a policy/environment pair drives simulator choice.
- Distinguished an indefinite process from finite episodes and unlimited trial
  time. Source inspection confirmed RoboDyna apple sorting feeds a finite batch
  and actuates a diverter; it was not claimed as an indefinite pick-and-place task.
- A duration-statistics search result named `mt-libero/MT-Libero-Dataset`; opening
  it redirected to `hebero/Hebero-Dataset`. Recorded the actual derived release
  and its state-only nature, rather than calling it original LIBERO video data.
  Action-count / 20 Hz conversions are external expert-demo evidence, not local
  VLA rollout measurements. Original and derived demo counts can differ.

### Evidence and limits

Primary sources are linked beside claims in the study note. Recorded published
single-GPU guidance for MolmoAct2, OpenPI, and OpenVLA-OFT; SmolVLA headroom is
an assessment, not a measured peak. Selected actual longer `libero_10` tasks,
with published mean action counts and 20 Hz timing, plus candidate timestamped
events and planned 2/5-second feasibility checks. Neither usable forecasting
signal nor GPU performance has been established.

Verified that the earlier publication's CPU test and GitGuardian checks passed
on commit `b1b8656`:
[Tests run](https://github.com/sunildkumar/cv_final_project/actions/runs/37536882482).
This documentation update does not change code, dependencies, or measured
PushCube results. New VLA/RoboCasa/conveyor experiments remain unrun. No manual
human code review or implementation is recorded; the user supplied the study
constraints and diagnosed the mismatch with forecasting needs.


Documentation-update verification: six CPU tests passed in 0.15 seconds in the
same isolated environment; all eight relative file links/anchors resolved;
`git diff --check` passed. Duration values were checked against each task's
reported total actions / 50 demonstrations / 20 Hz, rounded to one decimal.
The displayed mean steps are already rounded, so exact seconds use total counts.
Wrong-destination labels were flagged as potentially ambiguous from video alone
when the instruction changes; instruction-conditioned prediction is not silently
added to the proposal. Final remote CI results will be checked after the push.


Published the study notes in commit `65c272c`. The installed `gh pr edit`
command failed because its GraphQL query requests deprecated Projects Classic
fields; it did not update the title/body. Retried using GitHub's REST PATCH API,
which successfully updated PR #3's title and full description to include the
research note and its evidence/limitations. This was a tooling failure, not a
permission rejection. The local `.DS_Store` remains untracked and untouched.
