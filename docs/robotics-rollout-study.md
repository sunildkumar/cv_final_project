# Robotics rollouts for sparse-event forecasting

Research notes reviewed October 7, 2026 (America/New_York). This records the
conversation's constraints, published findings, and proposed experiments. Only
the PushCube exploration has run locally. No VLA rollout, GPU memory benchmark,
new environment, event-labeling pipeline, or video predictor has been implemented.
The primary project domain and final dataset remain open in the
[proposal](project-proposal.md).

## Constraints and selection criteria

- Use an existing pretrained robot policy with frozen weights. Do not train or
  fine-tune the policy; training our forecasting model remains the project goal.
- Assume access to real GPUs, initially one RTX 3090 or 4090 with 24 GB VRAM.
  Mac compatibility is useful for development, but does not constrain collection.
- Seek enough task competence for meaningful attempts and a useful mixture of
  successes and failures. Maximizing robot task success is not our objective.
- Prefer a VLA conditioned on a task instruction, camera images, and robot
  sensor readings. Exact simulator object poses are reserved for label generation.
- Choose a pretrained checkpoint together with its matching robot, cameras,
  action parameterization, normalization, and environment. Language can select
  supported skills; it does not create new scene assets or guarantee new skills.

MuJoCo is a physics engine; ManiSkill is a robotics framework built on SAPIEN.
Neither determines policy competence by itself. Our simulator choice should
follow the usable checkpoint/environment combination, then video quality,
event observability, and collection throughput.
[MuJoCo overview](https://mujoco.readthedocs.io/en/stable/overview.html);
[ManiSkill overview](https://maniskill.readthedocs.io/en/latest/user_guide/index.html).

## What the PushCube exploration established

The existing code verifies CPU physics, pretrained state-policy inference,
rendering, MP4 recording, tqdm progress, and seed reporting on the Mac. The PPO
reads privileged simulator state rather than images; it is a learned policy,
but not the proposed VLA collection setup.

Seed 0 first met the task's broad goal-region condition at step 7. At 20 Hz,
that is **0.35 simulated seconds**, despite a 2.55-second recorded clip. Extending
an episode to 200 steps/10 seconds adds recording time but does not lengthen the
lead-up to an event that already happened. Slower playback likewise creates no
new information. The two 100-seed sweeps and their reproducibility limitations
are documented in the [README](../README.md#ppo-evaluation-across-starting-seeds)
and [Agent Log](agent-logs/2026-10-06-maniskill-mac-video.md).

PushCube is an integration check. A forecasting dataset needs meaningful
pre-event motion, not just a long recording or a larger timeout.

## Frozen VLA candidates on one GPU

These have released LIBERO checkpoints and simulation evaluation paths. Memory
figures are published guidance, not measurements on our hardware. Reserve memory
for the simulator/renderer and begin with one environment per policy instance.

| Policy | Released checkpoint | Single-GPU evidence / assessment |
| --- | --- | --- |
| MolmoAct2 | [allenai/MolmoAct2-LIBERO](https://huggingface.co/allenai/MolmoAct2-LIBERO) | Authors report under 16 GB in bfloat16; float32 uses about 24–26 GB. Start with bfloat16. |
| π₀.₅ | OpenPI's `pi05_libero` | [OpenPI](https://github.com/Physical-Intelligence/openpi#requirements) lists >8 GB for inference, with RTX 4090 as an example. This is a requirement, not a measured peak. The [LIBERO example](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md) supplies the evaluation pipeline. |
| OpenVLA-OFT | `moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10` | Authors specify [about 16 GB for LIBERO inference](https://github.com/moojink/openvla-oft#system-requirements). The [combined checkpoint](https://github.com/moojink/openvla-oft/blob/main/LIBERO.md#launching-libero-evaluations) covers four suites, using cameras, proprioception, and language. |
| SmolVLA | [HuggingFaceVLA/smolvla_libero](https://huggingface.co/HuggingFaceVLA/smolvla_libero) | Compact model; substantial 24 GB headroom is an expectation, not a verified peak. Its [config](https://huggingface.co/HuggingFaceVLA/smolvla_libero/blob/main/config.json) expects two cameras, eight robot-state values, and seven action channels. |

Use the adapted checkpoints above, rather than assuming base models work on
an arbitrary robot. The four standard LIBERO suites cover **40 tasks**: Spatial,
Object, Goal, and Long (`libero_10`). LIBERO's additional 90 tasks are not assumed
to be supported by these checkpoints. [Suite documentation](https://huggingface.co/docs/lerobot/libero).

A proposed first policy is MolmoAct2-LIBERO, with SmolVLA as a lightweight second
policy on the same tasks. This is a candidate comparison, not a final selection.
MolmoAct2 also has [ManiSkill evaluation integrations](https://github.com/allenai/molmoact2/tree/main/sim_eval)
for DROID/YAM box-loading tasks; a VLA does not inherently require MuJoCo.
Ai2's [released real-robot policy rollouts](https://huggingface.co/collections/allenai/molmoact2-eval-rollouts)
are another possible video source, with outcome/timestamp coverage to inspect.

## Longer tasks with duration evidence

The following are actual `libero_10` tasks in the
[official task map](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/benchmark/libero_suite_task_map.py).
Their full scene-prefixed names identify the environment; instructions below
are shortened for readability. Do not assume a numeric task ordering across
library versions; select by the resolved task name.

Duration evidence comes from a **derived LIBERO dataset**, the
[Hebero dataset card](https://huggingface.co/datasets/hebero/Hebero-Dataset), which
reports 50 expert demonstrations per task and their action counts. The card's
20 Hz convention agrees with the
[original LIBERO environment default](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/envs/env_wrapper.py).
Approximate mean seconds below equal the reported total action count divided
by 50 demonstrations and 20 Hz; the displayed mean step counts are rounded. These are expert-demo statistics, not our VLA rollout measurements or
per-event lead times. This derived release is state-only; it is duration evidence,
not an adopted source of forecasting videos.

| Shortened task instruction | Mean steps | Approx. mean seconds | Candidate later events |
| --- | ---: | ---: | --- |
| Put the black bowl in the bottom drawer and close it | 248 | 12.4 | Placement, drawer closure |
| Put the white mug on the left plate and the yellow-and-white mug on the right plate | 257 | 12.9 | Second grasp/placement, wrong destination |
| Turn on the stove and put the moka pot on it | 265 | 13.2 | Pot placement after appliance interaction |
| Put alphabet soup and tomato sauce in the basket | 293 | 14.7 | Second transfer, release, placement |
| Put the yellow-and-white mug in the microwave and close it | 304 | 15.2 | Mug placement, door closure |
| Put both moka pots on the stove | 415 | 20.7 | Second pickup, transport, placement |

The two-pot demonstrations range from 340 to 516 steps, approximately 17–26
seconds in that release. Counts can differ between dataset conversions; the
[OpenVLA-OFT evaluation code](https://github.com/moojink/openvla-oft/blob/main/experiments/robot/libero/run_libero_eval.py)
separately records a longest Long-suite training demo of 505 steps and sets a
520-step evaluation cap. A cap is not an observed completion time.

Prioritize **both moka pots**, **mug + microwave**, and **two objects + basket**
for a pilot. They offer multiple event opportunities and are candidates for
2- and 5-second prediction horizons around later events. Ten seconds remains
conditional on measured usable pre-event context. Task structure suggests
complexity; empirical difficulty and failure frequency are policy-dependent.

For longer sequences, [RoboCasa](https://robocasa.ai/docs/build/html/benchmarking/lifelong_learning.html)
provides 4–5-stage and 6+-stage tasks with released GR00T checkpoints. Its
[LeRobot integration](https://huggingface.co/docs/lerobot/robocasa) also links
[`lerobot/smolvla_robocasa`](https://huggingface.co/lerobot/smolvla_robocasa).
Exact task coverage, durations, version/robot compatibility, and 24 GB rollout
memory must be checked before selecting this alternative. These releases do not
establish that a LIBERO checkpoint works unchanged in RoboCasa.

## Forecasting data requirements

A truly indefinite task is not necessary to test the proposal's central question:
whether an auxiliary future-embedding objective improves causal sparse-event
prediction, especially with limited labels. Finite episodes can provide a
continuous stream within each rollout, provided there is enough usable history
before the target events and enough future video for supervision.

Choose target events before committing to a task. A drop, grasp loss, release,
placement, collision, or closure can be timestamped. “Never completed the task”
is an outcome defined at a deadline, not a naturally timestamped physical event.
Definitions need thresholds and persistence checks; brief contact alone may not
mean stable grasp or successful placement. Across changing language instructions,
identical video can have different correct destinations. For a video-only
predictor, start with visually observable physical events or fixed task goals;
conditioning the predictor on the instruction would be a separate design decision,
not an assumed input in the current proposal.

For forecasting collection, record **complete successes and failures**, including
normal operation and pre-event context. The current failure-only PPO evaluator
was designed for inspecting failures; it is not the proposed training-data
retention protocol. Do not construct an artificial continuous scene by
concatenating resets. Reset temporal-model state at real episode boundaries.

The policy may consume language and robot readings. The proposed predictor uses
only observed video; simulator state is used to create and audit labels. Split
whole rollouts and scene/seed groups before creating overlapping clips. At each
prediction timestamp, input clips end at or before that time. Horizons extending
past the recording end are censored, not automatically labeled “no event.”

## Continuous factory process as an optional extension

The user's conveyor idea targets repeated operation: random arrival timing,
position and orientation, repeated pickup/placement, and continued recording
after misses or drops. A persistent workcell would remove/recycle completed and
missed objects without resetting the robot or scene between items. Difficulty
could progress from a paused/indexed belt to continuous movement, variable
spacing, bursts, and mixed destinations. This is proposed environment work,
not implemented functionality; the policy would remain frozen.

Related systems exist, but no exact indefinite pick-and-place environment plus
usable pretrained VLA was verified in this research:

- [NIST ARIAC's industrial scenario](https://pages.nist.gov/ARIAC_docs/en/main/pages/scenario.html)
  includes conveyor feeding, pickup, inspection, and placement. The older
  [2023 trial configuration](https://pages.nist.gov/ARIAC_docs/en/2023.5.0/competition/trials.html)
  allows unlimited trial time but specifies finite part quantities. Unlimited
  duration does not establish indefinite replenishment. Matching VLA integration
  remains unverified.
- [RoboDyna](https://github.com/RoboDyna/robodyna) has dynamic conveyor tasks and
  VLA evaluation integrations, with asynchronous physics that continues while
  policy inference runs. Its
  [apple-sorting source](https://github.com/RoboDyna/robodyna/blob/main/envs/sort_apples_belt.py)
  feeds a finite batch and uses buttons to aim a diverter. It is not the proposed
  indefinite grasp-and-place task. A separately found
  [π₀.₅ checkpoint](https://huggingface.co/JackLiu0406/robodyna) explicitly reports
  an unconverged training snapshot without validated rollouts; it is not treated
  as a verified collection solution.

A pretrained stationary-object policy might handle an indexed belt but fail to
intercept moving targets. Test meaningful competence before investing in a
continuous environment. Conveyor work is justified if sustained operation,
workload pressure, recovery, or failure cascades become study objectives; it is
not required merely to make an episode longer.

## Next feasibility checks (not yet run)

1. Pin one checkpoint and its upstream code/dependency revisions. Validate the
   observation/action/normalization contract on a single GPU and environment.
2. Run a small pilot of the three longer LIBERO tasks above, retaining all videos
   and simulator timestamps. Measure startup, policy latency, total GPU memory,
   and rollout-generation time separately from simulated task duration.
3. Plot/inspect event timelines and measure completion-time distributions,
   pre-event context, inter-event gaps, and meaningful failed attempts. Record
   exact label definitions and distinguish automated labels from manual audit.
4. Select forecasting horizons from this evidence. Long whole-episode duration
   alone does not prove a useful 5- or 10-second signal before a specific event.
5. Freeze the collection protocol and splits before building the causal video
   baselines and future-embedding comparison described in the proposal.
