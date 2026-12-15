# 2026-12-08 — Scenes; noise

[PR 44](https://github.com/sunildkumar/cv_final_project/pull/44)

## Work and tooling

Codex data agent implemented seeded native Task 3 resets, clean and perturbed
attempts, matched scene validation, a GPU worker and a collection audit. The
parent agent coordinates other model and training agents. Workers run through
normal Git checkouts in tmux and acquire GPU leases.

## Agent failures and corrections

My first launch used HF offline mode and failed during asset metadata lookup.
I enabled the normal online metadata request. I stopped an initial boot to
replace UUID-only masking with the repository's CUDA/EGL mapping verification.
At revision 62e5d66, four clean episodes completed but every second attempt
failed exact scene replay. My assumption that a seed alone would reproduce the
same settled scene was wrong. I isolated those artifacts, saved MuJoCo state
and model body poses, restored both before every attempt, and added an initial
RGB hash comparison. The corrected pilot used a new directory.
The audit then caught inherited gripper clipping. I verified the installed
Panda implementation uses sign, added explicit legacy pilot replay, and
corrected the production path to preserve exact gripper values.

## Human diagnosis and implementation

Sunil selected Task 3, scene variation and Gaussian action noise. No human code
review recorded yet.

## Verification and evidence

Local CPU `make test PYTEST_ARGS="-q"` passed 186 tests with 26 skipped after
the snapshot and gripper fixes, including scheduling, resume and drift tests. See the [pilot report](../experiments/task3-noise-pilot.md) for
runtime evidence.

## Remaining limitations

Saved snapshots are authoritative for replay. Recreating a scene from its seed
alone can vary with simulator state. Match checks cover the initial image and
physics state. They do not establish bit-identical future policy execution.

## Production follow-through

After the parent accepted the pilot, I ran one exact-gripper qualification
scene and then 1,000 production attempts across four leased Floodcity A100s
in tmux. All passed the full replay audit. I sent the training and embedding
agents the shared output path and verified split counts. See the
[production report](../experiments/task3-production.md) for commands, evidence
and limitations. No additional simulator predicates were enabled.
