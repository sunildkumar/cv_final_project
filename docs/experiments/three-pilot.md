# Native placement pilot

Before collection we selected Goal 8 bowl, Goal 2 bottle and Long 5 book, default order. Use the pinned LeRobot LIBERO π0 checkpoint, native language, relative actions, 20 Hz, first success or native stop, caps 300/300/520. Smoke the first clean start separately. Then use ten evenly spaced native indices including endpoints, rounded down. Each triplet shares reset and policy seed 912000 + 100 task ID + scene. Attempt zero is native. Attempts one and two add independent Gaussian noise of SD 0.05 in normalized action units to the six arm coordinates every step, clipped to ±1, leaving gripper unchanged. Noise seeds equal ten times policy seed plus attempt. Check common latent draws, even when action histories diverge. Report success counts and contact coverage by condition, with starts as paired units. No fitting, model selection or held-out claims. Native termination censors later release and stability.

## Diagnostic extension declared before expansion

After the first native smoke launch we specified a separate two-second continuation after success only. Keep the exact terminal RGB and simulator state as extension frame zero. Continue the policy queue, random streams and intervention for 40 transitions without reset. Save native predicate reversals, including any loss of placement. This deliberately exceeds the task boundary and never changes the benchmark score. Check native parity against the initial smoke and verify uninterrupted simulator time. No continuation on capped failures.

## Policy support and reproduction

The pinned checkpoint's train_config.json names HuggingFaceVLA/libero. Its [task table](https://huggingface.co/datasets/HuggingFaceVLA/libero/blob/86958911c0f959db2bbbdb107eb3e17c5f9c798e/meta/tasks.parquet) contains all three exact instructions (dataset IDs 10 bowl, 14 bottle, 9 book). This checks language coverage, not example-level membership in the training run. The simulator gets its native task description. π0 uses the existing multi-camera and proprioceptive policy inputs. The exported video is the canonical external camera only.

From the pinned server environment use one worker per free physical GPU UUID, in tmux. On BS1 assign indices 0, 1, 2 to bowl, bottle, book respectively. The worker verifies both leases, occupancy and EGL mapping. Use the same command with `--smoke --scenes 0 --output outputs/parity` replacing the last two options for the diagnostic check. The native-only smoke used revision 1cdabfb and outputs/smoke.

```sh
export PYTHONPATH="$PWD/src" TORCH_COMPILE_DISABLE=1
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/cv_final_project/checkouts/libero-two-gpu.2MWM1b/server/.venv"
uv run --project server --locked --no-sync python -u -m cv_final_project.video.three_pilot \
  --gpu "$UUID" --task "$TASK" --scenes 0 1 2 3 4 5 6 7 8 9 --output outputs/production
```

## Alignment

Each episode directory contains episode.mp4, trajectory.npz, observables.npz and receipt.json. Frame zero follows native reset settling. Transition i moves from frame i to i+1. Timestamps are relative seconds. The optional continuation directory repeats that layout with extension.json and its own relative clock. Use raw state and RGB hashes at the boundary because independently compressed frames can differ. The extension preserves native done flags as signals and deliberately continues.

World translations are metres and matrices map local axes to world coordinates. The gripper position is the grip site. Opening is the difference of two finger joint positions. Target is the plate body or the native cabinet/caddy region site. Site sizes are half extents, zero for the plate sentinel. Object poses refer to body origins. The book origin is near its bottom. Contacts are sampled at control boundaries and can miss transient contacts. Contact offsets delimit body ID pairs by frame. Support means any nonrobot, nontarget external contact, including distractors. Neither contact nor native success guarantees a stable release.

## Qualification

Three clean smoke successes occurred at frames 75, 90 and 174 (bowl, bottle, book). The second qualification at a6b8261 produced identical native video hashes and array contents, plus 41 diagnostic frames per success counting the shared endpoint. The original finger flags missed child tip bodies. Retain both qualification sets unchanged, reconstruct from body pairs and exclude both sets from pilot totals. Before expansion the corrected descendant calculation matched independent ancestry checks on all 465 stored frame rows including duplicated boundaries. The first native starts are deliberately repeated in the pilot, so these qualifications supply no independent statistical evidence.

The pilot launched at 4fca4a9 on three BS1 cards. Artifacts and per-worker logs are under `~/cv-three-pilot/outputs` on shared storage. From that checkout and the pinned Python environment run the following checks.

```sh
python scripts/three_native_parity.py outputs/smoke outputs/parity
python scripts/audit_three_geometry.py outputs/smoke --smoke --legacy-fingers
python scripts/audit_three_geometry.py outputs/parity --smoke --legacy-fingers --require-continuation
python scripts/audit_three_geometry.py outputs/production --require-continuation
python scripts/three_summary.py outputs/production
```

## Results

Collection ran on three RTX 3090s using `lerobot/pi0_libero_finetuned` revision 45dcc8fc and LIBERO assets 0b3ea86. All 90 native attempts passed independent replay checks. The 66 successes each have a verified extension. The other 24 reached the native time limit. No attempt was discarded. See `outputs/summary.json` and `outputs/final-audit.log` in the shared checkout. No training or W&B fit was involved.

| Task | Clean successes | Noisy successes | Starts with both outcomes | Any finger contact, clean / noisy | Finger contact at success | Predicate true 2 s later |
|---|---:|---:|---:|---:|---:|---:|
| Bowl | 9/10 | 12/20 | 5/10 | 10/10, 20/20 | 20/21 | 20/21 |
| Bottle | 9/10 | 19/20 | 2/10 | 9/10, 20/20 | 14/28 | 28/28 |
| Book | 6/10 | 11/20 | 5/10 | 10/10, 20/20 | 17/17 | 11/17 |

The final two columns condition on native success. The endpoint column permits intervening predicate reversals. Book placement has the clearest discrepancy. All 17 successes retained finger contact at the first positive frame, and six were negative two seconds later. The bottle task produced only two native failures, limiting failure analysis. Bowl perturbations gave more failures, but noise sometimes rescued a failed clean start in every task. Interpret perturbations as controlled variability. A noisy attempt is never automatically a failure. See [event analysis](https://github.com/sunildkumar/cv_final_project/pull/71) for finer timing.

These are descriptive results from ten layouts and one shared policy draw stream per layout. An eventual forecasting experiment should group by native start, define whether its endpoint is first placement or subsequent retention and exclude diagnostic future frames from inputs. No generalization estimate is available.
