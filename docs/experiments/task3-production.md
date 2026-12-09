# Randomized drawer dataset generation

## Frozen collection protocol

Generate Task 3 videos for three-second completion forecasting. Freeze source
`0a1a358`, the server lock, the pinned pi0 policy and LIBERO assets specified
in `configs/video/libero-collection.json`. Use the two noise levels selected
in the [pilot](task3-noise-pilot.md). Each of 200 independent scene indices
has a clean attempt, two low-noise attempts (0.02) and two moderate-noise
attempts (0.05). Noise acts on the six normalized pose channels and preserves
the exact gripper action. Scene seeds equal 800000 + 100 times the index.
Within each scene, policy seeds add 1–5 and noise seeds add 11–15. Keep
all outcomes. Stop at first success, simulator termination or 520 steps.
Save 20 Hz video including reset and final frames. Replay from archived
snapshots because native seeded reset alone can drift.

Train uses indices 0–139, validation 140–169 and test 170–199. All attempts
from one scene share a split. These IDs and settings are fixed before fitting.
No prediction model or checkpoint selection is involved in collection.
The analytic controls for subsequent work are elapsed-time prediction and
embedding persistence. Model fitting requires its own protocol.

## Reproduction

Use [server setup](../libero-collection.md) and run from the clean checkout.
On Floodcity we reused the locked server environment via
`UV_PROJECT_ENVIRONMENT=$HOME/.local/share/cv_final_project/checkouts/libero-two-gpu.2MWM1b/server/.venv`.
The worker prepends the checkout's source directory. First qualify exact
gripper preservation on a separate pilot root using the first A100.

```sh
scripts/task3-worker.sh "$GPU_UUID" --output outputs/gripper-qualification --pilot \
  --low-noise 0.02 --moderate-noise 0.05 --scenes 0
uv run --locked python scripts/audit-task3.py outputs/gripper-qualification --count 1
```

After qualification, use one tmux session per A100 with `INDEX` set to 0,
1, 2 or 3 and `GPU_UUID` its physical UUID. After all workers finish run
the audit once. Revision `f2f70c8` adds split coverage counts to the audit.

```sh
scripts/task3-worker.sh "$GPU_UUID" --output outputs/production \
  --low-noise 0.02 --moderate-noise 0.05 --scenes $(seq "$INDEX" 4 199)
git switch --detach f2f70c8
uv run --locked python scripts/audit-task3.py outputs/production --count 200
```

Artifacts and worker logs live under `floodcity-p:~/cv-task3-pilot/outputs`.

## Qualification

The exact-gripper GPU check completed five episodes in pilot scene 0. The
clean attempt timed out. One low-noise attempt succeeded at 10.70 seconds
and one moderate-noise attempt succeeded at 13.65 seconds. The other two
attempts timed out. All five passed action replay including exact gripper
equality and paired initial image and state checks. This scene remains excluded
from the production splits.

## Window accounting

Count fully observed non-overlapping clips of 16 frames starting at reset.
At each last-frame index before termination, count a positive when success
occurs within the next 60 frames. Count a negative when the whole horizon
is observed without success. Censor shorter unresolved windows and exclude
cutoffs at the terminal frame. Images from a scene share the same split.

## Results

All 1,000 production attempts passed the audit at revision `f2f70c8`.
The output is `floodcity-p:~/cv-task3-pilot/outputs/production-audit.txt`.
Checks covered receipt identities, media and trajectory hashes, seeded action
replay, exact gripper preservation, outcome alignment and paired initial-state
and RGB hashes. There were 200 distinct initial image hashes and 200 distinct
state hashes. Comparing these sets with pilot receipts yielded zero intersections.
Of 200 scenes, 154 had both successful and timed-out attempts.

| Split | Rollouts | Success | Timeout | Positive windows | Negative windows | Censored |
|---|---:|---:|---:|---:|---:|---:|
| Train | 700 | 473 | 227 | 1,776 | 11,592 | 908 |
| Validation | 150 | 101 | 49 | 378 | 2,473 | 196 |
| Test | 150 | 100 | 50 | 367 | 2,471 | 200 |
| Total | 1,000 | 674 | 326 | 2,521 | 16,536 | 1,304 |

| Noise σ | Success | Median completion among successes (s) | Range (s) |
|---:|---:|---:|---:|
| 0 | 134/200 | 11.225 | 10.05–23.20 |
| 0.02 | 277/400 | 11.40 | 9.90–25.85 |
| 0.05 | 263/400 | 11.40 | 10.00–26.00 |

All unsuccessful episodes reached the simulator cap. The near-identical
median completion times motivate retaining an elapsed-time baseline. Policy
seeds vary within scene, so paired contrasts include policy sampling variation.
Exact initial image hashes detect duplicates but cannot rule out visually
similar layouts. No richer simulator predicates were collected.
