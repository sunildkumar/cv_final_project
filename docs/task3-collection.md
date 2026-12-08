# Task 3 paired collection

Use the pinned Linux setup in [LIBERO collection](libero-collection.md).
Run `uv sync --project server --locked` in the clean checkout.
The worker requires one free GPU UUID, acquires its existing project lease,
and accepts any disjoint list of scene indices. On machines sharing a home
directory, use the same absolute output root. Run each command inside tmux.

```sh
scripts/task3-worker.sh "$GPU_UUID" --output outputs/pilot --pilot \
  --low-noise 0.02 --moderate-noise 0.05 --scenes 0 4 8
```

For four workers assign the other lists `1 5 9`, `2 6`, and `3 7`. Repeating
the command checks completed artifact hashes and resumes missing attempts.
Changing either sigma requires a new output root. Pilot scene seeds are disjoint
from production. Review success rates, timing, and videos before selecting
production noise settings. For production omit `--pilot`, use a fresh root,
and distribute scene indices 0 through 199. Split by scene (0–139 train,
140–169 validation, 170–199 test). Keep pilot episodes out of those splits.

Each scene uses LIBERO's native BDDL reset sampler and the standard settling
steps. The collector saves the resulting MuJoCo state in `initial_state.npy`
and model body poses in `snapshot.npz`, then requires identical replay on each attempt. Check for distinct scene hashes
across the complete collection. Five independent policy seeds produce one
clean, two low-noise, and two moderate-noise attempts. Noise acts on the first
six normalized action components each step before clipping. Keep every outcome.
Different policy seeds mean paired differences include policy sampling variation.

Each `scene-NNNN/attempt-I` contains a receipt, MP4 and transition NPZ.
The receipt records policy seed as `seed`, separate scene and noise seeds,
asset and policy revisions, outcome, and first success frame. Frame zero is
the settled reset. The 520-step cap is 26 seconds at 20 Hz. Timeouts give
no timestamp for irreversible failure. No additional task predicates are logged.

Audit the completed pilot using `uv run --locked python scripts/audit-task3.py outputs/pilot --count 10`. Use 200 for production.
