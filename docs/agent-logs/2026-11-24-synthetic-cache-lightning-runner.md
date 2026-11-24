# 2026-11-24 — Synthetic cache; Lightning runner

PR [#17](https://github.com/sunildkumar/cv_final_project/pull/17)

## Work and tooling

Three Codex agents implemented the V-JEPA cache benchmark and full-cache path,
the Lightning runner, and the analytic baselines and training environment.
The coordinating agent reviewed integration, ran the combined CPU checks,
and started the deterministic paired-video export from merged main on floodcity.
After Sunil authorized S5c, three agents prepared and checked the comparison
launcher, artifact auditor, and gated server continuation.

## Agent failures and corrections

Placing Lightning and W&B in the root dependency project would have changed the
qualified encoder dependency lock. The agents moved both packages into a
separate locked project under `training/` to preserve the existing projects.
Integration review also caught that epoch auxiliary loss weighted batches by
XY examples. The runner now pools over valid future targets, with fixtures
covering uneven masks and entirely masked epochs.

## Human diagnosis and implementation

Sunil set the split sizes and chose Lightning and split-level experiment
tracking. No human code review or manual verification has been recorded.

## Verification and evidence

- Root CPU suite passed with 106 tests and 10 skips.
- Encoder CPU suite passed with 210 tests and one skip.
- The training environment suite passed 61 tests and exercised all four architecture implementations,
  the analytic baselines, and the Lightning runner. A CPU fixture wrote a named
  offline W&B run. Another fixture checked checkpoint selection and test isolation.
- The shell launcher parsed with `bash -n`. The root, training and encoder uv
  locks validated.
- CPU export was started at commit `27c099b41b6bb51166df0143f8ba5f86c338533a`
  with `configs/motion-acceleration-pilot.json` and CUDA hidden. The output is
  `~/cv_final_project/outputs/s5-acceleration.dzDskd` on floodcity. Verified
  the complete 10,000-example inventory before benchmarking.
- The [S5a throughput report](../experiments/s5a-cache-throughput.md) records
  53.30 seconds for 24 benchmark trajectories and the separate full launch.
- The Linux cu128 training environment passed the same 61 tests with CUDA
  hidden. The [CUDA smoke test](../experiments/s5b-lightning-cuda-smoke.md)
  then exercised a one-step Lightning fit and separate test on physical GPU 0.
  Both stages wrote offline W&B records.

- The four-model fit, checkpoint binding, test evaluations, baselines and
  report auditor ran on the existing three-example CPU fixture on floodcity.
  Source and cached features came from the earlier V-JEPA qualification.
- With the report auditor included, the local root CPU suite passed 110 tests
  with 10 skips and the encoder suite passed 214 tests with one skip.
- Mock checks exercised launch ordering, failure preservation, lease refusal,
  plan hash rejection, and test payload isolation through the cache handoff.

- Two CPU playback tests verified 137 frames at 9 fps, target-only prediction
  markers, and rejection of reordered predictions.
- The full cache and the separately pinned S5c continuation are running on
  floodcity. The cache is under
  `~/cv_final_project/outputs/s5a-vjepa-full.ZQix2s`. The S5c continuation at
  `~/cv_final_project/outputs/s5c-campaign.dFix6p/campaign` uses revision
  `acaff90e5d73f0f9fc0fb29034bf120b6d201275`. It was observed in the
  `wait-cache` stage with no fit outputs.

## Remaining limitations

Full-dataset model quality is pending. The floodcity W&B credential authenticated
without membership in the project team. The comparison continuation records
metrics to offline W&B bundles and local CSV.
