# 2026-11-24 — Synthetic video; Export

PR: [#12](https://github.com/sunildkumar/cv_final_project/pull/12).

## Work and tooling

`pilot_tickets` implemented deterministic paired video export with PyAV, plus the
opt-in 5,000/2,500/2,500 acceleration config. `architecture_tickets` independently
reviewed the exporter. The lead coordinated reviews, ran combined CPU checks,
and prepared the stack.

## Agent failures and corrections

The review reproduced Git provenance from the caller's unrelated checkout and
a paired CLI default that inherited legacy splits. The implementer anchored
provenance to the source checkout and required an explicit paired config. A
tiny test canvas initially failed the intended travel bound and was enlarged.

## Human diagnosis and implementation

Sunil selected the pilot counts and requested paired observed and future video.
Aditya owns project data. No human implementation or review is recorded here.

## Verification and evidence

- 42 focused exporter and legacy generator CPU tests passed.
- The lead verified a three-split FFV1 export through cache and loader with a
  fake encoder. The combined core suite passed 94 tests with 3 optional skips.

## Remaining limitations

The full 10,000-trajectory export has not run. No encoder weights or GPUs were
used in these checks.
