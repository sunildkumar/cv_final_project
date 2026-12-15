# 2026-12-08 — Raw token diagnostics

## Work and tooling

The data agent owns token extraction. The training agent implements the
models and metrics. Codex owns leased GPU deployment, independent validation
checks and Matplotlib diagnostics. The [plan](../experiments/raw-diagnostics.md)
records the comparisons before fitting.

## Agent failures and corrections

No experiment has launched at the time of the initial plan.

## Human diagnosis and implementation

No human verification is recorded.

## Verification and evidence

Pending implementation and runs.

Before launch the orchestrator corrected two mistaken assumptions in the
first draft. The primary checkpoint criterion is first maximum validation
pre-onset AP. The effective batch is 64, with microbatch size eight and
gradient accumulation. No data were fit under the superseded draft.

[PR #63](https://github.com/sunildkumar/cv_final_project/pull/63) contains
the independent audit and plots. Three CPU tests passed. All three tiny
fits passed independent checks of clip support, labels, per-example BCE,
class/episode weighting, AP, checkpoint selection, shared initialization
and matched token-arm RNG histories. The tiny plot was inspected. The
throughput comparison did not support increasing microbatch size.

Before production launch Codex found that the staged pooled CLI argument
was a string while the loader required a Path. The training agent was
notified before deployment.

The training agent fixed the path conversion before the production pin
a196afe. Independent checksum scans on both hosts verified the same 812
eligible files. The initial launch gate stopped both BS2 arms at 92.03%
page residency against the preferred 95%. After the training lead accepted
that level, Codex preserved the gate logs, started one selective warm pass
and launched both jobs. The pooled job passed its own gate. The three
focused CPU diagnostics tests passed after adding optimizer plots.

All three production fits completed. Codex independently reconstructed
validation support and metrics, checked stop and checkpoint selection,
verified checkpoint hashes on the server and inspected the pre-onset
figure. The report records the overfitting and uncertainty. No test
selection seal or test scoring was requested for this stage.

Codex rendered and inspected both presentation figures. The timeline
uses a deliberately selected timely validation example. The renderer
verified the video hash against the annotation before extracting frames.

The first timeline used the observed-window calibration. Recalibration on all active successful rollouts changed the threshold from .9841 to .9965, preserving the same first alarm and lead for this episode.
