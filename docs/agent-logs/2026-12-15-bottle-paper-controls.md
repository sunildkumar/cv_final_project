# 2026-12-15 — Bottle paper controls

PR: [#92](https://github.com/sunildkumar/cv_final_project/pull/92)

## Work and tooling

Codex planned PAPER-05a and PAPER-05 under the GPU orchestration skill,
with owner authorization for the two BS2 GPUs and the December 16 cutoff.

## Agent failures and corrections

The first written budget stated 129 updates per epoch. The remainder batch has
19 windows, so the correct count is 130. Corrected the protocol before fitting.

The configurable paired summary retained a reference to the removed
`METHODS` constant. The initial BS2 CPU suite logged 6 summary failures,
687 passes and 6 skips. The focused check reproduced the same six failures.
Replaced the stale name and added a test for two custom methods without the
default forecast directory. The original test log remains `pytest.log` in
the run root. The retry exposed a separate CLI wiring omission: the parsed
namespace did not register `--contrast`. Registered the option and reran
the default and custom contrast checks. Fit and extraction workers did not
call the analysis script.

## Human diagnosis and implementation

The project owner set the experimental and GPU scope. No human code review or
manual implementation is recorded at protocol freeze.

## Verification and evidence

The [latest-frame](../experiments/bottle-paper-controls.md) and
[matched-budget](../experiments/bottle-paper-budget.md) reports record the
predeclared protocols. BS2 reported boot ID
`6111700c-bb68-42ef-beca-9e1d14a7010d`, two RTX 4090s with 2 MiB memory each
and no listed compute clients or live user tmux server at 03:34 UTC December
16. Both eight-endpoint latest-frame smoke probes passed with the same
1,617,278,464-byte peak allocation and bitwise replay of archived original
pooling. Both smoke workers exited 0 and released their locks. Two extraction
shards started at 03:39 UTC after individual re-admission. Both exited 0
by 04:11 UTC. The sorted union of the position arrays exactly matched all
34,472 source rows, and the label and cohort digests matched. The one-batch
matched-budget direct and forecast smoke jobs each passed the frozen
backbone and selected checkpoint replay checks. Both exited zero, after
which the GPUs were re-admitted for the fixed three-seed budget runs.

The corrected server CPU suite at `b4fba74` passed 694 tests with six skips
and 78 warnings. CUDA was hidden and pytest ran in the locked training
environment. Preserve `pytest-final.log` with both earlier logs in the run
root. The six CPU real-clip fits completed. All three MLP runs reproduced
archived selected decisions exactly. Two spatial runs selected different
epochs and predictions, despite a near-exact first-epoch loss replay.
The report records the observed agreement and compares only the new matched
BS2 fits for PAPER-05a.

All 18 production fits completed under the same pinned fit revision
`37829de`. Codex audited the matching data, budget, seeds, parameter counts,
normalizers and prediction archives, plus checkpoint replay for both
budget conditions. See `audit-latest.json`, `audit-budget.json`, and
`audit-normalization.log` in the BS2 results directory. At 04:20 UTC on
December 16, both RTX 4090s reported 2 MiB memory, 0% utilization, no compute
clients, no active project locks, and no user tmux server.

## Remaining limitations

Fresh held-out evaluation is outside this work. PAPER-05a's matched cohort
omits 20 endpoints available to the at-risk streaming replay. Spatial CPU
replay divergence in two seeds was observed across hosts and its numerical
cause was not isolated. The stage-one budget match controls samples and
updates, with the temporary classifier changing parameter count and target
access differing across objectives.
