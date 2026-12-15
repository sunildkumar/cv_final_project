# 2026-12-09 — Goal 2; Bottle collection

PR: [#72](https://github.com/sunildkumar/cv_final_project/pull/72)

## Work and tooling

Codex implemented grouped pose proposals, paired LIBERO π0 rollouts, continuous
post-release capture, audited video manifests and simulation-derived labels.
The project owner approved the collection protocol and free cluster scope.

## Agent failures and corrections

The first non-interactive BS1 attempt failed before launch with
`uv: command not found`. The agent preserved that log and relaunched using
the already installed `$HOME/.local/bin/uv` executable. The laptop then
rebooted. Recovery verified live tmux workers and matched admitted process
records before reading artifacts. No duplicate workers were launched.
The cross-family repeated smoke scene exposed a different outcome on one
attempt, and the report records the difference explicitly.

The first GitHub push over SSH was denied because that credential route did not authenticate.
The authenticated local GitHub CLI HTTPS helper pushed the branch without copying credentials to
the cluster. No changes to the frozen rollout source or runtime were made after dispatch.

## Human diagnosis and implementation

The project owner accepted the cross-device outcome discrepancy as a documented
qualification limitation and directed the agent to keep paired scenes intact
and balance physical GPUs across forecast splits. No manual source changes are
recorded.

## Verification and evidence

The [experiment report](../experiments/goal2-bottle-collection.md) records the
predeclared protocol, commands, completed qualification, and its limits.
The recovery agent ran the full CPU suite (216 passed, 27 skipped), then verified
15 RTX 3090 and five RTX 4090 smoke episodes with both the production manifest
audit and the separate raw-telemetry reconstruction. The forecasting agent
independently checked the BS1 smoke receipts, geometry and intra-frame video,
tested prefix-only remuxes, and reproduced the balanced group assignment before
production dispatch.

The five production workers finished all 1,000 attempts without retry. The agent verified
physical GPU release, raw and derived audit results, exact split/device assignment and the sealed
manifest digest. A CPU-only tmux finalizer ran the three audits after the five completed worker
receipts. The supplementary checker also passed a 1,000-row synthetic fixture before use.
The core, encoder, and hub Python 3.12 jobs passed in the
[GitHub CPU matrix](https://github.com/sunildkumar/cv_final_project/actions/runs/48366722463)
on the pre-report code revision. These checks are not evidence of human code
review or forecasting quality.

## Remaining limitations

The data covers the simulator neighborhood of one native Goal 2 anchor. Endpoints
use contact samples at 20 Hz and simulator state.
