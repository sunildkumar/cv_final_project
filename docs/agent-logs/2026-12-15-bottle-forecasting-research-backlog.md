# 2026-12-15 — Bottle forecasting; Research backlog

PR: [#80](https://github.com/sunildkumar/cv_final_project/pull/80)

## Work and tooling

Codex used the research GPU orchestration planning guidance, Git and shell
checks to organize the [research backlog](../bottle-forecasting-backlog.md)
and link it from the README.

## Agent failures and corrections

Earlier experiments used release-relative classifiers. This plan specifies a
shared classifier across observation times and aligns the two forecast horizons.
The SSH fetch failed, so Codex fetched main over authenticated HTTPS.

## Human diagnosis and implementation

Sunil identified the timing mismatch and the exclusion of missed grasps from
classification. He requested the grouped plan. Manual video review is pending.

## Verification and evidence

Compared the ordered task IDs extracted with awk against all 63 expected IDs
using diff. They matched. Checked the README link and its target on disk.
No code tests or model runs were performed for this documentation change.

## Remaining limitations

Missed-grasp thresholds, later recovery rates and future clip coverage still
need verification. The backlog records proposals only.
