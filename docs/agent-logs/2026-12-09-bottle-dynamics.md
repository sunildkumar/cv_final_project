# 2026-12-09 — Bottle dynamics

## Work and tooling

Codex coordinates two Sol agents. One prepares causal V-JEPA 2 pairs and the other trains and evaluates the predictors. The comparison builds on the grouped bottle oracle study in #73.

## Human diagnosis and implementation

Sunil identified that pooled ground-truth features already support classification and approved predicting that representation from either pooled features or the full current token sequence. No human code review recorded yet.

## Agent failures and corrections

The initial SSH push failed. HTTPS with the GitHub credential helper succeeded. A third Sol agent independently reviewed the experiment. Its first refit comparison used an overly strict numerical tolerance. The maximum BCE discrepancy was 5.31e-10. With relative tolerance 1e-7, all four primary selections still had to agree exactly and did.

## Verification

[PR #74](https://github.com/sunildkumar/cv_final_project/pull/74) builds on the [cache audit](../experiments/bottle-dynamics-cache.md) and [experiment report](../experiments/bottle-dynamics.md). The reviewer checked split membership, causal alignment, candidate selection, train-only scaling, model replay and thresholds. The parent authorized held-out encoding only after review of the frozen selections. Independent reconstruction matched 35 metric rows, 30 paired comparisons and 2,000 scene bootstrap draws. Audit receipts are under the fit run's independent-audit directory. All six GPU slots were released.

The earlier oracle results informed this design. Treat reused test estimates as exploratory. Neither predicted-feature gain excludes zero at the primary lead. The Transformer also receives richer current inputs, so its point estimate cannot isolate the effect of forecasting supervision.
