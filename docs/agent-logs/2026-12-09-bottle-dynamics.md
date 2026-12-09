# 2026-12-09 — Bottle dynamics

## Work and tooling

Codex coordinates two Sol agents. One prepares causal V-JEPA 2 pairs and the other trains and evaluates the predictors. The comparison builds on the grouped bottle oracle study in #73.

## Human diagnosis and implementation

Sunil identified that pooled ground-truth features already support classification and approved predicting that representation from either pooled features or the full current token sequence. No human code review recorded yet.

## Agent failures and corrections

No failures recorded at dispatch.

## Verification

Pending development checks and model selection. The previous oracle results were visible when designing this study, so the reused test comparison is exploratory.
