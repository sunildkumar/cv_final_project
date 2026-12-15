# 2026-12-08 — Horizon sensitivity

The audit agent independently reconstructed eligibility, targets, elapsed-time scores and first-alert metrics. Training and model agents own fitting and the primary analysis. Tools used include Git, Python, SSH and pytest. No matching human review exports were found at the top level of Downloads. No review corrections were used.

All 2,000 trajectory timestamp arrays exactly matched frame index divided by 20. Independent key and label maps agreed with monitor_targets at c92cee4 on every split and horizon. Thirteen streaming tests and two audit fixture tests passed. Review identified a float32 serialization risk for clock thresholds in active replay. The trainer changed export precision and this audit restores float32 explicitly. This is a code-level verification of causal heads, not a guarantee against every predictive shortcut in encoded video.

The first independent 3.2 s audit rejected a strict equality assumption. Five original DINO validation scores differed on CPU replay by at most 7.46e−9. The audit now records maximum score drift, pooled AP drift and changed threshold crossings. It keeps original scores on all overlapping observations and adds replay scores only for newly eligible active windows. Both 3.2 s cohorts then passed.

[PR #58](https://github.com/sunildkumar/cv_final_project/pull/58) · [Report](../experiments/horizon-sensitivity.md)

The complete independent audit verified 112 selections and both evaluation supports. No crossing changed under replay or static canonicalization. The agent inspected all three rendered figures. Packet ordering checks found potential codec lookahead, documented separately from the causal model checks. No retraining or human label verification was performed.
