# Can the auxiliary head predict the actual future clip?

## Protocol fixed before scoring

Use only original moderate validation episodes retained under the frozen label eligibility rule. Evaluate the single seed 2026, 64-frame horizon, λ=1 and λ=100 auxiliary checkpoints after their existing classification selection files appear. Verify checkpoint and configuration hashes. No tuning, retraining, new checkpoint selection, or held-out scoring. One pass per model. Compare copying the current 2,048 × 1,024 token tensor against the residual prediction. Include every complete target at index i+4, even when the rollout has ended exactly at that clip boundary. Do not extrapolate terminal state into missing embeddings.

Report mean elementwise squared error, fractional reduction versus copying, and mean cosine across matching tokens. Within each scene and clip index, retrieve the correct future among all eligible attempts with complete targets using mean matching-token cosine. Exclude groups of size one only from retrieval. Weight queries equally, report group sizes, chance mean 1/K, fraction of queries tied for best score within absolute 1e−6 and fractional top-one credit shared across tied winners. Retrieval compares attempts within the same layout and time. It can exploit visual continuity or persistent attempt differences.

As a spatial diagnostic, align corresponding 2-frame × 16 × 16 RGB blocks between input and target. Split by mean absolute channel difference above 10 on the 0–255 scale. Report token-weighted errors and cosine in both strata. This retrospective difference is a proxy for visible change, including lighting, occlusion and compression. It is never supplied to the predictor. Contextualized tokens may encode information outside their local patch.
