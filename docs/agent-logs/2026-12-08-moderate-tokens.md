# 2026-12-08 — Moderate tokens

The data agent implemented extraction and independent file re-reading. Training and model agents specified the qualification handoff and own downstream experiments. Tools included Git, SSH, tmux, uv, pytest and the pinned Transformers encoder. No human verification was claimed.

The initial GPU qualification confirmed float32 output [4,2048,1024] and a maximum pooled relative L2 discrepancy below 0.00001 on 32 clips after FP16 storage. The pinned implementation permutes video to channels-first, uses a 2×16×16 strided projection, then flattens time, row and column in that order. Qualification preceded five leased workers. The remaining authorized BS2 GPU was released for downstream engineering checks.

[PR #61](https://github.com/sunildkumar/cv_final_project/pull/61) · [Experiment](../experiments/moderate-tokens.md)

The agent initially expected CPU replay to match the cached CUDA output to 0.001 relative L2 per token. It failed on the first clip. Repeating at batch four instead of one reproduced the discrepancy. CPU and GPU runs used identical processed input bytes and float32 weights. The independent RTX 4090 replay passed at every position against the RTX 3090 cache. The exact source of CPU drift remains unresolved. Use GPU extraction for this campaign.

The qualification subset was published manually through the same atomic writer once all 50 individual audit confirmations were present, before the background verifier completed its scan. The verifier independently checked the same subset content. The report checkout consolidates publication in one auditor and adds explicit input scene identity checks. The actual extraction and verification revisions remain pinned in the report.

The final same-device replay matched every stored first-clip value after rounding. All 1,000 on-disk records passed re-reading and alignment checks. Local CPU tests passed 188 with 26 skipped, and a separate torch-enabled encoder run passed six with one optional test skipped. GitHub core, encoder and hub checks passed on the reporting code. The data agent also independently compared downstream raw-training examples with the previous horizon audit. Every observed and active key and label matched, including the auxiliary mask.
