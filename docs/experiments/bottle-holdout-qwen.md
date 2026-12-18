# PAPER-07 — Fresh bottle assessment with Qwen3.5

## Question and protocol

Can frozen pretrained Qwen3.5 models predict the first terminal event within
two seconds from the same causal RGB windows used by the supervised continuous
bottle assessment? The five video arms and the 4B latest-frame control reuse the
frozen [development evaluation](bottle-qwen.md). No model weights, prompt,
thresholds, sampling settings or scoring rules were selected on the fresh
cohort.

The assessment covers scenes 760–909 only. H1 enrolled 150 scenes and 750
trajectories under the existing recovery-aware detector and matched-window
definition. H3 receives the shared ordered roster of 7,201 windows with known
targets and exact future endpoints. Each video input contains RGB Agentview
frames t−15 through t, inclusive, at 20 Hz and 256 × 256 pixels. The still
control uses exactly frame t. The label, absolute time, scene and attempt
identifiers are excluded from the inference request. The three possible replies
are continue, fail and complete. Timeout and invalid responses remain in the
denominator as errors. The primary supervised contrast and fresh exclusions
are recorded by H2.

| Checkpoint | Frozen Hugging Face revision |
| --- | --- |
| Qwen/Qwen3.5-0.8B | `2fc06364715b967f1860aea9cf38778875588b17` |
| Qwen/Qwen3.5-2B | `15852e8c16360a2fea060d615a32b45270f8a8fc` |
| Qwen/Qwen3.5-4B | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Qwen/Qwen3.5-9B | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Qwen/Qwen3.5-27B | `81a287ca484a5e71148f5beb7f367bb5286d70f9` |

Use vLLM 0.17.1 with BF16, one GPU, eager execution, 2,048 maximum context
tokens, eight requests per batch, no prefix caching and a 4,096-token scheduler
budget. The frozen prompt is identified by SHA-256
`a3a70ea7fe5cfcb334e67d7767168b97c268439f99650608e7976ea6d147bd2b`.
Request constrained exact labels, temperature zero, seed 2026, eight maximum
generation tokens, and a 180-second timeout with zero transport retries.

The primary H3 measure is three-way window macro-F1, with per-class precision
and recall, coverage and runtime. H2 owns whole-scene paired bootstrap estimates
using 2,000 draws shared across arms at seed 2026.

## Frozen identities and development verification

The inference and GPU worker source is
`1ac6f53d7f1730924d7559c577a9ad2e51c9dab6`. The assessment adapter and auditor
source is `6130808a3a1481f3a2c2c13a59ecbac81ae9546b`. Inference source files
are unchanged between those revisions. The existing frozen runtime package
manifest SHA-256 is
`a72e23125ada084e0efcc06072ddd9f0b2b05618e978361727a42c5ca13278c6`.
The original pinned weight inventory SHA-256 is
`149017c93a590079b32c5dd4ad2aba00f512ab772f4b3359e97661af7b7547c8`.

The hardened adapter reproduced all 1,429 ordered development validation
windows and all 150 decoded RGB array hashes. Its development-only manifest
SHA-256 is
`94c2bf95a08a2885304a4f9d8a2122c964f1221887020caff18ea1e4bac5d034`.
The qualification receipt SHA-256 is
`1eebebe2f4fcdd897b0ff268419c1a8878e4e8afe1e35850ff681f46c8629ca0`.
It binds six original-arm device-specific proofs on FC0/2 and two backup
proofs on BS2 GPU1. Each of these eight smokes returned three valid exact
labels on the same three training clips, and the processor rendered 512 video
or 64 still visual tokens.

The assessment freeze, release and roster were exclusively bound to the
following byte identities.

| Artifact | SHA-256 |
| --- | --- |
| H3 base plan | `7f079614f23b6d7c20bd120de3667486a6f86bce867767833f3b1439b11ec797` |
| Integrated freeze | `4381011cc6e60986a0c0a50e1146c2e7749215b639509a205a8634daec35a25b` |
| Owner release | `3bf2322295ddf53fed815d34c221af93296ab4b776ca277c35928d7c501d4bf4` |
| H1 ordered matched roster | `a5ca7474aaeb2f8b2f3de3a638a31712533aa591faf701f4a58658c46bb91e8a` |
| H3 decoded assessment manifest | `45c0111f98d30f3b70608e1a68d753b47b1b3c51c30a79b46ccf5beff05df4a1` |

## Reproduction

The assessment artifact root on Millcreek is
`/millcreek/home/sunil/cv-bottle-holdout-qwen-20261217`. The development
runtime, model snapshots and training smoke clips live at
`/millcreek/home/sunil/cv-bottle-paper-qwen-20261215`. Prepare fresh output in
an authorized environment using the exact source and archived runtime. Reuse
the original assessment roster only after verifying the already issued
release receipt.

```bash
base=/millcreek/home/sunil/cv-bottle-holdout-paper07/outputs
stage=/millcreek/home/sunil/cv-bottle-paper-qwen-20261215
roster_sha=a5ca7474aaeb2f8b2f3de3a638a31712533aa591faf701f4a58658c46bb91e8a
"$stage/runtime/bin/python" scripts/bottle-qwen-assessment.py prepare assessment \
  "$base/assessment-v1/roster.json" "$roster_sha" "$new_media" \
  --freeze "$base/freeze.json" --release "$base/release.json"
```

Run the GPU worker with the exact runner checkout, a matching same-device smoke
receipt and a unique output directory. An idle GPU and explicit current
allocation are required. The original worker checks both host and project
exclusive GPU locks and resolves the CUDA logical device to the admitted UUID.

```bash
export BOTTLE_QWEN_ASSESSMENT_INPUTS="$new_media"
export BOTTLE_QWEN_ASSESSMENT_MANIFEST_SHA256="$(sha256sum "$new_media/assessment.json" | cut -d' ' -f1)"
export BOTTLE_QWEN_CUTOFF_UTC="$authorized_cutoff"
source=1ac6f53d7f1730924d7559c577a9ad2e51c9dab6
bash scripts/bottle-qwen-worker.sh assessment "$gpu" "$size" "$mode" \
  "$stage" "$source" "$new_output" "$matching_smoke"
```

The independent auditor verifies exact ordered row membership, the successful
worker receipt, checkpoint, prompt and runtime, reply status/token consistency
and identical video hashes and latest-frame RGB hashes across the completed arms.
The H2 scorer uses the same shared roster and its paired scene draws.

## Failures and limits

The initial FC2 9B training smoke passed, followed by three failed attempts to
initialize CUDA on 2B and 4B-image. FC0 fallback smokes passed all five intended
arms. Its 9B fallback smoke and five initial fresh starts subsequently failed
with the same CUDA driver initialization error before requests. These are
infrastructure failures, with zero response rows. The owner approved an
eight-minute cooldown and an identical 27B retry. That FC0 retry failed
before requests. The FC2 9B assessment completed, but its subsequent 27B
development qualification and eight-minute cooldown retry also failed before
requests. The driver failure cause was unresolved and no GPU reset was used.

BS2 GPU1 qualified the 2B-video and 4B-image backup on the original runtime,
then returned to H1 for extraction. Its three training-fixture responses
agreed exactly with both the archived A100 and FC0 proofs on predicted labels,
completion IDs, visual/prompt token counts and decoded media hashes. The
backup fixture-parity SHA-256 is
`debd4278efe6f9ab95c276030a8b466ea6b20f1e35575a1c9a31e874869c3d6c`.
The owner subsequently allocated that GPU for the two qualified arms after
H1's successful shard release at 04:19:31 UTC. The fresh backup arms use a
24 GiB RTX 4090 with BF16, compared with the original A100, and the three
development fixtures do not establish full cross-device decision parity.

## Results

Five of the six frozen candidate arms completed the entire released roster.
All five passed the independent cross-arm audit, including exact ordered
roster, original model/runtime provenance, response token checks and
matching decoded video/latest-frame hashes. Every arm returned 7,201 valid
responses with zero invalid and zero timeout responses. The 27B video arm
remains unavailable because FC0/FC2 CUDA driver initialization failures
prevented a qualified fresh run. There are zero assessment response rows
for this arm and no score is assigned.

All results below use the fixed 7,201 matched test windows across 750
attempts and 150 scenes. The 2,000 whole-scene bootstrap draws are shared
with the supervised analysis. Each Qwen entry is one fixed inference run.

| Arm | Host / GPU | Macro-F1 %, 95% interval | Continue / fail / complete predictions | Wall (s) | W&B |
| --- | --- | ---: | ---: | ---: | --- |
| 0.8B video | BS2 / 0 | 25.29 [24.41, 26.08] | 7,201 / 0 / 0 | 490.43 | [Run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/dqnksqwp) |
| 2B video | BS2 / 1 | 7.29 [6.39, 8.16] | 0 / 0 / 7,201 | 1205.73 | [Run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/6rjy1kna) |
| 4B video | BS2 / 0 | 27.27 [26.02, 28.51] | 7,106 / 0 / 95 | 722.88 | [Run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/9xctf6wl) |
| 9B video | FC / 2 | 39.53 [37.52, 41.26] | 6,558 / 0 / 643 | 792.37 | [Run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/859fss8a) |
| 27B video | — | — | — | — | Unavailable |
| 4B image | BS2 / 1 | 25.29 [24.41, 26.07] | 7,200 / 0 / 1 | 532.42 | [Run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/azgwcyji) |

| Arm | Continue P / R (%) | Fail P / R (%) | Complete P / R (%) | Median / p95 request latency (s) |
| --- | ---: | ---: | ---: | ---: |
| 0.8B video | 61.13 / 100.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.286 / 0.338 |
| 2B video | 0.00 / 0.00 | 0.00 / 0.00 | 12.28 / 100.00 | 0.337 / 0.404 |
| 4B video | 61.29 / 98.93 | 0.00 / 0.00 | 31.58 / 3.39 | 0.481 / 0.581 |
| 9B video | 64.18 / 95.62 | 0.00 / 0.00 | 49.61 / 36.09 | 0.589 / 0.620 |
| 4B image | 61.12 / 99.98 | 0.00 / 0.00 | 0.00 / 0.00 | 0.325 / 0.398 |

The 4B video-minus-image contrast is +1.98 pp [1.16, 2.85], and the 9B
video-minus-majority contrast is +14.24 pp [12.51, 15.75]. The 9B
video-minus-standard-current contrast is −38.89 pp [−41.56, −36.48].
All intervals consist of 2,000 defined draws. The video input appears to
improve the fixed 4B model's complete-class recall relative to the still
input, but both failed to predict any of the 1,915 true failure windows.
This limits the interpretation even for the highest-performing observed
Qwen size. The full six-size comparison cannot be completed from the
available results.

The successful inference runs total 3,743.83 seconds of summed per-run wall
time (62.40 minutes), excluding failed startups, qualification and media
preparation. The five runs had 36,005 valid requests in all. These were
local BF16 model calls with no paid inference. The BS2 runs used RTX 4090
devices rather than the original A100 hardware, with the same pinned runtime,
settings, model revisions and per-device smoke prerequisites. The timing
measurements are descriptive across different GPUs and scheduling conditions.

## Final audit and artifact inventory

The five-arm cross-audit `assessment-summary.json` is stored under
the H3 shared root and has SHA-256
`bddb68c7ceeeefa81ee4f64f89f31c8162a632735e91a92da5d7c86a0f02c0a4`.
It explicitly records `missing_arms=["27B-video"]`. The reporting-only
auditor source is `87ccb5153e5392138dfea4c0e726b839281a89de`, integrated
in reporting head `23e93c68e35ebb06eeb225943e55adfd0ccee96e`.
The frozen inference runner remains `1ac6f53d7f1730924d7559c577a9ad2e51c9dab6`.
The full per-arm confusion counts, class estimates and shared scene intervals
are in `qwen-paired-summary.json` under the H2 shared root, SHA-256
`8f4aa2a8b5307d424dd6b57153a570c6da3a9aacc3d4a1c2e2a3e9e2d3663590`.

| Arm | Result directory under H3 root | Response ledger SHA-256 |
| --- | --- | --- |
| 0.8B video | `bs2-gpu0-0.8B-video-assessment/result` | `8c7e76a38d47ea4e40b385b8279a1fbc1966695e5f21dc5bce23468a87f58ea1` |
| 2B video | `bs2-gpu1-2B-video-assessment/result` | `02ec8c86adb7e0123cd442fe130461866719dbd168729e686f14804e92f2b35c` |
| 4B video | `bs2-gpu0-4B-video-assessment/result` | `ccc1d87d37b7af083b0d90e4ad201df2ac14cfe0073ba107d6e9a71f9f8ba664` |
| 9B video | `gpu2-9B-video-assessment/result` | `8a858c9e994097de10bbebc7e3b14040308ad863a5bfa9c3da2a7eeed6620028` |
| 4B image | `bs2-gpu1-4B-image-assessment/result` | `35b7de4bb38ab0d38f755bd600d0253edfcf68d086b1b0b56d6134ca2c4626c9` |

Each result directory holds `responses.jsonl`, model/runtime provenance,
and the finished-response ledger. Every corresponding assessment
`worker.finish` records exit zero. The final 0.8B video assessment exited
at 04:55:09 UTC.

Operational authorization and evidence receipts are in the same H3 root:
`qualification-receipt.json` (SHA
`1eebebe2f4fcdd897b0ff268419c1a8878e4e8afe1e35850ff681f46c8629ca0`),
`h3-plan-fc2-recovery.json` (SHA
`bcf5912b701f86d25c71ffade2e501b2d4d237105511a0ab6b08e924f1223731`),
`h3-plan-bs2-assessment-approval.json` (SHA
`3cc01972d152fc044d07274cee4f26e112fd866703b7761e32c40c840836e6d0`),
and `h3-plan-bs2-gpu0-approval.json` (SHA
`c0df23ef2d3ed60969ccd72655a1f1d2c112cc031bed7444928f26f2e7db07e9`).
BS2 GPU0's 4B and 0.8B video device-specific smokes completed before their
assessment runs, each with 3 valid and zero invalid or timeout responses.
Their `result/finish.json` SHA-256 values are respectively
`43a1fcafcfeb4ee33dbf4a97c70c7942f013822981d7c4a86b15ddd5df0e58a2` and
`f6d43ac0cc88bcfd3297c078182c9cb6915a70293a5480a370c8bc52fbd77340`.

To reproduce the reporting-only audit and bootstrap from existing
results, use the reporting checkout and pinned runtime. This command
reads finished ledgers and performs no inference.

```bash
root=/millcreek/home/sunil
h3="$root/cv-bottle-holdout-qwen-20261217"
base="$root/cv-bottle-holdout-paper07/outputs"
cd "$root/cv-bottle-holdout-reporting-20261217"
python="$root/cv-bottle-paper-qwen-20261215/runtime/bin/python"
"$python" scripts/bottle-qwen-assessment.py audit "$h3/assessment-media" \
  45c0111f98d30f3b70608e1a68d753b47b1b3c51c30a79b46ccf5beff05df4a1 \
  1ac6f53d7f1730924d7559c577a9ad2e51c9dab6 "$new_audit" \
  "0.8B-video=$h3/bs2-gpu0-0.8B-video-assessment/result" \
  "2B-video=$h3/bs2-gpu1-2B-video-assessment/result" \
  "4B-video=$h3/bs2-gpu0-4B-video-assessment/result" \
  "9B-video=$h3/gpu2-9B-video-assessment/result" \
  "4B-image=$h3/bs2-gpu1-4B-image-assessment/result" --missing-arm 27B-video
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src"
export UV_PROJECT_ENVIRONMENT="$root/.local/share/cv_final_project/s5-lightning-cu128"
uv_bin="$root/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv_bin" run --project training --locked --no-sync python \
  scripts/report-bottle-holdout-qwen.py "$new_summary" \
  "$base/scoring-v1" "$base/assessment-v1" "$new_audit" \
  "0.8B-video=$h3/bs2-gpu0-0.8B-video-assessment/result/responses.jsonl" \
  "2B-video=$h3/bs2-gpu1-2B-video-assessment/result/responses.jsonl" \
  "4B-video=$h3/bs2-gpu0-4B-video-assessment/result/responses.jsonl" \
  "9B-video=$h3/gpu2-9B-video-assessment/result/responses.jsonl" \
  "4B-image=$h3/bs2-gpu1-4B-image-assessment/result/responses.jsonl"
```
