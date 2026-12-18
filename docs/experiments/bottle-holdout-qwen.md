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
and identical video hashes and latest-frame RGB hashes across all six arms.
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

Assessment inference in progress. The completed 9B-video arm independently
passed its provenance and full-cohort ledger audit.

| Arm | Matched windows | Valid / invalid / timeout | Macro-F1 (%) | Continue P / R (%) | Fail P / R (%) | Complete P / R (%) | Wall (s) | W&B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 9B video | 7,201 | 7,201 / 0 / 0 | 39.53 | 64.18 / 95.62 | 0.00 / 0.00 | 49.61 / 36.09 | 792.37 | [Run](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/859fss8a) |

The 9B-video ledger SHA-256 is
`8a858c9e994097de10bbebc7e3b14040308ad863a5bfa9c3da2a7eeed6620028`, with
independent audit SHA-256
`3d49ef48346a4793f8a5d0cb23751695c1fe9221834422cf25f79437e54e500d`. It
reported 6,558 continue and 643 complete calls, with zero fail calls.

