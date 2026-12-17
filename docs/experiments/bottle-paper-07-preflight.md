# PAPER-07 development-only prerequisite audit

The preflight checks whether published development artifacts can support a
later freeze. It leaves the gate closed. The [candidate checklist](bottle-paper-07-candidate.md)
records the proposed comparisons, estimators and release dependencies. This
audit did not plan or execute a holdout command. Both sealed partitions
remain outside the verifier.

## Method

Use the continuous v1 development event inventory, pooled index and pilot
label archive from the [continuous cache](bottle-continuous-cache.md).
Hash the small metadata artifacts before reading them. Rebuild labels and
compare every archived array. Join every fitted validation archive by its
ordered pilot row, scene and target, and verify next-40-frame offsets.
The verifier reads only named files on Millcreek, rejects symlinked paths
and path escape, and bounds individual file size. The Qwen RGB paths and
other paths embedded in manifests are never followed. Feature payload
digests in the machine report are carried through from the existing index.
The verifier does not reread those payloads or decode RGB.

Pin file digests of the selected baseline checkpoints, check stored epochs
and any stored seed, and recompute validation macro-F1 from saved decisions
or probabilities. The spatial runs were selected in the earlier
[matched replication](bottle-matched-transformers.md), so these are archive
checks on reused validation. The forecast head and spatial predictor do
not store their seeds. Their seed provenance comes from the pinned
per-run configuration and directory, alongside their distinct file digests.
This audit reads their weights on CPU to verify metadata and hash identity.
It does not evaluate them on raw model inputs. The standard pair and oracle
use the published fit-audit artifacts also used in PAPER-02/04.

## Development scope and remaining gaps

The candidate primary comparison is archived matched spatial forecast
minus archived spatial direct across three seeds. Standard MLP future
forecasts serve a different architecture in the optional streaming
comparison. Their warning thresholds cannot be transferred to the
spatial pair. The archived spatial direct checkpoint has no training
normalizer tensors. The forecast pair head stores its global pair
normalization, while the separate predictor checkpoint does not store
the 4×4 normalization. The separate [cached-feature replay](#cached-feature-normalization-and-scoring-parity)
restored the original shared train-only tensors and verified all six
selected checkpoints on every matched development validation window.
The fresh enrollment and its role-aware end-to-end score remain outside
this preparation ticket.

| Dependency | Observed development evidence | Remaining freeze requirement |
| --- | --- | --- |
| [#92 supervised controls](https://github.com/sunildkumar/cv_final_project/pull/92) | Both repeated-frame shards and 18 fits completed. Final receipt binds all ordered validation arrays, configs, selected checkpoints and normalizers. | Owner acceptance of controls. PAPER-05a needs separate repeated-frame encoding and remains matched-window only. |
| [#93 Qwen](https://github.com/sunildkumar/cv_final_project/pull/93) | All six completed arm ledgers match their checkpoint, source, prompt, cohort, and completion receipts. | Owner acceptance of the proposed all-five video plus 4B still slate and execution placement. |
| [#94 warning and diagnostics](https://github.com/sunildkumar/cv_final_project/pull/94) | CPU replay on 1,449 causal endpoints, including 20 with unknown labels and missing future. Standard fitted seed archives and the clock matched. | Owner accepts the warning plan and budget or omits it. Two onset reviews and adjudication remain outstanding. The optional warning path uses logged confirmation until a reviewed timing alternative is explicitly fixed. |

Historical deadline or execution status is not a release decision. The owner must
approve the exact freeze after final comparison selection, development
end-to-end checks and pinned toolchain review. An explicit fresh-cohort
release must follow it. No tuning, threshold changes or swapping methods
can follow assessment inspection under the one-time protocol.

## Verified findings

The corrected run exited 0 on BS2 CPU at
`5d1cf8d909aac47f564bee771ddd928b07dec30c`. It hashed 74 named files
(56,824,845 bytes) and reproduced all 33,043 matched train windows and
1,429 matched validation windows. Class counts in continue/fail/complete
order were 19,985/8,766/4,292 train and 849/352/228 validation. The
validation cohort was 150 attempts from 30 scenes. Causal risk time was
1,449 endpoints. The 20 excess endpoints all have both unknown labels
and missing exact future. Recomputed clock probabilities and decisions
matched the saved PAPER-02 values, including thresholds .75 current, .77
forecast and the silent clock sentinel 2.0.

| Archived comparator, seeds 2026/2027/2028 | Selected epochs, seed order | Recomputed validation macro-F1, % |
| --- | --- | --- |
| Matched spatial direct | Head 13/5/18 | 80.96/81.53/81.68 |
| Matched spatial forecast | Predictor 13/10/11, head 7/6/13 | 82.09/80.47/80.45 |
| Fit-audit current only | Head 19/19/19 | 78.66/79.14/78.94 |
| Fit-audit standard MLP forecast | Predictor 15/15/15, head 19/19/19 | 77.80/79.74/80.93 |
| Fit-audit actual-future teacher | Head 20/20/20 | 93.24/94.36/93.70 |

All rows use the same 1,429-window development validation cohort. The
scores here are archive parity checks. The raw evidence also pins all six
#92 real-clip membership archives (code `37829dea3df0ca8fb44b5bfe0968a366bc40637f`).
The #93 input manifest binds all 1,429 ordered development scene, attempt,
endpoint, label, and video-hash records, without opening RGB.

The archive source snapshots were matched spatial
`715ab463a41e5648d3a9053159e1030f4454740c`, fit audit
`c985a2fdf16d04d9517d74b2c2ad97a330626d1c`, and PAPER-02 numerical
source `13e020b3204748589eafa0bd636516a487bf95ad`. Dependency PR
heads inspected for status were #92 `6fe1f9083d53d7990d75be75e6af4bf28ee82dfc`,
#93 `ed838052b5150bd60444fe44c5135cecbfff84de`, and #94
`d1a800547a1c4cff8159372bffd18e5b49a59799`. These status receipts do
not freeze the eventual optional model results.

## Exact reproduction and raw evidence

Use the BS2 checkout at verifier source above and choose a fresh
destination path. The command uses PyTorch 2.11.0+cu128 on CPU and NumPy
2.5.5. The training lock SHA-256 is
`e551df019d89cb3c744a7c8fd061d56020af8f01283a7b6a5fe4c251652b3664`.

```bash
root=/millcreek/home/sunil
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src"
export UV_PROJECT_ENVIRONMENT="$root/.local/share/cv_final_project/s5-lightning-cu128"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
uv_bin="$root/.local/share/cv_final_project/qualification-tools/tools/uv/bin/uv"
"$uv_bin" run --project training --locked --no-sync python -m pytest -q tests/test_bottle_paper_preflight.py
"$uv_bin" run --project training --locked --no-sync python -m cv_final_project.bottle_paper_preflight "$OUT"
```

The initial artifact audit rejected a valid standard checkpoint normalizer
because the archive contains nullable grid metadata in addition to the
global mean and scale. The corrected audit uses the required tensors and
still hashes the entire file. The targeted tests check digest mismatch,
path escape, symlink rejection, ordered-key mismatch and invalid
probabilities. The output status stays `development_evidence_verified_release_withheld`.

The server-only machine-readable result is
`bumbershoot2:/millcreek/home/sunil/cv-bottle-paper-freeze.Tpz9tb/outputs/preflight-corrected.json`
with raw SHA-256
`f96eaa89f1dc6b59d4384efef9909c456b7c82367bf2d3415d67dc32c2bcdc20`.
It names every verified input path relative to
`/millcreek/home/sunil` and records the corresponding raw digest.

## Cached-feature normalization and scoring parity

The follow-up on BS2 CPU at
`aeab9f2a7fa11d1b0b2618ff0675697d674cd22a` used the original
`_normalization` and `_standardize` arithmetic from the matched spatial
fit, including batches of 256, FP64 moment accumulation and FP32 output.
It verified the full two development pooled-payload SHA-256 digests
(`07e33fe2e65e4f08f660b6c731aa301c955e875bb44887f4caadefc398848793`
global and
`fe6288e8574747b72ca28327b104ffab035c3fca4980c36531bc064903d14d72`
4×4), then restored the stats from the current embeddings of 33,043
matched training windows. Every saved spatial forecast head's global
mean and scale were bitwise identical to the reconstructed global tensors.

The matched direct classifier and matched forecast pipeline reproduced
all 8,574 decisions across 1,429 validation windows, two arms and
three seeds. Each validation macro-F1 equals the table above. Weighted
cross-entropy matched within the prespecified numerical verification
tolerances (`rtol=1e-5`, `atol=1e-6`). Forecast embedding MSE in
standardized feature units was 0.43048134, 0.42401850, 0.42803818 in seed
order, matching the archive within the same tolerances. Maximum component
differences from saved forecast embeddings were 2.15e−6, 1.91e−6 and
1.91e−6 standardized feature units. These small numerical differences
left every archived decision intact. The run consumed no future feature
as a causal model input. Actual future was used only to verify the
reconstruction metric.

Use the locked environment above with this follow-up source. Set
`OUTDIR` to a fresh absolute directory on the development checkout.

```bash
"$uv_bin" run --project training --locked --no-sync python -m cv_final_project.bottle_paper_spatial_replay "$OUTDIR"
```

The verifier requires the exact previously generated preflight receipt
at the named Millcreek path. It reads no video and has no assessment
dataset parameter. The follow-up output root is
`bumbershoot2:/millcreek/home/sunil/cv-bottle-paper-freeze.Tpz9tb/outputs/spatial-restore/`.

| Output | SHA-256 |
| --- | --- |
| `train-normalizers.npz` | `d95efeb748e2159891811bfe0b4cd3e8baa4754a830f88c3cb87a7d22048de74` |
| `validation-replay.npz` | `3f1ec2d002386d8cab99db095e264dd197e24f51a3b9ac9d46644796439b7ae4` |
| `results.json` | `8640709cf35c66eaebd792d52cb091bbef855f2aaa322224e24b00012add3b4b` |

The byte digests refer to the completed server files for a later freeze to
bind. The first one contains both normalizer pairs and ordered training
current-feature row indices. It should travel with the original selected
checkpoints. This evidence qualifies the candidate's exact cached-feature
scoring on development. It does not grant fresh access.

## Bounded raw development trace

The BS2 CPU trace at `6059ee2eca4cdcee68b18135a53c3504df6838c7` linked
two completed GPU smoke receipts from the PAPER-05a producer at
`e86b8f30075cb33ab2775f38472133f55d43794a`. Both archived runs used the
same eight development windows on separate RTX 4090s, at inclusive endpoints
15, 25, 35, and 45 in train scene 1 attempt 0 and validation scene 0
attempt 0. Thus the proof has eight unique clips, with two prior
hardware executions. Both receipts assert exact equality between
freshly encoded original-clip 4×4 pools and the released cached rows.
The new trace binds the producer revision, actual clean-exit receipts,
ordered matched row digest, source video receipt, and both fixture runs.

On CPU, the unchanged production decoder rechecked the two approved
video byte hashes, stream cadence, native geometry, and full count.
It materialized 16 frames per approved clip and matched all eight
endpoint RGB hashes to both archived GPU runs. The trace also records
the eight full-clip RGB hashes. The v1 pooled global row is the
literal FP32 mean of its 16 spatial cells. Recomputing that mean was
bitwise equal for all eight rows. This completes the join between
archived extraction and both current inputs needed by the spatial model.
The revised trace rehashes both complete pooled NPYs against the pinned
metadata before it copies samples from the same open files. It rejects a
change in file metadata during verification and sampling. It also matches
both sampled feature hashes against the first CPU trace. The archived GPU
receipts provide bitwise 4×4 parity and bind the pooled artifact as a whole.
They contain endpoint RGB hashes and no independent per-row feature
digests. The whole-file check binds the current samples to those receipts.

Using the restored training normalizers and selected model hashes, the
CPU scorer replayed the four validation rows for both spatial arms across
all three seeds. All 24 decisions matched the full-cohort CPU replay.
The maximum absolute probability difference was 4.17 × 10⁻⁷. This trace
qualifies the bounded causal development chain using archived GPU work.
It does not rerun the encoder or qualify a different hardware profile.
The full-cohort earlier checks cover exact-future coverage and terminal
boundaries. No fresh or old test input was opened.

Run on the same locked BS2 CPU environment from the trace revision,
with `TRACE_OUT` set to a new path:

```bash
"$uv_bin" run --project training --locked --no-sync python -m pytest -q \
  tests/test_bottle_paper_intake.py tests/test_bottle_paper_preflight.py \
  tests/test_bottle_phase_diagnostics.py tests/test_bottle_stream_labels.py
"$uv_bin" run --project training --locked --no-sync python -m cv_final_project.bottle_paper_raw_trace "$TRACE_OUT"
```

Trace evidence is
`bumbershoot2:/millcreek/home/sunil/cv-bottle-paper-freeze.Tpz9tb/outputs/raw-development-trace-reverified.json`
with SHA-256
`e96c6f8d3c884712dfbdc41b07129563a951d5a509d4300dcce70b8e3ab2d879`.
The [machine-readable candidate](bottle-paper-07-candidate.json) binds
these receipts, current model identities and pending release gates.
Its canonical identity is SHA-256 over sorted, compact UTF-8 JSON
serialization with ASCII escaping and no nonfinite values. Keep that
identity distinct from its raw file-byte digest. To validate and reproduce
both digests from the PR checkout:

```bash
"$uv_bin" run --project training --locked --no-sync python -c '
import hashlib, json
from pathlib import Path
from cv_final_project.bottle_paper_intake import canonical_sha256, check_candidate
data = Path("docs/experiments/bottle-paper-07-candidate.json").read_bytes()
candidate = json.loads(data)
check_candidate(candidate)
print("raw_sha256", hashlib.sha256(data).hexdigest())
print("canonical_sha256", canonical_sha256(candidate))'
```

The intake is metadata-only. It rejects fresh, old test, unknown, or mixed
roles, and rejects an enabled release state before artifact lookup.
Synthetic fixtures cover conflicting membership, a mixed development
register, duplicates, incorrect video boundaries, and path injection.
The original development-only archive and extraction guards are unchanged.

The review regression changes a spatial row and its corresponding global
mean while preserving their relationship. Whole-file digest validation
rejects both modified files before sampling. The negative test and 18 other
focused tests passed on BS2. The validation subset retained exact parity.

## Completed validation dependencies

The final receipt verifier performed metadata identity checks only. It
verified exact ordered matched membership in all 18 supervised prediction
archives, bound their configurations, checkpoints, normalization
artifacts where separate, and qualification and audit artifacts. The
two repeated-frame extraction receipts cover 34,472 development windows.
It bound the six Qwen output ledgers and provenance records to their fixed
visual input mode, revision, prompt, inference source and development
manifest. Every Qwen completion receipt records 1,429 valid responses,
zero invalid responses and zero timeouts. The completed Qwen summary is
bound at SHA-256
`5aff3642887678f1f5c65fc5b7027af10762c6e830e17eb9383fdaa92d3b3acd`.

The source snapshots are #92 `ceee5393a2cd393f6491f9a0b519a5bfd2ccb1ec`,
#93 `b8003db18e86e63312bf13a51d1d8f3cb925dc81`, and #94 `d807f61`.
Evidence is in `outputs/final-validation-receipts.json` under the BS2
evidence root. Its SHA-256 is
`fc448bdf1064b1b58c6f6e781b7931d7ea276317c91ac8c55de026189b9e42a3`.
The file records the verifier source and the path and SHA-256 of each
checked artifact. Reproduce at source `4add0b4` using the CPU environment
above and a fresh output path:

```bash
"$uv_bin" run --project training --locked --no-sync python -m cv_final_project.bottle_paper_final_receipts "$OUT"
```

The development dependencies are complete. The proposed default remains
subject to owner acceptance, a reviewed role-aware assessment executor,
an accepted hardware/runtime profile, the exact freeze, and explicit
release. No assessment file was opened and no inference or experiment was
rerun.

## Development-only one-time evaluator qualification

The BS2 CPU verifier at `3725fac806b00a682fe80090cfcf432b5e7b3736`
reused the paired estimator in `scripts/summarize-bottle-stream-seeds.py`
with the exact bytes from final PR #92 and its explicit contrast API.
Only the two matched spatial methods were scored. The six archived
method/seed score arrays and result records were pinned against the
verified preflight, copied from the checked bytes and validated for exact
paired cohort membership. The verifier ran zero model inference.

Forecast minus direct was −0.3856 macro-F1 percentage points with a
paired 95% whole-scene interval of [−1.9546, +1.2109] points. Seed-specific
differences were +1.1286, −1.0621 and −1.2232 points. These agree with
the published rounded −0.39 [−1.95, +1.21] and +1.13, −1.06, −1.22.
Each archive contained all 1,429 windows from 30 scenes (849 continue,
352 fail, 228 complete). The scorer used the published 2,000 paired draws
at seed 2026, sharing draws across both methods and all three model seeds.

The start receipt binds the raw and canonical candidate hashes, protocol,
scorer and verifier source bytes, NumPy version, preflight and archive
hashes. Finalization requires exactly the same identity. Started and final
records are created exclusively and checksummed. A missing, malformed,
or inconsistent record fails closed, including a partially written record.
The duplicate finalization command failed and left the original final
receipt intact. The BS2 tests passed 20 receipt, intake and preflight
fixtures and six compatibility tests for the published scorer. This is a
development guard. It introduces no assessment role, launch, or release
functionality.

In the locked CPU environment above, from the verifier revision, use a
fresh directory directly under the checkout's existing `outputs/` directory:

```bash
"$uv_bin" run --project training --locked --no-sync python -m cv_final_project.bottle_paper_receipt start outputs/one-time-development-integrated
"$uv_bin" run --project training --locked --no-sync python -m cv_final_project.bottle_paper_receipt finalize outputs/one-time-development-integrated
```

The BS2 output directory `outputs/one-time-development-integrated/` includes
`started.json` (SHA-256
`6ae95a4ffa66acf46745fcfd1246c7a3b3e2ded63090c8a5288ec0def2087cd6`)
and `final.json` (SHA-256
`a6678f547c59282636fcf380462657750ac840a02b1bd974862c5370637e3bd7`).
The published candidate remains proposed. Final owner acceptance, the
assessment-role executor, hardware/runtime acceptance, the exact freeze
and explicit release remain pending. Neither assessment cohort was opened.
