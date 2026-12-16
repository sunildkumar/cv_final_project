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
the 4×4 normalization. Restore the original shared train-only
normalization recipe and pin its emitted tensors. Run the literal
old-source inference stack on all matched development windows and verify
that each seed reproduces the archive. The prior validation results
do not establish fresh endpoint, cache or scorer compatibility.

| Dependency | Observed development evidence | Remaining freeze requirement |
| --- | --- | --- |
| [#92 supervised controls](https://github.com/sunildkumar/cv_final_project/pull/92) | Real-clip global and spatial archived validation membership checked for seeds 2026–2028. The operator reported repeated-frame extraction under way and later fits and budget smoke checks pending. | Finish selected comparative evidence. PAPER-05a matches 1,429 validation windows while PAPER-02 requires 1,449 at-risk causal endpoints. A streaming latest-frame arm would need independently approved broader coverage. |
| [#93 Qwen](https://github.com/sunildkumar/cv_final_project/pull/93) | Observed manifest and exact ordered developmental RGB endpoint keys. The operator reported all model snapshots available and one successful three-case 4B video GPU smoke. No scored validation results available at that checkpoint. | Owner names any selected arm only after complete development qualification and observation. Bind invalid denominator, configuration, runtime, and transport behavior. |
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
