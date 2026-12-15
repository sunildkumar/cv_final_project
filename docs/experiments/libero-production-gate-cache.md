# LIBERO single-video GPU gate and encoder qualification

## Question and outcome

Does the exact parallel LIBERO revision encode and overfit one supervised
training trajectory on real CUDA, and can the approved Bumbershoot cards
contribute to one checksummed cache? All four heads passed the 4090 gate.
The second 4090 produced identical embeddings on the bounded probe. The
3090s missed the predeclared raw cross-type comparison, passed the scoped
downstream check, and were accepted for mixed-fleet caching under the
limitations below. The report covers qualification, prior to full fitting.

## Frozen inputs and runtime

- Exact source `c07cda8fcf7f52caecb3f1bc74b4cb000eee7d84`, [parallel PR #39](https://github.com/sunildkumar/cv_final_project/pull/39).
  Shared checkout `/millcreek/home/sunil/.local/share/cv_final_project/checkouts/libero-parallel-c07cda8.i3zkiB` and run `/millcreek/home/sunil/cv_final_project/outputs/libero-parallel-gate.d8InZS`.
- [Published all-attempts LIBERO release](https://huggingface.co/datasets/sunildkumar/libero-event-forecasting/tree/f631bbda6c1bb940ee6b9a8572b84187d87a8f64).
  Shared release root `/millcreek/home/sunil/cv_final_project/outputs/libero-publication.d6XzIT/release`.
  The grouped protocol excludes task 4 and assigns rollouts by task and
  benchmark initial state. The gate uses only train episode `libero_10/task-00/attempt-0006`.
- Protocol SHA-256 `8d8efc8f80d34932a6618e019cb7212b3a2e8b1ec7f403e1939ed11d04b51fa7`.
  Gate staged manifest SHA-256 `4438c98954e6632bfd706a368177b5972f471f64006e4f41970a761b4c05a378`.
  Gate bundle SHA-256 `8d5d2b22a5a85dd665936b8f470d7e88600f59d4de970167f9065ac10787ab77`.
  Gate report SHA-256 `3ff0eea6679bf418f4836e87f8d4d9d43dbcc5d969f9b625764d59473f2f0b07`. The stage verified the video hash.
- Encoder `facebook/vjepa2-vitl-fpc64-256@b3c1679b7c34d3255ef3547f27c7b226aefab26f`, mean pooling
  over encoder tokens, float32 features and clip batch 1. Each window uses
  two observed 64-frame clips at 20 Hz. The target is task success in the
  3 seconds after cutoff. Future supervision uses complete clips starting
  0.1, 1, or 2 seconds after cutoff.
- RTX 4090 driver 560.35.05 on bumbershoot2 and RTX 3090 driver 580.178.04 on
  bumbershoot1. Python 3.12, torch `2.11.0+cu128`, CUDA runtime
  `12.8`. Encoder package provenance
  `{"av": "15.1.0", "numpy": "2.5.5", "torch": "2.11.0+cu128", "torchvision": "0.26.0+cu128", "transformers": "5.22.2"}`.

The initial PR #38 setup was canceled before CUDA during slow installation on
shared NFS. The PR #39 run used read-only existing S5 interpreters after
verifying installed package sets and identical registry wheel and sdist
digests between the deployment and earlier locks. The locks differ in project
and platform metadata. Both Python interpreters imported `cv_final_project`
from the exact PR #39 checkout. Evidence is in `runtime-equivalence.json`.

| Environment | Actual Python path | PR #39 lock SHA-256 | Existing runtime lock SHA-256 |
| --- | --- | --- | --- |
| encoder-cu128 | `/millcreek/home/sunil/.local/share/cv_final_project/s5-configurable-replay-cu128/bin/python` | `f6e60c32fcc744dc69b499b242f151e9c9090842bb99a846ce1f8d1944433fc7` | `b59db2d529c6bb1d0b7a192d41d3edfb91721e29253dc09ba575dd46e6f6135f` |
| training | `/millcreek/home/sunil/.local/share/cv_final_project/s5-longer-240-cu128/bin/python` | `e551df019d89cb3c744a7c8fd061d56020af8f01283a7b6a5fe4c251652b3664` | `36274a44ff0bb0ff877ab8c1877168f848e6d5aab0ae5ec959a8842e5923d8e1` |

## Real CUDA gate

Bumbershoot2 GPU 0 physical UUID `GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6`
held the campaign fleet lock. The gate used seed 2026, Adam at 0.003, and up
to 1,000 full-video steps. All 19 windows had event labels, with
4 positives and 15 negatives. Every model
met the BCE ceiling of 0.05 and maximum absolute probability error ceiling
of 0.1. All checkpoint reload comparisons were exact. The auxiliary model
had finite nonzero backbone and future-head gradients and reduced its
future MSE. Sampled peak board VRAM was 2508 MiB. The gate exited 0.

| Model | Steps | Initial BCE | Final BCE | Max probability error | Future MSE | Exact reload | Run |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| current_clip_mlp | 16 | 0.724157 | 0.005499 | 0.083213 | — | Pass | [W&B](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ccm1dchw) |
| causal_gru | 37 | 0.703501 | 0.016493 | 0.061000 | — | Pass | [W&B](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/x5br1zml) |
| future_embedding_gru | 36 | 0.703501 | 0.017410 | 0.065428 | 2.966897 → 0.082169 | Pass | [W&B](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/8wzozsii) |
| causal_transformer | 54 | 0.608432 | 0.006137 | 0.072530 | — | Pass | [W&B](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/ng7ntz3r) |

## Bounded encoder measurements and acceptance

Each worker warmed on window zero and encoded the same first eight gate
windows, 40 clips including valid futures. Timing covers video decode,
frozen encoding and compressed NPZ writes and excludes startup and warmup.
PyTorch peak reserved memory was reset after warmup. This short measurement
is a throughput estimate for larger, heterogeneous release videos.

| Worker | Seconds | Windows/s | Clips/s | PyTorch peak reserved (GiB) | Max absolute feature difference | Raw parity vs 4090 GPU 0 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| bumbershoot1-gpu0 | 51.96 | 0.154 | 0.770 | 1.947 | 2.86102295e-05 | FAIL, retained |
| bumbershoot1-gpu1 | 51.92 | 0.154 | 0.770 | 1.947 | 2.86102295e-05 | FAIL, retained |
| bumbershoot1-gpu2 | 52.12 | 0.153 | 0.767 | 1.947 | 2.86102295e-05 | FAIL, retained |
| bumbershoot1-gpu3 | 52.09 | 0.154 | 0.768 | 1.947 | 2.86102295e-05 | FAIL, retained |
| bumbershoot2-gpu1 | 22.64 | 0.353 | 1.767 | 1.947 | 0 | PASS, bit-exact |

The raw elementwise check used `atol=1e-5, rtol=1e-4`. All four 3090s had
six of 40,960 values outside the threshold per card. Maximum deviation was
2.861e-5, mean absolute deviation 2.086e-6, and RMSE 3.029e-6. The largest
difference divided by its allowed threshold was 1.068. The original R1
FAIL is recorded in `probes/comparison.json`.

The declared downstream acceptance check required probability change
≤1e-4, unchanged binary predictions at 0.5, and unchanged subset BCE and
probability error threshold decisions. It tested the same eight windows with
the four trained gate checkpoints on CPU. Model maximum probability deltas
were current_clip_mlp 1.75e-10, causal_gru 2.33e-09, future_embedding_gru 2.33e-09, causal_transformer 2.33e-09. Every tested decision was unchanged. The eight windows were
all negative. For 24 valid future target embeddings,
maximum discrepancy was 2.86102295e-05 and mean
discrepancy 2.03913055e-06. The auxiliary model's
future MSE was 0.082062155 on 4090 encodings and
0.082062192 on 3090 encodings. The orchestrator accepted
the four 3090s for the mixed-fleet cache with the raw FAIL and negative-only
downstream limitation retained. See `probes/downstream-impact.json` and
`qualification.accepted`.

## Reproduction

Use the pinned checkout, locked environments, authorized W&B credential
provisioning, and a free physical GPU UUID under its fleet lock. Set
`CUDA_VISIBLE_DEVICES` to that UUID before invoking the launcher.

```bash
git rev-parse HEAD
uv sync --locked
uv sync --project encoder-cu128 --locked
uv sync --project training --locked --extra cu128
release="$HOME/cv_final_project/outputs/libero-publication.d6XzIT/release"
run=$(mktemp -d "$HOME/cv_final_project/outputs/libero-gate-repeat.XXXXXX")
scripts/libero-grouped.sh gate "$release" "$run"
```

The executed gate used the equivalent separate `stage`, `video encode`,
`bind`, and `libero_train single-video` commands in `gate-launch.sh`.
Run the retained bounded probe under the same encoder and admitted physical
device, with a fresh existing output directory for each invocation.

```bash
root="$HOME/cv_final_project/outputs/libero-parallel-gate.d8InZS"
probe=$(mktemp -d "$HOME/cv_final_project/outputs/libero-encoder-probe.XXXXXX")
encoder-cu128/.venv/bin/python "$root/probes/encode_probe.py" "$probe" \
  "$root/gate-stage/episodes.json" configs/video/libero-vjepa.json
CUDA_VISIBLE_DEVICES= .venv/bin/python "$root/probes/compare.py" "$root"
CUDA_VISIBLE_DEVICES= training/.venv/bin/python "$root/probes/impact.py" "$root"
```

The last two commands require the retained gate and per-device probe output
folders. Those folders contain launch receipts, end-to-end metrics, the
matched caches, and terminal status. Floodcity GPU 3 was revoked before its
waiting probe entered CUDA, and the matching tmux session was stopped. The
exact #39 cache workers started exclusively on Bumbershoot. The full plan has
48 whole-rollout shards across 923 videos and 14,173 train, 3,018 validation,
and 3,058 test windows. Generated features and training outputs remain on
shared storage. The canceled predecessor is in `/millcreek/home/sunil/cv_final_project/outputs/libero-grouped-gate.oCFlBa`.

## Cache commands and artifacts

At the same pinned source and release, `prepare.sh` created 16 shards per
split with the following command. The resulting `shard-plan.json` SHA-256
is `ee12e83f9fb4e5cc4499c621b92537b2d18aed20e048b9678717f4821d30887f`.

```bash
run=/millcreek/home/sunil/cv_final_project/outputs/libero-parallel-gate.d8InZS
.venv/bin/python -m cv_final_project.libero_parallel plan \
  --stage "$run/full-stage" --output "$run/shard-plan.json" --shards-per-split 16
```

The retained `queue.sh HOST PHYSICAL_INDEX GPU_UUID` ran the original
worker per card. The resumed 3090 workers used the same arguments with
`queue-v2.sh`. Their encoding command was the following, wrapped in the
per-shard timeout described below. The worker checks the exact protocol,
checkout, qualification receipt, and GPU lease before launch.

```bash
encoder=/millcreek/home/sunil/.local/share/cv_final_project/s5-configurable-replay-cu128/bin/python
"$encoder" -m cv_final_project.libero_parallel encode \
  --stage "$run/full-stage" --plan "$run/shard-plan.json" \
  --gate-report "$run/single-video/report.json" --shard-root "$run/shards" \
  --shard "$shard" --clip-batch-size 1
```

The archived CPU-only `aggregate.sh` waited for verified shard receipts,
aggregated each split and bound the fit-only and complete manifests. See the
[checked-in aggregation and binding commands](../libero-grouped-forecasting.md#parallel-execution-across-hosts)
and the exact logs under `dispatch/`. The recorded special-case dispatch
and release scripts are `transition-b1.sh`, `test-assist-gpu2.sh`, and
`release-check.sh`.

The run root contains these immutable verification records.

| Record | SHA-256 |
| --- | --- |
| `runtime-equivalence.json` | `29da0d881d8461584d7f50dfaded038ce737294b38854c320902758b0eb4b3f0` |
| `qualification.accepted` | `16d89a6cbc2e75021fe257c364e8aae056f2f7836177f3c04fa7ced477465fc0` |
| `reports/cache-completion.json` | `71b7187332c141ea708532196176a39a447f0368938fc175be0b0fe1604ab527` |

## Cache dispatch correction

The initial queue set a 45-minute per-shard limit. The measured 3090 rate
projected about 96 minutes for a roughly 885-window training shard. The four
3090s were transitioned after their third complete rollout each. The stop
sequence let the original shell wrappers briefly orphan one subsequent
worker process group each. The recovery matched their original session IDs
and exact campaign command lines, stopped them, verified that the original
processes and GPU locks were released, and preserved both the completed
rollouts and the deliberate exit-143 evidence. Replacement queues started at
23:56:43 UTC with a 3-hour shard limit and validated the same published
rollout manifests. The CPU aggregator was restarted after its intentional
interruption marker exit. The two 4090 queues stayed active during the
transition. The recovery receipt is in `dispatch/timeout-recovery.log`.

## Completed cache and handoff

All 48 planned shard receipts verified, including 14,173 training windows
(647 rollouts), 3,018 validation windows (137 rollouts), and 3,058 test windows
(139 rollouts). The fit-only and complete bundle hashes were independently
recomputed. The train and validation sample metadata, payload hashes, and
target records match exactly between the two bundle scopes. Test scoring
was handed to the separate fit and evaluation coordinator.

| Cache host | Rollouts | Train windows | Validation windows | Test windows | Encoder clips | Active command time summed (GPU-h) | Host queue span (h) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bumbershoot1 | 428 | 7089 | 939 | 1340 | 40302 | 14.781 | 4.083 |
| bumbershoot2 | 495 | 7084 | 2079 | 1718 | 46869 | 7.493 | 4.118 |

The active command column sums elapsed shard invocations, including
startup, verification, and the preserved interrupted attempts. Host queue span
measures the first dispatch through the last completed command on the host.
Per-device counts and exact timestamps are in `reports/cache-completion.json`.

- Fit-only bundle SHA-256 `1b4a75a0b3125418571f1bdb115f8542a10c8b1cbd848ad3a0fca954c93226b9`.
- Complete bundle SHA-256 `f3b8cf88f832d75fbea0fd56d247f10886a17bfeaf36b3b91aa79698701758a8`.

The released 3090 on bumbershoot1 GPU 2 assisted with one unclaimed test
shard, `test-004`. The other test workers continued without interruption.
The aggregate coordinator exited zero after checking that every expected
window and payload was present. Individual GPU release receipts are in
`dispatch/releases/`.
