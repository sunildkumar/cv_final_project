# LIBERO validation-only capacity comparison

## Question and frozen inputs

Compare the current forecasting head against a joint width/depth expansion at
one matched 100%-label budget. Only train and validation curves inform the
comparison. Each pair uses the same physical GPU, fit bundle, supervised mask,
optimizer settings, order seed, and checkpoint rule.

- Implementation: [PR #40](https://github.com/sunildkumar/cv_final_project/pull/40)
  at `a5d2945a639b37ee7374a29d9a05dfdb02d438ee`.
- Reference architecture and evidence: [PR #39](https://github.com/sunildkumar/cv_final_project/pull/39)
  at `c07cda8fcf7f52caecb3f1bc74b4cb000eee7d84`.
- LIBERO task/group assignment and window/event protocol:
  `8d8efc8f80d34932a6618e019cb7212b3a2e8b1ec7f403e1939ed11d04b51fa7`.
- Existing verified gate bundle:
  `8d5d2b22a5a85dd665936b8f470d7e88600f59d4de970167f9065ac10787ab77`.
- Exact fit-only bundle:
  `1b4a75a0b3125418571f1bdb115f8542a10c8b1cbd848ad3a0fca954c93226b9`.
- Seed and order seed 2026, Adam 0.001, batch size 128, unweighted event BCE,
  auxiliary MSE weight 0.1 where applicable, dropout 0, at most 240 epochs,
  patience 20 epochs. Keep the best validation macro-task AP, breaking exact
  ties by lower validation macro-task BCE. AP is unitless and BCE uses nats.
- Post-epoch macro-task train AP/BCE use each budget's labeled windows and
  the same evaluation-time aggregation as validation. With 100% labels,
  support is 12,548 train (924 positive) and 2,676 validation (199 positive)
  windows. Measure training
  every five epochs and at the selected and final checkpoints. Validation
  still runs each epoch.
- Per-model candidate qualification uses the same one-rollout gate with the
  exact #40 revision, scope, and plan. Each architecture has its own activation.
- Monitored current plan:
  `b43aac2819f5fac19d22a4242cc4d2f477aa6179aeb585af97245913faff05dc`.
- Joint 2× plan:
  `8731c2e6da8c23c80ff30eb78304408feeca091a9c369a5ac0a483c72099aedd`.
- Shared artifact root:
  `/millcreek/home/sunil/cv_final_project/outputs/libero-capacity-a5d2945.V2MIOn`.

## Selected validation results

Each row reports the best checkpoint on the same 2,676 validation windows.
The table shows a single seed and the predeclared macro-task AP criterion.

| Architecture | Current AP | Joint 2× AP | Joint 4× AP |
| --- | ---: | ---: | ---: |
| Current-clip MLP | 0.75096 | 0.75426 |  |
| Causal GRU | 0.73974 | 0.73952 | 0.74533 |
| Auxiliary GRU | 0.72645 | 0.75146 | 0.73645 |
| Causal transformer | 0.77055 | 0.78121 |  |

The 2× transformer scored highest among these validation fits. The 2×
auxiliary GRU had the largest within-architecture gain, which receded at
4×. Late training improved the training scores and generally worsened the
validation scores. The 2× transformer showed this divergence despite its
higher peak AP.

## MLP results

Both arms completed and passed the gate, fit-artifact, and curve audits on
Bumbershoot 2 GPU 0 (RTX 4090, UUID
`GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6`). The monitored current control
reproduced #39's best and final validation AP. Gate results were 16 steps,
BCE 0.00549872, exact reload for current, and 21 steps, BCE 0.00226944,
exact reload for the enlarged arm.

| MLP size | Parameters | Epoch | Train macro AP | Train macro BCE | Validation macro AP | Validation macro BCE | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Current 208×3 | 302,401 | 16 selected | 0.91267 | 0.07669 | 0.75096 | 0.15911 | [vuhcpn98](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/vuhcpn98) |
| Current 208×3 | 302,401 | 36 final | 0.96562 | 0.06476 | 0.70638 | 0.30835 | |
| Joint 312×4 | 615,129 | 16 selected | 0.91482 | 0.07682 | 0.75426 | 0.16409 | [xu2pqzx3](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/xu2pqzx3) |
| Joint 312×4 | 615,129 | 36 final | 0.97303 | 0.05106 | 0.73561 | 0.29890 | |

Best validation macro-task AP increased by **0.0032968**. At the selected
checkpoint validation BCE increased from 0.15911 to 0.16409. Both arms show
late overfit, with improving train AP/BCE and worsening validation AP/BCE
after selection. This is a small single-seed AP increase with worse selected
probabilistic loss. Keep the MLP 4× arm outside the current queue.

The MLP activation checksum is
`ab73be248b2a2473273c7afbefa828c6d0e88710f923e5d814a2be2b533931b1`.
Reports and curves live under `fits/capacity/<variant>/labels-100/current_clip_mlp/`.
Queue evidence is at `queues/mlp-b2-gpu0/session.8jAGmS/`, which includes the
zero exits and release receipt
`da3d801c78b9c1f7e6ddf16f12a13847d00dc7b543e5d381a5ed0dfe315cf4ea`.

## Causal GRU results

Both arms completed and passed the gate, fit-artifact, and curve audits on
Bumbershoot 1 GPU 1 (RTX 3090, UUID
`GPU-d6f4515f-7164-b3ca-620a-ac9b718e9219`). The monitored current control
reproduced #39's best and final validation AP. The current gate took 37
steps and reached BCE 0.01649201. The expanded gate took 22 steps and
reached BCE 0.00874528. Both checkpoints reloaded exactly.

| Causal GRU size | Parameters | Epoch | Train macro AP | Train macro BCE | Validation macro AP | Validation macro BCE | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Current 344×3 | 2,838,345 | 26 selected | 0.93753 | 0.06282 | 0.73974 | 0.16414 | [be7fh598](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/be7fh598) |
| Current 344×3 | 2,838,345 | 46 final | 0.96629 | 0.05556 | 0.69575 | 0.20723 | |
| Joint 448×4 | 5,602,241 | 23 selected | 0.93173 | 0.06712 | 0.73952 | 0.15841 | [80s1rwl8](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/80s1rwl8) |
| Joint 448×4 | 5,602,241 | 43 final | 0.96754 | 0.05636 | 0.71101 | 0.17092 | |

The expanded arm changed best validation AP by **−0.0002214** and lowered
selected validation BCE by 0.00573. Both arms' train AP and BCE improved
between the selected and final epochs while validation AP and BCE worsened.
The larger arm's best AP is effectively tied at this seed. The current
size remains the more efficient candidate on that evidence. A separate 4×
fit provides a matched backbone for the auxiliary objective comparison.

The causal GRU activation checksum is
`a931fee96dd5dc19f3def0153de352126c01dd69c757174f5d70198024446764`.
Reports and curves live under `fits/capacity/<variant>/labels-100/causal_gru/`.
Queue evidence is at `queues/causal-gru-b1-gpu1/session.BDadXK/`, which
includes the zero exits and release receipt
`c3081f84998878e2ffb552f624a28f02fd09ddfb3b91c98485e324cfa51f9b72`.

## Auxiliary GRU results

Both arms completed and passed the gate, fit-artifact, and curve audits on
Bumbershoot 1 GPU 3 (RTX 3090, UUID
`GPU-f7e4ab6a-cbae-86d5-300c-d0acd872e784`). The causal GRU pair ran on a
different board of the same GPU model on the same host and runtime. The
current gate took 36 steps and reached BCE 0.01741654. The expanded gate took
22 steps and reached BCE 0.00946154. Both reloaded exactly and passed
auxiliary-loss reduction, shared-backbone gradient, and auxiliary-head
gradient checks.

| Auxiliary GRU size | Parameters | Auxiliary parameters | Epoch | Train macro AP | Train macro BCE | Validation macro AP | Validation macro BCE | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Current 344×3 | 3,278,793 | 440,448 | 11 selected | 0.85140 | 0.09241 | 0.72645 | 0.16049 | [noln893e](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/noln893e) |
| Current 344×3 | 3,278,793 | 440,448 | 31 final | 0.95014 | 0.06312 | 0.70875 | 0.18653 | |
| Joint 448×4 | 6,056,001 | 453,760 | 35 selected | 0.94065 | 0.06288 | 0.75146 | 0.19593 | [nx90y1c8](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/nx90y1c8) |
| Joint 448×4 | 6,056,001 | 453,760 | 55 final | 0.97081 | 0.06117 | 0.70117 | 0.23299 | |

The expanded arm improved selected validation AP by **0.0250183** while
selected validation BCE increased by 0.03544. Both sizes show late overfit.
The current control reproduced #39's peak and final validation AP. The
2× result motivates a 4× matched-backbone probe and the probability-loss
tradeoff stays unresolved.

The auxiliary GRU activation checksum is
`ce98fe61d65ad1dabced3f8a915f6fecac619ec5890034e9177cbd91bc55c415`.
Reports and curves live under `fits/capacity/<variant>/labels-100/future_embedding_gru/`.
Queue evidence is at `queues/aux-gru-b1-gpu3/session.bCy7Xw/`, which
includes the zero exits and release receipt
`1f91e5dba0cd8ff24e263e951ae0e91e8fa05f3a8fc0b4d872fece6f390e603f`.

## Matched 4× GRU follow-up

The auxiliary GRU's selected AP gain prompted an additional joint width/depth
probe with the same 592×5 plain and auxiliary backbones. The full-label
plain GRU pair was essentially tied on validation AP. Its 4× fit gives the
auxiliary GRU a same-size comparison. Use the original fit-only cache,
100% label budget, seed 2026, five-epoch monitoring, and validation-only
checkpoint rule. Both arms keep the board used for their prior fits.

The GRU-only plan at `plans/gru-joint-4x.json` has SHA-256
`eff1c65eb39d798fde1122e4dc6b0e2af12bf94c0f3a919ca6f2ddf8f3806eab`.
The plain and auxiliary activation SHA-256 values are
`34707ef7e96c17b01e1f016e4dfd5e079c7b87ae7d47491ac9d9d9637c9ef46d`
and `5fa80cd044007889f4380cca164140838844529e80c698adc9cb5093faa44f0f`,
respectively. The activations also bind each model's original activation and
the exact pair of prior fit reports.

The plain gate reached BCE 0.01227237 at 102 steps. The auxiliary gate
reached BCE 0.01571639 at 123 steps and passed both auxiliary gradient
checks. Both passed exact checkpoint reload and the fit and curve audits.

| GRU size 592×5 | Parameters | Auxiliary parameters | Epoch | Train macro AP | Train macro BCE | Validation macro AP | Validation macro BCE | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Plain | 11,299,505 | 0 | 18 selected | 0.90574 | 0.07552 | 0.74533 | 0.15490 | [cfmogkri](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/cfmogkri) |
| Plain | 11,299,505 | 0 | 38 final | 0.96526 | 0.05299 | 0.72579 | 0.18183 | |
| Auxiliary | 11,771,697 | 472,192 | 39 selected | 0.95442 | 0.07752 | 0.73645 | 0.17690 | [r9nn0xd6](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/r9nn0xd6) |
| Auxiliary | 11,771,697 | 472,192 | 59 final | 0.97394 | 0.04890 | 0.72007 | 0.20820 | |

The 4× plain GRU gained **0.00559** selected AP over its current size.
The 4× auxiliary GRU gained **0.01000** over its current size and was
**0.01502** below the 2× auxiliary peak. At 4×, plain and auxiliary
share 11,299,505 primary parameters. On this split and seed, the 4×
plain run scored 0.00888 higher in selected AP than the matched 4×
auxiliary run. Both overfit late. The 2× auxiliary model had the highest
observed validation AP among the GRU runs. We stopped the GRU ladder
at 4× given the incremental gains and late divergence.

Reports and curves live under
`fits/capacity/gru-joint-4x-eff1c65eb39d/labels-100/<model>/`.
Both queues finished with zero exits. Release evidence is at
`queues/gru-joint-4x-causal_gru/session.ue0feE/release` (SHA-256
`09202d00dba00d852609376b3d6b64beab70e2b0191392f1e270484a34eae8bb`)
and `queues/gru-joint-4x-future_embedding_gru/session.3Cncaj/release`
(SHA-256 `dbabb3241cf42e142c0e4224e5264391b58e761cc218111bfe8925374fa4a8f9`).

## Transformer results

The matched 100% comparison ran on Bumbershoot 2 GPU 0 (RTX 4090,
UUID `GPU-e2e1e952-fb87-773e-ce18-ef4b1fe0acb6`), after the #39
transformer baseline release. Its selected validation AP was 0.7705 at
epoch 17 and 0.7695 at epoch 37, while validation BCE went from 0.1245
to 0.1493 and optimizer train BCE fell from 0.0827 to 0.0659. This
motivated one controlled capacity step. The activation SHA-256 is
`4863ac7401810c27c5d67581a3ad14eb1ff677a235b95c13b53c759f8b4e2a1d`.
Queue evidence is at `queues/transformer-b2-gpu0/session.tOc1Ow/`.

The audited current fit reproduced #39's selected and final validation AP.
The current single-video gate took 54 steps and reached BCE 0.00613718.
The independent 2× gate took 100 steps and reached BCE 0.00754459. Both
gates passed exact checkpoint reload.

| Transformer size | Parameters | Epoch | Train macro AP | Train macro BCE | Validation macro AP | Validation macro BCE | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Current 168×5 | 1,321,657 | 17 selected | 0.84743 | 0.08867 | 0.77055 | 0.12447 | [hbdx2t2r](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/hbdx2t2r) |
| Current 168×5 | 1,321,657 | 37 final | 0.91543 | 0.06326 | 0.76952 | 0.14926 | |
| Joint 224×6 | 2,667,841 | 45 selected | 0.91907 | 0.06464 | 0.78121 | 0.12883 | [v40u17xn](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/v40u17xn) |
| Joint 224×6 | 2,667,841 | 65 final | 0.95371 | 0.05840 | 0.74375 | 0.18996 | |

The 2× transformer gained **0.01067** in selected validation AP. Selected
validation BCE rose from 0.12447 to 0.12883 and selected validation Brier
score fell from 0.03669 to 0.03426. The probability scores therefore
give mixed evidence at selection. From epoch 45 to 65, the 2× train
BCE improved from 0.06464 to 0.05840 while validation BCE worsened to
0.18996, validation Brier worsened to 0.04091 and validation AP fell
by 0.03746. The current transformer held AP nearly flat late, but its
validation BCE also increased. We stopped the transformer ladder at
2× given the late divergence.

Reports and curves live under
`fits/capacity/<variant>/labels-100/causal_transformer/`.
Both fits and the queue exited zero. Bumbershoot 2 GPU 0 was released at
03:55:24 UTC on December 2, 2026, with no CUDA process and the shared lease
available. The receipt is `queues/transformer-b2-gpu0/session.tOc1Ow/release`
(SHA-256 `f7d7052d435e088ab2b81ce34ef9a46b5744bba741987792ea523a8f3041be80`).

## Reproduce and scope

From an approved and released slot, run the commands below on the listed
host. Each wrapper verifies the posted activation SHA and cache fingerprints,
runs its own single-video gate and training fit, and audits the curve checksum,
cadence, selected epoch, and checkpoint identity. See `README.md` in the
artifact root for the read-only run audit.

```bash
work=/millcreek/home/sunil/cv_final_project/outputs/libero-capacity-a5d2945.V2MIOn

# bumbershoot2, GPU 0
for variant in monitored-current joint-2x; do
  "$work/capacity-worker.sh" bumbershoot2 0 "$variant" current_clip_mlp \
    ab73be248b2a2473273c7afbefa828c6d0e88710f923e5d814a2be2b533931b1
done

# bumbershoot1, GPU 1
for variant in monitored-current joint-2x; do
  "$work/capacity-worker.sh" bumbershoot1 1 "$variant" causal_gru \
    a931fee96dd5dc19f3def0153de352126c01dd69c757174f5d70198024446764
done

# bumbershoot1, GPU 3
for variant in monitored-current joint-2x; do
  "$work/capacity-worker.sh" bumbershoot1 3 "$variant" future_embedding_gru \
    ce98fe61d65ad1dabced3f8a915f6fecac619ec5890034e9177cbd91bc55c415
done

# bumbershoot2, GPU 0, after the transformer baseline release
for variant in monitored-current joint-2x; do
  "$work/capacity-worker.sh" bumbershoot2 0 "$variant" causal_transformer \
    4863ac7401810c27c5d67581a3ad14eb1ff677a235b95c13b53c759f8b4e2a1d
done

# Bumbershoot 1, GPUs 1 and 3 respectively
"$work/gru-joint-4x-queue.sh" causal_gru \
  34707ef7e96c17b01e1f016e4dfd5e079c7b87ae7d47491ac9d9d9637c9ef46d
"$work/gru-joint-4x-queue.sh" future_embedding_gru \
  5fa80cd044007889f4380cca164140838844529e80c698adc9cb5093faa44f0f
```

These commands recognize an existing verified result. An independent rerun
requires a separate output root with the same pinned source, plans, activations,
cache references, and runtime, as well as a fresh resource admission.

These are fixed-split, single-seed evidence. The curves rank candidates on
validation and do not establish uncertainty across seeds, task generalization,
or held-out performance. Any unchanged baselines and held-out stage remain
under their existing #39 identity.
