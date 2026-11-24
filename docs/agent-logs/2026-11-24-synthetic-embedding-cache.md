# 2026-11-24 — Synthetic embeddings; Folder cache

PR: [#13](https://github.com/sunildkumar/cv_final_project/pull/13).

## Work and tooling

`architecture_tickets` implemented the standalone folder cache around the
existing frozen encoder. `gru_models` independently reviewed the implementation
and rechecked both fixes. The lead coordinated the shared manifest contract,
verified integration on CPU, and prepared the stacked PR.

## Agent failures and corrections

The full-window digest missed identical final clips across splits when the
earlier history differed. Path checks also missed distinct paths with identical
observed and future video bytes. The implementer added final-clip fingerprints
and encoded-byte checks across both roles, with regression fixtures.

## Human diagnosis and implementation

Sunil requested standalone cache generation and separate future supervision.
No human implementation or review is recorded here.

## Verification and evidence

- 20 focused CPU cache tests passed. The reviewer reran the original final-clip
  collision and hardlink reproductions and confirmed both now fail as intended.
- Three-split FFV1 exporter-to-cache-to-loader smoke passed with a fake encoder.

## Remaining limitations

Pretrained V-JEPA encoding, GPU runtime and memory, and full-cache throughput
have not been verified.
