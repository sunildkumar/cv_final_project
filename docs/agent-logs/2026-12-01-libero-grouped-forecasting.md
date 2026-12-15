# 2026-12-01 — LIBERO grouped; Forecasting

PR: https://github.com/sunildkumar/cv_final_project/pull/36

## Work and tooling

Aditya approved a grouped 70/15/15 main split, asked for a question to Sunil
about task-generalization priorities, and requested the single-video gate,
four-model comparison with reduced label budgets, W&B tracking and a PR.
Codex used the project research GPU orchestration skill, Git/GitHub CLI,
uv, NumPy, PyAV, CPU PyTorch, the pinned W&B SDK and primary metric docs.
No subagents were used. No GPU or server job was launched from this machine.

Downloaded only the pinned public release's small metadata/manifests. Implemented
initial-state group splitting and nested training-label masks, source/cache
binding, the single-video fitting gate, native PyTorch training over the four
existing models, validation-only checkpoint selection, a sealed twelve-fit
comparison, baseline scores and W&B logging. Existing synthetic trainers and
dependency declarations/locks are unchanged. The project
`cv-final-project/libero-forecasting` was confirmed through the W&B API using
the ignored local credential; no secret belongs in this log or Git.

## Agent failures and corrections

- The first freeze failed because Python Counter addition dropped zero-valued
  class counts. Group summaries now retain zero values explicitly.
- Initial per-task rounding consistently favored validation. Before any model
  fitting, rounding tie priority was alternated across tasks, then the final
  manifest was frozen. No test performance informed this change.
- Review found that a zero-valued BCE attached to event logits could give the
  event head zero gradients during auxiliary-only batches, allowing stale Adam
  momentum to update it. Absent losses now use independent zero scalars; a
  regression test checks no event-head gradient and nonzero auxiliary backbone
  gradients when all primary labels are hidden.
- A first checkpoint identity used torch's version subclass; it was converted
  to a plain string before verification to keep `weights_only=True` reloads
  within tensor/basic-value checkpoint types.

## Human diagnosis and implementation

Aditya supplied the scientific direction, approved starting with grouped
trajectory evaluation, and requested Sunil's previous fitting flow. The prior
decision excludes task 4 downstream while preserving its publication. No human
implementation, code review or new model-result diagnosis is recorded here.
The proposed task-held-out follow-up remains separate pending team direction.

## Verification and evidence

- Actual frozen eligible membership: **647 train / 137 validation / 139 test
  videos**, grouped into **315 / 68 / 67** initial states. Task 4 is excluded.
  The [standalone split audit](../experiments/libero-grouped-split.md) records
  exact source revision/hashes, window counts, budget membership and limits.
- Metadata audit found 923 distinct eligible video hashes and no exact hash
  crossing the three splits. This did not re-download or inspect video payloads.
- CPU tests use actual tiny encoded videos, fake width-8 features, the real cache
  writer/reader, all four optimizer/reload gates, twelve fits, sealed test,
  resumption and tampered-selection rejection. They establish implementation
  behavior, not real-video model quality.
- Full optional CPU suite: **326 passed, one optional Lightning skip in 18.75 s**.
  CUDA was hidden and Hub offline. The existing multiprocessing worker check
  ran outside the socket-restricted sandbox.
- Isolated core-only suite: **175 passed, 21 optional skips in 5.36 s**.
- W&B 0.31.2 initialized/logged/finished an explicitly marked offline SDK fixture
  under ignored `outputs/libero-wandb-contract/`. No online training run or
  dataset quality claim was made by that check.
- All four offline lock checks and shell syntax/whitespace checks passed.
- Reproducing the freeze from the pinned metadata produced byte-identical output
  (`cmp` passed). Final production-size CPU forward/backward checks covered all
  four architectures at [B,2,1024] with three future offsets. Cached tensors stay
  on CPU, and an exclusive fit lock prevents concurrent resume writers.
- Final focused tests after report-formatting changes: **15 passed in 3.94 s**.
- Committed implementation/protocol as
  `4ba02824fe29b8e1203d8e5eb350b4fa35879a55`, pushed
  `codex/libero-grouped-forecasting`, and opened PR #36 against main. The PR
  contains the frozen split evidence and an explicit handoff for the unexecuted
  pretrained GPU stages. This follow-up records publication, not a merge or
  server dispatch. Remote CI success is not claimed in this file.

## Remaining limitations

No real pretrained LIBERO embeddings are present locally and Aditya has no GPU
access. Real single-video overfitting and the requested held-out four-model
comparison must be executed by Sunil's GPU agent using the committed handoff;
no successful real-data fit, test score or W&B training curve is claimed here.
The complete local CPU workflow uses deliberately tiny fixture models/data.
The real protocol starts from the final synthetic model sizes, uses one seed,
and does not establish statistical significance or unseen-task generalization.
The existing `.DS_Store` change and ignored credentials remain excluded.
