# Forecasting model implementation tickets

The proposal asks whether temporal context and an auxiliary future-embedding
objective help anticipate sparse events. These tickets deliver architectures
and verification on synthetic CPU tensors. Aditya owns data. Event definitions,
dataset selection, horizon choices and model-size selection remain open.
See the [project proposal](https://github.com/sunildkumar/cv_final_project/blob/codex/import-project-proposal/docs/project-proposal.md)
and the [video pipeline PR](https://github.com/sunildkumar/cv_final_project/pull/6).

## Shared input and output contract

- Use cached clip embeddings from the frozen 300M V-JEPA 2 ViT-L encoder
  (`facebook/vjepa2-vitl-fpc64-256`). The model code works on embeddings directly.
  The default embedding width is 1,024. Accept a constructor override for synthetic
  tests and read the cache width at integration time.
- A batch of observed embeddings has shape `[B, S, D]`, with `S >= 1` completed
  clips ordered from earliest to latest in one episode. The last clip defines the
  cutoff. Each event predictor returns one raw logit per batch row, shape `[B]`,
  for the event within a caller-selected horizon. Training code will own label
  construction, loss and any conversion to probabilities.
- The cache keeps future targets separate at `[B, K, D]`, with a `[B, K]`
  validity mask. A future offset runs from the cutoff to the first frame of the
  target clip. Offset selection and masking belong in later training code.
- Keep constructor settings explicit and test at least two different widths and
  depths. Use deterministic tensors on CPU, verify finite output and backward
  gradients, and cover invalid shapes or constructor settings. Run the CPU model
  tests with the video pipeline's `encoder-cpu` extra and keep core CI working
  without the extra.

## M1 — Current-clip MLP

**Dependencies:** Shared embedding contract. Can proceed with synthetic tensors.

Implement `CurrentClipMLP`, a classifier that selects the last embedding and maps it to
an event logit. Start from LayerNorm, a 128-wide hidden layer, GELU, dropout and a
scalar output. Expose hidden width, number of hidden layers and dropout in the
constructor. Preserve the batch axis when `B=1`.

**Acceptance:** Check output shape for single and multiple samples, verify that
changing earlier embeddings leaves the logit unchanged in evaluation mode, and
run a synthetic backward pass for two width/depth configurations.

## M2 — Causal GRU

**Dependencies:** Shared embedding contract. Independent of M1 implementation.

Implement `CausalGRU`, a unidirectional GRU over the clip history and an event head on the
final state. Expose recurrent hidden size, layer count and dropout. Document
how dropout behaves with one recurrent layer. Provide `encode_history` for the
sequence of recurrent states, and expose the event head for M3. Each independent
window starts from fresh recurrent state.

**Acceptance:** Check output shape at different widths, depths and sequence
lengths. Check that prefix states are unchanged when later clips are perturbed,
and that the final prefix state matches encoding that prefix alone. Verify
gradients through both the recurrent backbone and event head.

## M3 — GRU with future-embedding prediction

**Dependencies:** M2's reusable backbone and event head.

Implement `FutureEmbeddingGRU` by composing a `CausalGRU` supplied by the caller.
Reuse its history encoder and event head. Add an auxiliary MLP from the same
final recurrent state to `[B, K, D]` predicted embeddings. Configure head width,
number of hidden layers, dropout and number of future offsets in the constructor.
The event logit stays `[B]`. Both outputs depend only on the observed clips.

**Acceptance:** Check both output shapes for one and multiple offsets. With
matched baseline weights and dropout off, check that the event logits match M2.
Verify that a dummy auxiliary loss reaches the auxiliary head and the shared GRU
without sending gradients into the event head. Verify the event loss reaches the
GRU and event head. Synthetic scalar losses are enough for this check.

## M4 — Causal transformer

**Dependencies:** Shared embedding contract. Separate from the GRU implementation.

Implement `CausalTransformer` with an input projection, positional information,
causal self-attention and an event head at the final clip. Expose `encode_history`
for the sequence of encoded states. Expose model width, layer count, attention head
count, feed-forward width, dropout and the supported maximum history length in
the constructor. Validate head divisibility and document the context limit.

**Acceptance:** Check that changing clips after a cutoff leaves encoded states
through that cutoff unchanged in evaluation mode and that a prefix matches an
independent forward pass on the same prefix. Check one-clip and multi-clip
event outputs, backward gradients and invalid head or context configurations.

## Use the model modules

```python
import torch

from cv_final_project.models.clip_mlp import CurrentClipMLP
from cv_final_project.models.future_gru import FutureEmbeddingGRU
from cv_final_project.models.gru import CausalGRU
from cv_final_project.models.transformer import CausalTransformer

observed = torch.zeros(2, 3, 1024, device="cpu")
clip_logits = CurrentClipMLP()(observed)
gru_logits = CausalGRU()(observed)
transformer_logits = CausalTransformer()(observed)
joint_model = FutureEmbeddingGRU(CausalGRU(), num_future_offsets=2)
joint_logits, future_embeddings = joint_model(observed)
```

All event outputs are raw logits with shape `[B]`. The wrapper retains the
supplied GRU instance and shares its parameters. Give it a separate GRU instance
for independent fits of M2 and M3. The auxiliary output has shape `[B, K, D]`.

Run `make test PYTEST_ARGS="-q"` for the core suite and
`make test-encoder PYTEST_ARGS="-q"` to include the model tests on CPU.

## Scope shared by all four tickets

This round covers modules, focused CPU tests and usage notes. Data collection,
encoder execution, training loops, experiments, ablation sweeps, model selection,
GPU work and deployment belong in later tickets. Width and depth settings expose
the controls for later validation-based ablations. Synthetic checks establish
implementation behavior only.
