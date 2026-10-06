# Predicting Sparse Events from Streaming Video

- **Team:** Sunil Kumar and Aditya Jain (Aditya's NetID: `aj4740`).
- **Course:** NYU Computer Vision, Fall 2026.
- **Project category / format:** To be decided (application/demo or research).
- **Project track:** Agent Track.
- **Source:** Latest team proposal supplied on October 6, 2026; cleaned into
  Markdown for durable repository context.

This document describes proposed work, not an implemented system or completed
experiments. The primary application domain and dataset remain undecided. Use
the [agent instructions](../AGENTS.md) for repository workflow and course guidance.

## Abstract

We propose to build a system that predicts sparse future events from a continuous
video stream and updates its prediction in near real time.

This matters in applications where a prediction is most useful while an event is
still developing, such as alerting to a possible manufacturing failure or tracking
the chance of a goal during a live sports broadcast. Unlike a model that classifies
isolated clips after the fact, our system will maintain context as new frames
arrive and estimate how likely an event is within a future time horizon.

We have not yet decided which application domain offers the best data and
evaluation.

Our current plan is to use V-JEPA as a frozen spatiotemporal encoder and train a
smaller causal model over its embeddings. The model will learn to predict both
the probability of the target event and the V-JEPA representation of a short
segment several seconds in the future. We will test whether this additional
future-prediction objective improves event prediction when event labels are
limited, while remaining fast enough for a streaming demo.

## Problem statement and motivation

Most frames in a long video are not directly informative about a rare event.
For example, only a small fraction of a soccer match occurs shortly before a goal,
and most manufacturing video may show normal operation. A model trained only to
classify whether an event will occur may therefore receive very little useful
supervision. An offline system that recognizes the event only after it has
happened cannot provide a useful live alert. We instead want a model that
processes the stream incrementally, carries relevant context forward, and updates
its prediction with low enough latency to be used while the video is unfolding.

Our main question is whether predicting the general future state of the video can
help with this problem. We will divide the incoming stream into short segments of
consecutive frames so that the model can update its state and predictions as each
segment arrives.

Instead of learning only from rare goal or failure labels, the model could learn
from every segment with available future context by trying to predict the
representation of another segment several seconds later. We are interested in
whether this improves event prediction, especially when only a small number of
event labels are available. The system will operate causally: each prediction can
use only video that has already occurred.

## Methodology

### System architecture

Use a pretrained V-JEPA model as a frozen video encoder. It converts each short
video segment into an embedding. A small causal model, probably a GRU or causal
transformer, processes these embeddings over time and maintains a summary of the
stream. The supplied references point to V-JEPA 2; the exact encoder version,
checkpoint, segment length, and embedding representation still need to be chosen.

At prediction time $t$, the current segment must contain only frames observed
through $t$. Future segments provide training targets, not inference inputs.

### Prediction heads

Train two outputs from the temporal model:

1. **Event head:** outputs $\hat{p}^{(h)}_t$, the predicted probability that the
   target event will occur within the next $h$ seconds, using only video observed
   through time $t$.
2. **Future-prediction head:** outputs $\hat{z}_{t+h}$, the predicted V-JEPA
   embedding of a future video segment. Its training target $z_{t+h}$ is produced
   by the frozen encoder for that future segment.

Here, $t$ and $h$ refer to time in seconds; the precise alignment of segment
timestamps and event-label boundaries remains part of the task definition.

### Model comparison

| Model | Inputs and temporal context | Training objectives |
| --- | --- | --- |
| **1: Current-segment classifier** | Only the current V-JEPA segment embedding. | Event prediction. |
| **2: Temporal-memory baseline** | Updates a learned state from the previous state and the new segment embedding, then predicts the event from that state. | Event prediction. |
| **3: Temporal memory with future prediction** | Keeps Model 2's temporal state and event-prediction components, and adds a head that directly predicts the future V-JEPA embedding. | Event prediction plus future-embedding prediction against the frozen encoder's actual future embedding. |

### Low-label experiment

Remove event annotations from a controlled fraction of the training examples.
Model 3 may still use all training video with available future context for the
self-supervised future-embedding objective, while applying event loss only to the
labeled subset. This tests whether future prediction improves label efficiency
without increasing the amount of raw video.

### Training objectives

Models 1 and 2 use weighted binary cross-entropy or focal loss for the sparse
event target. Model 3 adds a future-embedding loss between $\hat{z}_{t+h}$ and the
frozen encoder's future embedding $z_{t+h}$:

$$
\mathcal{L} = \mathcal{L}_{\text{event}} + \lambda\mathcal{L}_{\text{future}}.
$$

Initially use L1 or cosine distance for $\mathcal{L}_{\text{future}}$, then compare
if useful. The loss choice and weighting $\lambda$ are not yet fixed.

### Stretch goal: probabilistic event timing

Instead of only a binary "within horizon" target, predict a categorical
distribution over time-to-event bins, for example $[0,5]$, $(5,10]$, $(10,15]$
seconds, and "no event within 15 seconds," with a four-way softmax.

### Evaluation

Use average precision, event-level precision and recall, false alerts, and lead
time (how far before an event the model first makes a correct prediction). Also
report training losses and validation curves, and measure causal inference
latency. Check for shortcuts such as scoreboards, replays, camera cuts, or
dataset-specific visual cues. If feasible, build a replay-based streaming demo
that displays the prediction over time.

Alert thresholds, event matching, false-alert reporting units, and the latency
measurement protocol still need to be defined before comparing models.

## Datasets

Choose the primary domain using data access, annotation quality, event frequency,
and the availability of continuous pre-event context. Scope one domain as the main
study and treat a second domain as a stretch goal.

### Manufacturing and procedural video

Candidates include [IPAD](https://ljf1113.github.io/IPAD_VAD/),
[IMPACT](https://diwen.ai/IMPACT/),
[IndustReal](https://github.com/TimSchoonbeek/IndustReal),
[ATA](https://usa.honda-ri.com/ata), and
[Assembly101](https://assembly-101.github.io/). These are candidates to assess,
not confirmed sources of suitable failure-anticipation labels.

Real manufacturing footage with suitable failure annotations may be limited,
so a fully synthetic dataset may be the best option.
[ManiSkill](https://maniskill.readthedocs.io/en/latest/tasks/table_top_gripper/)
would let us generate controlled successful and failed assembly trajectories with
exact event timing, state, and failure labels. The specific simulation task and
failure-generation protocol remain to be designed; simulation-to-real transfer
would remain a limitation.

### Sports video

Candidates include SoccerNet and hockey data. SoccerNet has an
[action-anticipation benchmark](https://arxiv.org/abs/2504.12021).
[UniSoccer](https://jyrao.github.io/UniSoccer/)'s
[SoccerReplay-1988](https://huggingface.co/datasets/Homie0609/SoccerReplay-1988)
contains 1,988 full matches (1,488 train, 250 validation, 250 test), 24 event classes
with second-level annotations, and commentary. Its access terms include an
NDA/noncommercial license, and full video files may require separate access.
Dataset access still needs to be confirmed for this project. No specific hockey
dataset has been selected.

## Project plan

The plan is organized by phases; calendar dates and compute requirements have
not yet been specified.

### 1. Data and feasibility

Choose the primary domain and dataset based on access, event frequency,
annotation quality, and availability of continuous pre-event context. Build the
causal data pipeline and verify that the task can be evaluated without future
leakage. If suitable real manufacturing data is unavailable, switch to synthetic
ManiSkill data or sports video.

**Deliverable:** finalized task definition, dataset, train/validation/test splits,
and evaluation protocol.

### 2. Baseline streaming system

Extract frozen V-JEPA features and implement the current-segment and
temporal-memory baselines. Establish event-prediction accuracy, inference latency,
and simple non-temporal baselines before adding the future-prediction objective.

**Deliverable:** working causal pipeline and results for Models 1 and 2.

### 3. Future prediction and controlled experiments

Add the future-embedding objective and compare Model 3 against the baselines.
Run the central ablations: forecasting horizon, amount of labeled data, temporal
memory, and contribution of the future-prediction loss. If time permits, add the
probabilistic event-timing head.

**Deliverable:** main benchmark table and evidence for whether future-state
prediction helps.

### 4. Integration, evaluation, and presentation

Build the streaming demo and complete failure analysis, shortcut checks, latency
measurements, and qualitative examples. Package the code and prepare the final
report and presentation.

**Deliverable:** final demo, reproducible results, and analysis of when the
approach succeeds or fails.

## Expected outcomes

- A causal model that updates a live event prediction as video arrives.
- A controlled comparison among a current-segment classifier, a temporal-memory
  model, and the same temporal model with an auxiliary future-embedding objective.
- Forecasting-horizon experiments, initially around 2, 5, and 10 seconds.
- A low-label experiment measuring whether the auxiliary objective makes better
  use of unlabeled video.
- If time permits, a probabilistic event-timing head over time bins.
- A streaming replay demo plus latency, failure, and shortcut analysis.

These are planned outcomes; improvement from the auxiliary objective and
near-real-time feasibility are hypotheses to test.

## Open decisions and risks

- **Project format and scope:** application/demo versus research remains open;
  one primary domain is preferred, with a second domain as a stretch goal.
- **Data and target event:** select the domain, dataset, event definition, and
  splits after checking access, annotations, event frequency, and pre-event context.
  Real failure footage may be unsuitable or unavailable; synthetic data adds a
  simulation-to-real limitation, and sports broadcasts may contain shortcuts.
- **Model details:** choose the V-JEPA version/checkpoint, segment duration and
  sampling, embedding representation, GRU versus causal transformer, temporal
  context, event loss, future loss, and loss weight.
- **Experiment protocol:** define labeled fractions and annotation removal,
  horizons, causal segment alignment, alert/evaluation rules, and latency targets.
- **Resources and schedule:** hardware, storage, feature-extraction cost, training
  budget, and calendar milestones remain unspecified.
- **Stretch goals:** probabilistic timing and second-domain generalization depend
  on the feasibility of the main study.

## Questions / requests for feedback

1. Is the proposed contribution—testing whether future-embedding prediction
   improves causal sparse-event anticipation—appropriately scoped and distinct
   enough?
2. Should the project focus entirely on one domain, as currently preferred, or is
   a second-domain generalization test worth the added scope?
3. Which domain offers the strongest feasible study: sports broadcasts or
   manufacturing/anomaly video?

## References

- [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985).
- [Official V-JEPA 2 implementation](https://github.com/facebookresearch/vjepa2).
- [Action Anticipation from SoccerNet Football Video Broadcasts](https://arxiv.org/abs/2504.12021).
- [UniSoccer project page](https://jyrao.github.io/UniSoccer/).
- [SoccerReplay-1988 dataset page](https://huggingface.co/datasets/Homie0609/SoccerReplay-1988).
- [IPAD: Industrial Process Anomaly Detection Dataset](https://ljf1113.github.io/IPAD_VAD/).
- [IMPACT project page](https://diwen.ai/IMPACT/).
- [IndustReal repository](https://github.com/TimSchoonbeek/IndustReal).
- [ATA dataset page](https://usa.honda-ri.com/ata).
- [Assembly101 project page](https://assembly-101.github.io/).
- [ManiSkill table-top gripper task documentation](https://maniskill.readthedocs.io/en/latest/tasks/table_top_gripper/).
