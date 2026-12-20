# Paper outline

Plan for readers familiar with ML and computer vision who are new to the project.
Aim for about one page each in Sections 2 and 3 and about four pages across
Sections 4 and 5. Use the remaining space for the abstract, introduction,
discussion, contributions, and related work. Keep the paper under nine pages,
excluding references and the Agent Log.

## Abstract

- Compress the question, controlled and robotic settings, main comparison, and
  measured takeaway. State where the observed benefit of predicting future
  representations was limited.

## 1. Introduction

- Motivate a robot monitor that can warn about failure while there is still time
  to intervene. Introduce the difference between forecasting a future event
  directly and forecasting a future visual representation before decoding it.
- Frame the progression from controlled motion to robotic failure anticipation,
  then to testing and diagnosing representation forecasting. Preview the main
  contributions and state the Agent Track.

## 2. Can we learn to predict the future in a controlled environment?

- **Question and hypothesis.** Can a frozen V-JEPA 2 representation support
  future-position prediction on synthetic motion? Explain why position should
  be recoverable and why a future-representation objective might help.
- **Method.** Define the synthetic motion, observed and target frames, position
  supervision, and pixel error. Describe the four heads and how their
  comparisons test readout capacity and auxiliary supervision.
- **Experiments and results.** Compare the four heads on matched data. Show
  position accuracy and the effect of capacity, then quantify the weak gain from
  the auxiliary objective. Give the horizon and units for the comparisons.
- **Interpretation and next question.** Explain what the controlled test
  establishes about forecasting motion. Ask whether the same approach can
  anticipate a policy's failure in a robot rollout.

## 3. Can we anticipate robotic failures?

- **Question and hypothesis.** Can the observed prefix of a LIBERO rollout
  predict eventual outcomes? Explain why early cues might depend on the task
  and when a failure first becomes visible.
- **Method.** Introduce the pi0 policy and rollout data. Define the multitask
  completion and drawer-timeout settings, forecast times, and the distinction
  between visible failure onset and the eventual timeout label.
- **Experiments and results.** Compare the completion and drawer analyses with
  their splits and baselines. Relate performance by horizon to when failure
  becomes visible. Flag the limits of interpreting late discrimination as
  early warning.
- **Interpretation and next question.** Identify what the findings support at
  actionable lead times. Motivate a focused task with simulator-timed events
  for measuring whether predicting future representations improves forecasts.

## 4. Does predicting future visual representations help?

- **Question and hypothesis.** Test whether predicted future visual features
  improve first-event forecasting over recent observations alone. Explain why
  future-state cues could help distinguish outcomes with similar prefixes.
- **Method.** Define the continuous bottle task, the 16-frame observed window,
  and the first simulator-labeled event in the following two seconds. Explain
  what the current, predicted-future, and oracle-future models see, and identify
  training supervision and the inputs available at inference.
- **Experiments and results.** Lead with the matched current, predicted, and
  oracle comparison. Use the architecture, supervision, horizon, and latest-frame
  ablations to identify what drives observed changes. Extend evaluation to
  streaming and Qwen, with run status, coverage, and comparable metrics tied to
  the available evidence.
- **Interpretation and next question.** Use the gap between predicted and oracle
  features to ask where useful information might be lost. Explain what the
  ablations establish and what remains open.

## 5. Why doesn’t predicting the future help more?

- **Question and hypothesis.** Ask whether task-relevant physical errors explain
  the limited forecast gain. Explain how a prediction can be globally close in
  embedding space while losing evidence about an event.
- **Method.** Describe the physical state probes, oracle interpolation, global
  and task-relevant error measurements, and analysis by event subtype. Define
  what the interpolation varies and what it holds fixed.
- **Experiments and results.** Use probes and interpolation to test sensitivity
  to representation error. Compare global error with task-relevant error and
  show where subtype results agree or differ. Report null effects and the
  uncertainty relevant to each claim.
- **Interpretation and next question.** Evaluate alternative explanations such
  as readout limitations or cues already available in observed frames. Identify
  which explanations the diagnostics support and which require further tests.
  Carry those limits into the discussion of failure monitors.

## 6. Discussion and conclusion

- Synthesize what the experiments establish about direct event forecasts and
  forecasts based on predicted visual features. Discuss actionable lead time,
  generalization limits, and open questions supported by the diagnostics.
- State the paper's contributions. Include the individual contributions of both
  teammates and verify their descriptions with them.

## 7. Related work

- Position the study among JEPA and predictive representations, visual
  anticipation, action-conditioned prediction, and robot failure monitoring.
  Connect each area to the specific question tested here.

## References

- Include cited work and resources needed to interpret the experimental setup.

## Agent Log appendix

- Assemble the appendix from the per-PR Agent Logs. Include division of work,
  documented failures and corrections, and evidence of verification.
