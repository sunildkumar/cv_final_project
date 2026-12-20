# 2026-12-19 — Bottle inputs

## Work and tooling

Codex revised two sentences in Section 4.1 to distinguish the simulator
measurements used for labeling from the video provided to the models.

## Agent failures and corrections

The earlier wording switched to future tense in a description of a completed
experiment. The revision uses past tense throughout those sentences.

## Human diagnosis and implementation

Sunil reviewed the independent feedback and approved the revised wording.

## Verification and evidence

Codex ran `git diff --check`, rebuilt the paper with `tectonic --only-cached
main.tex`, and checked the extracted PDF text on page 5. References still
start on page 10. Tectonic reported BibTeX warnings.

## Remaining limitations

This was a prose edit. No experiments were rerun.

## Section 5.1 follow-up

Sunil approved describing tipping as an indicator of failure. The prior
sentence conflated the probe's instantaneous tilt label with the sustained
tilt required by the failure rule. Codex revised the sentence, rebuilt
with Tectonic, and verified the text on page 7 and references on page 10.
