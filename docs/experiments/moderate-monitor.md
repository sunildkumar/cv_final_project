# Can the monitor recognize a breakdown beyond initial scene risk?

## Prespecified design

Compare a static DINOv2 reset-image MLP with latest-image DINOv2, eight
V-JEPA 2 heads and an elapsed-time lookup. A static score cannot localize
onset. Compare AP at matched times and distinguish premature alarms from
timely detections. Retain the original [monitor results](task3-monitor.md)
unchanged and fit only the new reset control there. Comparisons across
collections are descriptive. The original held-out results were already known.

Use the moderate collection's 200 scenes with five attempts each, split by
scene ID into 140 train, 30 validation and 30 test scenes. Follow the
[original protocol](task3-monitor.md) for every setting including zero shift,
active 16-frame cutoffs, seed 2026, balanced episode/class loss, auxiliary
targets, 100 epochs maximum, patience 12, first maximum validation AP and
the validation threshold targeting at most 5% successful-rollout alarms.
Seal all selections within each collection before scoring its test set.
Exclude unresolved timeouts and report missingness. Gemini timings are
provisional retrospective judgments. Include misses in deadline metrics.
Report all models and use validation AP for any headline selection.

Reset uses the same 384-wide two-layer MLP as latest-image DINO. Compute
one logit per episode and reuse it at all eligible times, including during
training. Moderate uses the raw reset image. The original control shares
the decoded first frame from attempt zero within each scene to avoid
attempt-specific compression artifacts. Image quality differs across cohorts.
The pooled early metric through frame 191 only includes active clips.
Check how many episodes remain at each time before assuming a common prefix.

## Reproduction

From this checkout on Bumbershoot, use a fresh output directory and W&B
credentials. Run the following shell function once per collection. Workers
may shard matrix calls with --only after the first plan exists.

```sh
uv sync --project training --locked --extra cu128
export OMP_NUM_THREADS=2
run() { uv run --project training --no-sync --env-file "$HOME/cv_final_project/.env" python "$@"; }
campaign() {
  out=$1 cache=$2 labels=$3 device=$4
  shift 4
  run scripts/task3_matrix.py fit --device "$device" --target monitor --output "$out" --cache "$cache" --labels "$labels" "$@"
  run scripts/task3_monitor_audit.py "$out" "$cache/vjepa/manifest.jsonl" "$labels" --freeze-selections
  run scripts/task3_matrix.py test --device cpu --target monitor --output "$out" --cache "$cache" --labels "$labels" "$@"
  run scripts/task3_monitor_audit.py "$out" "$cache/vjepa/manifest.jsonl" "$labels"
}
c=~/cv-task3-moderate-cache/outputs
campaign outputs/original-reset ~/cv-task3-cache/outputs/production ~/cv-task3-pilot/outputs/gemini326/labels.jsonl cpu --reset only --reset-manifest "$c/original/reset/manifest.jsonl"
campaign outputs/moderate "$c/production" ~/cv-task3-moderate/outputs/annotations/labels.jsonl gpu --reset include
```

## Results

### Original reset control

Run from e2a222b on Bumbershoot 1 CPU. Raw outputs live at
`~/cv-task3-moderate-training/outputs/original-reset`. The reset manifest
SHA-256 is 5d0a5c55bdca16d939d21de162f2bc287a5f5d91313a6b9cb3ce6afbbb34f6e8.
All other original inputs and missingness match the prior report.
A two-epoch engineering run used the historical smoke.jsonl with
`--monitor-smoke` and a separate output. It passed validation auditing
on 45 internal episodes and never scored test.

The [fit](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/8sr77t67)
reached validation AP 0.3941. Threshold 0.585508704185486 alarmed on
3/101 validation successes. On [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/xv5e2pws),
AP was 0.3910 across 2,910 windows (36.5% positive). AP through 9.55 s
was 0.1043. Mean AP across 31 matched times was 0.5532, close to the
clock's 0.5442 and below latest-frame DINO's 0.7811 and the original
validation-selected video GRU's 0.8111.

Three of 100 successes alarmed. Two of 46 timed failures alarmed, both
prematurely. The remaining 44 never alarmed. Thus no first alert identified
onset. Counting already-active alarms gives a misleading detected-only
median delay of 0.35 s. All scores tied within each held-out scene.
Four unresolved test timeouts were excluded.

### Moderate collection

Production uses e2a222b and the same shared checkout, under
`outputs/moderate`. GPU fits used BS1 indices 0–3 and BS2 indices 0–1.
The exact revision, cache paths, training lock, device and checkpoint hashes
are recorded alongside predictions, alerts and per-time scores. The following
SHA-256 digests identify the inputs.

| Input | SHA-256 |
|---|---|
| Collection plan | f3e23acb9c0542bcbe96063ed89896fc92bf12e8773db27bdfe5322bc869f5b9 |
| Provisional annotations | b454a9a3538b494919f3f64c12819e72879243115007e7ea9a1ed581f20b0711 |
| V-JEPA manifest | f27d3414a7d1a55b5d28889704899b625811a6e13ae0b8ffbe872458c79c7262 |
| Latest DINO manifest | cf9cd206045ff844c64e0d6cb9ae44770ea1cb7647f24041dcfd10f046b4e1e0 |
| Reset DINO manifest | 045578969b9066377618d727e1aea32e9eb01a3aa10af2a462f14db3ce4bb6b0 |

| Split | Simulator successes | Timed failures | Excluded timeouts |
|---|---:|---:|---:|
| Train | 206 | 461 | 33 |
| Validation | 44 | 101 | 5 |
| Test | 44 | 98 | 8 |

Every included episode contributes all 12 early cutoffs through 9.55 s.
Every timed failure has at least one eligible post-onset observation.
Exclusions are selective. Gemini judged 43 of 46 unresolved timeouts
successful, including all eight excluded test episodes. Simulator timeouts
can look successful under the visual criterion. Results condition on a
usable annotation and may overstate performance on visually ambiguous cases.
Only two validation successes may trigger an alarm under the 5% rule.
A single additional successful test rollout alarming moves its rate by
2.27 percentage points. Test rates can exceed the validation target.

Suffix 1 adds auxiliary prediction. Epochs are one-based. Thresholds are
rounded for display. The second table counts successful alarms among 44
successes and all other events among 98 timed failures. Premature and
detected can overlap. A clean first alert occurs at or after onset without
an earlier alarm. The three-second clean count also requires that first alert
within three seconds. Capped delay assigns three seconds to misses and
truncates longer delays there, using the first post-onset positive even if
the model already alarmed. That statistic alone can reward premature alerts.

| Model | Epoch / total | Val AP | Test AP | Early AP | Matched-time AP | Threshold | Val false alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| clock | — | 0.9532 | 0.9483 | 0.4755 | 0.6341 | 0.96444 | 2 |
| [reset-mlp-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/kl3fhmk3) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/o4nip50h) | 5/17 | 0.5921 | 0.6701 | 0.2724 | 0.6854 | 0.50178 | 2 |
| [dino-mlp-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/duia2iym) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/pspaa8wa) | 24/36 | 0.9835 | 0.9749 | 0.8219 | 0.7803 | 0.98491 | 2 |
| [vjepa-mlp-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/6gmzf2u8) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/1zei1gly) | 34/46 | 0.9859 | 0.9780 | 0.8135 | 0.7830 | 0.91412 | 2 |
| [vjepa-mlp-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/afswebwr) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/pxs10p2m) | 30/42 | 0.9859 | 0.9778 | 0.8433 | 0.7922 | 0.94326 | 2 |
| [vjepa-rnn-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/9vxei1ip) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/5o7c38um) | 54/66 | 0.9895 | 0.9856 | 0.8655 | 0.8075 | 0.93405 | 2 |
| [vjepa-rnn-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/iskl2p8w) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/edugqo1a) | 28/40 | 0.9890 | 0.9849 | 0.8680 | 0.8086 | 0.88613 | 2 |
| [vjepa-gru-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/uet3qe8f) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/eol977ms) | 38/50 | 0.9909 | 0.9844 | 0.8553 | 0.8053 | 0.47457 | 2 |
| [vjepa-gru-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/03n1jspc) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/upvtp61h) | 21/33 | 0.9904 | 0.9854 | 0.8767 | 0.8137 | 0.83697 | 2 |
| [vjepa-transformer-0](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/62ahw4yn) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/3nfi1a52) | 18/30 | 0.9878 | 0.9845 | 0.8451 | 0.7964 | 0.92201 | 2 |
| [vjepa-transformer-1](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/yuxx05yz) · [test](https://forge.coreweave.com/wandb/cv-final-project/libero-forecasting/runs/iqnjsi72) | 35/47 | 0.9894 | 0.9827 | 0.8773 | 0.8095 | 0.84042 | 2 |

| Model | False alarms | Premature | Detected | Missed | Clean first | Clean within 3 s | Median detected delay (s) | Capped delay (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clock | 3 | 1 | 98 | 0 | 97 | 0 | 11.40 | 2.97 |
| reset-mlp-0 | 0 | 13 | 13 | 85 | 0 | 0 | 0.55 | 2.67 |
| dino-mlp-0 | 2 | 6 | 86 | 12 | 81 | 14 | 5.45 | 2.70 |
| vjepa-mlp-0 | 2 | 11 | 95 | 3 | 84 | 29 | 3.55 | 2.37 |
| vjepa-mlp-1 | 3 | 7 | 97 | 1 | 90 | 27 | 3.75 | 2.43 |
| vjepa-rnn-0 | 3 | 7 | 98 | 0 | 91 | 35 | 3.35 | 2.37 |
| vjepa-rnn-1 | 3 | 7 | 98 | 0 | 91 | 36 | 3.95 | 2.32 |
| vjepa-gru-0 | 4 | 23 | 98 | 0 | 75 | 63 | 1.00 | 1.32 |
| vjepa-gru-1 | 2 | 8 | 98 | 0 | 90 | 45 | 2.45 | 2.09 |
| vjepa-transformer-0 | 3 | 5 | 98 | 0 | 93 | 17 | 5.20 | 2.62 |
| vjepa-transformer-1 | 2 | 8 | 98 | 0 | 90 | 48 | 2.35 | 2.05 |

### Interpretation

The plain GRU had the highest validation AP in both collections. All moderate
checkpoints and thresholds were sealed together before held-out scoring.
Training used 17,824 windows (10,846 positive), validation 3,907 (2,313)
and test 3,822 (2,266). The common prefix has 1,704 test windows with 370
positives. Matched-time AP averages 28 cutoffs equally. All reset scores
tied within each of 30 test scenes. See the separate
[matched-scene analysis](https://github.com/sunildkumar/cv_final_project/pull/56)
for a comparison controlling both scene and time. Data generation and
cache provenance are in [collection](https://github.com/sunildkumar/cv_final_project/pull/55)
and [encoding](https://github.com/sunildkumar/cv_final_project/pull/54).

The clock's pooled AP of 0.948 illustrates the danger of treating ongoing
rollouts as independent examples. Once most successes have ended, a late
clip is likely positive. The clock eventually flags every timed failure,
yet delivers zero clean first alerts within three seconds. The GRU delivers
63/98. This comes with 23 premature alarms and four false alarms among
44 successes (9.1%), above the nominal validation target. The auxiliary
GRU trades fewer premature and false alarms for fewer timely first alerts.
These are comparisons at independently calibrated operating points.
Differences in latency therefore reflect threshold choice as well as ranking.

In the original cohort the same plain GRU delivered 25/46 timely clean
alerts, similar to latest-image DINO's 26/46. In moderate scenes those counts
are 63/98 and 14/98 respectively. This makes temporal context worth pursuing,
but the cohorts differ in scene distribution, prevalence, excluded episodes
and threshold calibration. The encoder also differs between latest DINO and
the video models. Comparing the GRU against the video MLP holds the encoder
fixed. All results are single-seed and retrospective. No provisional onset
is assumed to be human ground truth.

The independent matched audit compared 1,104 positive/negative pairs in
26 moderate test scenes at identical times. The plain GRU ranked the positive
higher with concordance 0.856 versus 0.746 for latest DINO, an exploratory
paired difference of 11.0 percentage points (scene bootstrap interval
4.4–19.8). The video MLP reached 0.758. Clock and reset tie by construction.
This comparison removes scene and elapsed-time differences within each pair.
