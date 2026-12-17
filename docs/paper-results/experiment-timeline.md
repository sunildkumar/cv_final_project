# Experiment timeline

Entries follow approximate execution order. The [earlier results index](early.md) and [bottle results index](index.md) link to experiment reports and artifacts. AP means average precision, BA means balanced accuracy, and pp means percentage points.

## November — Synthetic motion

1. **S4 single-example fit** — The current-clip MLP, causal GRU, future-predicting GRU and causal Transformer each fit one synthetic example and reproduced their predictions after checkpoint reload.
2. **S5 encoder throughput** — One GPU cached 0.450 trajectories/s on 24 timed items. Warm throughput stayed nearly flat at batch sizes 2–8 while memory rose.
3. **S5 Lightning CUDA smoke** — Completed a one-step fit and one-item test.
4. **S5 accelerating shapes, 20 epochs** — At +3 s on 2,500 test trajectories, center errors were 2.9950/2.7796/2.8537/4.5262 px for MLP/GRU/auxiliary GRU/Transformer. Persistence scored 5.0576 px and quadratic centroid extrapolation 0.0396 px. Auxiliary GRU was 0.0741 px worse than GRU [0.0152, 0.1346].
5. **S5 sliding forecast replay** — Repeated causal forecasts over one fast test trajectory at overlapping cutoffs.
6. **S5 width/depth sweep** — Validation-selected MLP/GRU/auxiliary GRU/Transformer test errors were 1.6883/1.8624/2.0068/2.9680 px.
7. **S5 joint width/depth sweep** — The four test errors were 1.8210/1.7374/1.8971/3.4108 px.
8. **S5 balanced 2× capacity** — At 60 epochs the four test errors were 1.8616/1.7396/1.8282/3.3268 px.
9. **S5 extended training** — At 120 epochs the four test errors were 1.4751/1.5459/1.6701/2.3274 px.
10. **S5 240-epoch continuation** — The four test errors reached 1.3118/1.3141/1.3510/1.8868 px. The single-trajectory sliding replay used the same fast example.
11. **Synthetic video VLM pilot** — Among ten videos, Nemotron Super VL scored 8 at 26.12 px and Nano Omni scored 4 at 10.87 px, with only two in common. Gemma 4 scored zero requests after provider 429s. A paid Super VL probe exceeded the reasoning cap.
12. **Synthetic video VLM sweep, Dec 1–3** — The Dec 1 snapshot scored 988/990 Super VL and 941/990 Nano Omni videos. After resuming a dropped worker, the full test scored 2,498/2,500 at 28.4591 px and 2,351/2,500 at 25.0302 px. On the 2,349 common valid videos the means were 28.0200 and 25.0129 px.

## Late November–early December — LIBERO and drawer Task 3

13. **LIBERO pi0 collection and runtime pilots** — CUDA 12.8 passed BF16, NMS, EGL and simulator stepping. The collection retry produced six attempts with two successes, and independent launch on the second GPU qualified.
14. **LIBERO production collection** — Initial run stopped at 873 attempts. Continuation added 100 each for tasks 6 and 8. Final release held 1,073 attempts, 369 successes and 704 timeouts. Task 4 was excluded from learning after 19/150 successes.
15. **LIBERO grouped split and cache qualification** — The nine-task split had 647/137/139 train/validation/test videos. Four single-video CUDA fits and 48 shard receipts passed. Elementwise 3090/4090 parity failed, and the downstream acceptance probe covered eight negative windows.
16. **LIBERO nested-label forecast** — At +3 s on 2,708 test windows, 10/25/100% label budgets gave GRU macro-task AP .4771/.5594/.6564 and auxiliary GRU .4856/.5780/.6623. All paired intervals included zero. MLP scored .5134/.5829/.6457, Transformer .3934/.5395/.6167 and task prior .0848.
17. **LIBERO validation capacity sweep** — Joint 2× Transformer validation macro-task AP reached .78121 vs .77055 reference. Auxiliary GRU reference/2×/4× scored .72645/.75146/.73645.
18. **LIBERO Qwen3.6-35B-A3B pilot** — The run handoff reported .796 macro AP on 36 balanced validation clips using BF16 across four RTX 3090s. Primary prediction and scoring artifacts were unavailable for verification.
19. **Drawer action-noise pilot and production** — After an offline asset-fetch failure, the noise qualification ran 50 attempts. The 200-scene production run yielded 674 successes and 326 timeouts from 1,000 attempts.
20. **Drawer eager/batched encoder and training qualification** — Corrected scene replay gave approximate batch parity. Produced 20,405 aligned clips, and small pilot fits qualified training.
21. **Drawer native completion forecast** — At +3 s across 2,838 test windows, AP was .5271 clock, .8844 latest DINO, .9227 V-JEPA MLP, .9335 Transformer and .9362 auxiliary Transformer. Auxiliary Transformer gain included zero, while auxiliary GRU lost .0171 AP [−.0285, −.0073].
22. **Drawer eventual timeout from early clips** — On 150 test attempts, AP averaged .3333 clock, .7008 DINO, .7114 V-JEPA MLP and .7204 RNN over +0.8/+1.6/+2.4 s. Same-scene DINO/V-JEPA concordance was .7268/.7551, with an interval spanning zero for their difference.
23. **Drawer Gemini visible-onset review** — Recorded numeric retrospective onsets for 286/326 timeouts, including 46/50 test timeouts.
24. **Drawer original failure monitor** — V-JEPA GRU test AP .9798 and matched-time AP .8111 versus clock .8782/.5442. By onset +1 s, 30/46 versus 2/46 warned with 4/100 success alarms each. The three-case replay showed an early warning, silent success and false alarm.
25. **Drawer flow-noise diversity pilot** — Original/moderate/aggressive success counts were 66/25/6 per 100 attempts, with mixed outcomes in 14/10/3 of 20 scenes. The moderate setting went to production.
26. **Drawer moderate production and reset controls** — 294/1,000 successes and 660/706 numeric timeout onsets. Test support was 44 successes, 98 timed failures and eight unresolved timeouts. Matching by scene and time put static reset and clock at .500 pair accuracy.
27. **Drawer matched original/moderate monitoring** — Latest DINO, V-JEPA GRU and auxiliary GRU test pair accuracies were .914/.957/.919 on original and .746/.856/.844 on moderate.
28. **Drawer 0–4.8 s failure-horizon sweep** — At 3.2 s, original/moderate test pre-onset AP was .483/.530 vs DINO .390/.490 and clock .190/.362. Timely alerts were 17/46 and 46/98. On moderate, full-active scoring increased success alarms from 7/44 to 19/44 with the original threshold.
29. **Drawer raw-token cache** — Stored 27,042 grids. CPU replay failed 0.001 token tolerance despite identical preprocessed bytes. CUDA and pooled comparisons supported scoped reuse.
30. **Drawer initial raw/auxiliary/pooled forecast** — At 3.2 s, observed validation pre-onset AP .679/.684/.678. Both paired contrasts included zero. Auxiliary token MSE fell 34.5% vs copy, while training diagnostics showed overfit and weak auxiliary gradients.

## December 8–9 — Drawer overnight follow-ups and placement transfer

31. **Drawer development scaling and narrow-head controls** — Added 50 and then 90 training scenes. At 190 scenes the pooled MLP reached observed/active validation pre-onset AP .6694/.5885 and linear reached .5953/.4954. MLP observed gains leveled between 190 and 280 scenes.
32. **Drawer repeated-onset sensitivity** — Four of 101 validation repeat calls lost the numeric label and 13/97 numeric pairs shifted by over 3.2 s. Frozen warning scores varied with the annotation.
33. **Drawer global Gaussian soft labels** — Hard/robust-σ/SD-σ pooled MLP observed validation pre-onset AP .6621/.6555/.6534 and active AP .5567/.5474/.5524. Neither global softening improved ranking; σ values were 0.524 and 1.501 s.
34. **Drawer five-draw onset uncertainty and trajectory Gaussian fit** — At two alarms per 44 validation successes, hard→trajectory targets improved Gaussian squared error .0568→.0518 and empirical .0595→.0551 on 3,907 active windows. Gaussian first-warning credit .128→.142 but empirical .137→.130. The companion sensitivity rescored raw and pooled checkpoints against both onset distributions.
35. **Drawer pooled 1.6/2.4/3.2/4.8 s overnight sweep** — Twelve three-seed fits reached the sealed test. On common active support, 4.8 vs 3.2 s gained 13.3 pp timely warning credit [2.9, 24.6], 2.0 pp pre-onset AP [−0.3, 6.1] and 2.3 pp success alarms [0.0, 5.4]. The ≥0.8 s lead gain included zero.
36. **Drawer pooled 140/190/280-scene overnight sweep** — Three-seed test active pre-onset AP .435/.474/.488. Timely alerts rose 8.7/17.0/19.7 per 98, with 4.7/4.7/4.3 alarms per 44 successes.
37. **Drawer narrow pooled head control** — Reducing 25.2M→0.79M parameters gave single-seed test active AP .441 vs .454, with 15 vs 13 timely warnings and five success alarms each.
38. **Drawer raw data expansion controls** — Single-seed matched 4090 140→190-scene test active AP .460→.490, timely 10→17 per 98. Matched 3090 140→280 gain +.088 AP [.049, .122] with three additional success alarms.
39. **Drawer short-horizon raw pair and shallow model** — At 1.6 s auxiliary improved validation pre-onset AP .485→.511 but test active AP fell .345→.332. Common 3.2 s test warnings rose 12→20 per 98. One-block raw scored .456 active AP and four timely warnings.
40. **Drawer auxiliary-weight screen** — At λ=10/100, test token skill .360/.407. λ=100 gained .037 active AP [−.003, .076] vs matched raw with unchanged timely count.
41. **Drawer sealed three-seed raw/auxiliary attention** — On active test at 3.2 s, AP .442/.458, timely alerts 10.7/9.7 per 98 and success alarms 5.3/3.3 per 44. All 33 overnight fits completed under seven seals, with 223 paired interval rows independently reconstructed.
42. **Drawer future-token content audit** — Validation copy/λ=1/λ=100 token MSE 6.7560/4.4278/3.9977 and retrieval 59.08/66.56/70.08%.
43. **Drawer frozen decoder, refit and matched state probes** — Forecast tokens beat copying for future coordinates, with direct probes stronger than initial transfer. Held-out current-plus-hidden position error fell from 3.014 to 2.764 cm with λ=100, single seed across different upstream GPUs.
44. **Drawer direct physical-loss matched pair** — Direct and auxiliary models scored 3.897 and 3.901 cm over 3,471 validation forecast pairs.
45. **Bowl, bottle and book placement pilot** — Across 30 attempts/task, native completions were 21/28/17. Two-second continuation yielded stable released placement in 20/21, 27/28 and 0/17. Same-scene native 3.2 s contrasts were possible in 6/10, 2/10 and 7/10 starts.

## December 9 — Bottle release-aligned stability

46. **Goal 2 bottle collection** — From 1,000 attempts in 200 scenes, 427 had native success, 313 stable upright, 125 tips, 16 drops, nine other unstable placements and 537 missed grasps. 462 were forecast-eligible. The initial tmux launch failed to find uv.
47. **Release-aligned actual-future oracle** — At leads .2/.4/.8/1.6/2 s, test BA for current + actual vs current was 90.2/82.3/84.3/63.9/65.4% vs 64.2/63.4/59.2/55.5/50.0%. At .8 s the gain was 25.1 pp BA and 18.5 pp AP.
48. **Release-aligned cache and causal audit** — Built 7,309/1,485 dense train/validation pairs and 1,605/405 event pairs, verified exact clip identities and reproduced representative cutoffs after remuxing.
49. **Release-aligned residual MLP and Transformer** — Dense validation MSE .013646/.013099 vs .027538 persistence. At .8 s on 60 test attempts, BA/AP 60.4/74.6% MLP and 68.1/82.5% Transformer vs 59.2/77.2% current and 84.3/95.8% actual oracle. Forecast gains included zero.
50. **Release-aligned direct supervised Transformer** — At .8 s test BA/AP 67.7/78.0%. At 2 s it gained 14.8 pp AP [3.1, 28.1] over the current and forecast controls, with uncertain BA gain.
51. **Release-aligned staged fine-tuning** — On the reused test cohort, three leads selected epoch zero. At 2 s BA/AP 62.8/83.2%, gains of +12.8/+19.8 pp vs frozen. Comparisons with direct included zero.
52. **Release-aligned frozen oracle substitution** — At .8 s test BA/AP actual/identity/MLP/Transformer 84.3/95.8%, 51.3/76.4%, 67.2/79.8%, 57.5/74.9%. Similar MSE masked collapse of stable–unstable logit separation.
53. **Bottle expanded rollout collection** — Added 560 train scenes (2,800 attempts, 1,214 eligible, 855 stable) to reach 700. Collected and audited 150 fresh assessment scenes and 750 attempts. Recovered after an offline smoke failure.
54. **Expansion cache and historical baseline replay** — Stored 44,231 training rows and 1,869 validation rows. 3090/4090 MSE was close but unequal. Verified 402 historical anchor identities and pooled parity within 3.81e−6.
55. **Release-aligned probabilistic CVAE** — A longer toy run improved mode coverage. The 140-scene fit scored validation energy .081334 vs .156288 persistence and prior-mean MSE .013242 vs .027538. Its nominal 90% interval covered 82.7% at .8 s. Frozen oracle BA/AP was 71.05/90.21% using the CVAE mean feature vs Transformer 66.12/86.37%.

## December 15–16 — Continuous bottle forecasting and paper controls

56. **Current-state spatial probe** — On 1,485 validation clips, attention reduced bottle position error from 3.57 to 3.08 cm and rotation from 15.63° to 12.44°. FP16 parity failed the original strict tolerance but passed a rounding-bound audit.
57. **Grasp-radius audit** — In 850 development rollouts, raising 10→15 cm detected 178→412 of 447 missed lifts and raised three-miss cases from one to six. At 20 cm, 15 attempts remained unresolved.
58. **Continuous cache and confirmed-event audit** — Produced 85,105 train and 3,458 validation windows; 73 sampled reused rows matched bitwise. Corrected a missing publication index. A training rollout lifted after three detected misses.
59. **Two-second streaming oracle pilot** — Matched validation macro-F1 majority/elapsed/current/duplicate/actual 24.85/50.17/80.59/80.29/94.03%. Failure recall rose from 65.3% current to 91.5% actual.
60. **Two-second streaming model sweep** — Validation macro-F1 current/MLP/spatial Transformer/CVAE/guided MLP/direct grid 80.59/80.74/82.09/81.17/79.33/80.49%. All paired forecast gains over current included zero. CVAE had lowest feature MSE, .4192.
61. **Streaming frozen oracle transfer** — On the matched validation windows, duplication scored 71.10% macro-F1 and learned substitutes 78.62–80.99%. The direct grid fit reached 99.54% training F1.
62. **Matched spatial Transformer replication** — Three-seed validation macro-F1 global/direct/forecast 80.11/81.39/81.00%. Forecast minus direct −0.39 pp [−1.95, 1.21]. Direct fit showed validation CE rising .379→.823 after epoch five.
63. **Continuous width/depth and guide-loss sweeps** — Validation MLP standardized MSE .4049 at depth one vs .4337 at depth four. Guided MSE worsened from .4132 at β=0 to .4640 at β=1 and .4898 with added regularization, without a consistent guide gain.
64. **Continuous cross-fitting and outer validation** — Current/direct/MLP/guided/CVAE/Transformer F1 78.91/78.31/79.49/78.99/79.19/78.83%. All cross-fit minus conventional intervals included zero.
65. **Continuous horizon sweep** — Across .5/1/2/3/4 s, validation forecast–current macro-F1 differences −1.12/−0.86/+0.58/+0.07/−1.00 pp all included zero. Actual-future arms scored 85.19–93.77%. Failure precision fell at all five horizons.
66. **Spatial-grid prediction vs duplicate** — After recovering from a CUDA qualification failure, standardized MSE fell 1.1872→.5642; validation macro-F1 duplicate/forecast/actual 77.90/78.77/94.84%. The forecast–duplicate interval included zero.
67. **Physical state recovery** — At 2 s on validation, current/forecast/actual bottle position error 11.31/6.99/3.21 cm and grasp BA 44.45/76.45/97.21%. Terminal-tip tilt MAE 73.05°/73.79°/54.69°.
68. **Oracle-weighted MSE** — Three-seed validation uniform/shuffled/ordered macro-F1 79.12/79.37/79.44%. Ordered gained .323 pp vs uniform [.013, .640], with uncertain difference vs shuffled.
69. **PCA trajectory replay** — At the selected failure, the forecast replay reproduced archived MSE .4159426. Train-fitted PC1/PC2 explained 20.92/13.36%.
70. **Future tipping and cabinet-support probes** — On 1,429 validation windows, tip BA 59.65% current and 93.33% actual, with all learned gains uncertain. Support BA 75.82% current, 95.44–95.87% learned and 98.11% actual. The MLP found 274–280/298 support transitions vs 16 current.
71. **Time-matched trajectory cohort** — Within-trajectory distances were smaller than same-outcome between-scene distances by .04354 for successes and .03293 for failures at 2 s. The late-terminal cohort retained only five failure scenes, all tips.
72. **Scale3 collection and throughput pilot** — Dec 16 snapshot had eight sealed parts, 1,320 sealed and 1,439 logged attempts. Two Bumbershoot2 boards reached about 6.1 attempts/min. Floodcity boards 1/3 needed resets and 0/2 failed exact scene pairing.
73. **Oracle interpolation and residual geometry** — Fixed validation teacher MLP/identity macro-F1 79.37/71.86% without actual input, 91.32/87.69% at 50% actual, 93.77% each at 100%. Forecast projected MSE was 1.30080 vs 10.26455 per axis for persistence.
74. **Failure-specific reconstruction and elapsed-phase control** — Validation MLP MSE continue/fail/complete .402/.523/.292. Fail minus complete remained +.349 [.090, .843] after matching phase and terminal lead. Deterministic clock/current F1 61.19/78.91%.
75. **V-JEPA 2 predictor transfer** — One-seed validation macro-F1 duplicate/frozen/fine-tuned/scratch/actual 79.47/80.14/80.85/80.71/95.82%. Fine-tuned vs scratch +0.14 pp [−1.39, 1.52] despite lower MSE. Frozen MSE 4.53049 vs 1.18722 copy.
76. **Real video vs repeated latest frame** — Three-seed matched validation macro-F1 fell 80.11→74.71% global and 81.72→76.90% spatial. Two spatial real-clip replays selected different checkpoints, so the reported contrast uses same-hardware reruns.
77. **Matched-budget forecast vs direct supervision** — On the same validation rows, three-seed F1 80.40% forecast-pretrained vs 80.65% direct (−0.24 pp [−2.31, 1.94]). Updates matched and stage-one parameter counts differed.
78. **Streaming warning replay** — On 150 development attempts with a 10% success-alarm budget, current warned 49/88 failures and forecast warned 52/88 with 5/57 success alarms each. Gain +3.41 pp [−3.00, 10.84], median lead 0.85 s each among alerted failures. Gains at 0/5/20% budgets were +9.09/+13.64/−2.27 pp.
79. **Fixed-landmark comparison** — At first/1/2/3 s, development macro-F1 changes were +1.27/−2.54/+0.35/−1.73 pp with all paired intervals crossing zero.
80. **Qualitative rescue and degradation audit** — Sixteen selected cases covered eight decision strata, including an isolated correct fail without a persistent warning and an actual-future input that degraded one teacher prediction.
81. **Embedding error and decision audit** — Validation high vs low error-quartile accuracy fell 13.21 pp for global MSE and 31.77 pp for oracle-projected MSE. Within failures, both associations were uncertain.
82. **Failure subtype and phase** — Validation recall gain +4.45 pp across 352 failure windows, +6.12 [2.97, 9.78] for 256 unrecovered misses and −1.59 [−12.78, 7.69] for 84 tips. Pre-grasp continue false-fail rate rose 5.19 pp.
83. **Zero-shot Qwen3.5 video and latest-frame** — On 1,429 validation windows per arm, 0.8/2/4/9/27B video macro-F1 24.85/9.17/26.72/36.51/25.45%, and 4B still 24.83%. Best video arm 9B scored below elapsed time (50.17%), current MLP (78.91%), forecast MLP (79.49%) and actual oracle (94.03%). All arms had zero fail calls despite successful 6/6 echo probes for each 4B modality. Device visibility and driver-init failures preceded the completed evaluation.
84. **PAPER-07 development preflight** — Eight development clips passed cache parity and all 24 sampled CPU replay decisions matched. The one-time scorer reproduced −0.3856 pp [−1.9546, 1.2109] for forecast vs direct Transformer from archived development predictions.
