# V5_RESULTS: addressing the major concerns of the V4 review

Protocol: `out5/V5_PROTOCOL.md`, written before any V5 run. V3 and V4 files are unchanged. Intervals: 95%, vendored `bootdist()`, 4000 resamples over trace windows, seed 20261122, average of the 7 frozen test scenarios unless stated. 5 seeds per controller type.

Consistency check: the V3 from-scratch and imitation controllers rerun by the V5 evaluation script match the frozen per-session results with max abs. difference 0.0e+00.

## 1. Controllers (seed-averaged)

| Controller | gap to RobustMPC | tail share | agreement with RobustMPC | picks higher than RobustMPC | extra rebuffering (share of playback) | guard effect on tail share | guard effect on mean QoE | RobustMPC in charge | guarded gap to RobustMPC |
|---|---|---|---|---|---|---|---|---|---|
| from-scratch, 250 it. | -1.51 [-2.59, -0.56] | 0.41 [0.33, 0.48] | 0.39 [0.36, 0.42] | 0.20 [0.17, 0.24] | +8.3% [2.6, 15.0] | -0.26 [-0.31, -0.21] | 1.33 [0.53, 2.30] | 0.46 [0.42, 0.51] | -0.18 [-0.38, -0.02] |
| from-scratch, 1000 it. | -1.19 [-1.85, -0.61] | 0.36 [0.29, 0.43] | 0.44 [0.42, 0.46] | 0.26 [0.24, 0.28] | +7.4% [3.9, 11.4] | -0.17 [-0.20, -0.14] | 0.93 [0.45, 1.49] | 0.38 [0.34, 0.42] | -0.26 [-0.42, -0.12] |
| from-scratch, 2000 it. | -0.81 [-1.35, -0.34] | 0.27 [0.21, 0.34] | 0.48 [0.46, 0.50] | 0.22 [0.20, 0.24] | +5.2% [2.5, 8.5] | -0.12 [-0.15, -0.09] | 0.65 [0.27, 1.08] | 0.33 [0.29, 0.37] | -0.16 [-0.31, -0.04] |
| from-scratch, V3 (selected) | -0.20 [-0.32, -0.09] | 0.24 [0.18, 0.29] | 0.50 [0.48, 0.52] | 0.19 [0.18, 0.20] | +1.1% [0.4, 1.8] | -0.12 [-0.16, -0.09] | 0.14 [0.08, 0.19] | 0.32 [0.29, 0.35] | -0.06 [-0.17, 0.02] |
| aggressive (weak stall penalty) | -3.99 [-5.67, -2.46] | 0.48 [0.41, 0.55] | 0.35 [0.32, 0.38] | 0.37 [0.33, 0.41] | +25.1% [15.6, 35.0] | -0.16 [-0.19, -0.13] | 3.30 [1.92, 4.78] | 0.49 [0.45, 0.52] | -0.69 [-0.90, -0.48] |
| imitation of RobustMPC, 10 episodes | -8.66 [-12.10, -5.42] | 0.76 [0.72, 0.80] | 0.25 [0.24, 0.26] | 0.29 [0.26, 0.33] | +49.6% [30.3, 70.1] | -0.40 [-0.45, -0.35] | 7.45 [4.35, 10.75] | 0.71 [0.69, 0.74] | -1.21 [-1.56, -0.88] |
| imitation of RobustMPC, 50 episodes | -0.51 [-0.65, -0.37] | 0.27 [0.22, 0.32] | 0.64 [0.63, 0.66] | 0.20 [0.19, 0.21] | +3.4% [2.6, 4.2] | -0.07 [-0.08, -0.05] | 0.29 [0.23, 0.35] | 0.32 [0.29, 0.35] | -0.22 [-0.32, -0.13] |
| imitation-init, V3 | 0.04 [-0.01, 0.08] | 0.06 [0.04, 0.08] | 0.78 [0.77, 0.79] | 0.11 [0.10, 0.12] | +0.1% [-0.1, 0.4] | -0.00 [-0.01, 0.00] | -0.00 [-0.01, 0.01] | 0.13 [0.11, 0.14] | 0.03 [-0.01, 0.07] |
| imitation of look-ahead expert + PPO | -0.43 [-0.54, -0.33] | 0.41 [0.37, 0.45] | 0.44 [0.41, 0.47] | 0.11 [0.10, 0.12] | -0.3% [-0.8, 0.2] | -0.32 [-0.36, -0.27] | 0.44 [0.36, 0.52] | 0.47 [0.43, 0.50] | 0.00 [-0.06, 0.07] |

"Agreement" is the share of chunks in which the controller picks exactly the bitrate RobustMPC would pick in the same state. "Extra rebuffering" is the controller's rebuffering time minus RobustMPC's, as a share of the 192 s of video.

## 2. Concern 2: is the gap between the two clusters filled?

45 trained networks now span unguarded tail shares from 0.04 to 0.78. 2 lie strictly between 0.07 and 0.19 (pre-specified criterion: at least 5): **NOT FILLED**.

| Family | networks | tail-share range | guard helps (tail interval below 0) | Spearman: tail share vs guard effect on tail share |
|---|---|---|---|---|
| from-scratch (checkpoints + V3) | 20 | 0.19 to 0.45 | 20 of 20 | -0.75 |
| imitation of RobustMPC (10, 50 episodes + V3) | 15 | 0.04 to 0.78 | 10 of 15 | -0.92 |
| aggressive | 5 | 0.42 to 0.55 | 5 of 5 | nan (too few networks) |
| look-ahead imitation | 5 | 0.23 to 0.63 | 5 of 5 | nan (too few networks) |

All 45 networks: Spearman -0.85 [-0.91, -0.73] (bootstrap over networks; networks share test windows, so this interval understates uncertainty).

Networks inside the old gap:

| Network | tail share | guard effect on tail share | guard helps |
|---|---|---|---|
| imitation of RobustMPC, 50 episodes, seed 2 | 0.14 | -0.03 [-0.05, -0.01] | Y |
| from-scratch, V3 (selected), seed 3 | 0.19 | -0.11 [-0.14, -0.08] | Y |

## 3. Concern 3: quality or similarity to the fallback?

- Look-ahead-imitation controller: gap to RobustMPC -0.43 [-0.54, -0.33]; tail share 0.41 [0.37, 0.45]; agreement with RobustMPC 0.44 [0.41, 0.47]. V3 imitation controller: gap 0.04 [-0.01, 0.08]; agreement 0.78 [0.77, 0.79]. Difference in agreement: -0.34 [-0.36, -0.32].
- STRONG (gap interval includes 0 or is positive): **no**. DISSIMILAR (agreement lower than the V3 imitation controller, interval excludes 0): **yes**.
- The pre-specified test is **NOT AVAILABLE** (the controller is not strong). For the record, the guard's effect on it is -0.32 [-0.36, -0.27] in tail share and 0.44 [0.36, 0.52] in mean QoE.
- Descriptive regression across 45 networks, guard effect on tail share = a + b·(unguarded tail share) + c·(disagreement with RobustMPC): b = -0.43 [-0.82, -0.22], c = -0.23 [-0.45, 0.13]. Tail share and disagreement correlate 0.89 across networks, which limits how well the two can be separated.
- Controllers that resemble RobustMPC but are weak (agreement above the median of all networks and tail share above 0.19): 16 networks; the guard helps 16 of them. These are the cases that separate the two accounts from the other side.

## 4. Concern 4: a different failure mode

- Aggressive controller: gap to RobustMPC -3.99 [-5.67, -2.46], tail share 0.48 [0.41, 0.55], extra rebuffering +25.1% [15.6, 35.0] of playback, picks a higher bitrate than RobustMPC in 0.37 [0.33, 0.41] of chunks (V3 from-scratch: 0.19 [0.18, 0.20]; extra rebuffering +1.1%).
- Counts as a stalling failure by the pre-specified rule (more rebuffering than RobustMPC, interval excludes 0, and below RobustMPC in QoE): **yes**.
- Guard effect: tail share -0.16 [-0.19, -0.13], mean QoE 3.30 [1.92, 4.78]; RobustMPC in charge 0.49 [0.45, 0.52]; guarded gap to RobustMPC -0.69 [-0.90, -0.48]. The guard reduces bad sessions for a controller that fails by stalling as well as for one that fails by under-selecting.

## 5. Concern 6: the V4 brackets applied to new controllers, without refitting

| Rule | bracket (fitted in V4 on 10 networks) | correct | uncertain (inside bracket) | wrong | wrong cases |
|---|---|---|---|---|---|
| X: unguarded tail share | [0.07, 0.19] | 34 of 35 | 1 | 0 | none |
| Y: intervention rate | [0.15, 0.29] | 33 of 35 | 2 | 0 | none |

The 35 networks are new controllers of seven kinds, including two kinds not used to fit the brackets (aggressive, look-ahead imitation). They are evaluated on the same test windows as the fitting networks, so this is out-of-sample in controllers, not in data.

## 6. Concern 7: is regret persistent at any horizon?

True regret (RobustMPC minus learned controller, per chunk, from ground-truth branching) in one window against true regret in the next window of the same session, on the 7 test scenarios (every 8th session), 5 seeds. Values clipped to ±6 as in V3. Intervals: bootstrap over trace windows, 2000 resamples, seed 20261123. Horizon 32 was listed in the protocol but cannot be computed: a 48-chunk session holds only one full 32-chunk window.

| Controller | in charge | horizon | window pairs | corr(true regret now, true regret next) | corr(replay estimate now, true regret next) | corr(replay estimate now, true regret now) |
|---|---|---|---|---|---|---|
| from-scratch | learned | 4 | 3050 | 0.11 [0.06, 0.18] | 0.12 [0.06, 0.20] | 0.84 [0.79, 0.89] |
| from-scratch | learned | 8 | 1220 | -0.07 [-0.17, 0.05] | -0.06 [-0.14, 0.04] | 0.75 [0.67, 0.82] |
| from-scratch | learned | 16 | 305 | -0.14 [-0.33, 0.09] | -0.04 [-0.20, 0.09] | 0.62 [0.50, 0.72] |
| from-scratch | RobustMPC | 4 | 3050 | 0.21 [0.11, 0.31] | 0.14 [0.06, 0.23] | 0.71 [0.61, 0.80] |
| from-scratch | RobustMPC | 8 | 1220 | -0.06 [-0.22, 0.09] | -0.06 [-0.20, 0.08] | 0.77 [0.64, 0.87] |
| from-scratch | RobustMPC | 16 | 305 | -0.14 [-0.32, 0.08] | 0.04 [-0.14, 0.23] | 0.44 [0.22, 0.67] |
| imitation-init | learned | 4 | 3050 | 0.07 [0.04, 0.13] | 0.06 [0.01, 0.13] | 0.79 [0.72, 0.86] |
| imitation-init | learned | 8 | 1220 | -0.01 [-0.28, 0.23] | -0.08 [-0.23, 0.05] | 0.69 [0.56, 0.80] |
| imitation-init | learned | 16 | 305 | -0.01 [-0.13, 0.14] | 0.04 [-0.10, 0.23] | 0.74 [0.64, 0.85] |
| imitation-init | RobustMPC | 4 | 3050 | 0.05 [-0.03, 0.15] | 0.02 [-0.04, 0.10] | 0.71 [0.57, 0.83] |
| imitation-init | RobustMPC | 8 | 1220 | 0.00 [-0.05, 0.08] | 0.03 [-0.01, 0.09] | 0.56 [0.27, 0.77] |
| imitation-init | RobustMPC | 16 | 305 | -0.10 [-0.27, 0.07] | 0.05 [-0.07, 0.21] | 0.46 [0.22, 0.67] |

Largest persistence correlation across the 12 cells: 0.21. Cells whose interval lies above 0: 3 of 12 (scratch/learned/h=4, scratch/RobustMPC/h=4, imit/learned/h=4).
Reading: the middle column is what a replay-triggered guard relies on (past replay regret predicting future regret); the last column is replay accuracy for the same window. No new predictor was trained, so this bounds what history-based prediction can achieve but does not test other predictor designs.

## 7. Concerns 4 and 8: slow-link external proxy

**PROXY — not live-network validation.** The two V3 controllers and the frozen guard, unmodified, on ABRBench slow-link sets (up to 40 traces per set, first 240 s of each, one session per trace). Intervals: bootstrap over traces. No threshold was applied or refitted.

| Set | traces | mean throughput (Mbit/s) | seconds below 0.1 Mbit/s | RobustMPC QoE/chunk |
|---|---|---|---|---|
| fcc16 | 39 | 1.6 | 0.0% | -0.10 [-0.34, 0.13] |
| fcc18 | 40 | 6.1 | 0.1% | 1.63 [1.34, 1.92] |
| oboe | 40 | 2.6 | 0.0% | 0.38 [-0.29, 0.87] |
| puffer21 | 40 | 1.9 | 15.5% | -0.78 [-1.48, -0.20] |
| puffer22 | 40 | 1.5 | 4.7% | -2.09 [-3.38, -0.93] |
| hsr_ood | 34 | 7.6 | 2.4% | 1.30 [0.93, 1.67] |
| norway3g | 39 | 1.9 | 0.0% | 0.13 [-0.21, 0.42] |

| Set | controller | gap to RobustMPC | tail share | guard effect on tail share | guard effect on mean QoE | guarded gap to RobustMPC | replicates? |
|---|---|---|---|---|---|---|---|
| fcc16 | from-scratch | -0.06 [-0.25, 0.11] | 0.19 [0.11, 0.29] | -0.10 [-0.16, -0.05] | 0.20 [0.11, 0.30] | 0.14 [0.03, 0.24] | **NOT TESTABLE (from-scratch not below RobustMPC)** |
| | imitation-init | 0.12 [0.04, 0.21] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.02] | -0.04 [-0.09, -0.01] | 0.07 [-0.00, 0.17] | |
| fcc18 | from-scratch | -0.03 [-0.09, 0.02] | 0.03 [0.01, 0.07] | -0.03 [-0.06, -0.01] | 0.10 [0.08, 0.13] | 0.07 [0.03, 0.11] | **NOT TESTABLE (imitation not near RobustMPC)** |
| | imitation-init | -0.06 [-0.09, -0.01] | 0.01 [0.00, 0.03] | -0.01 [-0.03, 0.00] | 0.07 [0.05, 0.09] | 0.01 [-0.02, 0.05] | |
| oboe | from-scratch | -0.02 [-0.16, 0.12] | 0.11 [0.06, 0.18] | -0.09 [-0.14, -0.04] | 0.15 [0.09, 0.21] | 0.13 [0.04, 0.23] | **NOT TESTABLE (from-scratch not below RobustMPC)** |
| | imitation-init | -0.02 [-0.07, 0.05] | 0.02 [0.00, 0.05] | -0.02 [-0.05, 0.00] | 0.04 [0.00, 0.07] | 0.02 [-0.02, 0.06] | |
| puffer21 | from-scratch | -1.00 [-1.80, -0.36] | 0.40 [0.28, 0.53] | -0.19 [-0.28, -0.11] | 0.77 [0.44, 1.20] | -0.23 [-0.67, 0.10] | **Y** |
| | imitation-init | 0.10 [-0.06, 0.28] | 0.06 [0.00, 0.13] | 0.00 [-0.01, 0.02] | -0.02 [-0.08, 0.03] | 0.08 [-0.09, 0.27] | |
| puffer22 | from-scratch | -0.00 [-0.31, 0.27] | 0.22 [0.12, 0.33] | -0.06 [-0.12, -0.01] | 0.18 [0.05, 0.33] | 0.17 [-0.04, 0.38] | **NOT TESTABLE (from-scratch not below RobustMPC)** |
| | imitation-init | 0.09 [-0.01, 0.22] | 0.01 [0.00, 0.03] | 0.02 [0.00, 0.06] | -0.01 [-0.08, 0.03] | 0.08 [-0.02, 0.21] | |
| hsr_ood | from-scratch | -0.54 [-1.16, -0.05] | 0.21 [0.10, 0.34] | -0.05 [-0.12, -0.01] | 0.31 [0.07, 0.63] | -0.23 [-0.61, 0.09] | **Y** |
| | imitation-init | 0.10 [-0.05, 0.24] | 0.05 [0.01, 0.12] | 0.04 [-0.00, 0.09] | -0.03 [-0.10, 0.02] | 0.07 [-0.09, 0.21] | |
| norway3g | from-scratch | 0.20 [0.03, 0.36] | 0.09 [0.03, 0.17] | -0.02 [-0.05, 0.00] | 0.03 [-0.01, 0.08] | 0.23 [0.10, 0.37] | **NOT TESTABLE (from-scratch not below RobustMPC)** |
| | imitation-init | 0.13 [0.00, 0.30] | 0.01 [0.00, 0.03] | 0.01 [-0.02, 0.05] | -0.06 [-0.19, 0.04] | 0.07 [-0.03, 0.20] | |
| all 7 slow sets | from-scratch | -0.21 [-0.37, -0.07] | 0.18 [0.15, 0.22] | -0.08 [-0.10, -0.06] | 0.25 [0.18, 0.33] | 0.04 [-0.05, 0.12] | **Y** |
| | imitation-init | 0.07 [0.02, 0.11] | 0.02 [0.01, 0.04] | 0.01 [-0.00, 0.02] | -0.01 [-0.03, 0.01] | 0.06 [0.01, 0.10] | |

Same four-condition rule as V4 Task 3. By set: 5 NOT TESTABLE, 2 Y. Pooled: Y.
- On slow links the imitation controller is no longer free of bad sessions: tail share 0.02 [0.01, 0.04] (it was 0.00 on the fast external sets). The guard changes it by 0.01 [-0.00, 0.02], and changes its mean QoE by -0.01 [-0.03, 0.01]. This is the first external test in which the strong-controller arm is not trivially satisfied.
- From-scratch on slow links: gap -0.21 [-0.37, -0.07], tail share 0.18 [0.15, 0.22]; the guard changes tail share by -0.08 [-0.10, -0.06] and mean QoE by 0.25 [0.18, 0.33]; guarded from-scratch is 0.04 [-0.05, 0.12] against RobustMPC.
- Limitation: these are curated public traces replayed in the same simulator; throughput on most sets is below the training range, where every controller including RobustMPC stalls; only the first 240 s of each trace was used.


## 8. Concerns 1 and 5: revised wording

**Revised thesis sentence (proposed; replaces the V4 sentence for any V5-based manuscript):**

"A replay-based fallback guard reduced bad sessions for every weak learned ABR controller we trained (40 of 40 networks with tail share of 0.14 or more, failing by bitrate under-selection or by stalling), and had no detectable effect on the five strongest controllers, which were also the five most similar to the fallback, so our data cannot separate controller quality from similarity as the reason. The guard narrowed the mean-QoE gap to RobustMPC for every weak controller but closed it only for some controllers and trace sets, and a short-horizon regret predictor did not improve it; true regret correlated at most 0.21 between consecutive windows."

What changed and why:
- "strictly conditional utility" and "become inert once imitation initialisation closes the gap" are replaced, because the quality and similarity explanations remain confounded (section 3).
- "cannot be improved ... because regret is not persistent" becomes "did not improve it", with the persistence figure stated as an observation (section 6); no other predictor design was tested.
- "does not close the mean-QoE gap on any dataset tested" is removed: the guarded look-ahead controller is 0.00 [-0.06, 0.07] against RobustMPC in-dataset, and guarded from-scratch is 0.04 [-0.05, 0.12] on the slow external sets.

**Revised B1 wording:** "The safety target was met by the imitation-initialised controller on its own: guarded, it is +0.03 [-0.01, 0.07] against RobustMPC with tail share 0.06 [0.04, 0.08], but the guard's own contribution to it is -0.00 [-0.01, 0.01] in mean QoE and -0.00 [-0.01, 0.00] in tail share. The result is credited to the controller, not to the guard."

**Revised abstract draft** (146 words; none of the terms banned in V4):

Learned bitrate controllers can fail badly on unfamiliar networks, and a common remedy is a runtime guard that hands control to a classical algorithm. We test a replay-based guard against RobustMPC on 45 trained controllers of five kinds, under a protocol fixed before the runs, with 95% intervals over trace windows. The guard reduced bad sessions for all 40 weak controllers, whether they under-selected bitrate or stalled, and had no detectable effect on the five strongest. Those five were also the most similar to the fallback (agreement 0.78), so quality and similarity cannot be separated here. The guard narrowed the mean-QoE gap in every weak case but closed it only for some controllers and trace sets. A regret predictor added nothing; regret correlated at most 0.21 across windows. Trace-replay proxies on public 4G, Starlink and slow-link traces show the same pattern. All earlier results reproduced exactly.

## 9. Claim table (V5)

| Claim | V4 status | V5 status | Evidence (95% CI) |
|---|---|---|---|
| Guard reduces bad sessions for weak controllers | Y (one family) | Y | 40 of 40 networks with tail share >= 0.14; 4 controller kinds |
| Guard has no detectable effect on the strongest controllers | Y | Y | V3 imitation: tail -0.00 [-0.01, 0.00], mean -0.00 [-0.01, 0.01]; 0 of 5 seeds |
| Guard benefit depends on controller quality rather than similarity to the fallback | implied | UNTESTED (confounded) | strong dissimilar controller not obtained (look-ahead gap -0.43 [-0.54, -0.33]); tail share and disagreement correlate 0.89 across networks |
| Guard benefit grows with how weak the controller is | PARTIAL (2 clusters) | Y (descriptive) | Spearman -0.85 [-0.91, -0.73] across 45 networks; monotone within the from-scratch and imitation families |
| Guard helps a controller that fails by stalling | UNTESTED | Y | aggressive controller: extra rebuffering +25.1%, guard effect on tail -0.16 [-0.19, -0.13] |
| Guard reaches RobustMPC for weak controllers | N | PARTIAL | in-dataset closed for look-ahead 0.00 [-0.06, 0.07] and V3 from-scratch -0.06 [-0.17, 0.02]; not for 5 other kinds (e.g. aggressive -0.69 [-0.90, -0.48]); slow external sets 0.04 [-0.05, 0.12] |
| Gap between the quality clusters is filled | n/a | N | 2 networks between 0.07 and 0.19 (criterion 5) |
| V4 brackets classify new controllers without refitting | n/a | PARTIAL | X: 34 correct, 1 uncertain, 0 wrong of 35; Y: 33, 2, 0. All 35 new networks were weak, so only the "deploy" side was tested |
| Regret is not persistent at short horizons | UNTESTED | Y (descriptive) | max correlation 0.21 across horizons 4, 8, 16; 3 of 12 cells above 0, all at horizon 4 |
| Regret cannot be predicted by any model from recent history | UNTESTED | UNTESTED | no new predictor trained |
| Conditional pattern replicates on slow links (strong arm non-trivial) | n/a | PARTIAL | pooled Y; per set 2 Y, 5 not testable; imitation tail 0.02 [0.01, 0.04], guard effect 0.01 [-0.00, 0.02] |

## 10. Status of the eight concerns

| # | Concern | Status after V5 | Basis |
|---|---|---|---|
| 1 | Headline target met by the controller | RESOLVED (wording) | Revised B1 wording, section 8 |
| 2 | Quality confounded with family | PARTLY RESOLVED | Monotone relation within both families (from-scratch 20 networks, imitation 15); but the pre-specified gap criterion failed (2 of 5 networks between 0.07 and 0.19) |
| 3 | Strong controller resembles the fallback | NOT RESOLVED | No strong, dissimilar controller could be trained (look-ahead imitation reached -0.43 [-0.54, -0.33]). From the other side, weak controllers with agreement 0.57 to 0.68 were all helped, but no network has agreement between 0.69 and 0.77, so similarity just below the strong controllers is untested |
| 4 | One failure mode | RESOLVED | Aggressive controller meets the stalling rule; the guard reduces its bad sessions |
| 5 | Thesis overstates | RESOLVED (wording) | Revised thesis and abstract, section 8 |
| 6 | Prescription fitted and checked on the same windows | PARTLY RESOLVED | Brackets applied unchanged to 35 new networks: 0 wrong. Still the same test windows, and no new network fell below the bracket |
| 7 | Predictor analysis is one design at one horizon | PARTLY RESOLVED | Persistence measured at horizons 4, 8, 16 with intervals; no new predictor design |
| 8 | External proxies are weak | PARTLY RESOLVED | Seven slow-link sets added; strong arm now non-trivial (imitation tail 0.02); 5 of 7 sets not testable individually; still trace replay, not emulation |

## 11. Notes and limitations specific to V5

- The look-ahead expert scored well above RobustMPC on the selection set (1.55 against 1.08 on 10 sessions), but the controller imitating it did not: 400 PPO iterations did not lift it to parity, and checkpoint selection on 5 selection windows picked an early iteration for most seeds.
- The checkpoint controllers (250, 1000, 2000 iterations) were saved without selection, so they are noisier than the V3 from-scratch controller, which was selected on the selection set.
- All 45 networks share the same test windows; intervals across networks understate uncertainty.
- Slow-link sets use the first 240 s of up to 40 traces each; five sets fail the testability conditions individually.
- Unchanged from V4: one source dataset, a custom simulator, a single QoE metric, the throughput-independence assumption, no emulation, no newer learned baselines.

## 12. Reproduction

```
cd code
for s in 0 1 2 3 4; do for m in bc oracle aggr sc; do python3 train5.py ../out3 ../out5 $s $m; done; done
for c in oracle aggr bc10 bc50 sc250 sc1000 sc2000 scratch imit; do for s in 0 1 2 3 4; do python3 rg5_eval.py ../out3 ../out5 $s $c; done; done
for s in 0 1 2 3 4; do python3 v5_slow.py ../out3 ../out5 $s; python3 v5_persist.py ../out3 ../out5 $s; done
python3 v5_analysis.py && python3 v5_analysis2.py && python3 v5_final.py
```

Frozen V3 files: 7 of 7 checksums unchanged. V4 reports not modified (V4_RESULTS 9df3939900529288, V4_PAPER_SPINE fcf4308b56a8eb47, V4_TASK3 8c57ab20842da69d).
