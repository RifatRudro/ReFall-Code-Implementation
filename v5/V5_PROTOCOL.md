# V5_PROTOCOL (written before any V5 run)

V5 addresses the eight major concerns of the V4 review. V3 and V4 files stay frozen and are not edited. V5 adds controllers and analyses; it changes nothing in the simulator, video model, QoE definition, splits, session lists or guard parameters (H=8, BUDGET=0.5, MIN_DWELL=4).

## What V5 is allowed to do that V4 was not
- Train new controllers on the same training split with the same augmentation. The V3 from-scratch and imitation controllers are reused unchanged.
- Apply the V4 brackets ([0.07, 0.19] on unguarded tail share; [0.15, 0.29] on intervention rate) to new controllers and new traces WITHOUT refitting.

## New controllers (5 seeds each, weights in out5/)
| Name | How it is made | Purpose |
|---|---|---|
| sc250, sc1000, sc2000 | from-scratch PPO, checkpoints at iteration 250, 1000, 2000 (no checkpoint selection) | intermediate quality within the from-scratch family (concern 2) |
| bc10, bc50 | imitation of RobustMPC from 10 or 50 episodes, no fine-tuning | intermediate quality within the imitation family (concern 2) |
| oracle | imitation of a look-ahead expert that knows the true future throughput for 5 chunks (500 episodes), then 400 PPO iterations, checkpoint chosen on the selection set | a strong controller not derived from RobustMPC (concern 3) |
| aggr | from-scratch PPO, 800 iterations, trained with the rebuffering penalty scaled to 20% | a controller that fails by stalling, not by under-selecting (concern 4) |

## Measurements per controller (7 test scenarios, frozen session lists)
Unguarded QoE; tail share (> 0.5 QoE/chunk below RobustMPC); agreement = share of chunks where the controller picks the same bitrate RobustMPC would pick in the same state; rebuffering ratio and mean bitrate level (failure mode); replay-guard effect on tail share and mean QoE; intervention rate. Intervals: vendored bootdist(), 4000 resamples over windows, explicit seeds.

## Pre-specified analyses and decision rules
1. **Dose-response (concern 2).** Guard effect on tail share against unguarded tail share across all trained networks, and separately within the from-scratch checkpoint family and within the imitation family. "Filled" if at least 5 networks have unguarded tail share strictly between 0.07 and 0.19.
2. **Quality versus similarity (concern 3).** The oracle controller is STRONG if its gap to RobustMPC has a 95% interval that includes 0 or is positive, and DISSIMILAR if its agreement with RobustMPC is lower than the V3 imitation controller's with the interval of the difference excluding 0.
   - strong and dissimilar, guard effect on tail share includes 0: supports "benefit depends on quality".
   - strong and dissimilar, guard reduces tail share (interval excludes 0): supports "inert only when the controller resembles the fallback".
   - not strong or not dissimilar: the test is NOT AVAILABLE; say so.
   In addition, a regression of guard effect on unguarded tail share and disagreement (1 − agreement) across networks, with a bootstrap over networks, reported descriptively.
3. **Failure mode (concern 4).** The aggr controller counts as a stalling failure if its rebuffering ratio exceeds RobustMPC's with the interval of the difference excluding 0 and it is below RobustMPC in mean QoE. Report whether the guard reduces its tail share.
4. **Prescription, out of sample (concern 6).** Apply the V4 brackets unchanged to every new network (seed-level): predicted Y above the upper endpoint, N below the lower, uncertain inside. Observed "helps" = guard effect on tail share has a 95% interval below 0. Report correct / uncertain / wrong counts for X and Y. These networks share the test windows with the fitting networks; they are new controllers, not new data.
5. **Regret persistence (concern 7).** Correlation between true regret in consecutive windows at horizons 4, 8, 16, 32 on the test scenarios, both V3 controllers, both control directions, with intervals from a bootstrap over windows. No new predictor is trained in V5.
6. **Slow-link external proxy (concerns 4, 8).** The two V3 controllers and the guard, unmodified, on ABRBench slow sets (ABRBench-3G test sets FCC-16, FCC-18, Oboe, Puffer-21, Puffer-22, the HSR OOD set, and Norway 3G): up to 40 traces per set, first 240-second window of each. Same four-condition replication rule as V4 Task 3. PROXY, not live-network validation.
7. **Wording (concerns 1, 5).** Revised thesis sentence, B1 wording and abstract aligned with the claim table.

## Not addressed in V5
Simulator validation, emulation, a higher bitrate ladder for Starlink, new predictor designs, more source data for training, a formal guarantee.
