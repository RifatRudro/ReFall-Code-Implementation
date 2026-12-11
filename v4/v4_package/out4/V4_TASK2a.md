# V4_TASK2a: why the regret predictor failed its gate (horizon 8 only)

Comment references: regret predictor (brief C14; V3 C3-C5).

## 1. Regeneration check

The horizon-8 predictor regenerated with identical seeds reproduces V3 on all 5 seeds (max abs. difference 0): pinball 0.144 (V3 0.144), correlation 0.25 (V3 0.25), improvement over constant quantiles -11.5% (V3 -11.5%), 0 of 5 seeds pass the gate. Proceeding.

## 2. Data and definitions

- **States.** `code/v4_task2a_gen.py` reruns the 48 calibration sessions per seed with the vendored `loop()`, once with the learned controller in charge and once with RobustMPC in charge, for the from-scratch and for the imitation controller. At each synchronisation chunk c in {8, 16, 24, 32} it logs the predictor inputs, the true regret over the next 8 chunks (ground-truth branching) and the replay estimate over the same 8 chunks. That gives 4 states per session and direction: 1920 states per controller over 5 seeds, from 6 calibration windows.
- **Predictor absolute error.** |median prediction − true regret over [c, c+8)|, with true regret clipped to ±6 as in the V3 gate.
- **Replay bias at h=8, same window.** Replay estimate over [c, c+8) minus true regret over [c, c+8). This is the quantity in V3's replay-accuracy table.
- **Replay bias at h=8, trailing window.** Replay estimate over [c−8, c) minus true regret over [c−8, c). The replay estimate over the trailing window is one of the predictor's inputs (asserted equal to the logged feature), so this is the error in what the predictor is fed.
- **Buffer volatility.** Standard deviation of the playback buffer level in seconds over the 5 logged states at chunks c−8, c−6, c−4, c−2, c.
- **Guard coverage per state (requested item iii).** Not recoverable: Task 1 logged coverage per session, not per state, and did not run the calibration scenario. Not analysed.
- **Intervals.** 95% percentile intervals from a cluster bootstrap, 2000 resamples, seed 20261117. Two versions are given: resampling the 6 calibration windows (honest about dependence, but only 6 clusters, so the interval is coarse) and resampling the 48 sessions (narrower, but sessions from one window overlap and are not independent). The vendored `bootdist()` only bootstraps means, so correlations use this separate resampler with the same cluster scheme.
- **Imitation controller.** No predictor was trained for it and training one is out of scope. The from-scratch predictor is applied to imitation-controller states as a transfer; those rows describe replay bias reliably but predictor error only under transfer.

## 3. Correlations of predictor absolute error

| Controller | covariate | Pearson [CI, windows] | Pearson [CI, sessions] | Spearman [CI, windows] | Spearman [CI, sessions] |
|---|---|---|---|---|---|
| from-scratch | abs. replay bias, trailing window (predictor input) | 0.01 [-0.09, 0.05] | 0.01 [-0.07, 0.07] | -0.06 [-0.10, -0.01] | -0.06 [-0.12, 0.00] |
| from-scratch | abs. replay bias, same window | 0.14 [0.09, 0.19] | 0.14 [0.08, 0.20] | 0.13 [0.09, 0.16] | 0.13 [0.07, 0.18] |
| from-scratch | buffer volatility | 0.09 [0.02, 0.15] | 0.09 [0.00, 0.16] | 0.06 [-0.01, 0.12] | 0.06 [-0.02, 0.13] |
| imitation (transfer) | abs. replay bias, trailing window (predictor input) | 0.02 [-0.03, 0.05] | 0.02 [-0.05, 0.07] | -0.05 [-0.12, 0.02] | -0.05 [-0.11, 0.01] |
| imitation (transfer) | abs. replay bias, same window | 0.09 [0.07, 0.17] | 0.09 [0.06, 0.14] | 0.13 [0.10, 0.17] | 0.13 [0.08, 0.17] |
| imitation (transfer) | buffer volatility | 0.11 [-0.03, 0.22] | 0.11 [-0.01, 0.22] | 0.04 [-0.04, 0.11] | 0.04 [-0.04, 0.12] |

By control direction, from-scratch controller, trailing-window replay bias:

| In charge | Pearson [CI, windows] | Spearman [CI, windows] | states |
|---|---|---|---|
| learned | 0.01 [-0.09, 0.07] | -0.06 [-0.14, 0.02] | 960 |
| RobustMPC | 0.01 [-0.07, 0.04] | -0.01 [-0.05, 0.03] | 960 |

## 4. Does the predictor inherit the replay's bias? A direct test

A correlation between two error magnitudes can arise simply because both are large in hard states. The inheritance claim is causal, so it is tested directly: the replay input is replaced by the true trailing-window regret (the value an unbiased replay would have supplied), all other inputs are left unchanged, and the same predictor is re-evaluated. No retraining.

| Controller | predictor abs. error, as deployed | with replay input corrected | change [CI, windows] | corr(median, truth) as deployed | corrected |
|---|---|---|---|---|---|
| from-scratch | 0.39 [0.34, 0.44] | 0.39 [0.34, 0.44] | -0.001 [-0.004, 0.000] | 0.32 | n/a |
| imitation (transfer) | 0.40 [0.35, 0.46] | 0.40 [0.34, 0.46] | -0.000 [-0.001, 0.001] | 0.11 | n/a |

Supporting quantities, from-scratch controller:

- Correlation between the predictor's median output and its replay input: 0.22. Correlation between the replay input and the next-window true regret: 0.08. Correlation between the predictor's median and the next-window true regret: 0.32.
- Signed errors: correlation between the predictor's signed error and the trailing-window signed replay bias is 0.01.
- Persistence of true regret: correlation between true regret over [c−8, c) and over [c, c+8) is 0.12. This bounds what any predictor built on recent regret can achieve.
- Reference: predicting the calibration median for every state gives mean abs. error 0.37; the predictor gives 0.39.

## 5. Replay bias by controller

Hypothesis from the brief: replay bias is smaller on the imitation controller because there are fewer risky decisions to replay.

| Controller | in charge | mean replay bias h=8 [CI, windows] | mean abs. replay error [CI, windows] | share of windows with abs. true regret > 0.5 [CI, windows] |
|---|---|---|---|---|
| from-scratch | learned | -0.05 [-0.09, -0.01] | 0.17 [0.14, 0.19] | 0.25 [0.18, 0.32] |
| from-scratch | RobustMPC | 0.11 [0.03, 0.27] | 0.18 [0.06, 0.38] | 0.31 [0.24, 0.38] |
| imitation | learned | -0.09 [-0.14, -0.04] | 0.19 [0.14, 0.24] | 0.15 [0.11, 0.20] |
| imitation | RobustMPC | 0.12 [0.04, 0.25] | 0.15 [0.07, 0.29] | 0.18 [0.14, 0.22] |

Same quantities on the 7 test scenarios (from the frozen V3 files and the Task 1 files; pooled point estimates as in V3's replay-accuracy table, which reports no intervals):

| Controller | in charge | mean replay bias h=8 | mean abs. error | share of windows with abs. true regret > 0.5 |
|---|---|---|---|---|
| from-scratch | learned | -0.21 | 0.44 | 0.47 |
| from-scratch | RobustMPC | -0.02 | 0.29 | 0.46 |
| imitation | learned | -0.08 | 0.25 | 0.18 |
| imitation | RobustMPC | +0.11 | 0.20 | 0.16 |

The from-scratch rows reproduce V3 (-0.21 / 0.44 with the learned controller in charge, -0.02 / 0.29 with RobustMPC in charge). These test-scenario figures carry no interval because the per-window pairs were not saved in V3; treat the comparison between controllers as descriptive.

## 6. Verdict

Pre-stated rule: the mechanism "the predictor inherits the replay's bias" is called CONSISTENT only if, on the from-scratch controller, (a) predictor error is positively associated with the error in its replay input, with the window-level interval excluding 0, and (b) correcting the replay input reduces predictor error, with the interval excluding 0.

- (a) Association: Pearson 0.01 [-0.09, 0.05] (windows), 0.01 [-0.07, 0.07] (sessions). Does not hold at the window level.
- (b) Direct test: correcting the replay input changes mean abs. error by -0.001 [-0.004, 0.000]. Does not hold: removing the replay bias from the input does not improve the predictor.

**Mechanism verdict: DESCRIPTIVE-ONLY.** B2(i) is NOT MET.

## 7. What the data point to instead (descriptive, not a tested mechanism)

- **The target has little persistence.** True regret over one 8-chunk window correlates only 0.12 with true regret over the next. A predictor that reads recent history has almost nothing to extrapolate from, whether or not its replay input is biased.
- **The predictor is no better than a constant.** Its mean abs. error is 0.39 against 0.37 for the calibration median, in line with the gate result (pinball 11.5% worse than constant quantiles).
- **Its error tracks how hard the window is, not what it was fed.** Predictor error correlates with same-window replay error (0.14 [0.09, 0.19]) and weakly with buffer volatility (0.09 [0.02, 0.15]), both of which are large in volatile windows, but not with the error in its own replay input (0.01 [-0.09, 0.05]).
- **On the second half of the hypothesis** (replay bias is smaller on the imitation controller): on the 7 test scenarios the bias with the learned controller in charge is -0.08 for imitation against -0.21 for from-scratch, and large-regret windows are rarer (0.18 against 0.47), which fits. On the calibration windows the bias is not smaller (-0.09 against -0.05). The evidence is mixed and the test-scenario comparison has no interval.
- These points suggest the failure is one of low signal (regret over the next 8 chunks is close to unpredictable from the recent past) and not of inherited bias. That reading was not pre-registered and was not tested against an alternative, so it is offered as a description. Whether it counts toward B2(i) is a judgement for review; under the brief's rule as written, B2(i) is NOT MET.

Commands (from `code/`): `for s in 0 1 2 3 4; do python3 v4_task2a_gen.py ../out3 ../out4 $s; done; python3 v4_task2a.py`
