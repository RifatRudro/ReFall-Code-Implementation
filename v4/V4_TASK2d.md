# V4_TASK2d: held-out validation of the conditional-benefit prescription

Comment references: guard versus controller quality (brief C12; closest V3 C1-C2).

Analysis of existing files only (`out3/rg3_seed*.json`, `out4/rg4_task1_seed*.json`). No training, no closed-loop runs. Intervals: vendored `bootdist()`, 4000 resamples over trace windows, seed 20261118.

Definitions used throughout:
- **Guard helps (observed)**: the 95% interval of the guard's effect on tail share lies entirely below 0.
- **Bracket**: lower endpoint = largest value among controllers where the guard does not help; upper endpoint = smallest value among controllers where it helps. A bracket exists only if lower < upper.
- **Prediction**: Y above the upper endpoint, N below the lower endpoint, "uncertain" inside the bracket.

## 2d-1. Leave-one-seed-out, threshold X on unguarded tail share

| Fold (held-out seed) | fitted bracket (8 networks) | held-out family | held-out value | guard effect on tail share | observed helps | predicted | correct |
|---|---|---|---|---|---|---|---|
| 0 | [0.06, 0.19] | from-scratch | 0.25 | -0.13 [-0.18, -0.09] | Y | Y | Y |
| 0 | [0.06, 0.19] | imitation | 0.07 | -0.00 [-0.02, 0.00] | N | uncertain | uncertain |
| 1 | [0.07, 0.19] | from-scratch | 0.26 | -0.12 [-0.16, -0.09] | Y | Y | Y |
| 1 | [0.07, 0.19] | imitation | 0.06 | -0.01 [-0.02, 0.00] | N | N | Y |
| 2 | [0.07, 0.19] | from-scratch | 0.23 | -0.10 [-0.13, -0.07] | Y | Y | Y |
| 2 | [0.07, 0.19] | imitation | 0.06 | 0.00 [-0.01, 0.01] | N | N | Y |
| 3 | [0.07, 0.23] | from-scratch | 0.19 | -0.11 [-0.14, -0.08] | Y | uncertain | uncertain |
| 3 | [0.07, 0.23] | imitation | 0.04 | 0.00 [-0.00, 0.01] | N | N | Y |
| 4 | [0.07, 0.19] | from-scratch | 0.25 | -0.14 [-0.19, -0.09] | Y | Y | Y |
| 4 | [0.07, 0.19] | imitation | 0.06 | 0.00 [-0.00, 0.01] | N | N | Y |

Result: 8 of 10 held-out controllers predicted correctly, 2 uncertain (inside the fitted bracket), 0 wrong. Fitted brackets range from [0.06, 0.19] to [0.07, 0.23]. The bracket on all 10 networks is [0.07, 0.19].

What this validation does and does not test:
- It tests whether the bracket is stable when one seed is removed, and whether a new seed of an **already-seen family** is classified correctly.
- It does not test a new controller family. Every fold trains on 4 from-scratch and 4 imitation networks and tests on one of each, and the two families sit in separate clusters, so the task is easy by construction.
- The held-out controllers are evaluated on the same test windows as the fitting controllers. They are held out by seed, not by data.
- Leave-one-family-out, the harder test, cannot be run: with one family removed the remaining networks are all of one class and no bracket exists.

## 2d-2. Leave-one-scenario-out (scenario level)

For each held-out scenario the bracket is refitted on the 10 networks using only the other 6 scenarios. The held-out scenario's family-level tail share (seeds averaged) is then compared with that bracket.

| Held-out scenario | bracket from other 6 scenarios | family | held-out tail share | guard effect on tail share in that scenario | observed helps | predicted | correct |
|---|---|---|---|---|---|---|---|
| in_dist | [0.07, 0.20] | from-scratch | 0.13 | -0.00 [-0.02, 0.03] | N | uncertain | uncertain |
| in_dist | [0.07, 0.20] | imitation | 0.05 | 0.01 [0.00, 0.03] | N | N | Y |
| mixed_4g5g | [0.07, 0.20] | from-scratch | 0.10 | -0.07 [-0.13, -0.02] | Y | uncertain | uncertain |
| mixed_4g5g | [0.07, 0.20] | imitation | 0.06 | 0.00 [-0.01, 0.01] | N | N | Y |
| 5g_driving | [0.07, 0.19] | from-scratch | 0.16 | -0.12 [-0.22, -0.04] | Y | uncertain | uncertain |
| 5g_driving | [0.07, 0.19] | imitation | 0.02 | -0.00 [-0.02, 0.01] | N | N | Y |
| 5g_static | [0.07, 0.13] | from-scratch | 0.52 | -0.45 [-0.57, -0.32] | Y | Y | Y |
| 5g_static | [0.07, 0.13] | imitation | 0.06 | -0.01 [-0.01, 0.00] | N | N | Y |
| satellite_synth | [0.07, 0.20] | from-scratch | 0.14 | -0.03 [-0.08, 0.02] | N | uncertain | uncertain |
| satellite_synth | [0.07, 0.20] | imitation | 0.03 | -0.00 [-0.01, 0.00] | N | N | Y |
| outage_synth | [0.07, 0.20] | from-scratch | 0.16 | -0.01 [-0.04, 0.02] | N | uncertain | uncertain |
| outage_synth | [0.07, 0.20] | imitation | 0.05 | 0.00 [-0.02, 0.02] | N | N | Y |
| low_bw_synth | [0.05, 0.18] | from-scratch | 0.43 | -0.17 [-0.34, -0.05] | Y | Y | Y |
| low_bw_synth | [0.05, 0.18] | imitation | 0.12 | -0.01 [-0.03, 0.01] | N | uncertain | uncertain |

Result: 8 of 14 scenario-family cells predicted correctly, 6 uncertain, 0 wrong.
The known counterexample from Task 2c is `from-scratch / in_dist`: tail share 0.13, guard effect -0.00 [-0.02, 0.02].
Reading: the rule does not transfer cleanly to single scenarios. Of the 8 cells with a definite prediction, 8 are correct; the remaining 6 fall inside the bracket. A single scenario has few windows (8 for `in_dist` and the three synthetic ones), so both its tail share and its guard-effect interval are noisy; a controller can have a tail share inside or above the bracket in one scenario without a detectable guard effect there. The prescription is a controller-level rule, averaged over scenarios, not a per-scenario rule.

## 2d-3. Leave-one-seed-out, threshold Y on intervention rate (share of chunks with RobustMPC in charge)

| Fold (held-out seed) | fitted bracket (8 networks) | held-out family | held-out value | guard effect on tail share | observed helps | predicted | correct |
|---|---|---|---|---|---|---|---|
| 0 | [0.15, 0.29] | from-scratch | 0.34 | -0.13 [-0.18, -0.09] | Y | Y | Y |
| 0 | [0.15, 0.29] | imitation | 0.10 | -0.00 [-0.02, 0.00] | N | N | Y |
| 1 | [0.15, 0.29] | from-scratch | 0.29 | -0.12 [-0.16, -0.09] | Y | uncertain | uncertain |
| 1 | [0.15, 0.29] | imitation | 0.14 | -0.01 [-0.02, 0.00] | N | N | Y |
| 2 | [0.15, 0.29] | from-scratch | 0.29 | -0.10 [-0.13, -0.07] | Y | Y | Y |
| 2 | [0.15, 0.29] | imitation | 0.13 | 0.00 [-0.01, 0.01] | N | N | Y |
| 3 | [0.14, 0.29] | from-scratch | 0.31 | -0.11 [-0.14, -0.08] | Y | Y | Y |
| 3 | [0.14, 0.29] | imitation | 0.15 | 0.00 [-0.00, 0.01] | N | uncertain | uncertain |
| 4 | [0.15, 0.29] | from-scratch | 0.36 | -0.14 [-0.19, -0.09] | Y | Y | Y |
| 4 | [0.15, 0.29] | imitation | 0.11 | 0.00 [-0.00, 0.01] | N | N | Y |

Result: 8 of 10 held-out controllers predicted correctly, 2 uncertain (inside the fitted bracket), 0 wrong. Fitted brackets range from [0.14, 0.29] to [0.15, 0.29]. The bracket on all 10 networks is [0.15, 0.29].

## Comparison of X and Y as held-out predictors

- X (tail share): 8 correct, 2 uncertain, 0 wrong out of 10.
- Y (intervention rate): 8 correct, 2 uncertain, 0 wrong out of 10.
- X and Y are comparable in this leave-one-seed-out test. The difference rests on at most a few networks near a bracket edge and should not be over-read. Y can be observed only after the guard is deployed; X needs only a RobustMPC shadow run.

## 2d-4. Prescription for the paper spine (Task 4, section 6)

"If the unguarded controller's tail share exceeds roughly 0.13 (bracket [0.07, 0.19]; leave-one-seed-out: 8 of 10 held-out controllers correct, 2 uncertain, 0 wrong), or if the guard's intervention rate exceeds roughly 22% (bracket [15%, 29%]; leave-one-seed-out: 8 of 10 correct, 2 uncertain, 0 wrong), the controller is likely to benefit from the guard through fewer bad sessions. Below these brackets the guard had no detectable effect and should not be deployed in the expectation of a mean-QoE gain. The point values are conventions; only the brackets are identifiable from this data, and a controller inside a bracket cannot be classified. The rule was validated across seeds of two controller families on shared test windows, not on a new family, new traces or a single scenario (leave-one-scenario-out: 8 of 14 cells correct, 6 uncertain, 0 wrong)."

Differences from the wording proposed in the brief: accuracy is given as counts with the uncertain cases separate, because a percentage would hide them; "inert" is replaced by "no detectable effect"; and the validation scope is stated in the last sentence.

## 2d-5. B2(iii) verdict

**PARTIAL.**

- Leave-one-seed-out on X: no wrong predictions: yes; 2 of 10 controllers fall inside the bracket and are not classified.
- Leave-one-seed-out on Y: 8 correct, 2 uncertain, 0 wrong.
- Leave-one-scenario-out: 8 correct, 6 uncertain, 0 wrong of 14: noisy or failing.
- The prescription is a bracket, not a point, and the paper must say so. The validation is of bracket stability within two known families; it is weaker than a test on unseen controllers or unseen traces, and should be described as such.

Command: `python3 code/v4_task2d.py` (from `code/`).
