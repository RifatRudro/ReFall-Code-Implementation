# V4_TASK2c: guard benefit versus controller quality

Comment references: guard versus controller quality (brief C12; no single V3 comment, closest are V3 C1-C2).

All intervals: 95%, vendored `bootdist()`, 4000 resamples over trace windows, average of the 7 test scenarios, bootstrap seed 20261115. No training and no new closed-loop runs.

## 1. Controller-level table

| Controller | unguarded tail share | unguarded mean gap to RobustMPC | guard effect on mean QoE | guard effect on tail share | RobustMPC in charge (share of chunks) | hand-overs per session |
|---|---|---|---|---|---|---|
| from-scratch | 0.24 [0.19, 0.29] | -0.20 [-0.32, -0.09] | 0.14 [0.08, 0.19] | -0.12 [-0.16, -0.09] | 0.32 [0.29, 0.35] | 1.51 [1.37, 1.66] |
| imitation-initialised | 0.06 [0.04, 0.08] | 0.04 [-0.01, 0.08] | -0.00 [-0.01, 0.01] | -0.00 [-0.01, 0.00] | 0.13 [0.11, 0.14] | 0.59 [0.52, 0.66] |
| RobustMPC (parity reference) | 0.00 by definition | 0.00 by definition | 0 by construction, not measured | 0 by construction, not measured | not applicable | not applicable |

The RobustMPC row is not a measurement. A guard that switches between RobustMPC and RobustMPC cannot change the outcome, so its effect is zero by construction. Only two points are measured.

## 1b. Supplementary resolution: the same quantities per trained controller (10 controllers = 2 families x 5 seeds)

Each row is one trained network, averaged over the 7 test scenarios. Intervals: bootstrap over windows within that seed. These 10 points are not independent of the two rows above; they show the spread inside each family.

| Controller | seed | unguarded tail share | unguarded gap to RobustMPC | guard effect on mean QoE | guard effect on tail share | RobustMPC in charge |
|---|---|---|---|---|---|---|
| from-scratch | 0 | 0.25 [0.19, 0.32] | -0.26 [-0.41, -0.12] | 0.17 [0.08, 0.27] | -0.13 [-0.18, -0.09] | 0.34 [0.31, 0.38] |
| from-scratch | 1 | 0.26 [0.20, 0.33] | -0.33 [-0.49, -0.18] | 0.21 [0.14, 0.28] | -0.12 [-0.16, -0.09] | 0.29 [0.26, 0.32] |
| from-scratch | 2 | 0.23 [0.18, 0.29] | -0.17 [-0.28, -0.05] | 0.08 [-0.00, 0.15] | -0.10 [-0.13, -0.07] | 0.29 [0.26, 0.33] |
| from-scratch | 3 | 0.19 [0.15, 0.22] | -0.02 [-0.10, 0.06] | 0.06 [0.02, 0.11] | -0.11 [-0.14, -0.09] | 0.31 [0.28, 0.34] |
| from-scratch | 4 | 0.25 [0.19, 0.31] | -0.22 [-0.37, -0.08] | 0.16 [0.05, 0.26] | -0.14 [-0.19, -0.09] | 0.36 [0.33, 0.39] |
| imitation-initialised | 0 | 0.07 [0.04, 0.09] | 0.01 [-0.06, 0.07] | 0.01 [-0.01, 0.03] | -0.00 [-0.02, 0.00] | 0.10 [0.08, 0.12] |
| imitation-initialised | 1 | 0.06 [0.04, 0.09] | 0.02 [-0.02, 0.06] | -0.01 [-0.04, 0.01] | -0.01 [-0.02, 0.00] | 0.14 [0.12, 0.16] |
| imitation-initialised | 2 | 0.06 [0.04, 0.08] | 0.04 [-0.01, 0.08] | -0.00 [-0.03, 0.02] | 0.00 [-0.01, 0.01] | 0.13 [0.11, 0.15] |
| imitation-initialised | 3 | 0.04 [0.02, 0.06] | 0.08 [0.01, 0.14] | -0.00 [-0.02, 0.02] | 0.00 [-0.00, 0.01] | 0.15 [0.13, 0.18] |
| imitation-initialised | 4 | 0.06 [0.04, 0.09] | 0.03 [-0.05, 0.08] | 0.00 [-0.02, 0.02] | 0.00 [-0.00, 0.01] | 0.11 [0.09, 0.13] |

## 1c. Supplementary resolution: scenario cells (14 cells = 2 families x 7 scenarios, seeds averaged)

| Controller | scenario | unguarded tail share | guard effect on tail share | guard effect on mean QoE | RobustMPC in charge |
|---|---|---|---|---|---|
| from-scratch | in_dist | 0.13 [0.00, 0.31] | -0.00 [-0.02, 0.02] | -0.01 [-0.06, 0.03] | 0.17 [0.11, 0.22] |
| from-scratch | mixed_4g5g | 0.10 [0.04, 0.17] | -0.07 [-0.13, -0.02] | 0.07 [0.01, 0.14] | 0.35 [0.31, 0.40] |
| from-scratch | 5g_driving | 0.16 [0.08, 0.25] | -0.12 [-0.22, -0.04] | 0.11 [-0.01, 0.22] | 0.45 [0.36, 0.52] |
| from-scratch | 5g_static | 0.52 [0.41, 0.63] | -0.45 [-0.57, -0.31] | 0.09 [-0.19, 0.32] | 0.67 [0.61, 0.72] |
| from-scratch | satellite_synth | 0.14 [0.03, 0.29] | -0.03 [-0.08, 0.02] | 0.04 [-0.01, 0.12] | 0.21 [0.12, 0.34] |
| from-scratch | outage_synth | 0.16 [0.03, 0.34] | -0.01 [-0.04, 0.02] | 0.09 [-0.04, 0.26] | 0.12 [0.08, 0.17] |
| from-scratch | low_bw_synth | 0.43 [0.24, 0.61] | -0.17 [-0.34, -0.05] | 0.56 [0.32, 0.80] | 0.26 [0.17, 0.35] |
| imitation-initialised | in_dist | 0.05 [0.00, 0.12] | 0.01 [0.00, 0.03] | -0.03 [-0.06, -0.01] | 0.15 [0.09, 0.21] |
| imitation-initialised | mixed_4g5g | 0.06 [0.03, 0.10] | 0.00 [-0.01, 0.01] | 0.01 [-0.03, 0.04] | 0.13 [0.10, 0.16] |
| imitation-initialised | 5g_driving | 0.02 [0.00, 0.05] | -0.00 [-0.02, 0.01] | 0.01 [-0.02, 0.03] | 0.12 [0.09, 0.15] |
| imitation-initialised | 5g_static | 0.06 [0.02, 0.12] | -0.01 [-0.01, 0.00] | 0.04 [0.01, 0.07] | 0.15 [0.11, 0.19] |
| imitation-initialised | satellite_synth | 0.03 [0.00, 0.07] | -0.00 [-0.01, 0.00] | -0.00 [-0.02, 0.01] | 0.10 [0.06, 0.14] |
| imitation-initialised | outage_synth | 0.05 [0.02, 0.08] | 0.00 [-0.01, 0.02] | -0.03 [-0.07, -0.00] | 0.13 [0.09, 0.17] |
| imitation-initialised | low_bw_synth | 0.12 [0.04, 0.21] | -0.01 [-0.03, 0.01] | 0.01 [-0.02, 0.05] | 0.12 [0.07, 0.18] |

## 2. Shape

- Measured: at unguarded tail share 0.24 the guard changes tail share by -0.12 [-0.16, -0.09] and mean QoE by 0.14 [0.08, 0.19]; at 0.06 it changes them by -0.00 [-0.01, 0.00] and -0.00 [-0.01, 0.01].
- The data are consistent with "guard benefit decreases as controller quality rises, reaching zero at parity". They are equally consistent with a step (no benefit below some tail share, benefit above it) or a smooth decline; two measured points cannot tell these apart.
- Across the 10 trained controllers, Spearman correlation between unguarded tail share and the guard's tail-share effect is -0.92, and with its mean-QoE effect 0.92. No interval is given: the 10 points fall into two tight clusters (tail share 0.04-0.07 for imitation, 0.19-0.26 for from-scratch), so the correlation mostly restates the difference between families.
- Within the from-scratch family alone (5 seeds, tail share 0.19 to 0.26), the guard's tail-share interval excludes 0 for 5 of 5 seeds; within the imitation family, for 0 of 5.
- Not established: the shape between tail shares of roughly 0.08 and 0.17, where no trained controller falls; whether the relationship holds for other controller families; and whether the from-scratch result reflects controller quality in general or its specific failure (never selecting the top bitrates).

## 3. Intervention rate as a covariate

- RobustMPC is in charge for 0.32 [0.29, 0.35] of chunks on the from-scratch controller and 0.13 [0.11, 0.14] on the imitation controller; hand-overs per session are 1.51 [1.37, 1.66] and 0.59 [0.52, 0.66].
- Across the 10 trained controllers, Spearman correlation between unguarded tail share and intervention rate is 0.65 (same two-cluster caveat). Ranges: imitation 0.10-0.15, from-scratch 0.29-0.36.
- Across the 14 scenario cells, the guard's tail-share reduction excludes 0 in 4 cells (intervention rate 0.26 to 0.67) and not in 10 (intervention rate 0.10 to 0.21). The ranges do not overlap.
- Usability: the intervention rate separates the two controller families and the scenario cells, but narrowly: the highest rate without a detectable reduction is 0.21 (`from-scratch / satellite_synth`, tail-share effect -0.03 [-0.08, 0.02]) and the lowest with one is 0.26 (`from-scratch / low_bw_synth`). It is not zero when the guard is useless (13% on imitation with no benefit). It is usable as a coarse screen, not as a guarantee. It is also only observable after the guard is deployed; unguarded tail share needs a RobustMPC shadow run instead.

## 4. Candidate thresholds for the prescription (Task 4, section 6)

| Threshold | Candidate | Label | Evidence |
|---|---|---|---|
| X: deploy the guard if unguarded tail share exceeds X | X between 0.07 and 0.19; candidate X = 0.13 | EMPIRICAL bracket, ASSERTED point | Controller level: every trained controller with tail share <= 0.07 (5 imitation seeds) shows no tail-share reduction; every one with tail share >= 0.19 (5 from-scratch seeds) shows a reduction whose interval excludes 0. No controller lies between, so any X in the bracket fits equally; the midpoint is a convention. |
| X, scenario-cell cross-check | cells with a detectable reduction have unguarded tail share >= 0.10; cells without go up to 0.16 | EMPIRICAL, does not give a clean cut | The cell ranges overlap: per-scenario tail share alone does not determine whether the guard helps. |
| Y: the controller needs the guard if RobustMPC is in charge for more than Y% of chunks | Y between 15% and 29%; candidate Y = 22% | EMPIRICAL bracket, ASSERTED point | Controller level: intervention rate is at most 15% for the 5 imitation seeds and at least 29% for the 5 from-scratch seeds. Same gap, same caveat. |
| Do not expect a mean-QoE gain over RobustMPC from guarding | no threshold | EMPIRICAL | Guarded from-scratch is -0.06 [-0.16, 0.02] against RobustMPC (V3); guarded imitation is +0.03 [-0.01, 0.07] with a guard contribution of -0.00 [-0.01, 0.01] (Task 1). |

All thresholds were derived on the 7 test scenarios. They have not been verified on data that played no part in deriving them, so at this point they are fitted, not validated. A held-out check needs scenarios or controllers not used here.

Figure: `out4/fig_task2c.png`. Command: `python3 code/v4_task2cb.py` (from `code/`).
