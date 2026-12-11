# V4_TASK1: replay guard on the imitation-initialised controller

Comment references: guard versus controller quality (brief C12; V3 has no single matching comment, closest are V3 C1-C2).

## 0. DECISION CASE

**CASE STRONG**

- Condition (i), mean versus RobustMPC, average of 7 test scenarios: 0.03 [-0.01, 0.07]. Interval includes 0 or is positive: satisfied.
- Condition (ii), tail share: guarded imitation 0.06 [0.04, 0.08]; rg_replay on from-scratch 0.11 [0.07, 0.16]. Point estimate <= 0.11 and intervals overlap: satisfied.
- CASE INERT test: unguarded from-scratch tail share 0.24 [0.18, 0.29]; guarded-imitation interval does not overlap it, and the point estimate is not within 0.03 of 0.24.
- The case was assigned mechanically by `code/v4_task1_agg.py` from these three tests.

**Reading that the case label does not capture.** The label compares the guarded imitation controller with RobustMPC and with the V3 guard. It does not test whether the guard changed anything. The unguarded imitation controller already has tail share 0.06 [0.04, 0.08]. Adding the guard changes tail share by -0.00 [-0.01, 0.00] and mean QoE by -0.00 [-0.01, 0.01]. Both intervals include 0, so the guard has no detectable effect on this controller; the low tail share is a property of the imitation controller, not of the guard.

## 1. Paired differences in mean QoE per chunk

95% CI from the vendored `bootdist()`/`stat()`/`pooled()`, 4000 resamples over trace windows, bootstrap seed 20261114 (one stream, consumed in the order of this file). Holm adjustment across the 7 scenarios within each column.

| Scenario | (imit+guard) − RobustMPC | p (Holm) | (imit+guard) − imitation | p (Holm) | (imit+guard) − rg_replay(from-scratch) | p (Holm) |
|---|---|---|---|---|---|---|
| in_dist | 0.04 [-0.03, 0.10] | 0.747 | -0.03 [-0.06, -0.01] | 0.042 | 0.03 [-0.09, 0.17] | 1.000 |
| mixed_4g5g | 0.03 [-0.08, 0.15] | 1.000 | 0.01 [-0.03, 0.04] | 1.000 | -0.03 [-0.10, 0.04] | 1.000 |
| 5g_driving | 0.05 [-0.02, 0.12] | 0.742 | 0.01 [-0.02, 0.03] | 1.000 | 0.07 [0.01, 0.14] | 0.129 |
| 5g_static | -0.09 [-0.23, 0.03] | 0.742 | 0.04 [0.01, 0.07] | 0.002 | 0.19 [-0.03, 0.48] | 0.366 |
| satellite_synth | 0.10 [0.05, 0.14] | 0.002 | -0.00 [-0.02, 0.01] | 1.000 | 0.13 [0.03, 0.29] | 0.004 |
| outage_synth | 0.15 [0.08, 0.22] | 0.002 | -0.03 [-0.07, -0.00] | 0.240 | 0.03 [-0.19, 0.30] | 1.000 |
| low_bw_synth | -0.05 [-0.27, 0.12] | 1.000 | 0.01 [-0.02, 0.05] | 1.000 | 0.26 [0.02, 0.54] | 0.180 |
| **average, 7 test scenarios** | 0.03 [-0.01, 0.07] |  | -0.00 [-0.01, 0.01] |  | 0.10 [0.03, 0.17] | |
| **average, 4 real-trace scenarios** | 0.01 [-0.04, 0.06] |  | 0.00 [-0.01, 0.02] |  | 0.06 [-0.00, 0.15] | |

Reference differences recomputed with this bootstrap stream (V3 printed values in parentheses; V3 used seed 0, so bounds may differ in the second decimal):

- imitation (unguarded) − RobustMPC, 7 scenarios: 0.04 [-0.01, 0.08] (V3: 0.04 [-0.01, 0.08])
- rg_replay(from-scratch) − RobustMPC, 7 scenarios: -0.06 [-0.16, 0.02] (V3: -0.06 [-0.16, 0.02])
- from-scratch (unguarded) − RobustMPC, 7 scenarios: -0.20 [-0.32, -0.09] (V3: -0.20 [-0.32, -0.09])
- rg_replay(from-scratch) − from-scratch, 7 scenarios: 0.14 [0.07, 0.20] (V3: 0.14 [0.07, 0.20])

## 2. Tail share: sessions more than 0.5 QoE per chunk below RobustMPC

Point estimates from the vendored `fr`. 95% CI built from the vendored `bootdist()` on the per-session tail indicator (averaged over seeds), 4000 resamples over trace windows, same stream (seed 20261114). RobustMPC as reference is 0.00 by definition in every scenario and has no interval.

V3's ens_guard tail-share is 0.23; the unguarded from-scratch controller's is 0.24. CASE INERT uses 0.24 as the threshold.

| Scenario | from-scratch (unguarded) | imitation (unguarded) | imitation + guard | rg_replay (from-scratch) | RobustMPC |
|---|---|---|---|---|---|
| in_dist | 0.13 [0.00, 0.32] | 0.05 [0.00, 0.12] | 0.06 [0.00, 0.15] | 0.13 [0.00, 0.33] | 0.00 |
| mixed_4g5g | 0.10 [0.04, 0.17] | 0.06 [0.03, 0.10] | 0.07 [0.03, 0.11] | 0.03 [0.00, 0.07] | 0.00 |
| 5g_driving | 0.16 [0.08, 0.25] | 0.02 [0.00, 0.05] | 0.02 [0.00, 0.05] | 0.03 [0.00, 0.09] | 0.00 |
| 5g_static | 0.52 [0.41, 0.63] | 0.06 [0.02, 0.12] | 0.06 [0.01, 0.11] | 0.08 [0.02, 0.14] | 0.00 |
| satellite_synth | 0.14 [0.03, 0.29] | 0.03 [0.00, 0.07] | 0.03 [0.00, 0.06] | 0.12 [0.01, 0.26] | 0.00 |
| outage_synth | 0.16 [0.03, 0.34] | 0.05 [0.02, 0.08] | 0.05 [0.01, 0.10] | 0.15 [0.03, 0.31] | 0.00 |
| low_bw_synth | 0.43 [0.24, 0.61] | 0.12 [0.04, 0.21] | 0.12 [0.04, 0.20] | 0.26 [0.11, 0.42] | 0.00 |
| **average** | 0.24 [0.18, 0.29] | 0.06 [0.04, 0.08] | 0.06 [0.04, 0.08] | 0.11 [0.07, 0.16] | 0.00 |

V3 printed averages (point estimates only): from-scratch 0.24, rg_replay 0.11. These reproduce exactly as the point estimates above.

| Scenario | tail-share difference (imit+guard) − imitation | tail-share difference (imit+guard) − rg_replay(from-scratch) |
|---|---|---|
| in_dist | 0.01 [0.00, 0.03] | -0.07 [-0.17, 0.01] |
| mixed_4g5g | 0.00 [-0.01, 0.01] | 0.03 [0.01, 0.07] |
| 5g_driving | -0.00 [-0.02, 0.01] | -0.02 [-0.04, 0.00] |
| 5g_static | -0.01 [-0.01, 0.00] | -0.02 [-0.06, 0.02] |
| satellite_synth | -0.00 [-0.01, 0.00] | -0.09 [-0.22, -0.01] |
| outage_synth | 0.00 [-0.02, 0.02] | -0.10 [-0.22, -0.01] |
| low_bw_synth | -0.01 [-0.03, 0.01] | -0.14 [-0.23, -0.05] |
| **average** | -0.00 [-0.01, 0.00] | -0.06 [-0.09, -0.03] |

For reference, the V3 guard's effect on the from-scratch controller, rg_replay − from-scratch: -0.12 [-0.16, -0.09].

Guard activity, average over the 7 scenarios (descriptive, no interval computed): on imitation, RobustMPC is in charge for 13% of chunks with 0.59 hand-overs per session; on from-scratch, 32% and 1.51.

## 3. Mean QoE per chunk

V3 format with two added columns. Columns marked (V3) are copied verbatim from `out3/V3_RESULTS.md`. `rl_imit` is computed from the frozen JSON files (V3 printed it only as a difference). `imit+rg_replay` is new.

| Scenario | rl (V3) | rl_imit | mpc (V3) | bola (V3) | bba (V3) | rg_replay (V3) | imit+rg_replay | ens_guard (V3) | oracle (V3) |
|---|---|---|---|---|---|---|---|---|---|
| in_dist | 1.21 | 1.26 | 1.19 | 1.04 | -0.65 | 1.20 | 1.23 | 1.21 | 1.40 |
| mixed_4g5g | 2.37 | 2.40 | 2.37 | 1.25 | 2.15 | 2.44 | 2.41 | 2.37 | 2.57 |
| 5g_driving | 2.57 | 2.75 | 2.71 | 1.16 | 2.66 | 2.69 | 2.76 | 2.57 | 2.83 |
| 5g_static | 2.65 | 2.89 | 3.01 | 0.78 | 2.79 | 2.74 | 2.93 | 2.66 | 3.19 |
| satellite_synth | 1.95 | 2.12 | 2.02 | 1.68 | 1.33 | 1.99 | 2.12 | 1.95 | 2.16 |
| outage_synth | 0.46 | 0.62 | 0.44 | 0.68 | -2.97 | 0.55 | 0.59 | 0.46 | 0.78 |
| low_bw_synth | -1.80 | -0.98 | -0.92 | -0.72 | -5.68 | -1.23 | -0.97 | -1.81 | -0.76 |
| average | 1.35 | 1.58 | 1.55 | 0.84 | -0.05 | 1.48 | 1.58 | 1.35 | 1.74 |

The same means with 95% CIs (bootstrap over windows, same stream), so that no estimate stands without an interval:

| Scenario | rl | rl_imit | mpc | rg_replay | imit_rg_replay |
|---|---|---|---|---|---|
| in_dist | 1.21 [0.23, 2.07] | 1.26 [0.47, 2.04] | 1.19 [0.42, 1.93] | 1.20 [0.30, 2.04] | 1.23 [0.40, 2.02] |
| mixed_4g5g | 2.37 [2.08, 2.59] | 2.40 [2.15, 2.65] | 2.37 [2.08, 2.63] | 2.44 [2.19, 2.66] | 2.41 [2.14, 2.64] |
| 5g_driving | 2.57 [2.32, 2.79] | 2.75 [2.42, 3.05] | 2.71 [2.34, 3.01] | 2.69 [2.33, 2.97] | 2.76 [2.41, 3.06] |
| 5g_static | 2.65 [2.22, 2.99] | 2.89 [2.46, 3.28] | 3.01 [2.58, 3.39] | 2.74 [2.10, 3.23] | 2.93 [2.50, 3.31] |
| satellite_synth | 1.95 [1.13, 2.67] | 2.12 [1.43, 2.81] | 2.02 [1.30, 2.71] | 1.99 [1.18, 2.74] | 2.12 [1.40, 2.81] |
| outage_synth | 0.46 [-0.83, 1.57] | 0.62 [-0.29, 1.47] | 0.44 [-0.49, 1.23] | 0.55 [-0.56, 1.53] | 0.59 [-0.35, 1.47] |
| low_bw_synth | -1.80 [-3.88, -0.24] | -0.98 [-2.65, 0.23] | -0.92 [-2.43, 0.20] | -1.23 [-3.16, 0.14] | -0.97 [-2.68, 0.25] |
| **average** | 1.35 [0.96, 1.68] | 1.58 [1.26, 1.87] | 1.55 [1.24, 1.82] | 1.48 [1.10, 1.81] | 1.58 [1.25, 1.87] |

Intervals on single-controller means are wide because sessions differ greatly in difficulty; the paired differences in section 1 are the appropriate comparison.

## 4. B1 verdict for Task 1

**B1 MET as defined, with a qualification.** Both conditions hold; neither was decisive on its own. Condition (ii): tail share 0.06 [0.04, 0.08] against rg_replay 0.11 [0.07, 0.16] (V3 printed 0.11). Condition (i): mean difference to RobustMPC 0.03 [-0.01, 0.07], against the V3 guard on from-scratch at -0.06 [-0.16, 0.02].

The qualification: the conditions are met by the imitation controller with or without the guard. Unguarded imitation has tail share 0.06 [0.04, 0.08] and mean difference to RobustMPC 0.04 [-0.01, 0.08]. The guard's own contribution on this controller is -0.00 [-0.01, 0.00] in tail share and -0.00 [-0.01, 0.01] in mean QoE.

Sentence the paper may use: "The guarded imitation-initialised controller has a tail share of 0.06 [0.04, 0.08], comparable to the replay guard on the from-scratch controller (0.11 [0.07, 0.16]), and is not significantly below RobustMPC (mean difference +0.03 [-0.01, 0.07]). The guard itself contributes no detectable change on this controller (tail share -0.00 [-0.01, 0.00]; mean QoE -0.00 [-0.01, 0.01]); the improvement over V3 comes from the stronger controller."

## 5. Vendored-lib spot check

Scenario `5g_static`, seed 2, 69 sessions. `code/v4_spotcheck.py` executes the frozen `rg3.py` definitions directly (lines 1-165 read from the frozen file, no vendored library), points the learned controller at the imitation weights, and reruns the guard. Mean QoE per chunk: direct 2.895829, vendored 2.895829. Max abs. per-session difference: 0.0e+00.

Second check: the unguarded imitation controller was rerun through the vendored `plain()` for all 5 seeds and 7 scenarios inside the Task 1 run; max abs. per-session difference from the frozen JSON values: 0.0e+00.

## 6. Reproducibility

Commands (run from `code/`):

```
for s in 0 1 2 3 4; do python3 rg4_task1.py ../out3 ../out4 $s; done
python3 v4_spotcheck.py ../out3 ../out4 2 5g_static
python3 v4_task1_agg.py
```

- Controller weights: `out3/policy_imit_seed{0-4}.pkl`, reused, not retrained (training seeds 0-4).
- Guard: frozen parameters H=8, BUDGET=0.5, MIN_DWELL=4, BACK_RUN=4 (asserted at start of `rg4_task1.py`; ALPHA_SIDE and GAMMA are unused by the replay rule). The guard is deterministic; scenario construction uses `RandomState(123)` as in `rg3.py`.
- Bootstrap: seed 20261114, 4000 resamples, one stream consumed in file order.
- Departure from the requested schema: the new JSON files hold only the 7 test scenarios, and `sessions[scenario]` holds `imit_rg_replay` plus `rl_imit_recheck`; `bias` holds replay accuracy for the imitation controller at horizons 4, 8, 16, 32 in both control directions. Selection and calibration scenarios were not run.

| new file | sha256 (first 16 hex) |
|---|---|
| out4/rg4_task1_seed0.json | 42bb4966e267a601 |
| out4/rg4_task1_seed1.json | 309c76339e039b06 |
| out4/rg4_task1_seed2.json | 6f5298249785de8a |
| out4/rg4_task1_seed3.json | aa5e6a151ec00e57 |
| out4/rg4_task1_seed4.json | 03e411f4ebee1063 |

Frozen files: 12 of 12 checksums identical to those recorded in `V4_INTEGRITY.md`.

The sha256 of this file cannot be embedded in itself; it is printed by the aggregation script after writing and recorded in the status message.
