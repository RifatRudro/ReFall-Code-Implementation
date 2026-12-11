# Frozen protocol v3 (5 seeds for every result)

Learned controller trained from scratch (no imitation). Selection, calibration and test sets are disjoint by drive. Brackets: 95% CI from a bootstrap over trace windows.

## Comment 2: is the independent learned controller better than RobustMPC?

| Scenario | from-scratch − RobustMPC | imitation-initialised − RobustMPC |
|---|---|---|
| select | -0.01 [-0.38, 0.24] | 0.10 [0.03, 0.17] |
| calib | 0.13 [0.01, 0.25] | 0.12 [0.05, 0.19] |
| in_dist | 0.02 [-0.19, 0.20] | 0.07 [0.03, 0.11] |
| mixed_4g5g | -0.00 [-0.19, 0.16] | 0.03 [-0.10, 0.18] |
| 5g_driving | -0.13 [-0.25, 0.00] | 0.05 [-0.02, 0.11] |
| 5g_static | -0.36 [-0.57, -0.10] | -0.12 [-0.29, 0.02] |
| satellite_synth | -0.07 [-0.25, 0.07] | 0.10 [0.07, 0.13] |
| outage_synth | 0.03 [-0.41, 0.38] | 0.18 [0.14, 0.23] |
| low_bw_synth | -0.88 [-1.47, -0.34] | -0.06 [-0.30, 0.13] |
| **average, test scenarios** | -0.20 [-0.32, -0.09] | 0.04 [-0.01, 0.08] |

## Mean QoE per chunk

| Scenario | rl | mpc | bola | bba | rg_replay | ens_guard | oracle |
|---|---|---|---|---|---|---|---|
| in_dist | 1.21 | 1.19 | 1.04 | -0.65 | 1.20 | 1.21 | 1.40 |
| mixed_4g5g | 2.37 | 2.37 | 1.25 | 2.15 | 2.44 | 2.37 | 2.57 |
| 5g_driving | 2.57 | 2.71 | 1.16 | 2.66 | 2.69 | 2.57 | 2.83 |
| 5g_static | 2.65 | 3.01 | 0.78 | 2.79 | 2.74 | 2.66 | 3.19 |
| satellite_synth | 1.95 | 2.02 | 1.68 | 1.33 | 1.99 | 1.95 | 2.16 |
| outage_synth | 0.46 | 0.44 | 0.68 | -2.97 | 0.55 | 0.46 | 0.78 |
| low_bw_synth | -1.80 | -0.92 | -0.72 | -5.68 | -1.23 | -1.81 | -0.76 |
| **average** | 1.35 | 1.55 | 0.84 | -0.05 | 1.48 | 1.35 | 1.74 |

## Comments 1 and 7: paired differences with 95% CI and Holm-adjusted p-values (7 scenarios)

| Scenario | replay guard − RobustMPC | p (Holm) | replay guard − learned | p (Holm) | ensemble guard − learned |
|---|---|---|---|---|---|
| in_dist | 0.01 [-0.19, 0.17] | 1.000 | -0.01 [-0.06, 0.03] | 1.000 | 0.00 [-0.00, 0.00] |
| mixed_4g5g | 0.06 [-0.07, 0.22] | 1.000 | 0.07 [0.01, 0.13] | 0.159 | 0.01 [-0.00, 0.01] |
| 5g_driving | -0.02 [-0.15, 0.10] | 1.000 | 0.11 [-0.01, 0.22] | 0.288 | -0.00 [-0.01, 0.01] |
| 5g_static | -0.28 [-0.58, -0.05] | 0.060 | 0.09 [-0.21, 0.31] | 1.000 | 0.01 [-0.01, 0.04] |
| satellite_synth | -0.03 [-0.18, 0.07] | 1.000 | 0.04 [-0.01, 0.12] | 0.516 | 0.00 [-0.00, 0.01] |
| outage_synth | 0.12 [-0.16, 0.35] | 1.000 | 0.09 [-0.04, 0.26] | 0.681 | -0.00 [-0.01, 0.00] |
| low_bw_synth | -0.32 [-0.79, 0.06] | 0.795 | 0.56 [0.31, 0.80] | 0.002 | -0.01 [-0.04, 0.02] |
| **average, all scenarios** | -0.06 [-0.16, 0.02] | | 0.14 [0.07, 0.20] | | 0.00 [-0.01, 0.01] |
| **average, real traces** | -0.06 [-0.15, 0.03] | | 0.06 [-0.01, 0.13] | | 0.00 [-0.00, 0.01] |

## Share of sessions more than 0.5 QoE/chunk below RobustMPC

| Scenario | learned | rg_replay | ens_guard |
|---|---|---|---|
| in_dist | 0.13 | 0.13 | 0.13 |
| mixed_4g5g | 0.10 | 0.03 | 0.10 |
| 5g_driving | 0.16 | 0.03 | 0.16 |
| 5g_static | 0.52 | 0.08 | 0.51 |
| satellite_synth | 0.14 | 0.12 | 0.14 |
| outage_synth | 0.16 | 0.15 | 0.16 |
| low_bw_synth | 0.43 | 0.26 | 0.44 |
| **average** | 0.24 | 0.11 | 0.23 |

## Comment 9: replay accuracy against ground-truth branching, pooled over test scenarios

| Controller in charge | horizon (chunks) | windows | correlation | mean bias | mean abs. error | sign agreement when true regret exceeds 0.5 |
|---|---|---|---|---|---|---|
| learned | 4 | 1331 per seed | 0.79 | -0.12 | 0.26 | 0.93 |
| learned | 8 | 605 per seed | 0.74 | -0.21 | 0.44 | 0.94 |
| learned | 16 | 242 per seed | 0.65 | -0.38 | 0.59 | 0.94 |
| learned | 32 | 121 per seed | 0.59 | -0.48 | 0.62 | 0.93 |
| RobustMPC | 4 | 1331 per seed | 0.72 | +0.01 | 0.24 | 0.95 |
| RobustMPC | 8 | 605 per seed | 0.76 | -0.02 | 0.29 | 0.95 |
| RobustMPC | 16 | 242 per seed | 0.62 | -0.07 | 0.36 | 0.93 |
| RobustMPC | 32 | 121 per seed | 0.70 | -0.06 | 0.30 | 0.92 |

## Comments 3 to 5: redesigned regret predictor (replay regret and short history as inputs)

Pre-declared gate on held-out calibration states: pinball loss at least 10% below constant quantiles and correlation at least 0.30.

| Quantity | value (mean over seeds) |
|---|---|
| pinball loss, predictor | 0.144 |
| pinball loss, constant quantiles | 0.129 |
| improvement | -11.5% |
| correlation with true regret | 0.25 |
| seeds passing the gate | 0 of 5 |

| Scenario | conformal 80% interval coverage (calibration disjoint from selection) | correlation | pinball vs constant |
|---|---|---|---|
| in_dist | 0.79 | 0.07 | 0.248 vs 0.213 |
| mixed_4g5g | 0.75 | 0.19 | 0.226 vs 0.200 |
| 5g_driving | 0.83 | 0.40 | 0.153 vs 0.176 |
| 5g_static | 0.81 | 0.10 | 0.176 vs 0.210 |
| satellite_synth | 0.81 | 0.15 | 0.214 vs 0.190 |
| outage_synth | 0.67 | 0.00 | 0.365 vs 0.315 |
| low_bw_synth | 0.70 | 0.18 | 0.440 vs 0.430 |

## Comments 10 and 11: ablations on all 5 seeds (real-trace scenarios; selection set shown for reference)

| Scenario | rg_replay | rg_replay_h4 | rg_replay_h16 | rg_replay_b0.25 | rg_replay_b1.0 |
|---|---|---|---|---|---|
| select | 1.17 | 1.15 | 1.14 | 1.16 | 1.15 |
| in_dist | 1.20 | 1.18 | 1.22 | 1.20 | 1.21 |
| mixed_4g5g | 2.44 | 2.42 | 2.39 | 2.42 | 2.40 |
| 5g_driving | 2.69 | 2.75 | 2.67 | 2.74 | 2.62 |
| 5g_static | 2.74 | 2.83 | 2.77 | 2.81 | 2.79 |
| **average, real traces** | 2.27 | 2.30 | 2.26 | 2.29 | 2.25 |

## Comment 16: where the loss occurs (QoE per chunk by part of the session)

| Scenario | method | chunks 1-8 | chunks 9-24 | chunks 25-48 | first hand-over (chunk, sessions that switch) | sessions that never switch |
|---|---|---|---|---|---|---|
| in_dist | rl | -0.58 | 1.44 | 1.66 |  |  |
| in_dist | mpc | -1.29 | 1.55 | 1.78 |  |  |
| in_dist | rg_replay | -0.62 | 1.48 | 1.62 | 20.5 | 42% |
| low_bw_synth | rl | -3.39 | -1.25 | -1.64 |  |  |
| low_bw_synth | mpc | -5.45 | 0.04 | -0.05 |  |  |
| low_bw_synth | rg_replay | -3.41 | -0.77 | -0.82 | 21.8 | 26% |
