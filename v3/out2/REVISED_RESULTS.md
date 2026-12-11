# RegretGuard, revised evaluation (5 seeds; ablations on 3 seeds)

Values are means over sessions, averaged over seeds. Brackets are 95% confidence intervals from a bootstrap over trace windows.

## Mean QoE per chunk (logarithmic QoE)

| Scenario | sessions / windows | rl | mpc | rg_replay | rg_pred | rg_full | oracle | bba |
|---|---|---|---|---|---|---|---|---|
| in_dist | 64 / 8 | 1.18 | 1.19 | 1.20 | 1.20 | 1.22 | 1.37 | -0.65 |
| mixed_4g5g | 86 / 43 | 2.51 | 2.37 | 2.53 | 2.52 | 2.53 | 2.61 | 2.15 |
| 5g_driving | 66 / 33 | 2.76 | 2.71 | 2.77 | 2.79 | 2.79 | 2.84 | 2.66 |
| 5g_static | 69 / 69 | 2.91 | 3.01 | 2.92 | 2.97 | 2.95 | 3.13 | 2.79 |
| satellite_synth | 64 / 8 | 2.03 | 2.02 | 2.05 | 2.06 | 2.06 | 2.18 | 1.33 |
| outage_synth | 64 / 8 | 0.48 | 0.44 | 0.48 | 0.47 | 0.47 | 0.73 | -2.97 |
| low_bw_synth | 64 / 8 | -1.45 | -0.92 | -1.29 | -1.37 | -1.27 | -0.77 | -5.68 |
| **average over scenarios** | | 1.49 | 1.55 | 1.52 | 1.52 | 1.53 | 1.73 | -0.05 |

## Paired differences in mean QoE per chunk, with 95% CI

| Scenario | learned − RobustMPC | RegretGuard full − RobustMPC | RegretGuard full − learned | replay only − learned |
|---|---|---|---|---|
| in_dist | -0.01 [-0.26, 0.19] | 0.02 [-0.20, 0.19] | 0.03 [-0.01, 0.08] | 0.02 [-0.01, 0.05] |
| mixed_4g5g | 0.14 [0.05, 0.26] | 0.16 [0.06, 0.29] | 0.02 [-0.01, 0.05] | 0.02 [0.00, 0.04] |
| 5g_driving | 0.06 [-0.01, 0.12] | 0.09 [0.02, 0.15] | 0.03 [-0.01, 0.06] | 0.01 [-0.02, 0.03] |
| 5g_static | -0.10 [-0.24, 0.04] | -0.06 [-0.19, 0.06] | 0.04 [-0.03, 0.11] | 0.01 [-0.02, 0.04] |
| satellite_synth | 0.00 [-0.18, 0.14] | 0.03 [-0.10, 0.14] | 0.03 [-0.00, 0.07] | 0.02 [-0.01, 0.07] |
| outage_synth | 0.04 [-0.30, 0.32] | 0.03 [-0.31, 0.30] | -0.01 [-0.02, 0.01] | 0.01 [-0.02, 0.04] |
| low_bw_synth | -0.53 [-1.00, -0.08] | -0.36 [-0.88, 0.06] | 0.17 [0.07, 0.29] | 0.16 [0.07, 0.26] |
| **average over scenarios** | -0.06 [-0.16, 0.03] | -0.01 [-0.11, 0.07] | 0.05 [0.02, 0.07] | 0.04 [0.02, 0.05] |
| **average, real traces only** | 0.02 [-0.05, 0.09] | 0.05 [-0.01, 0.12] | 0.03 [0.01, 0.05] | 0.02 [0.00, 0.03] |

## Share of sessions more than 0.5 QoE/chunk below RobustMPC

| Scenario | learned | rg_replay | rg_pred | rg_full |
|---|---|---|---|---|
| in_dist | 0.13 | 0.13 | 0.12 | 0.12 |
| mixed_4g5g | 0.04 | 0.03 | 0.03 | 0.02 |
| 5g_driving | 0.02 | 0.02 | 0.02 | 0.02 |
| 5g_static | 0.06 | 0.07 | 0.05 | 0.06 |
| satellite_synth | 0.12 | 0.08 | 0.09 | 0.08 |
| outage_synth | 0.15 | 0.17 | 0.13 | 0.17 |
| low_bw_synth | 0.41 | 0.33 | 0.39 | 0.32 |
| **average** | 0.13 | 0.12 | 0.12 | 0.11 |

## Other metrics, averaged over scenarios

| Method | median session QoE | 5th-percentile session QoE | linear QoE (Mbit/s units) | rebuffering ratio (%) |
|---|---|---|---|---|
| rl | 1.73 | -1.58 | 3.74 | 4.5 |
| mpc | 1.72 | -1.19 | 5.47 | 3.6 |
| rg_replay | 1.76 | -1.52 | 4.28 | 4.3 |
| rg_pred | 1.75 | -1.54 | 4.37 | 4.3 |
| rg_full | 1.77 | -1.50 | 4.49 | 4.3 |
| bba | 0.49 | -5.51 | -5.52 | 9.5 |

## Fallback share of chunks and hand-overs per session (rg_full)

| Scenario | fallback share | hand-overs |
|---|---|---|
| in_dist | 0.14 | 1.25 |
| mixed_4g5g | 0.28 | 1.83 |
| 5g_driving | 0.36 | 1.78 |
| 5g_static | 0.52 | 2.21 |
| satellite_synth | 0.24 | 1.67 |
| outage_synth | 0.11 | 1.24 |
| low_bw_synth | 0.20 | 1.71 |

## Replay accuracy: shadow-replay regret estimate against ground-truth branching (8-chunk windows, learned controller in charge)

| Scenario | simulator | n | correlation | mean bias | mean abs. error | sign agreement when true regret exceeds 0.5 |
|---|---|---|---|---|---|---|
| in_dist | independent throughput | 110 | 0.79 | -0.08 | 0.25 | 0.98 |
| in_dist | throughput depends on download | 110 | 0.65 | +0.06 | 0.30 | 0.90 |
| mixed_4g5g | independent throughput | 145 | 0.73 | -0.02 | 0.23 | 0.91 |
| mixed_4g5g | throughput depends on download | 145 | 0.65 | -0.07 | 0.25 | 0.89 |
| 5g_driving | independent throughput | 110 | 0.73 | -0.00 | 0.18 | 0.95 |
| 5g_driving | throughput depends on download | 110 | 0.87 | -0.05 | 0.12 | 0.95 |
| 5g_static | independent throughput | 115 | 0.76 | -0.07 | 0.13 | 0.94 |
| 5g_static | throughput depends on download | 115 | 0.46 | -0.05 | 0.14 | 0.91 |
| satellite_synth | independent throughput | 110 | 0.60 | -0.09 | 0.33 | 0.92 |
| satellite_synth | throughput depends on download | 110 | 0.60 | -0.10 | 0.29 | 0.91 |
| outage_synth | independent throughput | 110 | 0.73 | +0.01 | 0.43 | 0.94 |
| outage_synth | throughput depends on download | 110 | 0.72 | +0.01 | 0.38 | 0.92 |
| low_bw_synth | independent throughput | 110 | 0.80 | -0.22 | 0.38 | 0.95 |
| low_bw_synth | throughput depends on download | 110 | 0.78 | -0.14 | 0.28 | 0.98 |

## Sensitivity: closed loop in the simulator where throughput depends on the download

| Scenario | learned | RobustMPC | rg_replay | rg_full | rg_full − RobustMPC [95% CI] | rg_full − learned [95% CI] |
|---|---|---|---|---|---|---|
| in_dist | 1.07 | 1.04 | 1.08 | 1.09 | 0.05 [-0.11, 0.18] | 0.02 [-0.01, 0.05] |
| mixed_4g5g | 2.41 | 2.27 | 2.39 | 2.40 | 0.13 [0.08, 0.18] | -0.01 [-0.05, 0.02] |
| 5g_driving | 2.67 | 2.64 | 2.68 | 2.68 | 0.04 [-0.01, 0.09] | 0.01 [-0.02, 0.03] |
| 5g_static | 2.85 | 2.94 | 2.87 | 2.87 | -0.07 [-0.18, 0.02] | 0.02 [-0.05, 0.07] |
| satellite_synth | 1.95 | 1.99 | 1.98 | 1.99 | -0.00 [-0.16, 0.12] | 0.04 [-0.01, 0.11] |
| outage_synth | 0.44 | 0.37 | 0.45 | 0.43 | 0.06 [-0.17, 0.22] | -0.01 [-0.06, 0.04] |
| low_bw_synth | -1.49 | -1.22 | -1.40 | -1.41 | -0.19 [-0.44, 0.03] | 0.08 [0.04, 0.12] |
| **average over scenarios** | 1.41 | 1.43 | 1.44 | 1.44 | 0.00 [-0.06, 0.06] | 0.02 [0.00, 0.04] |

## Regret predictor

| Scenario | static conformal 80% interval coverage | corr(median prediction, true regret) |
|---|---|---|
| in_dist | 0.79 | 0.12 |
| mixed_4g5g | 0.70 | 0.01 |
| 5g_driving | 0.74 | 0.25 |
| 5g_static | 0.75 | 0.05 |
| satellite_synth | 0.79 | 0.06 |
| outage_synth | 0.68 | 0.09 |
| low_bw_synth | 0.77 | 0.02 |

## Ablations (3 seeds): mean QoE per chunk

| Scenario | rg_full | rg_full_static | rg_full_noprobe | rg_replay | rg_replay_h4 | rg_replay_h16 | rg_replay_b0.25 | rg_replay_b1.0 | rg_pred |
|---|---|---|---|---|---|---|---|---|---|
| calib (validation) | 2.19 | 2.18 | 2.18 | 2.19 | 2.17 | 2.19 | 2.17 | 2.18 | 2.17 |
| in_dist | 1.23 | 1.23 | 1.21 | 1.23 | 1.22 | 1.21 | 1.22 | 1.21 | 1.23 |
| mixed_4g5g | 2.52 | 2.54 | 2.54 | 2.52 | 2.53 | 2.51 | 2.52 | 2.51 | 2.55 |
| 5g_driving | 2.80 | 2.80 | 2.79 | 2.78 | 2.80 | 2.79 | 2.78 | 2.76 | 2.81 |
| 5g_static | 2.95 | 2.94 | 2.95 | 2.94 | 2.98 | 2.97 | 2.97 | 2.96 | 2.96 |
| satellite_synth | 2.09 | 2.10 | 2.09 | 2.08 | 2.10 | 2.07 | 2.09 | 2.07 | 2.09 |
| outage_synth | 0.48 | 0.48 | 0.51 | 0.50 | 0.51 | 0.52 | 0.49 | 0.53 | 0.50 |
| low_bw_synth | -1.17 | -1.15 | -1.14 | -1.21 | -1.22 | -1.21 | -1.16 | -1.21 | -1.20 |
| **average over test scenarios** | 1.56 | 1.56 | 1.57 | 1.55 | 1.56 | 1.55 | 1.56 | 1.55 | 1.56 |

## Predictor family (offline, pooled test states, 3 seeds)

| Model | correlation with true regret | pinball loss |
|---|---|---|
| feed-forward network | 0.10 | 0.166 |
| gradient-boosted trees | 0.11 | 0.147 |
| constant quantiles | n/a | 0.153 |

## Per-decision cost (ms, numpy, one core)

| Method | ms |
|---|---|
| learned | 0.08 |
| robustmpc | 1.04 |
| rg_replay | 1.87 |
| rg_full | 1.98 |
