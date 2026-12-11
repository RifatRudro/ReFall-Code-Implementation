# XGuard-ABR pilot results (5 seeds, mean ± std across seeds)

## Closed-loop QoE per chunk (mean over sessions)

| Scenario | rl_unguarded | mpc_only | bba_only | xguard | input_ood_guard | ensemble_guard | oracle |
|---|---|---|---|---|---|---|---|
| in_dist | 1.18 ± 0.16 | 1.65 ± 0.00 | 0.40 ± 0.00 | 1.18 ± 0.16 | 1.18 ± 0.16 | 1.18 ± 0.16 | 1.76 ± 0.01 |
| mixed_4g5g | 2.33 ± 0.13 | 2.40 ± 0.00 | 2.17 ± 0.00 | 2.33 ± 0.12 | 2.33 ± 0.12 | 2.33 ± 0.12 | 2.57 ± 0.03 |
| 5g_driving | 2.50 ± 0.14 | 2.82 ± 0.00 | 2.67 ± 0.00 | 2.51 ± 0.13 | 2.50 ± 0.14 | 2.53 ± 0.13 | 2.88 ± 0.01 |
| 5g_static | 2.49 ± 0.19 | 3.04 ± 0.00 | 2.82 ± 0.00 | 2.49 ± 0.16 | 2.49 ± 0.19 | 2.54 ± 0.17 | 3.23 ± 0.03 |
| satellite_synth | 2.20 ± 0.12 | 2.45 ± 0.00 | 1.89 ± 0.00 | 2.20 ± 0.12 | 2.21 ± 0.11 | 2.21 ± 0.11 | 2.54 ± 0.01 |
| outage_synth | 0.33 ± 0.22 | 0.88 ± 0.00 | -1.51 ± 0.00 | 0.33 ± 0.22 | 0.34 ± 0.21 | 0.33 ± 0.22 | 1.14 ± 0.02 |
| low_bw_synth | -2.26 ± 0.70 | -0.60 ± 0.00 | -4.39 ± 0.00 | -2.26 ± 0.70 | -2.11 ± 0.68 | -2.26 ± 0.70 | -0.47 ± 0.03 |

## 5th-percentile session QoE

| Scenario | rl_unguarded | mpc_only | bba_only | xguard | input_ood_guard | ensemble_guard | oracle |
|---|---|---|---|---|---|---|---|
| in_dist | -3.75 ± 0.89 | -0.58 ± 0.00 | -5.96 ± 0.00 | -3.75 ± 0.89 | -3.75 ± 0.89 | -3.75 ± 0.89 | -0.58 ± 0.00 |
| mixed_4g5g | 0.62 ± 0.05 | 0.79 ± 0.00 | -1.23 ± 0.00 | 0.64 ± 0.10 | 0.62 ± 0.05 | 0.62 ± 0.05 | 1.07 ± 0.05 |
| 5g_driving | 1.57 ± 0.02 | 1.48 ± 0.00 | 0.99 ± 0.00 | 1.57 ± 0.02 | 1.57 ± 0.02 | 1.57 ± 0.02 | 1.57 ± 0.02 |
| 5g_static | -0.07 ± 0.27 | -0.70 ± 0.00 | -1.64 ± 0.00 | -0.05 ± 0.25 | -0.07 ± 0.27 | -0.29 ± 0.18 | 0.82 ± 0.18 |
| satellite_synth | -0.45 ± 0.27 | 0.39 ± 0.00 | -2.44 ± 0.00 | -0.45 ± 0.27 | -0.45 ± 0.27 | -0.45 ± 0.27 | 0.47 ± 0.01 |
| outage_synth | -6.27 ± 1.19 | -1.87 ± 0.00 | -9.01 ± 0.00 | -6.27 ± 1.19 | -6.28 ± 1.18 | -6.27 ± 1.19 | -1.87 ± 0.00 |
| low_bw_synth | -17.86 ± 3.92 | -7.11 ± 0.00 | -18.13 ± 0.00 | -17.86 ± 3.92 | -16.25 ± 3.65 | -17.86 ± 3.92 | -7.11 ± 0.00 |

## Rebuffering ratio (%)

| Scenario | rl_unguarded | mpc_only | bba_only | xguard | input_ood_guard | ensemble_guard | oracle |
|---|---|---|---|---|---|---|---|
| in_dist | 5.3 ± 0.9 | 2.1 ± 0.0 | 7.0 ± 0.0 | 5.3 ± 0.9 | 5.3 ± 0.9 | 5.3 ± 0.9 | 1.9 ± 0.2 |
| mixed_4g5g | 1.4 ± 0.2 | 1.5 ± 0.0 | 2.8 ± 0.0 | 1.4 ± 0.2 | 1.4 ± 0.2 | 1.4 ± 0.2 | 1.1 ± 0.1 |
| 5g_driving | 1.2 ± 0.1 | 1.3 ± 0.0 | 1.8 ± 0.0 | 1.2 ± 0.1 | 1.2 ± 0.1 | 1.2 ± 0.1 | 1.1 ± 0.1 |
| 5g_static | 2.5 ± 0.3 | 2.9 ± 0.0 | 4.0 ± 0.0 | 2.6 ± 0.5 | 2.5 ± 0.3 | 2.6 ± 0.3 | 1.8 ± 0.2 |
| satellite_synth | 2.2 ± 0.2 | 1.4 ± 0.0 | 3.8 ± 0.0 | 2.2 ± 0.2 | 2.2 ± 0.2 | 2.2 ± 0.2 | 1.2 ± 0.1 |
| outage_synth | 8.9 ± 1.1 | 4.1 ± 0.0 | 14.0 ± 0.0 | 8.9 ± 1.1 | 8.8 ± 1.1 | 8.9 ± 1.1 | 3.9 ± 0.2 |
| low_bw_synth | 17.0 ± 3.2 | 8.4 ± 0.0 | 20.6 ± 0.0 | 17.0 ± 3.2 | 16.2 ± 3.1 | 17.0 ± 3.2 | 8.2 ± 0.2 |

## Fraction of chunks under fallback control

| Scenario | xguard | input_ood_guard | ensemble_guard |
|---|---|---|---|
| in_dist | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| mixed_4g5g | 0.02 ± 0.01 | 0.01 ± 0.00 | 0.02 ± 0.00 |
| 5g_driving | 0.02 ± 0.02 | 0.01 ± 0.00 | 0.04 ± 0.00 |
| 5g_static | 0.03 ± 0.03 | 0.01 ± 0.00 | 0.09 ± 0.01 |
| satellite_synth | 0.01 ± 0.00 | 0.01 ± 0.00 | 0.01 ± 0.00 |
| outage_synth | 0.02 ± 0.03 | 0.01 ± 0.01 | 0.00 ± 0.00 |
| low_bw_synth | 0.00 ± 0.00 | 0.04 ± 0.01 | 0.00 ± 0.00 |

## Failure rate of the unguarded learned controller (share of sessions >0.5 QoE/chunk below RobustMPC)

| Scenario | failure rate |
|---|---|
| in_dist | 0.23 ± 0.05 |
| mixed_4g5g | 0.18 ± 0.10 |
| 5g_driving | 0.34 ± 0.13 |
| 5g_static | 0.69 ± 0.12 |
| satellite_synth | 0.27 ± 0.10 |
| outage_synth | 0.23 ± 0.02 |
| low_bw_synth | 0.39 ± 0.06 |
| pooled | 0.34 ± 0.08 |

## Detection, pooled over all test scenarios

| Detector | AUROC | alarm at/before onset | missed (no alarm) | false alarms (non-failing sessions) | median lead (chunks; negative = late) |
|---|---|---|---|---|---|
| xguard | 0.52 ± 0.10 | 0.00 ± 0.00 | 0.88 ± 0.09 | 0.06 ± 0.02 | -23.80 ± 10.81 |
| input_ood | 0.76 ± 0.03 | 0.00 ± 0.01 | 0.85 ± 0.02 | 0.01 ± 0.01 | -23.50 ± 5.46 |
| ensemble | 0.80 ± 0.05 | 0.00 ± 0.01 | 0.56 ± 0.03 | 0.05 ± 0.03 | -31.00 ± 0.89 |

## Detection per scenario (alarm rate / share of failing sessions with any alarm)

| Scenario | xguard | input_ood | ensemble |
|---|---|---|---|
| in_dist | 0.01 / 0.02 | 0.01 / 0.03 | 0.00 / 0.00 |
| mixed_4g5g | 0.12 / 0.29 | 0.06 / 0.18 | 0.12 / 0.52 |
| 5g_driving | 0.11 / 0.19 | 0.05 / 0.15 | 0.30 / 0.68 |
| 5g_static | 0.18 / 0.18 | 0.06 / 0.06 | 0.57 / 0.74 |
| satellite_synth | 0.03 / 0.02 | 0.02 / 0.10 | 0.13 / 0.36 |
| outage_synth | 0.09 / 0.04 | 0.05 / 0.23 | 0.00 / 0.00 |
| low_bw_synth | 0.00 / 0.00 | 0.16 / 0.41 | 0.00 / 0.00 |

## Ablations (seed 0 only, pooled detection)

| Variant | AUROC | at/before onset | missed | false alarms |
|---|---|---|---|---|
| attr_gxi | 0.49 | 0.00 | 0.98 | 0.03 |
| attr_occ | 0.66 | 0.00 | 0.84 | 0.03 |
| attr_ig | 0.50 | 0.00 | 0.94 | 0.09 |
| clusters_1 | 0.65 | 0.00 | 0.75 | 0.03 |
| clusters_2 | 0.67 | 0.00 | 0.70 | 0.05 |
| clusters_8 | 0.51 | 0.00 | 0.91 | 0.10 |
| fixed_threshold | 0.51 | 0.00 | 0.99 | 0.02 |
| alpha_0.01 | 0.50 | 0.00 | 1.00 | 0.00 |
| alpha_0.1 | 0.50 | 0.00 | 0.92 | 0.12 |
| distilled | 0.61 | 0.00 | 0.98 | 0.01 |

Distilled attribution model, cosine similarity to Integrated Gradients on calibration data: 0.973

### Closed-loop ablations (QoE per chunk)

| Scenario | xguard default (dwell 6, MPC) | dwell_2 | dwell_12 | fallback_bba |
|---|---|---|---|---|
| in_dist | 1.26 | 1.26 | 1.26 | 1.26 |
| mixed_4g5g | 2.18 | 2.18 | 2.18 | 2.18 |
| 5g_driving | 2.35 | 2.35 | 2.35 | 2.36 |
| 5g_static | 2.30 | 2.30 | 2.31 | 2.31 |
| satellite_synth | 2.12 | 2.12 | 2.12 | 2.12 |
| outage_synth | 0.46 | 0.45 | 0.46 | 0.35 |
| low_bw_synth | -1.82 | -1.82 | -1.82 | -1.82 |

### Per-decision cost (microseconds, numpy on one CPU core)

| Operation | µs |
|---|---|
| policy | 8 |
| ig32 | 102 |
| grad_x_input | 40 |
| distilled | 10 |
| score | 23 |

### Attribution mass by feature group (Integrated Gradients, seed 0)

| Scenario | last_quality | buffer | throughput_hist | delay_hist | next_sizes | remaining |
|---|---|---|---|---|---|---|
| train | 0.005 | 0.082 | 0.697 | 0.118 | 0.023 | 0.076 |
| in_dist | 0.004 | 0.104 | 0.644 | 0.131 | 0.026 | 0.092 |
| mixed_4g5g | 0.004 | 0.122 | 0.620 | 0.124 | 0.019 | 0.112 |
| 5g_driving | 0.004 | 0.132 | 0.597 | 0.122 | 0.020 | 0.125 |
| 5g_static | 0.003 | 0.137 | 0.613 | 0.102 | 0.013 | 0.131 |
| satellite_synth | 0.004 | 0.172 | 0.512 | 0.149 | 0.022 | 0.141 |
| outage_synth | 0.005 | 0.093 | 0.643 | 0.153 | 0.025 | 0.081 |
| low_bw_synth | 0.010 | 0.065 | 0.815 | 0.060 | 0.016 | 0.034 |

### Share of decisions per bitrate level (seed 0; levels 0.5, 1.5, 4, 8, 16, 35 Mbit/s)

| Scenario | L0 | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|---|
| train | 0.02 | 0.23 | 0.32 | 0.43 | 0.00 | 0.00 |
| in_dist | 0.03 | 0.13 | 0.35 | 0.49 | 0.00 | 0.00 |
| mixed_4g5g | 0.00 | 0.08 | 0.14 | 0.77 | 0.00 | 0.00 |
| 5g_driving | 0.00 | 0.04 | 0.08 | 0.87 | 0.00 | 0.00 |
| 5g_static | 0.00 | 0.03 | 0.02 | 0.95 | 0.00 | 0.00 |
| satellite_synth | 0.01 | 0.08 | 0.07 | 0.84 | 0.00 | 0.00 |
| outage_synth | 0.03 | 0.17 | 0.38 | 0.42 | 0.00 | 0.00 |
| low_bw_synth | 0.09 | 0.61 | 0.25 | 0.05 | 0.00 | 0.00 |
