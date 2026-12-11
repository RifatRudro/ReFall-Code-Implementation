# V4_TASK2b: is the ablation null informative?

Comment references: ablation null (brief C15; V3 C10-C11).

Data: frozen V3 results only. The ablations were run in V3 on the **from-scratch** controller, on the 4 real-trace scenarios. Intervals: vendored `bootdist()`, 4000 resamples over trace windows, bootstrap seed 20261116.

## 1. Difference from the frozen guard, mean QoE per chunk

| Variant | in_dist | mixed_4g5g | 5g_driving | 5g_static | average of 4 real-trace scenarios |
|---|---|---|---|---|---|
| horizon 4 (frozen: 8) | -0.02 [-0.06, 0.01] | -0.01 [-0.06, 0.03] | 0.06 [0.02, 0.14] | 0.09 [-0.03, 0.25] | 0.03 [-0.01, 0.08] |
| horizon 16 | 0.02 [-0.00, 0.04] | -0.05 [-0.08, -0.02] | -0.02 [-0.06, 0.04] | 0.03 [-0.05, 0.15] | -0.00 [-0.03, 0.03] |
| budget 0.25 (frozen: 0.5) | -0.00 [-0.03, 0.02] | -0.01 [-0.06, 0.02] | 0.05 [0.00, 0.12] | 0.07 [0.00, 0.18] | 0.03 [-0.00, 0.06] |
| budget 1.0 | 0.01 [-0.05, 0.06] | -0.04 [-0.08, 0.00] | -0.07 [-0.14, 0.03] | 0.05 [-0.14, 0.30] | -0.01 [-0.07, 0.05] |

Per-scenario cells: 4 of 16 intervals exclude 0 before correction; 2 of 16 remain below 0.05 after Holm adjustment across the 16 cells (smallest adjusted p = 0.008). The uncorrected per-scenario effects have opposite signs in different scenarios and cancel in the average.

## 2. Minimum detectable effect

Two methods, because the design has two sources of variation.

- **Window method (matches the V3 intervals).** Standard error = standard deviation of the bootstrap distribution of the 4-scenario average difference (seeds averaged, windows resampled). Minimum detectable effect at two-sided 5% significance and 80% power = (1.960 + 0.842) x standard error.
- **Seed method (answers "at 5 seeds").** The 5 per-seed average differences are treated as the sample. Standard error = their standard deviation / sqrt(5). Minimum detectable effect = (t(0.975, 4 df) + t(0.80, 4 df)) x standard error = (2.776 + 0.941) x standard error. This treats the windows as fixed, so it measures seed-to-seed reproducibility only.

| Variant | observed difference [95% CI] | MDE, window method | per-seed differences | mean over seeds, seed SE | MDE, seed method |
|---|---|---|---|---|---|
| horizon 4 (frozen: 8) | 0.03 [-0.01, 0.08] | 0.06 | -0.01, +0.01, +0.07, +0.01, +0.07 | +0.03, 0.017 | 0.06 |
| horizon 16 | -0.00 [-0.03, 0.03] | 0.05 | +0.01, -0.03, -0.01, -0.02, +0.04 | -0.00, 0.012 | 0.04 |
| budget 0.25 (frozen: 0.5) | 0.03 [-0.00, 0.06] | 0.04 | +0.02, -0.02, +0.06, +0.02, +0.06 | +0.03, 0.014 | 0.05 |
| budget 1.0 | -0.01 [-0.07, 0.05] | 0.09 | +0.03, -0.09, +0.03, -0.04, +0.01 | -0.01, 0.023 | 0.09 |

## 3. Conclusion

- All four averaged difference intervals include 0.
- The window-method minimum detectable effect is 0.04 to 0.09 QoE per chunk, and the seed-method value is 0.04 to 0.09. The statement the data support is: "no ablation changes mean QoE on real traces by more than about 0.09", not "the parameters have no effect".
- Scale for comparison: the guard's entire benefit over the unguarded from-scratch controller on the same 4 scenarios is 0.06 [-0.02, 0.13] (0.14 [0.07, 0.19] over all 7). The minimum detectable effects are 71% to 142% of that benefit.
- **Verdict: UNDERPOWERED for tuning sensitivity.** The design can detect an ablation effect only if it is roughly as large as the guard's whole real-trace benefit. It rules out large effects (above about 0.09); it cannot distinguish "insensitive" from "sensitive at a fraction of the guard's benefit". The V3 statement that ablations show insensitivity should be weakened accordingly.
- The two methods give similar values, so neither seeds nor windows alone is the bottleneck at this effect size.
- What would change the verdict: more independent windows per scenario and more seeds together; either alone shrinks only one of the two figures.

## 4. Context on the guard being inert for the imitation controller

The guard's own effect on the imitation controller is null (Task 1), so a guard that rarely intervenes on a strong controller would be expected to be insensitive to its parameters there. That reasoning does not apply to the ablations above: they were run on the from-scratch controller, where the guard is in charge of control for about a third of chunks and has a detectable effect. The null here therefore cannot be attributed to an idle guard, and it is also not evidence for the conditional-benefit account; that account rests on Task 1 and Task 2c. No ablation was run on the imitation controller.

Command: `python3 code/v4_task2cb.py` (from `code/`).
