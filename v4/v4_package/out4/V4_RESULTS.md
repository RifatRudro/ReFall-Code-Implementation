# V4_RESULTS: V3 versus V4

## 1. Verdicts

| Target | Verdict | Metric and values |
|---|---|---|
| **B1** | **MET** | Guarded-imitation mean versus RobustMPC: V4 +0.03 [-0.01, 0.07]; V3 counterpart (replay guard on from-scratch) -0.06 [-0.16, 0.02]. Guarded-imitation tail share: V4 0.06 [0.04, 0.08]; V3 rg_replay 0.11 (V4 interval [0.07, 0.16]). Qualification: the guard's own effect on the imitation controller is null (-0.00 [-0.01, 0.01] mean, -0.00 [-0.01, 0.00] tail share); the result is attributable to the controller. |
| **B2** | **PARTIALLY MET** | B2(i) NOT MET (Task 2a: hypothesised mechanism refuted, Pearson 0.01 [-0.09, 0.05]). B2(ii) MET (Task 2b: minimum detectable effect 0.04 to 0.09). B2(iii) PARTIAL (Task 2d: leave-one-seed-out 8 correct, 2 uncertain, 0 wrong; leave-one-scenario-out 8 of 14). V3 counterpart: a negative result and a failed predictor with no diagnosis. |
| **B3** | **MET** | V4_INTEGRITY: 245 of 245 point estimates exact; aggregate output byte-identical; 12 of 12 frozen checksums unchanged. |
| **External** | **PARTIAL** | Weak-controller rescue replicates on the 4G and Starlink proxies (guard effect on from-scratch tail share -0.53 [-0.63, -0.45] and -0.98 [-1.00, -0.93]); the strong-controller arm is trivially satisfied; thresholds not transferred. No V3 counterpart. |

## 2. Headline table

V3 cells are copied from `out3/V3_RESULTS.md`. Where V3 printed no interval, the V3 point value is shown and the interval computed in V4 is marked as such. Δ is V4 minus V3; where both columns describe the same quantity on the same data, Δ is zero by reproduction. New intervals use bootstrap seed 20261120 or the seed of the task named.

| Metric | V3 | V4 | Δ |
|---|---|---|---|
| From-scratch (unguarded) vs RobustMPC, real-trace avg | not printed in V3 | -0.12 [-0.22, -0.02] | n/a |
| From-scratch (unguarded) vs RobustMPC, all-scenario avg | -0.20 [-0.32, -0.09] | -0.20 [-0.32, -0.09] (reproduced) | 0 (same data) |
| Replay guard on from-scratch vs RobustMPC, real-trace avg | -0.06 [-0.15, 0.03] | reproduced by the byte-identical rerun | 0 (same data) |
| Replay guard on from-scratch vs RobustMPC, all-scenario avg | -0.06 [-0.16, 0.02] | -0.06 [-0.16, 0.02] (reproduced) | 0 (same data) |
| Imitation-init vs RobustMPC, all-scenario avg | 0.04 [-0.01, 0.08] | 0.04 [-0.01, 0.08] (reproduced) | 0 (same data) |
| Guarded controller vs RobustMPC (V3: guard on from-scratch; V4: guard on imitation) | -0.06 [-0.16, 0.02] | +0.03 [-0.01, 0.07] | +0.10 [0.03, 0.17] (paired) |
| rg_replay tail share (from-scratch) | 0.11 (no interval in V3) | 0.11 [0.07, 0.16] | 0 (same data; interval new) |
| Guarded-imitation tail share | not run | 0.06 [0.04, 0.08] | -0.06 [-0.09, -0.03] against rg_replay (paired) |
| Unguarded imitation tail share | not printed in V3 | 0.06 [0.04, 0.08] | n/a |
| Unguarded from-scratch tail share | 0.24 (no interval in V3) | 0.24 [0.18, 0.29] | 0 (same data; interval new) |
| Predictor pinball improvement over constant | -11.5% (no interval in V3) | -11.5% [-18.9%, -4.1%] (t-interval over 5 seeds) | 0 (regenerated identically) |
| Predictor correlation with true regret | 0.25 (no interval in V3) | 0.25 [0.16, 0.35] (t-interval over 5 seeds) | 0 (regenerated identically) |
| Gate pass count | 0 of 5 | 0 of 5 (exact 95% upper bound on the pass rate: 52%) | 0 |

Note on labels: earlier briefs called -0.06 [-0.15, 0.03] "from-scratch vs RobustMPC, real-trace". In V3 that number is the **replay guard on the from-scratch controller** against RobustMPC. The unguarded from-scratch controller's real-trace average was not printed in V3 and is computed here.

## 3. Claim table

This table is the single source of truth for what the paper may say. Statuses: Y / PARTIAL / N / TRIVIAL / UNTESTED.

| Claim | Status | Task | Evidence (95% CI) | V3 counterpart |
|---|---|---|---|---|
| Guard reduces from-scratch tail-share (in-dataset) | Y | V3, Task 1, 2c | tail share 0.24 [0.18, 0.29] to 0.11 [0.07, 0.16]; guard effect -0.12 [-0.16, -0.09]; 5 of 5 seeds | 0.24 to 0.11 (no interval in V3) |
| Guard is inert on imitation controller (in-dataset) | Y | Task 1 | average effect on tail share -0.00 [-0.01, 0.00], on mean QoE -0.00 [-0.01, 0.01]; 0 of 5 seeds show a tail reduction. Small per-scenario effects exist: in_dist -0.03 [-0.06, -0.01], 5g_static +0.04 [0.01, 0.07] | not run in V3 |
| Guard improves mean QoE over the unguarded controller | PARTIAL (locked status was N; see mismatch note) | V3, Task 1 | from-scratch: +0.14 [0.07, 0.20]; imitation: -0.00 [-0.01, 0.01] | +0.14 [0.07, 0.20] (from-scratch only) |
| Guard reaches RobustMPC on the from-scratch controller | N (not demonstrated) | V3, Task 3 | in-dataset -0.06 [-0.16, 0.02] (interval includes 0, so neither reaching nor falling short is established); external 4G -0.06 [-0.09, -0.01], Starlink -0.11 [-0.12, -0.11] | -0.06 [-0.16, 0.02] |
| Guard preserves imitation-controller parity | PARTIAL (imitation already at parity; guard's own effect null) | Task 1 | guarded +0.03 [-0.01, 0.07]; unguarded +0.04 [-0.01, 0.08]; guard effect -0.00 [-0.01, 0.01] | unguarded +0.04 [-0.01, 0.08] |
| Guard eliminates tail failures | N (low_bw_synth: 0.43 to 0.26) | V3, Task 1 | low_bw_synth tail share 0.43 [0.24, 0.61] to 0.26 [0.11, 0.42]; average 0.11 [0.07, 0.16] remains | 0.43 to 0.26 |
| Conditional pattern replicates on 4G OOD | PARTIAL (weak-arm replicates; strong-arm trivially satisfied; fast-link regime) | Task 3 | from-scratch tail 0.53 [0.45, 0.63], guard effect -0.53 [-0.63, -0.45]; imitation tail 0.00 [0.00, 0.00], gap -0.02 [-0.04, -0.00] | none |
| Conditional pattern replicates on Starlink proxy | PARTIAL (same; link capacity 4-6x top bitrate; single failure mode) | Task 3 | from-scratch tail 0.98 [0.93, 1.00], guard effect -0.98 [-1.00, -0.93]; imitation tail 0.00 [0.00, 0.00], gap -0.02 [-0.03, -0.01] | none |
| Guarded from-scratch reaches RobustMPC externally | N (4G -0.06; Starlink -0.11) | Task 3 | 4G -0.06 [-0.09, -0.01]; Starlink -0.11 [-0.12, -0.11] | none |
| Regret predictor mechanism (inherited replay bias) | N (Task 2a) | Task 2a | Pearson 0.01 [-0.09, 0.05]; correcting the replay input changes abs. error by -0.001 [-0.004, 0.000] | gate failed 0 of 5; no mechanism offered |
| Regret prediction is inherently unlearnable from recent history | UNTESTED (descriptive only) | Task 2a | window-to-window regret correlation 0.12; predictor abs. error 0.39 [0.34, 0.44] against 0.37 for a constant (the 0.12 and 0.37 are point values without intervals) | none |
| Ablation null means parameters have no effect | N (MDE ~0.09; underpowered for smaller effects) | Task 2b | four averaged differences between -0.01 [-0.07, 0.05] and 0.03 [-0.01, 0.08]; minimum detectable effect 0.04 to 0.09; 2 of 16 per-scenario cells remain significant after Holm adjustment | "all within 2.25 to 2.30" |
| Prescription thresholds validate externally | N (not transferred or refit) | Task 3 | no threshold was applied to external data | none |
| Prescription bracket never misclassifies held-out seed controllers | Y (0/10 wrong; 8 correct, 2 uncertain) | Task 2d | X: 8 correct, 2 uncertain, 0 wrong; Y: 8 correct, 2 uncertain, 0 wrong (counts; no interval applies) | none |
| Prescription transfers to single scenarios | N (8/14 correct, 6 uncertain, 0 wrong; too coarse) | Task 2d | 8 of 14 scenario-family cells correct, 6 inside the bracket, 0 wrong (counts) | none |

Rows that differ from the locked statuses:

- **"Guard improves mean QoE over the unguarded controller"** was locked as N. The evidence is +0.14 [0.07, 0.20] on the from-scratch controller and -0.00 [-0.01, 0.01] on the imitation controller, and the spine's section 3 states the +0.14. N would contradict that, so the row is recorded as PARTIAL (yes for the weak controller, no for the strong one).
- **"Guard reaches RobustMPC on the from-scratch controller"** keeps status N, but its note is changed from "narrows, does not close" to "not demonstrated": in-dataset the interval (-0.06 [-0.16, 0.02]) includes 0, so falling short is established only on the external sets.
- No row uses TRIVIAL as its status; the trivially satisfied strong-controller arm is recorded inside the two external PARTIAL rows, as in the locked wording.

All rows not marked Y appear in section 7 of `V4_PAPER_SPINE.md`.

## 4. Protocol integrity

Quoted from `out4/V4_INTEGRITY.md`:

| Check | Result |
|---|---|
| 1. Point estimates recomputed from `out3/rg3_seed*.json` with independent code | PASS: 245 of 245 cells match to printed precision |
| 2. `rg3_aggregate.py` rerun unchanged to `/tmp/v3check`, diffed against frozen `V3_RESULTS.md` | PASS: byte-identical, including every interval and Holm p-value |
| 3. Vendored `code/lib_v3.py` equivalence | PASS |
| 4. h=8 predictor regenerated with identical seeds | PASS: max abs. difference in gate statistics 0.0e+00 |

Frozen files re-hashed now: 12 of 12 match the checksums in the V4_INTEGRITY table. `out4/V4_TASK3.md` was not modified after acceptance (sha256 begins 8c57ab20842da69d).

Point estimates reproduce exactly from out3/rg3_seed*.json; the aggregate output is byte-identical under rerun; the vendored library is source-equivalent; the h=8 predictor regenerates bit-exactly.

Scope of that statement: bit-exactness was shown on one machine and numpy version; the vendored-library check reran one scenario for one seed, plus one further scenario and the full unguarded-imitation set during Task 1. V3 numbers reused in V4 with a new bootstrap seed matched the printed V3 intervals to two decimals. No protocol violation was found.

## 5. Abstract draft

Runtime fallback guards in ABR streaming exhibit strictly conditional utility: they reduce tail failures in a brittle learned controller, become inert once imitation initialisation closes the mean-QoE gap, and cannot be improved via short-horizon regret prediction because regret is not persistent across 8-chunk windows. The conditional pattern replicates qualitatively on two external trace collections, but only in the fast-link regime where the weak controller's failure is bitrate under-selection; the guard narrows but does not close the mean-QoE gap on any dataset tested. Against targets fixed beforehand, the safety target was met, though the gain comes from the stronger controller and not the guard; the contribution target was met in part (an ablation power analysis and a bracketed deployment rule checked across seeds only, while the hypothesised predictor mechanism was refuted); every earlier result reproduced exactly. External evidence is trace-replay proxy only.

(141 words.)
