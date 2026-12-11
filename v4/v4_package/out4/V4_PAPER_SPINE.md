# V4_PAPER_SPINE

Comment numbering: brief C6 / C8 (Starlink, 4G) = V3 C12 (data); brief C12 (guard versus controller quality) = closest V3 C1-C2; brief C13 (packet-level) = V3 C13 (simulator validation); brief C14 (predictor) = V3 C3-C5; brief C15 (ablation null) = V3 C10-C11.

## 1. Setup

Runtime fallback guards in ABR streaming exhibit strictly conditional utility: they reduce tail failures in a brittle learned controller, become inert once imitation initialisation closes the mean-QoE gap, and cannot be improved via short-horizon regret prediction because regret is not persistent across 8-chunk windows. The conditional pattern replicates qualitatively on two external trace collections, but only in the fast-link regime where the weak controller's failure is bitrate under-selection; the guard narrows but does not close the mean-QoE gap on any dataset tested.

All results use frozen protocol v3: 5 seeds, selection / calibration / test sets disjoint by drive, a trace-driven simulator with a six-level video (0.5 to 35 Mbit/s), a logarithmic QoE, and gates declared in code before the runs they govern. Every interval is a 95% bootstrap over trace windows. V4 added no training; it added one closed-loop run (the replay guard on the imitation-initialised controller), analyses of saved results, and proxy runs on external traces.

Reproduction (V4_INTEGRITY): 245 of 245 V3 point estimates recomputed exactly with independent code; the aggregation script rerun unchanged gives byte-identical output; the vendored harness is a byte-for-byte copy of the frozen functions and reproduces per-session results with zero difference; the horizon-8 regret predictor regenerates with identical gate statistics on all 5 seeds.

Novelty claim: "a pre-registered diagnostic of when safety wrappers for learned ABR controllers are worth deploying, plus a prescription derived from it, verified against the V3 result frontier." No novel controller or guard is claimed.

## 2. Main result

The from-scratch learned controller is below RobustMPC: -0.20 [-0.32, -0.09] QoE per chunk over the 7 test scenarios (-0.12 [-0.22, -0.02] on the 4 real-trace scenarios). The imitation-initialised controller is at parity: +0.04 [-0.01, 0.08] (0.01 [-0.05, 0.06] on real traces). Imitation initialisation reaches parity; training from scratch does not.

## 3. Safety result

Task 1 returns CASE STRONG with a qualification. The guarded imitation controller has tail share 0.06 [0.04, 0.08] and is +0.03 [-0.01, 0.07] against RobustMPC. But the unguarded imitation controller is already at 0.06 [0.04, 0.08], and the guard's own effect on it is -0.00 [-0.01, 0.01] in mean QoE and -0.00 [-0.01, 0.00] in tail share. The improvement over V3 is attributable to the stronger controller, not to the guard. **B1 verdict: MET as defined, not attributable to the guard.**

On the from-scratch controller the guard reduces tail share by -0.12 [-0.16, -0.09] (from 0.24 [0.18, 0.29] to 0.11 [0.07, 0.16]) and raises mean QoE by +0.14 [0.07, 0.20]. The conditional-benefit thesis is anchored here: a detectable tail reduction for 5 of 5 from-scratch seeds and 0 of 5 imitation seeds (Task 2c).

## 4. Diagnostic result

Predictor (brief C14; V3 C3-C5). The mechanism stated before the analysis, that the predictor inherits the replay's bias, is NOT MET: predictor error does not track the error in its replay input (Pearson 0.01 [-0.09, 0.05]), and correcting that input changes mean absolute error by -0.001 [-0.004, 0.000]. The descriptive alternative: true regret correlates only 0.12 between consecutive 8-chunk windows, and the predictor's absolute error is 0.39 [0.34, 0.44] against 0.37 for a constant. This is a description, not a pre-registered test. **B2(i): NOT MET.**

Ablations (brief C15; V3 C10-C11). The minimum detectable effect is 0.04 to 0.09 QoE per chunk by both the window and the seed method, against averaged differences between -0.01 [-0.07, 0.05] and 0.03 [-0.01, 0.08]. The ablation null converts to "no effect larger than about 0.09", which is 71% to 142% of the guard's whole real-trace benefit, so the design is underpowered for smaller effects. **B2(ii): MET.**

## 5. External results

PROXY — not live-network validation: the existing controllers and guard were run unmodified on the out-of-distribution sets of ABRBench-4G+ (101 traces) and on a 30-trace Starlink subset processed from StarNet. On both, the guard removed the from-scratch controller's bad sessions (tail share 0.53 [0.45, 0.63], guard effect -0.53 [-0.63, -0.45] on 4G; 0.98 [0.93, 1.00], guard effect -0.98 [-1.00, -0.93] on Starlink) and left the imitation-initialised controller unchanged, but that controller had no bad sessions to remove and sat slightly below RobustMPC (-0.02 [-0.04, -0.00] and -0.02 [-0.03, -0.01]), so the replication is rated PARTIAL. Guarded from-scratch stayed below RobustMPC on both (4G -0.06 [-0.09, -0.01]; Starlink -0.11 [-0.12, -0.11]), both collections are fast links that probe one failure mode, and no threshold was transferred or refitted.

## 6. Prescription

"If the unguarded controller's tail share exceeds roughly 0.13 (bracket [0.07, 0.19]; leave-one-seed-out: 8 of 10 held-out controllers correct, 2 uncertain, 0 wrong), or if the guard's intervention rate exceeds roughly 22% (bracket [15%, 29%]; leave-one-seed-out: 8 of 10 correct, 2 uncertain, 0 wrong), the controller is likely to benefit from the guard through fewer bad sessions. Below these brackets the guard had no detectable effect and should not be deployed in the expectation of a mean-QoE gain. The point values are conventions; only the brackets are identifiable from this data, and a controller inside a bracket cannot be classified. The rule was validated across seeds of two controller families on shared test windows, not on a new family, new traces or a single scenario (leave-one-scenario-out: 8 of 14 cells correct, 6 uncertain, 0 wrong)."

Across five leave-one-seed-out folds, the bracket never misclassified a held-out controller (0 of 10 wrong; 8 correct, 2 inside the bracket) for either X or Y; the bracket is a conservative screen, not a tight classifier.

Validated across seeds of two controller families on shared test windows; not validated on a new family, new traces, or a single scenario (leave-one-scenario-out: 8 of 14 cells correct, 6 uncertain, 0 wrong). **B2(iii): PARTIAL.**

## 7. Limitations

External evidence is limited to trace-replay proxies in the same simulator, not live-network validation. The existing controllers and guard were run unmodified on two public trace collections: the out-of-distribution sets of ABRBench-4G+ (101 traces, 148 sessions) and a 30-trace Starlink subset processed from StarNet (78 sessions). The qualitative pattern — the guard reduces bad sessions for the weak from-scratch controller and has no detectable effect on the imitation-initialised controller — replicated on the 4G set (PARTIAL) and on the Starlink subset (PARTIAL). Both collections are fast links on which the from-scratch controller fails in a single way (it under-selects bitrate), and on the Starlink subset link capacity is several times the top bitrate of our video model, so these proxies do not probe slow or outage-prone links, where the guard was weakest in our own data. The numeric thresholds of the prescription were neither transferred to nor refitted on the external traces. The full StarNet dataset was not used, no packet-level or emulation experiment was run, and no newer learned controller was evaluated. The numeric prescription was not transferred or refitted on external data, so the brackets remain in-dataset results.

(a) Two controller-quality clusters only; no intermediate controller; any X in [0.07, 0.19] fits equally.

(b) Condition (d) of the external replication is trivially satisfied because the imitation controller has zero bad sessions on external data; the guard's effect on a strong controller with occasional bad sessions is untested.

(c) The external data probes one failure mode (fast-link bitrate under-selection), not the slow-link and outage regimes where V3 found the guard weakest.

(d) Guarded from-scratch remains below RobustMPC on every external set (4G -0.06 [-0.09, -0.01]; Starlink -0.11 [-0.12, -0.11]).

Claims the paper may not make, or may make only with the stated qualification (every claim-table row not marked Y):

(e) *Guard improves mean QoE over the unguarded controller* [PARTIAL]: The guard raises mean QoE only for the weak from-scratch controller (+0.14 [0.07, 0.20]); on the imitation controller its effect is -0.00 [-0.01, 0.01].

(f) *Guard reaches RobustMPC on the from-scratch controller* [N]: Guarded from-scratch is not shown to reach RobustMPC: in-dataset the difference is -0.06 [-0.16, 0.02], and it is below RobustMPC on both external sets.

(g) *Guard preserves imitation-controller parity* [PARTIAL]: The imitation controller is at parity with RobustMPC with or without the guard; the guard contributes nothing detectable to that.

(h) *Guard eliminates tail failures* [N]: The guard does not remove all bad sessions: 0.11 [0.07, 0.16] remain on average and 0.26 [0.11, 0.42] at low bandwidth.

(i) *Conditional pattern replicates on 4G OOD* [PARTIAL]: Covered by the Task 3 paragraph and items (b) and (c).

(j) *Conditional pattern replicates on Starlink proxy* [PARTIAL]: Covered by the Task 3 paragraph and items (b) and (c).

(k) *Guarded from-scratch reaches RobustMPC externally* [N]: Covered by item (d).

(l) *Regret predictor mechanism (inherited replay bias)* [N]: The hypothesised mechanism for the predictor's failure (inherited replay bias) was tested and refuted.

(m) *Regret prediction is inherently unlearnable from recent history* [UNTESTED]: That regret cannot be predicted from recent history is a description (correlation 0.12 between consecutive windows), not a tested result; only one predictor design at one horizon was tried.

(n) *Ablation null means parameters have no effect* [N]: The ablations rule out effects above about 0.09 QoE per chunk only; smaller effects are undetectable, and 2 of 16 per-scenario cells differ after correction.

(o) *Prescription thresholds validate externally* [N]: Covered by the appended sentence above.

(p) *Prescription transfers to single scenarios* [N]: The prescription does not classify single scenarios: 6 of 14 scenario-level cells fall inside the bracket.

Unresolved from V3 and carried forward: one small dataset from one operator (V3 C12); a custom simulator with synthetic chunk sizes, never validated against a standard simulator or a real player (V3 C13); a single QoE metric, on which RobustMPC was not separately optimised (V3 C6); an untested assumption that throughput is independent of the chosen bitrate, with only an ad hoc sensitivity model (V3 C8); no credible BOLA baseline and no newer learned controllers (V3 C14); no formal guarantee and no systematic related-work positioning (V3 C15); no packet-level or emulation evidence (brief C13).

On wording: "pre-registered" here means declared in the protocol or analysis script before the relevant run; nothing was registered with a third party. The thesis sentence in section 1 is used as supplied; two of its clauses go further than the evidence, as listed in the claim table: the predictor clause rests on a description marked UNTESTED, and "does not close the mean-QoE gap" is established on the external sets but not in-dataset, where the interval (-0.06 [-0.16, 0.02]) includes 0.

