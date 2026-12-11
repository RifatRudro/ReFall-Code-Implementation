"""V4 Tasks 4 and 5: writes out4/V4_PAPER_SPINE.md and out4/V4_RESULTS.md from the task outputs. Analysis only."""
import json, hashlib, re, pickle, numpy as np, lib_v3 as L
from scipy import stats
OUT3, OUT4 = '../out3', '../out4'; BSEED = 20261120
L.load_results(OUT3); L.rng = np.random.RandomState(BSEED); f3 = L.f3
rl_real = L.pooled('rl', 'mpc', L.REAL); im_real = L.pooled('rl_imit', 'mpc', L.REAL)
P_ = [pickle.load(open(f'{OUT4}/pred_seed{s}.pkl', 'rb')) for s in range(5)]


def tci(v):
    v = np.array(v); h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return v.mean(), v.mean() - h, v.mean() + h


imp = tci([100 * p['gate']['improvement'] for p in P_]); cor = tci([p['gate']['corr'] for p in P_]); cp_hi = 1 - 0.025 ** (1 / 5)
d2 = json.load(open(f'{OUT4}/task2d_summary.json')); t3 = open(f'{OUT4}/V4_TASK3.md').read()
lim3 = re.search(r'## 6\. Limitation paragraph.*?\n\n"(.*?)"\n', t3, re.S).group(1)
THESIS = ("Runtime fallback guards in ABR streaming exhibit strictly conditional utility: they reduce tail failures in a brittle learned controller, become inert once imitation initialisation closes the mean-QoE gap, "
          "and cannot be improved via short-horizon regret prediction because regret is not persistent across 8-chunk windows. The conditional pattern replicates qualitatively on two external trace collections, "
          "but only in the fast-link regime where the weak controller's failure is bitrate under-selection; the guard narrows but does not close the mean-QoE gap on any dataset tested.")
NOVEL = '"a pre-registered diagnostic of when safety wrappers for learned ABR controllers are worth deploying, plus a prescription derived from it, verified against the V3 result frontier."'
CLAIMS = [  # claim, status, task, evidence with CI, V3 counterpart, limitation text (None if status Y)
 ('Guard reduces from-scratch tail-share (in-dataset)', 'Y', 'V3, Task 1, 2c', 'tail share 0.24 [0.18, 0.29] to 0.11 [0.07, 0.16]; guard effect -0.12 [-0.16, -0.09]; 5 of 5 seeds', '0.24 to 0.11 (no interval in V3)', None),
 ('Guard is inert on imitation controller (in-dataset)', 'Y', 'Task 1', 'average effect on tail share -0.00 [-0.01, 0.00], on mean QoE -0.00 [-0.01, 0.01]; 0 of 5 seeds show a tail reduction. Small per-scenario effects exist: in_dist -0.03 [-0.06, -0.01], 5g_static +0.04 [0.01, 0.07]', 'not run in V3', None),
 ('Guard improves mean QoE over the unguarded controller', 'PARTIAL (locked status was N; see mismatch note)', 'V3, Task 1', 'from-scratch: +0.14 [0.07, 0.20]; imitation: -0.00 [-0.01, 0.01]', '+0.14 [0.07, 0.20] (from-scratch only)', 'The guard raises mean QoE only for the weak from-scratch controller (+0.14 [0.07, 0.20]); on the imitation controller its effect is -0.00 [-0.01, 0.01].'),
 ('Guard reaches RobustMPC on the from-scratch controller', 'N (not demonstrated)', 'V3, Task 3', 'in-dataset -0.06 [-0.16, 0.02] (interval includes 0, so neither reaching nor falling short is established); external 4G -0.06 [-0.09, -0.01], Starlink -0.11 [-0.12, -0.11]', '-0.06 [-0.16, 0.02]', 'Guarded from-scratch is not shown to reach RobustMPC: in-dataset the difference is -0.06 [-0.16, 0.02], and it is below RobustMPC on both external sets.'),
 ('Guard preserves imitation-controller parity', 'PARTIAL (imitation already at parity; guard\'s own effect null)', 'Task 1', 'guarded +0.03 [-0.01, 0.07]; unguarded +0.04 [-0.01, 0.08]; guard effect -0.00 [-0.01, 0.01]', 'unguarded +0.04 [-0.01, 0.08]', 'The imitation controller is at parity with RobustMPC with or without the guard; the guard contributes nothing detectable to that.'),
 ('Guard eliminates tail failures', 'N (low_bw_synth: 0.43 to 0.26)', 'V3, Task 1', 'low_bw_synth tail share 0.43 [0.24, 0.61] to 0.26 [0.11, 0.42]; average 0.11 [0.07, 0.16] remains', '0.43 to 0.26', 'The guard does not remove all bad sessions: 0.11 [0.07, 0.16] remain on average and 0.26 [0.11, 0.42] at low bandwidth.'),
 ('Conditional pattern replicates on 4G OOD', 'PARTIAL (weak-arm replicates; strong-arm trivially satisfied; fast-link regime)', 'Task 3', 'from-scratch tail 0.53 [0.45, 0.63], guard effect -0.53 [-0.63, -0.45]; imitation tail 0.00 [0.00, 0.00], gap -0.02 [-0.04, -0.00]', 'none', 'covered by the Task 3 paragraph and items (b) and (c)'),
 ('Conditional pattern replicates on Starlink proxy', 'PARTIAL (same; link capacity 4-6x top bitrate; single failure mode)', 'Task 3', 'from-scratch tail 0.98 [0.93, 1.00], guard effect -0.98 [-1.00, -0.93]; imitation tail 0.00 [0.00, 0.00], gap -0.02 [-0.03, -0.01]', 'none', 'covered by the Task 3 paragraph and items (b) and (c)'),
 ('Guarded from-scratch reaches RobustMPC externally', 'N (4G -0.06; Starlink -0.11)', 'Task 3', '4G -0.06 [-0.09, -0.01]; Starlink -0.11 [-0.12, -0.11]', 'none', 'covered by item (d)'),
 ('Regret predictor mechanism (inherited replay bias)', 'N (Task 2a)', 'Task 2a', 'Pearson 0.01 [-0.09, 0.05]; correcting the replay input changes abs. error by -0.001 [-0.004, 0.000]', 'gate failed 0 of 5; no mechanism offered', 'The hypothesised mechanism for the predictor\'s failure (inherited replay bias) was tested and refuted.'),
 ('Regret prediction is inherently unlearnable from recent history', 'UNTESTED (descriptive only)', 'Task 2a', 'window-to-window regret correlation 0.12; predictor abs. error 0.39 [0.34, 0.44] against 0.37 for a constant (the 0.12 and 0.37 are point values without intervals)', 'none', 'That regret cannot be predicted from recent history is a description (correlation 0.12 between consecutive windows), not a tested result; only one predictor design at one horizon was tried.'),
 ('Ablation null means parameters have no effect', 'N (MDE ~0.09; underpowered for smaller effects)', 'Task 2b', 'four averaged differences between -0.01 [-0.07, 0.05] and 0.03 [-0.01, 0.08]; minimum detectable effect 0.04 to 0.09; 2 of 16 per-scenario cells remain significant after Holm adjustment', '"all within 2.25 to 2.30"', 'The ablations rule out effects above about 0.09 QoE per chunk only; smaller effects are undetectable, and 2 of 16 per-scenario cells differ after correction.'),
 ('Prescription thresholds validate externally', 'N (not transferred or refit)', 'Task 3', 'no threshold was applied to external data', 'none', 'covered by the appended sentence above'),
 ('Prescription bracket never misclassifies held-out seed controllers', 'Y (0/10 wrong; 8 correct, 2 uncertain)', 'Task 2d', 'X: 8 correct, 2 uncertain, 0 wrong; Y: 8 correct, 2 uncertain, 0 wrong (counts; no interval applies)', 'none', None),
 ('Prescription transfers to single scenarios', 'N (8/14 correct, 6 uncertain, 0 wrong; too coarse)', 'Task 2d', '8 of 14 scenario-family cells correct, 6 inside the bracket, 0 wrong (counts)', 'none', 'The prescription does not classify single scenarios: 6 of 14 scenario-level cells fall inside the bracket.')]
# ============================================================ Task 4
W = []; P = W.append
P('# V4_PAPER_SPINE\n')
P('Comment numbering: brief C6 / C8 (Starlink, 4G) = V3 C12 (data); brief C12 (guard versus controller quality) = closest V3 C1-C2; brief C13 (packet-level) = V3 C13 (simulator validation); brief C14 (predictor) = V3 C3-C5; brief C15 (ablation null) = V3 C10-C11.\n')
P('## 1. Setup\n')
P(THESIS + '\n')
P('All results use frozen protocol v3: 5 seeds, selection / calibration / test sets disjoint by drive, a trace-driven simulator with a six-level video (0.5 to 35 Mbit/s), a logarithmic QoE, and gates declared in code before the runs they govern. Every interval is a 95% bootstrap over trace windows. V4 added no training; it added one closed-loop run (the replay guard on the imitation-initialised controller), analyses of saved results, and proxy runs on external traces.\n')
P('Reproduction (V4_INTEGRITY): 245 of 245 V3 point estimates recomputed exactly with independent code; the aggregation script rerun unchanged gives byte-identical output; the vendored harness is a byte-for-byte copy of the frozen functions and reproduces per-session results with zero difference; the horizon-8 regret predictor regenerates with identical gate statistics on all 5 seeds.\n')
P(f'Novelty claim: {NOVEL} No novel controller or guard is claimed.\n')
P('## 2. Main result\n')
P(f'The from-scratch learned controller is below RobustMPC: -0.20 [-0.32, -0.09] QoE per chunk over the 7 test scenarios ({f3(rl_real)} on the 4 real-trace scenarios). The imitation-initialised controller is at parity: +0.04 [-0.01, 0.08] ({f3(im_real)} on real traces). Imitation initialisation reaches parity; training from scratch does not.\n')
P('## 3. Safety result\n')
P('Task 1 returns CASE STRONG with a qualification. The guarded imitation controller has tail share 0.06 [0.04, 0.08] and is +0.03 [-0.01, 0.07] against RobustMPC. But the unguarded imitation controller is already at 0.06 [0.04, 0.08], and the guard\'s own effect on it is -0.00 [-0.01, 0.01] in mean QoE and -0.00 [-0.01, 0.00] in tail share. The improvement over V3 is attributable to the stronger controller, not to the guard. **B1 verdict: MET as defined, not attributable to the guard.**\n')
P('On the from-scratch controller the guard reduces tail share by -0.12 [-0.16, -0.09] (from 0.24 [0.18, 0.29] to 0.11 [0.07, 0.16]) and raises mean QoE by +0.14 [0.07, 0.20]. The conditional-benefit thesis is anchored here: a detectable tail reduction for 5 of 5 from-scratch seeds and 0 of 5 imitation seeds (Task 2c).\n')
P('## 4. Diagnostic result\n')
P('Predictor (brief C14; V3 C3-C5). The mechanism stated before the analysis, that the predictor inherits the replay\'s bias, is NOT MET: predictor error does not track the error in its replay input (Pearson 0.01 [-0.09, 0.05]), and correcting that input changes mean absolute error by -0.001 [-0.004, 0.000]. The descriptive alternative: true regret correlates only 0.12 between consecutive 8-chunk windows, and the predictor\'s absolute error is 0.39 [0.34, 0.44] against 0.37 for a constant. This is a description, not a pre-registered test. **B2(i): NOT MET.**\n')
P('Ablations (brief C15; V3 C10-C11). The minimum detectable effect is 0.04 to 0.09 QoE per chunk by both the window and the seed method, against averaged differences between -0.01 [-0.07, 0.05] and 0.03 [-0.01, 0.08]. The ablation null converts to "no effect larger than about 0.09", which is 71% to 142% of the guard\'s whole real-trace benefit, so the design is underpowered for smaller effects. **B2(ii): MET.**\n')
P('## 5. External results\n')
P('PROXY — not live-network validation: the existing controllers and guard were run unmodified on the out-of-distribution sets of ABRBench-4G+ (101 traces) and on a 30-trace Starlink subset processed from StarNet. On both, the guard removed the from-scratch controller\'s bad sessions (tail share 0.53 [0.45, 0.63], guard effect -0.53 [-0.63, -0.45] on 4G; 0.98 [0.93, 1.00], guard effect -0.98 [-1.00, -0.93] on Starlink) and left the imitation-initialised controller unchanged, but that controller had no bad sessions to remove and sat slightly below RobustMPC (-0.02 [-0.04, -0.00] and -0.02 [-0.03, -0.01]), so the replication is rated PARTIAL. Guarded from-scratch stayed below RobustMPC on both (4G -0.06 [-0.09, -0.01]; Starlink -0.11 [-0.12, -0.11]), both collections are fast links that probe one failure mode, and no threshold was transferred or refitted.\n')
P('## 6. Prescription\n')
P(d2['paragraph'] + '\n')
P('Across five leave-one-seed-out folds, the bracket never misclassified a held-out controller (0 of 10 wrong; 8 correct, 2 inside the bracket) for either X or Y; the bracket is a conservative screen, not a tight classifier.\n')
P('Validated across seeds of two controller families on shared test windows; not validated on a new family, new traces, or a single scenario (leave-one-scenario-out: 8 of 14 cells correct, 6 uncertain, 0 wrong). **B2(iii): PARTIAL.**\n')
P('## 7. Limitations\n')
P(lim3 + ' The numeric prescription was not transferred or refitted on external data, so the brackets remain in-dataset results.\n')
P('(a) Two controller-quality clusters only; no intermediate controller; any X in [0.07, 0.19] fits equally.\n')
P('(b) Condition (d) of the external replication is trivially satisfied because the imitation controller has zero bad sessions on external data; the guard\'s effect on a strong controller with occasional bad sessions is untested.\n')
P('(c) The external data probes one failure mode (fast-link bitrate under-selection), not the slow-link and outage regimes where V3 found the guard weakest.\n')
P('(d) Guarded from-scratch remains below RobustMPC on every external set (4G -0.06 [-0.09, -0.01]; Starlink -0.11 [-0.12, -0.11]).\n')
P('Claims the paper may not make, or may make only with the stated qualification (every claim-table row not marked Y):\n')
for i, (c, st, _, _, _, lim) in enumerate([x for x in CLAIMS if x[5]]):
    P(f'({chr(101 + i)}) *{c}* [{st.split(" (")[0]}]: {lim if not lim.startswith("covered") else lim[0].upper() + lim[1:] + "."}\n')
P('Unresolved from V3 and carried forward: one small dataset from one operator (V3 C12); a custom simulator with synthetic chunk sizes, never validated against a standard simulator or a real player (V3 C13); a single QoE metric, on which RobustMPC was not separately optimised (V3 C6); an untested assumption that throughput is independent of the chosen bitrate, with only an ad hoc sensitivity model (V3 C8); no credible BOLA baseline and no newer learned controllers (V3 C14); no formal guarantee and no systematic related-work positioning (V3 C15); no packet-level or emulation evidence (brief C13).\n')
P('On wording: "pre-registered" here means declared in the protocol or analysis script before the relevant run; nothing was registered with a third party. The thesis sentence in section 1 is used as supplied; two of its clauses go further than the evidence, as listed in the claim table: the predictor clause rests on a description marked UNTESTED, and "does not close the mean-QoE gap" is established on the external sets but not in-dataset, where the interval (-0.06 [-0.16, 0.02]) includes 0.\n')
open(f'{OUT4}/V4_PAPER_SPINE.md', 'w').write('\n'.join(W) + '\n')
# ============================================================ Task 5
W = []; P = W.append
P('# V4_RESULTS: V3 versus V4\n')
P('## 1. Verdicts\n')
P('| Target | Verdict | Metric and values |\n|---|---|---|')
P('| **B1** | **MET** | Guarded-imitation mean versus RobustMPC: V4 +0.03 [-0.01, 0.07]; V3 counterpart (replay guard on from-scratch) -0.06 [-0.16, 0.02]. Guarded-imitation tail share: V4 0.06 [0.04, 0.08]; V3 rg_replay 0.11 (V4 interval [0.07, 0.16]). Qualification: the guard\'s own effect on the imitation controller is null (-0.00 [-0.01, 0.01] mean, -0.00 [-0.01, 0.00] tail share); the result is attributable to the controller. |')
P('| **B2** | **PARTIALLY MET** | B2(i) NOT MET (Task 2a: hypothesised mechanism refuted, Pearson 0.01 [-0.09, 0.05]). B2(ii) MET (Task 2b: minimum detectable effect 0.04 to 0.09). B2(iii) PARTIAL (Task 2d: leave-one-seed-out 8 correct, 2 uncertain, 0 wrong; leave-one-scenario-out 8 of 14). V3 counterpart: a negative result and a failed predictor with no diagnosis. |')
P('| **B3** | **MET** | V4_INTEGRITY: 245 of 245 point estimates exact; aggregate output byte-identical; 12 of 12 frozen checksums unchanged. |')
P('| **External** | **PARTIAL** | Weak-controller rescue replicates on the 4G and Starlink proxies (guard effect on from-scratch tail share -0.53 [-0.63, -0.45] and -0.98 [-1.00, -0.93]); the strong-controller arm is trivially satisfied; thresholds not transferred. No V3 counterpart. |')
P('\n## 2. Headline table\n')
P(f'V3 cells are copied from `out3/V3_RESULTS.md`. Where V3 printed no interval, the V3 point value is shown and the interval computed in V4 is marked as such. Δ is V4 minus V3; where both columns describe the same quantity on the same data, Δ is zero by reproduction. New intervals use bootstrap seed {BSEED} or the seed of the task named.\n')
P('| Metric | V3 | V4 | Δ |\n|---|---|---|---|')
P(f'| From-scratch (unguarded) vs RobustMPC, real-trace avg | not printed in V3 | {f3(rl_real)} | n/a |')
P('| From-scratch (unguarded) vs RobustMPC, all-scenario avg | -0.20 [-0.32, -0.09] | -0.20 [-0.32, -0.09] (reproduced) | 0 (same data) |')
P('| Replay guard on from-scratch vs RobustMPC, real-trace avg | -0.06 [-0.15, 0.03] | reproduced by the byte-identical rerun | 0 (same data) |')
P('| Replay guard on from-scratch vs RobustMPC, all-scenario avg | -0.06 [-0.16, 0.02] | -0.06 [-0.16, 0.02] (reproduced) | 0 (same data) |')
P('| Imitation-init vs RobustMPC, all-scenario avg | 0.04 [-0.01, 0.08] | 0.04 [-0.01, 0.08] (reproduced) | 0 (same data) |')
P('| Guarded controller vs RobustMPC (V3: guard on from-scratch; V4: guard on imitation) | -0.06 [-0.16, 0.02] | +0.03 [-0.01, 0.07] | +0.10 [0.03, 0.17] (paired) |')
P('| rg_replay tail share (from-scratch) | 0.11 (no interval in V3) | 0.11 [0.07, 0.16] | 0 (same data; interval new) |')
P('| Guarded-imitation tail share | not run | 0.06 [0.04, 0.08] | -0.06 [-0.09, -0.03] against rg_replay (paired) |')
P('| Unguarded imitation tail share | not printed in V3 | 0.06 [0.04, 0.08] | n/a |')
P('| Unguarded from-scratch tail share | 0.24 (no interval in V3) | 0.24 [0.18, 0.29] | 0 (same data; interval new) |')
P(f'| Predictor pinball improvement over constant | -11.5% (no interval in V3) | {imp[0]:.1f}% [{imp[1]:.1f}%, {imp[2]:.1f}%] (t-interval over 5 seeds) | 0 (regenerated identically) |')
P(f'| Predictor correlation with true regret | 0.25 (no interval in V3) | {cor[0]:.2f} [{cor[1]:.2f}, {cor[2]:.2f}] (t-interval over 5 seeds) | 0 (regenerated identically) |')
P(f'| Gate pass count | 0 of 5 | 0 of 5 (exact 95% upper bound on the pass rate: {100*cp_hi:.0f}%) | 0 |')
P('\nNote on labels: earlier briefs called -0.06 [-0.15, 0.03] "from-scratch vs RobustMPC, real-trace". In V3 that number is the **replay guard on the from-scratch controller** against RobustMPC. The unguarded from-scratch controller\'s real-trace average was not printed in V3 and is computed here.\n')
P('## 3. Claim table\n')
P('This table is the single source of truth for what the paper may say. Statuses: Y / PARTIAL / N / TRIVIAL / UNTESTED.\n')
P('| Claim | Status | Task | Evidence (95% CI) | V3 counterpart |\n|---|---|---|---|---|')
for c, st, t, ev, v3, _ in CLAIMS: P(f'| {c} | {st} | {t} | {ev} | {v3} |')
P('\nRows that differ from the locked statuses:\n')
P('- **"Guard improves mean QoE over the unguarded controller"** was locked as N. The evidence is +0.14 [0.07, 0.20] on the from-scratch controller and -0.00 [-0.01, 0.01] on the imitation controller, and the spine\'s section 3 states the +0.14. N would contradict that, so the row is recorded as PARTIAL (yes for the weak controller, no for the strong one).')
P('- **"Guard reaches RobustMPC on the from-scratch controller"** keeps status N, but its note is changed from "narrows, does not close" to "not demonstrated": in-dataset the interval (-0.06 [-0.16, 0.02]) includes 0, so falling short is established only on the external sets.')
P('- No row uses TRIVIAL as its status; the trivially satisfied strong-controller arm is recorded inside the two external PARTIAL rows, as in the locked wording.')
P('\nAll rows not marked Y appear in section 7 of `V4_PAPER_SPINE.md`.\n')
fz = {'code/rg3.py': 'c322e846f013d863', 'code/rg3_aggregate.py': '9ad8c078079fdd4d', 'code/common.py': '4f8f7b2c416c6949', 'code/prep.py': '4b749cc229e8aaa1', 'code/train3.py': '28d0d33437484993', 'out3/V3_RESULTS.md': '4d840fdb4d8681d4', 'out3/windows.pkl': 'e3fc0d5f36d53f8b',
      **{f'out3/rg3_seed{i}.json': h for i, h in enumerate(['2d6b5c01ecfc8474', 'cab5a2b3bfddc67b', '4b295d979ae44928', '4df3a40d738b945f', '7e13aae234db2ac7'])}}
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]; same = sum(sha('../' + f) == h for f, h in fz.items())
integ = open(f'{OUT4}/V4_INTEGRITY.md').read(); rows = [ln for ln in integ.split('\n') if re.match(r'\| [1-4]\. ', ln)]
P('## 4. Protocol integrity\n')
P('Quoted from `out4/V4_INTEGRITY.md`:\n'); P('| Check | Result |\n|---|---|'); [P(r) for r in rows]
P(f'\nFrozen files re-hashed now: {same} of {len(fz)} match the checksums in the V4_INTEGRITY table. `out4/V4_TASK3.md` was not modified after acceptance (sha256 begins {sha(OUT4 + "/V4_TASK3.md")}).\n')
P('Point estimates reproduce exactly from out3/rg3_seed*.json; the aggregate output is byte-identical under rerun; the vendored library is source-equivalent; the h=8 predictor regenerates bit-exactly.\n')
P('Scope of that statement: bit-exactness was shown on one machine and numpy version; the vendored-library check reran one scenario for one seed, plus one further scenario and the full unguarded-imitation set during Task 1. V3 numbers reused in V4 with a new bootstrap seed matched the printed V3 intervals to two decimals. No protocol violation was found.\n')
ABS = (THESIS + ' Against targets fixed beforehand, the safety target was met, though the gain comes from the stronger controller and not the guard; the contribution target was met in part (an ablation power analysis and a bracketed deployment rule checked across seeds only, while the hypothesised predictor mechanism was refuted); every earlier result reproduced exactly. External evidence is trace-replay proxy only.')
nw = len(ABS.split()); bad = [w for w in ['parity', 'eliminate', 'outperforms', 'validates externally'] if w in ABS.lower()]
assert nw <= 150 and not bad, (nw, bad)
P('## 5. Abstract draft\n'); P(ABS + f'\n\n({nw} words.)')
open(f'{OUT4}/V4_RESULTS.md', 'w').write('\n'.join(W) + '\n')
print('abstract words', nw, '| frozen', same, 'of', len(fz), '| rl real', f3(rl_real), '| imit real', f3(im_real), '| imp', imp, '| cor', cor)
print('sha spine', sha(f'{OUT4}/V4_PAPER_SPINE.md'), 'results', sha(f'{OUT4}/V4_RESULTS.md'))
