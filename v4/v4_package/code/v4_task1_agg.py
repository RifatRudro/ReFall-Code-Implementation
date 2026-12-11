"""V4 Task 1 aggregation. Calls the vendored v3 harness functions (bootdist, stat, pooled, holm, fr, sm, arr) unchanged."""
import json, glob, hashlib, subprocess, numpy as np, lib_v3 as L
OUT3, OUT4 = '../out3', '../out4'; BSEED = 20261114
L.load_results(OUT3); SCN = L.SCN; NEW = 'imit_rg_replay'
T1 = [json.load(open(f'{OUT4}/rg4_task1_seed{s}.json')) for s in range(5)]
for r, t in zip(L.Rs, T1):
    assert r['seed'] == t['seed']
    for k in SCN:
        assert r['clusters'][k] == t['clusters'][k]; r['sessions'][k][NEW] = t['sessions'][k][NEW]
recheck = max(abs(a['q'] - b['q']) for r, t in zip(L.Rs, T1) for k in SCN for a, b in zip(r['sessions'][k]['rl_imit'], t['sessions'][k]['rl_imit_recheck']))
L.rng = np.random.RandomState(BSEED); assert L.B == 4000
cl = lambda k: np.array(L.Rs[0]['clusters'][k]); sm, f3 = L.sm, L.f3
ci = lambda d: (np.percentile(d, 2.5), np.percentile(d, 97.5))


def mean_ci(m, scn):          # CI of a (scenario-averaged) mean, built from bootdist()
    d = np.mean([L.bootdist(sm(k, m), cl(k)) for k in scn], 0); return (np.mean([sm(k, m).mean() for k in scn]),) + ci(d)


ind = lambda k, m: np.mean([(L.arr(r, k, m) < L.arr(r, k, 'mpc') - 0.5).astype(float) for r in L.Rs], 0)   # per-session tail indicator, seed-averaged; its mean equals fr(k, m)


def tail(m, scn, m2=None):    # tail share (or difference m - m2) with CI from bootdist(), per Decision 5
    v = {k: ind(k, m) - (ind(k, m2) if m2 else 0) for k in scn}
    d = np.mean([L.bootdist(v[k], cl(k)) for k in scn], 0)
    pt = np.mean([L.fr(k, m) - (L.fr(k, m2) if m2 else 0) for k in scn]); return (pt,) + ci(d)


W = []; P = W.append
PAIRS = [(NEW, 'mpc', 'RobustMPC'), (NEW, 'rl_imit', 'imitation (unguarded)'), (NEW, 'rg_replay', 'rg_replay (from-scratch)')]
st = {b: [L.stat(sm(k, a) - sm(k, b), cl(k)) for k in SCN] for a, b, _ in PAIRS}; hp = {b: L.holm([x[3] for x in st[b]]) for b in st}
avg = {b: L.pooled(a, b, SCN) for a, b, _ in PAIRS}; avg_real = {b: L.pooled(a, b, L.REAL) for a, b, _ in PAIRS}
ref = {'rl_imit vs mpc': L.pooled('rl_imit', 'mpc', SCN), 'rg_replay vs mpc': L.pooled('rg_replay', 'mpc', SCN), 'rl vs mpc': L.pooled('rl', 'mpc', SCN), 'rg_replay vs rl': L.pooled('rg_replay', 'rl', SCN)}
TM = ['rl', 'rl_imit', NEW, 'rg_replay']
tl = {m: {k: tail(m, [k]) for k in SCN} for m in TM}; tla = {m: tail(m, SCN) for m in TM}
td = {b: {k: tail(NEW, [k], b) for k in SCN} for b in ['rl_imit', 'rg_replay']}; tda = {b: tail(NEW, SCN, b) for b in ['rl_imit', 'rg_replay']}
tda['rg_replay vs rl'] = tail('rg_replay', SCN, 'rl')
# ---- decision case (applied mechanically)
m_pt, m_lo, m_hi = avg['mpc']; t_pt, t_lo, t_hi = tla[NEW]; g_pt, g_lo, g_hi = tla['rg_replay']; u_pt, u_lo, u_hi = tla['rl']
overlap = lambda a, b: a[1] <= b[2] and b[1] <= a[2]
c_i = m_hi >= 0; c_ii = round(t_pt, 2) <= 0.11 and overlap(tla[NEW], tla['rg_replay'])
inert_tail = overlap(tla[NEW], tla['rl']) and abs(t_pt - 0.24) <= 0.03
if c_i and c_ii: case = 'CASE STRONG'
elif (m_hi < 0) and round(t_pt, 2) <= 0.11: case = 'CASE NEGATIVE'
elif c_i and inert_tail: case = 'CASE INERT'
else: case = 'CASE INDISTINCT'
sp = json.load(open(f'{OUT4}/spotcheck.json'))
P('# V4_TASK1: replay guard on the imitation-initialised controller\n')
P('Comment references: guard versus controller quality (brief C12; V3 has no single matching comment, closest are V3 C1-C2).\n')
P('## 0. DECISION CASE\n'); P(f'**{case}**\n')
P(f'- Condition (i), mean versus RobustMPC, average of 7 test scenarios: {f3(avg["mpc"])}. Interval {"includes 0 or is positive: satisfied" if c_i else "is strictly below 0: not satisfied"}.')
P(f'- Condition (ii), tail share: guarded imitation {f3(tla[NEW])}; rg_replay on from-scratch {f3(tla["rg_replay"])}. Point estimate {"<= 0.11" if round(t_pt, 2) <= 0.11 else "> 0.11"} and intervals {"overlap" if overlap(tla[NEW], tla["rg_replay"]) else "do not overlap"}: {"satisfied" if c_ii else "not satisfied"}.')
P(f'- CASE INERT test: unguarded from-scratch tail share {f3(tla["rl"])}; guarded-imitation interval {"overlaps" if overlap(tla[NEW], tla["rl"]) else "does not overlap"} it, and the point estimate is {"within" if abs(t_pt - 0.24) <= 0.03 else "not within"} 0.03 of 0.24.')
P('- The case was assigned mechanically by `code/v4_task1_agg.py` from these three tests.\n')
d_im = tda['rl_imit']; d_mean = avg['rl_imit']
P('**Reading that the case label does not capture.** The label compares the guarded imitation controller with RobustMPC and with the V3 guard. It does not test whether the guard changed anything. '
  f'The unguarded imitation controller already has tail share {f3(tla["rl_imit"])}. Adding the guard changes tail share by {f3(d_im)} and mean QoE by {f3(d_mean)}. '
  f'{"Both intervals include 0, so the guard has no detectable effect on this controller; the low tail share is a property of the imitation controller, not of the guard." if (d_im[1] <= 0 <= d_im[2] and d_mean[1] <= 0 <= d_mean[2]) else "At least one of these intervals excludes 0, so the guard has a detectable effect on this controller."}\n')
P(f'## 1. Paired differences in mean QoE per chunk\n\n95% CI from the vendored `bootdist()`/`stat()`/`pooled()`, 4000 resamples over trace windows, bootstrap seed {BSEED} (one stream, consumed in the order of this file). Holm adjustment across the 7 scenarios within each column.\n')
P('| Scenario | (imit+guard) − RobustMPC | p (Holm) | (imit+guard) − imitation | p (Holm) | (imit+guard) − rg_replay(from-scratch) | p (Holm) |\n|---|---|---|---|---|---|---|')
for i, k in enumerate(SCN): P(f'| {k} | ' + ' | '.join(f'{f3(st[b][i])} | {hp[b][i]:.3f}' for _, b, _ in PAIRS) + ' |')
P('| **average, 7 test scenarios** | ' + ' | '.join(f'{f3(avg[b])} | ' for _, b, _ in PAIRS) + '|')
P('| **average, 4 real-trace scenarios** | ' + ' | '.join(f'{f3(avg_real[b])} | ' for _, b, _ in PAIRS) + '|')
P('\nReference differences recomputed with this bootstrap stream (V3 printed values in parentheses; V3 used seed 0, so bounds may differ in the second decimal):\n')
P(f'- imitation (unguarded) − RobustMPC, 7 scenarios: {f3(ref["rl_imit vs mpc"])} (V3: 0.04 [-0.01, 0.08])')
P(f'- rg_replay(from-scratch) − RobustMPC, 7 scenarios: {f3(ref["rg_replay vs mpc"])} (V3: -0.06 [-0.16, 0.02])')
P(f'- from-scratch (unguarded) − RobustMPC, 7 scenarios: {f3(ref["rl vs mpc"])} (V3: -0.20 [-0.32, -0.09])')
P(f'- rg_replay(from-scratch) − from-scratch, 7 scenarios: {f3(ref["rg_replay vs rl"])} (V3: 0.14 [0.07, 0.20])')
P(f'\n## 2. Tail share: sessions more than 0.5 QoE per chunk below RobustMPC\n\nPoint estimates from the vendored `fr`. 95% CI built from the vendored `bootdist()` on the per-session tail indicator (averaged over seeds), 4000 resamples over trace windows, same stream (seed {BSEED}). RobustMPC as reference is 0.00 by definition in every scenario and has no interval.\n')
P('V3\'s ens_guard tail-share is 0.23; the unguarded from-scratch controller\'s is 0.24. CASE INERT uses 0.24 as the threshold.\n')
P('| Scenario | from-scratch (unguarded) | imitation (unguarded) | imitation + guard | rg_replay (from-scratch) | RobustMPC |\n|---|---|---|---|---|---|')
for k in SCN: P(f'| {k} | ' + ' | '.join(f3(tl[m][k]) for m in TM) + ' | 0.00 |')
P('| **average** | ' + ' | '.join(f3(tla[m]) for m in TM) + ' | 0.00 |')
P('\nV3 printed averages (point estimates only): from-scratch 0.24, rg_replay 0.11. These reproduce exactly as the point estimates above.\n')
P('| Scenario | tail-share difference (imit+guard) − imitation | tail-share difference (imit+guard) − rg_replay(from-scratch) |\n|---|---|---|')
for k in SCN: P(f'| {k} | {f3(td["rl_imit"][k])} | {f3(td["rg_replay"][k])} |')
P(f'| **average** | {f3(tda["rl_imit"])} | {f3(tda["rg_replay"])} |')
P(f'\nFor reference, the V3 guard\'s effect on the from-scratch controller, rg_replay − from-scratch: {f3(tda["rg_replay vs rl"])}.')
fb = np.mean([L.sm(k, NEW, 'fb').mean() for k in SCN]); hd = np.mean([L.sm(k, NEW, 'hand').mean() for k in SCN])
fb0 = np.mean([L.sm(k, 'rg_replay', 'fb').mean() for k in SCN]); hd0 = np.mean([L.sm(k, 'rg_replay', 'hand').mean() for k in SCN])
P(f'\nGuard activity, average over the 7 scenarios (descriptive, no interval computed): on imitation, RobustMPC is in charge for {100*fb:.0f}% of chunks with {hd:.2f} hand-overs per session; on from-scratch, {100*fb0:.0f}% and {hd0:.2f}.')
P('\n## 3. Mean QoE per chunk\n\nV3 format with two added columns. Columns marked (V3) are copied verbatim from `out3/V3_RESULTS.md`. `rl_imit` is computed from the frozen JSON files (V3 printed it only as a difference). `imit+rg_replay` is new.\n')
v3rows = {}
for ln in open(f'{OUT3}/V3_RESULTS.md').read().split('## Mean QoE per chunk')[1].split('## ')[0].split('\n'):
    c = [x.strip() for x in ln.strip().strip('|').split('|')]
    if len(c) == 8 and c[0] not in ('Scenario', '---'): v3rows[c[0].replace('*', '')] = c[1:]
P('| Scenario | rl (V3) | rl_imit | mpc (V3) | bola (V3) | bba (V3) | rg_replay (V3) | imit+rg_replay | ens_guard (V3) | oracle (V3) |\n|---|---|---|---|---|---|---|---|---|---|')
for k in SCN + ['average']:
    v = v3rows[k]; scn = SCN if k == 'average' else [k]
    P(f'| {k} | {v[0]} | {np.mean([sm(s, "rl_imit").mean() for s in scn]):.2f} | {v[1]} | {v[2]} | {v[3]} | {v[4]} | {np.mean([sm(s, NEW).mean() for s in scn]):.2f} | {v[5]} | {v[6]} |')
P('\nThe same means with 95% CIs (bootstrap over windows, same stream), so that no estimate stands without an interval:\n')
CM = ['rl', 'rl_imit', 'mpc', 'rg_replay', NEW]
P('| Scenario | ' + ' | '.join(CM) + ' |\n|' + '---|' * (len(CM) + 1))
for k in SCN: P(f'| {k} | ' + ' | '.join(f3(mean_ci(m, [k])) for m in CM) + ' |')
P('| **average** | ' + ' | '.join(f3(mean_ci(m, SCN)) for m in CM) + ' |')
P('\nIntervals on single-controller means are wide because sessions differ greatly in difficulty; the paired differences in section 1 are the appropriate comparison.')
b1 = c_i and c_ii
P('\n## 4. B1 verdict for Task 1\n')
if b1:
    P(f'**B1 MET as defined, with a qualification.** Both conditions hold; neither was decisive on its own. Condition (ii): tail share {f3(tla[NEW])} against rg_replay {f3(tla["rg_replay"])} (V3 printed 0.11). Condition (i): mean difference to RobustMPC {f3(avg["mpc"])}, against the V3 guard on from-scratch at -0.06 [-0.16, 0.02].\n')
    P(f'The qualification: the conditions are met by the imitation controller with or without the guard. Unguarded imitation has tail share {f3(tla["rl_imit"])} and mean difference to RobustMPC {f3(ref["rl_imit vs mpc"])}. The guard\'s own contribution on this controller is {f3(d_im)} in tail share and {f3(d_mean)} in mean QoE.\n')
    P(f'Sentence the paper may use: "The guarded imitation-initialised controller has a tail share of {t_pt:.2f} [{t_lo:.2f}, {t_hi:.2f}], comparable to the replay guard on the from-scratch controller ({g_pt:.2f} [{g_lo:.2f}, {g_hi:.2f}]), and is not significantly below RobustMPC (mean difference {m_pt:+.2f} [{m_lo:.2f}, {m_hi:.2f}]). '
      f'{"The guard itself contributes no detectable change on this controller (tail share %+.2f [%.2f, %.2f]; mean QoE %+.2f [%.2f, %.2f]); the improvement over V3 comes from the stronger controller." % (d_im + d_mean) if (d_im[1] <= 0 <= d_im[2] and d_mean[1] <= 0 <= d_mean[2]) else "The guard changes tail share by %+.2f [%.2f, %.2f] and mean QoE by %+.2f [%.2f, %.2f] on this controller." % (d_im + d_mean)}"')
else:
    P(f'**B1 NOT MET.** Condition (i) {"holds" if c_i else "fails"}: mean difference to RobustMPC {f3(avg["mpc"])}. Condition (ii) {"holds" if c_ii else "fails"}: tail share {f3(tla[NEW])} against rg_replay {f3(tla["rg_replay"])}. V3 counterpart: -0.06 [-0.16, 0.02] and 0.11.')
P('\n## 5. Vendored-lib spot check\n')
P(f'Scenario `{sp["scenario"]}`, seed {sp["seed"]}, {sp["n"]} sessions. `code/v4_spotcheck.py` executes the frozen `rg3.py` definitions directly (lines 1-165 read from the frozen file, no vendored library), points the learned controller at the imitation weights, and reruns the guard. Mean QoE per chunk: direct {sp["mean_direct"]:.6f}, vendored {sp["mean_vendored"]:.6f}. Max abs. per-session difference: {sp["max_abs_diff"]:.1e}.')
P(f'\nSecond check: the unguarded imitation controller was rerun through the vendored `plain()` for all 5 seeds and 7 scenarios inside the Task 1 run; max abs. per-session difference from the frozen JSON values: {recheck:.1e}.')
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]
frozen = {'code/rg3.py': 'c322e846f013d863', 'code/rg3_aggregate.py': '9ad8c078079fdd4d', 'code/common.py': '4f8f7b2c416c6949', 'code/prep.py': '4b749cc229e8aaa1', 'code/train3.py': '28d0d33437484993',
          'out3/V3_RESULTS.md': '4d840fdb4d8681d4', 'out3/windows.pkl': 'e3fc0d5f36d53f8b', 'out3/rg3_seed0.json': '2d6b5c01ecfc8474', 'out3/rg3_seed1.json': 'cab5a2b3bfddc67b',
          'out3/rg3_seed2.json': '4b295d979ae44928', 'out3/rg3_seed3.json': '4df3a40d738b945f', 'out3/rg3_seed4.json': '7e13aae234db2ac7'}
changed = [f for f, h in frozen.items() if sha('../' + f) != h]
P('\n## 6. Reproducibility\n')
P('Commands (run from `code/`):\n\n```\nfor s in 0 1 2 3 4; do python3 rg4_task1.py ../out3 ../out4 $s; done\npython3 v4_spotcheck.py ../out3 ../out4 2 5g_static\npython3 v4_task1_agg.py\n```\n')
P(f'- Controller weights: `out3/policy_imit_seed{{0-4}}.pkl`, reused, not retrained (training seeds 0-4).\n- Guard: frozen parameters H=8, BUDGET=0.5, MIN_DWELL=4, BACK_RUN=4 (asserted at start of `rg4_task1.py`; ALPHA_SIDE and GAMMA are unused by the replay rule). The guard is deterministic; scenario construction uses `RandomState(123)` as in `rg3.py`.\n- Bootstrap: seed {BSEED}, 4000 resamples, one stream consumed in file order.')
P('- Departure from the requested schema: the new JSON files hold only the 7 test scenarios, and `sessions[scenario]` holds `imit_rg_replay` plus `rl_imit_recheck`; `bias` holds replay accuracy for the imitation controller at horizons 4, 8, 16, 32 in both control directions. Selection and calibration scenarios were not run.')
P('\n| new file | sha256 (first 16 hex) |\n|---|---|'); [P(f'| out4/rg4_task1_seed{s}.json | {sha(f"{OUT4}/rg4_task1_seed{s}.json")} |') for s in range(5)]
P(f'\nFrozen files: {len(frozen) - len(changed)} of {len(frozen)} checksums identical to those recorded in `V4_INTEGRITY.md`' + ('.' if not changed else '; CHANGED: ' + ', '.join(changed)))
P('\nThe sha256 of this file cannot be embedded in itself; it is printed by the aggregation script after writing and recorded in the status message.')
open(f'{OUT4}/V4_TASK1.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W)); print('\nV4_TASK1.md sha256[:16] =', sha(f'{OUT4}/V4_TASK1.md'))
