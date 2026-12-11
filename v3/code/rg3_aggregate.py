"""Aggregate frozen-protocol v3 results: cluster bootstrap over trace windows, Holm correction across scenarios."""
import json, glob, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = sys.argv[1]
Rs = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/rg3_seed?.json'))]
SCN = ['in_dist', 'mixed_4g5g', '5g_driving', '5g_static', 'satellite_synth', 'outage_synth', 'low_bw_synth']; REAL = SCN[:4]
rng = np.random.RandomState(0); B = 4000
arr = lambda R, k, m, f='q': np.array([x[f] for x in R['sessions'][k][m]])
sm = lambda k, m, f='q': np.mean([arr(r, k, m, f) for r in Rs], 0)
has = lambda m: all(m in r['sessions']['in_dist'] for r in Rs)


def bootdist(v, cl):
    ids = np.unique(cl); per = [v[cl == i] for i in ids]
    return np.array([np.concatenate([per[j] for j in rng.randint(len(ids), size=len(ids))]).mean() for _ in range(B)])


def stat(v, cl):
    d = bootdist(v, cl); p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return v.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), max(p, 1.0 / B)


def pooled(a, b, scn):
    ds = [bootdist(sm(k, a) - sm(k, b), np.array(Rs[0]['clusters'][k])) for k in scn]; d = np.mean(ds, 0)
    return np.mean([(sm(k, a) - sm(k, b)).mean() for k in scn]), np.percentile(d, 2.5), np.percentile(d, 97.5)


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o): run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1, run)
    return adj


f3 = lambda t: '%.2f [%.2f, %.2f]' % t[:3]
G = ['rg_replay'] + (['rg_full'] if has('rg_full') else []) + ['ens_guard']
L = [f'# Frozen protocol v3 ({len(Rs)} seeds for every result)\n',
     'Learned controller trained from scratch (no imitation). Selection, calibration and test sets are disjoint by drive. Brackets: 95% CI from a bootstrap over trace windows.\n']
L.append('## Comment 2: is the independent learned controller better than RobustMPC?\n\n| Scenario | from-scratch − RobustMPC | imitation-initialised − RobustMPC |\n|---|---|---|')
for k in ['select', 'calib'] + SCN:
    cl = np.array(Rs[0]['clusters'][k]); L.append(f'| {k} | ' + f3(stat(sm(k, 'rl') - sm(k, 'mpc'), cl)) + ' | ' + f3(stat(sm(k, 'rl_imit') - sm(k, 'mpc'), cl)) + ' |')
L.append('| **average, test scenarios** | ' + f3(pooled('rl', 'mpc', SCN)) + ' | ' + f3(pooled('rl_imit', 'mpc', SCN)) + ' |')
M = ['rl', 'mpc', 'bola', 'bba'] + G
L.append('\n## Mean QoE per chunk\n\n| Scenario | ' + ' | '.join(M) + ' | oracle |\n|' + '---|' * (len(M) + 2))
orc = lambda k: np.mean([np.maximum(arr(r, k, 'rl'), arr(r, k, 'mpc')).mean() for r in Rs])
for k in SCN: L.append(f'| {k} | ' + ' | '.join('%.2f' % sm(k, m).mean() for m in M) + ' | %.2f |' % orc(k))
L.append('| **average** | ' + ' | '.join('%.2f' % np.mean([sm(k, m).mean() for k in SCN]) for m in M) + ' | %.2f |' % np.mean([orc(k) for k in SCN]))
L.append('\n## Comments 1 and 7: paired differences with 95% CI and Holm-adjusted p-values (7 scenarios)\n\n| Scenario | replay guard − RobustMPC | p (Holm) | replay guard − learned | p (Holm) | ensemble guard − learned |\n|---|---|---|---|---|---|')
s1 = [stat(sm(k, 'rg_replay') - sm(k, 'mpc'), np.array(Rs[0]['clusters'][k])) for k in SCN]; s2 = [stat(sm(k, 'rg_replay') - sm(k, 'rl'), np.array(Rs[0]['clusters'][k])) for k in SCN]
h1 = holm([s[3] for s in s1]); h2 = holm([s[3] for s in s2])
for i, k in enumerate(SCN):
    L.append(f'| {k} | {f3(s1[i])} | {h1[i]:.3f} | {f3(s2[i])} | {h2[i]:.3f} | ' + f3(stat(sm(k, 'ens_guard') - sm(k, 'rl'), np.array(Rs[0]['clusters'][k]))) + ' |')
L.append('| **average, all scenarios** | ' + f3(pooled('rg_replay', 'mpc', SCN)) + ' | | ' + f3(pooled('rg_replay', 'rl', SCN)) + ' | | ' + f3(pooled('ens_guard', 'rl', SCN)) + ' |')
L.append('| **average, real traces** | ' + f3(pooled('rg_replay', 'mpc', REAL)) + ' | | ' + f3(pooled('rg_replay', 'rl', REAL)) + ' | | ' + f3(pooled('ens_guard', 'rl', REAL)) + ' |')
fr = lambda k, m: np.mean([(arr(r, k, m) < arr(r, k, 'mpc') - 0.5).mean() for r in Rs])
L.append('\n## Share of sessions more than 0.5 QoE/chunk below RobustMPC\n\n| Scenario | learned | ' + ' | '.join(G) + ' |\n|' + '---|' * (len(G) + 2))
for k in SCN: L.append(f'| {k} | ' + ' | '.join('%.2f' % fr(k, m) for m in ['rl'] + G) + ' |')
L.append('| **average** | ' + ' | '.join('%.2f' % np.mean([fr(k, m) for k in SCN]) for m in ['rl'] + G) + ' |')
L.append('\n## Comment 9: replay accuracy against ground-truth branching, pooled over test scenarios\n\n| Controller in charge | horizon (chunks) | windows | correlation | mean bias | mean abs. error | sign agreement when true regret exceeds 0.5 |\n|---|---|---|---|---|---|---|')
for force, nm in [(0, 'learned'), (1, 'RobustMPC')]:
    for h in (4, 8, 16, 32):
        e = [r['bias'][f'{k}|{force}|{h}'] for r in Rs for k in SCN if f'{k}|{force}|{h}' in r['bias']]
        w = np.array([x['n'] for x in e]); av = lambda f: np.average([x[f] for x in e], weights=w)
        sg = [(x['sign'], x['nbig']) for x in e if x['sign'] is not None]
        L.append(f"| {nm} | {h} | {int(w.sum() / len(Rs))} per seed | {av('corr'):.2f} | {av('bias'):+.2f} | {av('mae'):.2f} | {np.average([a for a, _ in sg], weights=[b for _, b in sg]):.2f} |")
g = lambda f: np.mean([r['predictor_gate'][f] for r in Rs])
L.append(f"\n## Comments 3 to 5: redesigned regret predictor (replay regret and short history as inputs)\n\nPre-declared gate on held-out calibration states: pinball loss at least 10% below constant quantiles and correlation at least 0.30.\n\n| Quantity | value (mean over seeds) |\n|---|---|\n| pinball loss, predictor | {g('pinball'):.3f} |\n| pinball loss, constant quantiles | {g('pinball_const'):.3f} |\n| improvement | {100*g('improvement'):.1f}% |\n| correlation with true regret | {g('corr'):.2f} |\n| seeds passing the gate | {sum(r['predictor_gate']['passed'] for r in Rs)} of {len(Rs)} |")
L.append('\n| Scenario | conformal 80% interval coverage (calibration disjoint from selection) | correlation | pinball vs constant |\n|---|---|---|---|')
for k in SCN:
    c = lambda f: np.mean([r['coverage'][k][f] for r in Rs]); L.append(f"| {k} | {c('interval'):.2f} | {c('corr'):.2f} | {c('pinball'):.3f} vs {c('pinball_const'):.3f} |")
AV = ['rg_replay', 'rg_replay_h4', 'rg_replay_h16', 'rg_replay_b0.25', 'rg_replay_b1.0']
L.append(f'\n## Comments 10 and 11: ablations on all {len(Rs)} seeds (real-trace scenarios; selection set shown for reference)\n\n| Scenario | ' + ' | '.join(AV) + ' |\n|' + '---|' * (len(AV) + 1))
for k in ['select'] + REAL: L.append(f'| {k} | ' + ' | '.join('%.2f' % sm(k, v).mean() for v in AV) + ' |')
L.append('| **average, real traces** | ' + ' | '.join('%.2f' % np.mean([sm(k, v).mean() for k in REAL]) for v in AV) + ' |')
L.append('\n## Comment 16: where the loss occurs (QoE per chunk by part of the session)\n\n| Scenario | method | chunks 1-8 | chunks 9-24 | chunks 25-48 | first hand-over (chunk, sessions that switch) | sessions that never switch |\n|---|---|---|---|---|---|---|')
for k in ['in_dist', 'low_bw_synth']:
    for m in ['rl', 'mpc', 'rg_replay']:
        sg = np.mean([np.array([x['seg'] for x in r['sessions'][k][m]]).mean(0) for r in Rs], 0)
        if m == 'rg_replay':
            fs = np.concatenate([arr(r, k, m, 'first') for r in Rs]); ex = '%.1f | %.0f%%' % (fs[fs >= 0].mean(), 100 * (fs < 0).mean())
        else: ex = ' | '
        L.append(f'| {k} | {m} | {sg[0]:.2f} | {sg[1]:.2f} | {sg[2]:.2f} | {ex} |')
open(f'{OUT}/V3_RESULTS.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
fig, ax = plt.subplots(figsize=(11, 4.4)); cols = {'rl': '#b5493b', 'rg_replay': '#1f6f8b', 'ens_guard': '#7a6aa8'}
names = {'rl': 'Learned, from scratch (unguarded)', 'rg_replay': 'Replay guard', 'ens_guard': 'Ensemble-uncertainty guard'}
LAB = ['In-distribution\n(LTE/3G)', 'Mixed\n4G/5G', '5G\ndriving', '5G\nstatic', 'Satellite-like\n(synthetic)', 'Outages\n(synthetic)', 'Low bandwidth\n(synthetic)', 'Average']
for j, m in enumerate(cols):
    res = [stat(sm(k, m) - sm(k, 'mpc'), np.array(Rs[0]['clusters'][k])) for k in SCN] + [pooled(m, 'mpc', SCN)]
    x = np.arange(len(res)) + (j - 1) * 0.22; mu = np.array([r[0] for r in res])
    ax.errorbar(x, mu, yerr=[mu - [r[1] for r in res], [r[2] for r in res] - mu], fmt='o', color=cols[m], label=names[m], capsize=3, ms=5)
ax.axhline(0, color='k', lw=0.8); ax.axvline(6.5, color='#ccc', lw=0.8); ax.set_xticks(range(8)); ax.set_xticklabels(LAB, fontsize=9)
ax.set_ylabel('QoE per chunk relative to RobustMPC'); ax.set_title(f'Frozen protocol v3: difference from RobustMPC, 95% CI over trace windows ({len(Rs)} seeds)', loc='left', fontsize=11)
ax.legend(fontsize=8, frameon=False); ax.spines[['top', 'right']].set_visible(False); fig.tight_layout(); fig.savefig(f'{OUT}/fig_v3.png', dpi=160)
