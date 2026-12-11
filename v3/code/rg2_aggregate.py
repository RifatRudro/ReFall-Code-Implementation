"""Aggregate the revised RegretGuard evaluation: cluster-bootstrap confidence intervals over trace windows."""
import json, glob, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = sys.argv[1]
Rs = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/rg2_seed?.json'))]
AB = [r for r in Rs if 'rg_full_static' in r['sessions']['in_dist']]
SCN = ['in_dist', 'mixed_4g5g', '5g_driving', '5g_static', 'satellite_synth', 'outage_synth', 'low_bw_synth']
rng = np.random.RandomState(0)


def arr(R, k, m, f='q'): return np.array([x[f] for x in R['sessions'][k][m]])


def seedmean(k, m, f='q', rs=Rs): return np.mean([arr(r, k, m, f) for r in rs], 0)     # per-session value averaged over seeds


def boot(vals, cl, B=2000):
    """Mean and 95% CI by resampling whole windows (all sessions of a window stay together)."""
    ids = np.unique(cl); per = [vals[cl == i] for i in ids]; out = []
    for _ in range(B):
        pick = rng.randint(len(ids), size=len(ids)); out.append(np.concatenate([per[j] for j in pick]).mean())
    return vals.mean(), np.percentile(out, 2.5), np.percentile(out, 97.5)


def pooled(fn, scn=SCN):
    """Equal-weight average over scenarios; windows resampled within each scenario."""
    ms, bs = [], []
    for k in scn:
        v = fn(k); cl = np.array(Rs[0]['clusters'][k]); ids = np.unique(cl); per = [v[cl == i] for i in ids]; ms.append(v.mean())
        bs.append([np.concatenate([per[j] for j in rng.randint(len(ids), size=len(ids))]).mean() for _ in range(2000)])
    b = np.mean(bs, 0); return np.mean(ms), np.percentile(b, 2.5), np.percentile(b, 97.5)


f3 = lambda t: '%.2f [%.2f, %.2f]' % t
L = [f'# RegretGuard, revised evaluation ({len(Rs)} seeds; ablations on {len(AB)} seeds)\n',
     'Values are means over sessions, averaged over seeds. Brackets are 95% confidence intervals from a bootstrap over trace windows.\n']
M = ['rl', 'mpc', 'rg_replay', 'rg_pred', 'rg_full']
L.append('## Mean QoE per chunk (logarithmic QoE)\n\n| Scenario | sessions / windows | ' + ' | '.join(M) + ' | oracle | bba |\n|' + '---|' * (len(M) + 4))
for k in SCN:
    cl = np.array(Rs[0]['clusters'][k]); orc = np.mean([np.maximum(arr(r, k, 'rl'), arr(r, k, 'mpc')) for r in Rs], 0)
    L.append(f'| {k} | {len(cl)} / {len(np.unique(cl))} | ' + ' | '.join('%.2f' % seedmean(k, m).mean() for m in M) + ' | %.2f | %.2f |' % (orc.mean(), seedmean(k, 'bba').mean()))
L.append('| **average over scenarios** | | ' + ' | '.join('%.2f' % np.mean([seedmean(k, m).mean() for k in SCN]) for m in M) + ' | %.2f | %.2f |' % (
    np.mean([np.mean([np.maximum(arr(r, k, 'rl'), arr(r, k, 'mpc')) for r in Rs]) for k in SCN]), np.mean([seedmean(k, 'bba').mean() for k in SCN])))
L.append('\n## Paired differences in mean QoE per chunk, with 95% CI\n\n| Scenario | learned − RobustMPC | RegretGuard full − RobustMPC | RegretGuard full − learned | replay only − learned |\n|---|---|---|---|---|')
pairs = [('rl', 'mpc'), ('rg_full', 'mpc'), ('rg_full', 'rl'), ('rg_replay', 'rl')]
for k in SCN:
    cl = np.array(Rs[0]['clusters'][k]); L.append(f'| {k} | ' + ' | '.join(f3(boot(seedmean(k, a) - seedmean(k, b), cl)) for a, b in pairs) + ' |')
L.append('| **average over scenarios** | ' + ' | '.join(f3(pooled(lambda k, a=a, b=b: seedmean(k, a) - seedmean(k, b))) for a, b in pairs) + ' |')
L.append('| **average, real traces only** | ' + ' | '.join(f3(pooled(lambda k, a=a, b=b: seedmean(k, a) - seedmean(k, b), SCN[:4])) for a, b in pairs) + ' |')
L.append('\n## Share of sessions more than 0.5 QoE/chunk below RobustMPC\n\n| Scenario | learned | rg_replay | rg_pred | rg_full |\n|---|---|---|---|---|')
fr = lambda k, m: np.mean([(arr(r, k, m) < arr(r, k, 'mpc') - 0.5).mean() for r in Rs])
for k in SCN: L.append(f'| {k} | ' + ' | '.join('%.2f' % fr(k, m) for m in ['rl', 'rg_replay', 'rg_pred', 'rg_full']) + ' |')
L.append('| **average** | ' + ' | '.join('%.2f' % np.mean([fr(k, m) for k in SCN]) for m in ['rl', 'rg_replay', 'rg_pred', 'rg_full']) + ' |')
L.append('\n## Other metrics, averaged over scenarios\n\n| Method | median session QoE | 5th-percentile session QoE | linear QoE (Mbit/s units) | rebuffering ratio (%) |\n|---|---|---|---|---|')
for m in M + ['bba']:
    med = np.mean([np.mean([np.median(arr(r, k, m)) for r in Rs]) for k in SCN]); p5 = np.mean([np.mean([np.percentile(arr(r, k, m), 5) for r in Rs]) for k in SCN])
    lin = np.mean([seedmean(k, m, 'lin').mean() for k in SCN]); rb = np.mean([np.mean([arr(r, k, m, 'rebuf').sum() / (arr(r, k, m, 'rebuf').sum() + 192.0 * len(arr(r, k, m))) for r in Rs]) for k in SCN])
    L.append(f'| {m} | {med:.2f} | {p5:.2f} | {lin:.2f} | {100*rb:.1f} |')
L.append('\n## Fallback share of chunks and hand-overs per session (rg_full)\n\n| Scenario | fallback share | hand-overs |\n|---|---|---|')
for k in SCN: L.append(f"| {k} | {seedmean(k, 'rg_full', 'fb').mean():.2f} | {seedmean(k, 'rg_full', 'hand').mean():.2f} |")
L.append('\n## Replay accuracy: shadow-replay regret estimate against ground-truth branching (8-chunk windows, learned controller in charge)\n\n| Scenario | simulator | n | correlation | mean bias | mean abs. error | sign agreement when true regret exceeds 0.5 |\n|---|---|---|---|---|---|---|')
for k in SCN:
    for tag, nm in [('exo', 'independent throughput'), ('dep', 'throughput depends on download')]:
        g = lambda f: np.mean([r['bias'][f'{k}@{tag}'][f] for r in Rs if r['bias'][f'{k}@{tag}'][f] is not None])
        L.append(f"| {k} | {nm} | {int(g('n'))} | {g('corr'):.2f} | {g('mean_bias'):+.2f} | {g('mae'):.2f} | {g('sign_agree'):.2f} |")
L.append('\n## Sensitivity: closed loop in the simulator where throughput depends on the download\n\n| Scenario | learned | RobustMPC | rg_replay | rg_full | rg_full − RobustMPC [95% CI] | rg_full − learned [95% CI] |\n|---|---|---|---|---|---|---|')
for k in SCN:
    cl = np.array(Rs[0]['clusters'][k])
    L.append(f'| {k} | ' + ' | '.join('%.2f' % seedmean(k, m + '@dep').mean() for m in ['rl', 'mpc', 'rg_replay', 'rg_full']) + ' | ' +
             f3(boot(seedmean(k, 'rg_full@dep') - seedmean(k, 'mpc@dep'), cl)) + ' | ' + f3(boot(seedmean(k, 'rg_full@dep') - seedmean(k, 'rl@dep'), cl)) + ' |')
L.append('| **average over scenarios** | ' + ' | '.join('%.2f' % np.mean([seedmean(k, m + '@dep').mean() for k in SCN]) for m in ['rl', 'mpc', 'rg_replay', 'rg_full']) + ' | ' +
         f3(pooled(lambda k: seedmean(k, 'rg_full@dep') - seedmean(k, 'mpc@dep'))) + ' | ' + f3(pooled(lambda k: seedmean(k, 'rg_full@dep') - seedmean(k, 'rl@dep'))) + ' |')
L.append('\n## Regret predictor\n\n| Scenario | static conformal 80% interval coverage | corr(median prediction, true regret) |\n|---|---|---|')
for k in SCN: L.append(f"| {k} | {np.mean([r['coverage'][k]['interval'] for r in Rs]):.2f} | {np.mean([r['coverage'][k]['corr_median'] for r in Rs]):.2f} |")
if AB:
    V = ['rg_full', 'rg_full_static', 'rg_full_noprobe', 'rg_replay', 'rg_replay_h4', 'rg_replay_h16', 'rg_replay_b0.25', 'rg_replay_b1.0', 'rg_pred']
    L.append(f'\n## Ablations ({len(AB)} seeds): mean QoE per chunk\n\n| Scenario | ' + ' | '.join(V) + ' |\n|' + '---|' * (len(V) + 1))
    for k in ['calib'] + SCN: L.append(f'| {k}{" (validation)" if k == "calib" else ""} | ' + ' | '.join('%.2f' % seedmean(k, v, rs=AB).mean() for v in V) + ' |')
    L.append('| **average over test scenarios** | ' + ' | '.join('%.2f' % np.mean([seedmean(k, v, rs=AB).mean() for k in SCN]) for v in V) + ' |')
    pc = lambda a, b: np.mean([r['predictor_cmp'][a][b] for r in AB])
    L.append(f"\n## Predictor family (offline, pooled test states, {len(AB)} seeds)\n\n| Model | correlation with true regret | pinball loss |\n|---|---|---|\n| feed-forward network | {pc('mlp','corr'):.2f} | {pc('mlp','pinball'):.3f} |\n| gradient-boosted trees | {pc('gbm','corr'):.2f} | {pc('gbm','pinball'):.3f} |\n| constant quantiles | n/a | {pc('constant','pinball'):.3f} |")
    L.append('\n## Per-decision cost (ms, numpy, one core)\n\n| Method | ms |\n|---|---|')
    for m in AB[0]['overhead_ms']: L.append(f"| {m} | {np.mean([r['overhead_ms'][m] for r in AB]):.2f} |")
open(f'{OUT}/REVISED_RESULTS.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
fig, ax = plt.subplots(figsize=(11, 4.4)); cols = {('rl', 'mpc'): '#b5493b', ('rg_replay', 'mpc'): '#c28a2c', ('rg_full', 'mpc'): '#1f6f8b'}
names = {('rl', 'mpc'): 'Learned (unguarded)', ('rg_replay', 'mpc'): 'RegretGuard: replay only', ('rg_full', 'mpc'): 'RegretGuard: full'}
LAB = ['In-distribution\n(LTE/3G)', 'Mixed\n4G/5G', '5G\ndriving', '5G\nstatic', 'Satellite-like\n(synthetic)', 'Outages\n(synthetic)', 'Low bandwidth\n(synthetic)', 'Average']
for j, pr in enumerate(cols):
    res = [boot(seedmean(k, pr[0]) - seedmean(k, pr[1]), np.array(Rs[0]['clusters'][k])) for k in SCN] + [pooled(lambda k: seedmean(k, pr[0]) - seedmean(k, pr[1]))]
    x = np.arange(len(res)) + (j - 1) * 0.22; m = np.array([r[0] for r in res])
    ax.errorbar(x, m, yerr=[m - [r[1] for r in res], [r[2] for r in res] - m], fmt='o', color=cols[pr], label=names[pr], capsize=3, ms=5)
ax.axhline(0, color='k', lw=0.8); ax.axvline(6.5, color='#ccc', lw=0.8); ax.set_xticks(range(8)); ax.set_xticklabels(LAB, fontsize=9)
ax.set_ylabel('QoE per chunk relative to RobustMPC'); ax.set_title(f'Difference from RobustMPC, with 95% CI over trace windows ({len(Rs)} seeds)', loc='left', fontsize=11)
ax.legend(fontsize=8, frameon=False); ax.spines[['top', 'right']].set_visible(False); fig.tight_layout(); fig.savefig(f'{OUT}/fig_revised.png', dpi=160)
