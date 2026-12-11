"""Aggregate RegretGuard results across seeds (and compare with the earlier guards)."""
import json, glob, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = sys.argv[1]
Rs = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/rg_seed?.json'))]
Old = {r['seed']: r for r in [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/results_seed?.json'))]}
SCN = ['in_dist', 'mixed_4g5g', '5g_driving', '5g_static', 'satellite_synth', 'outage_synth', 'low_bw_synth']
M = ['rl_unguarded', 'mpc_only', 'rg_replay', 'rg_pred', 'rg_full', 'oracle']
ms = lambda v: '%.2f ± %.2f' % (np.mean(v), np.std(v))
L = [f'# RegretGuard results ({len(Rs)} seeds, mean ± std across seeds)\n']
for title, key, sc in [('Mean QoE per chunk', 'qoe_mean', 1), ('5th-percentile session QoE', 'qoe_p5', 1),
                       ('Share of sessions more than 0.5 QoE/chunk below RobustMPC', 'fail_rate', 1), ('Rebuffering ratio (%)', 'rebuf_ratio', 100)]:
    L.append(f'## {title}\n\n| Scenario | ' + ' | '.join(M) + (' | xguard (old) | ensemble guard (old) |' if key in ('qoe_mean', 'qoe_p5') else ' |') + '\n|' + '---|' * (len(M) + 1 + (2 if key in ('qoe_mean', 'qoe_p5') else 0)))
    for k in SCN + ['ALL (session-weighted)']:
        if k.startswith('ALL'):
            if key != 'qoe_mean' and key != 'fail_rate': continue
            n = {s: Rs[0]['coverage'][s]['n'] for s in SCN}   # not session counts; use equal scenario weights instead
            row = [ms([np.mean([r['perf'][s][m][key] for s in SCN]) * sc for r in Rs]) for m in M]
            extra = [ms([np.mean([Old[r['seed']]['perf'][s][o][key] for s in SCN]) for r in Rs]) for o in ['xguard', 'ensemble_guard']] if key == 'qoe_mean' else []
            L.append('| **average over scenarios** | ' + ' | '.join(row + extra) + ' |'); continue
        row = [ms([r['perf'][k][m][key] * sc for r in Rs]) for m in M]
        extra = [ms([Old[r['seed']]['perf'][k][o][key] for r in Rs]) for o in ['xguard', 'ensemble_guard']] if key in ('qoe_mean', 'qoe_p5') else []
        L.append(f'| {k} | ' + ' | '.join(row + extra) + ' |')
    L.append('')
L.append('## Control hand-overs and time under fallback (rg_full)\n\n| Scenario | fallback share of chunks | hand-overs per session |\n|---|---|---|')
for k in SCN: L.append(f'| {k} | ' + ms([r['perf'][k]['rg_full']['fallback_frac'] for r in Rs]) + ' | ' + ms([r['perf'][k]['rg_full']['handovers'] for r in Rs]) + ' |')
L.append('\n## Regret predictor: coverage of the static conformal 80% interval against true (branched) regret\n\n| Scenario | interval coverage | lower-bound coverage (target 0.90) | upper-bound coverage (target 0.90) | corr(median prediction, true) | adapted miscoverage levels at end (lower, upper; start 0.10) |\n|---|---|---|---|---|---|')
for k in SCN:
    L.append(f'| {k} | ' + ' | '.join(ms([r['coverage'][k][f] for r in Rs]) for f in ['interval', 'lower', 'upper', 'corr_median']) + ' | ' +
             '%.2f, %.2f' % (np.mean([r['aci_final'][k][0] for r in Rs]), np.mean([r['aci_final'][k][1] for r in Rs])) + ' |')
L.append(f"\nRegret labels per seed: {Rs[0]['n_train_labels']} training, {Rs[0]['n_calib_labels']} calibration.")
open(f'{OUT}/REGRETGUARD_RESULTS.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
C = {'rl_unguarded': '#b5493b', 'mpc_only': '#5b7083', 'rg_replay': '#c28a2c', 'rg_pred': '#7a6aa8', 'rg_full': '#1f6f8b', 'oracle': '#9aa5ad'}
N = {'rl_unguarded': 'Learned (unguarded)', 'mpc_only': 'RobustMPC only', 'rg_replay': 'RegretGuard: replay only', 'rg_pred': 'RegretGuard: predictor only',
     'rg_full': 'RegretGuard: full', 'oracle': 'Oracle (per-session best)'}
LAB = {'in_dist': 'In-distribution\n(LTE/3G)', 'mixed_4g5g': 'Mixed\n4G/5G', '5g_driving': '5G\ndriving', '5g_static': '5G\nstatic',
       'satellite_synth': 'Satellite-like\n(synthetic)', 'outage_synth': 'Outages\n(synthetic)', 'low_bw_synth': 'Low bandwidth\n(synthetic)'}
fig, axs = plt.subplots(2, 1, figsize=(12, 7.4), sharex=True); w = 0.14
for ax, key, yl in [(axs[0], 'qoe_mean', 'Mean QoE per chunk'), (axs[1], 'fail_rate', 'Share of sessions >0.5 below RobustMPC')]:
    for j, m in enumerate(M):
        if key == 'fail_rate' and m == 'mpc_only': continue
        mu = [np.mean([r['perf'][k][m][key] for r in Rs]) for k in SCN]; sd = [np.std([r['perf'][k][m][key] for r in Rs]) for k in SCN]
        ax.bar(np.arange(len(SCN)) + (j - 2.5) * w, mu, w, yerr=sd, color=C[m], label=N[m], error_kw=dict(lw=0.8, capsize=1.5))
    ax.axhline(0, color='k', lw=0.6); ax.set_ylabel(yl); ax.spines[['top', 'right']].set_visible(False)
axs[0].legend(fontsize=8, ncol=3, frameon=False); axs[0].set_title(f'RegretGuard, closed loop ({len(Rs)} seeds, bars = std across seeds)', loc='left', fontsize=11)
axs[1].set_xticks(range(len(SCN))); axs[1].set_xticklabels([LAB[k] for k in SCN], fontsize=9)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_regretguard.png', dpi=160)
