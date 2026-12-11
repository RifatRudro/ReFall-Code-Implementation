"""Aggregate per-seed results into tables and figures."""
import json, glob, pickle, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
OUT = sys.argv[1]
Rs = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/results_seed*.json'))]
SCN = ['in_dist', 'mixed_4g5g', '5g_driving', '5g_static', 'satellite_synth', 'outage_synth', 'low_bw_synth']
LAB = {'in_dist': 'In-distribution\n(LTE/3G)', 'mixed_4g5g': 'Mixed\n4G/5G', '5g_driving': '5G\ndriving', '5g_static': '5G\nstatic',
       'satellite_synth': 'Satellite-like\n(synthetic)', 'outage_synth': 'Outages\n(synthetic)', 'low_bw_synth': 'Low bandwidth\n(synthetic)'}
M = ['rl_unguarded', 'mpc_only', 'bba_only', 'xguard', 'input_ood_guard', 'ensemble_guard', 'oracle']
ms = lambda v: (float(np.mean(v)), float(np.std(v)))
L = [f'# XGuard-ABR pilot results ({len(Rs)} seeds, mean ± std across seeds)\n']
L.append('## Closed-loop QoE per chunk (mean over sessions)\n\n| Scenario | ' + ' | '.join(M) + ' |\n|' + '---|' * (len(M) + 1))
for k in SCN:
    L.append(f'| {k} | ' + ' | '.join('%.2f ± %.2f' % ms([r['perf'][k][m]['qoe_mean'] for r in Rs]) for m in M) + ' |')
L.append('\n## 5th-percentile session QoE\n\n| Scenario | ' + ' | '.join(M) + ' |\n|' + '---|' * (len(M) + 1))
for k in SCN:
    L.append(f'| {k} | ' + ' | '.join('%.2f ± %.2f' % ms([r['perf'][k][m]['qoe_p5'] for r in Rs]) for m in M) + ' |')
L.append('\n## Rebuffering ratio (%)\n\n| Scenario | ' + ' | '.join(M) + ' |\n|' + '---|' * (len(M) + 1))
for k in SCN:
    L.append(f'| {k} | ' + ' | '.join('%.1f ± %.1f' % ms([100 * r['perf'][k][m]['rebuf_ratio'] for r in Rs]) for m in M) + ' |')
L.append('\n## Fraction of chunks under fallback control\n\n| Scenario | xguard | input_ood_guard | ensemble_guard |\n|---|---|---|---|')
for k in SCN:
    L.append(f'| {k} | ' + ' | '.join('%.2f ± %.2f' % ms([r['perf'][k][m]['fallback_frac'] for r in Rs]) for m in ['xguard', 'input_ood_guard', 'ensemble_guard']) + ' |')
L.append('\n## Failure rate of the unguarded learned controller (share of sessions >0.5 QoE/chunk below RobustMPC)\n\n| Scenario | failure rate |\n|---|---|')
for k in SCN + ['pooled']:
    L.append(f'| {k} | ' + '%.2f ± %.2f' % ms([r['detection']['xguard'][k]['collapse_rate'] for r in Rs]) + ' |')
L.append('\n## Detection, pooled over all test scenarios\n\n| Detector | AUROC | alarm at/before onset | missed (no alarm) | false alarms (non-failing sessions) | median lead (chunks; negative = late) |\n|---|---|---|---|---|---|')
for d in ['xguard', 'input_ood', 'ensemble']:
    g = lambda f: [r['detection'][d]['pooled'][f] for r in Rs if r['detection'][d]['pooled'][f] is not None]
    L.append(f'| {d} | ' + ' | '.join('%.2f ± %.2f' % ms(g(f)) for f in ['auroc', 'detected', 'missed', 'false_alarm', 'lead_median_chunks']) + ' |')
L.append('\n## Detection per scenario (alarm rate / share of failing sessions with any alarm)\n\n| Scenario | xguard | input_ood | ensemble |\n|---|---|---|---|')
for k in SCN:
    row = []
    for d in ['xguard', 'input_ood', 'ensemble']:
        a = np.mean([r['detection'][d][k]['alarm_rate'] for r in Rs]); m_ = [1 - r['detection'][d][k]['missed'] for r in Rs if r['detection'][d][k]['missed'] is not None]
        row.append('%.2f / %s' % (a, '%.2f' % np.mean(m_) if m_ else 'n/a'))
    L.append(f'| {k} | ' + ' | '.join(row) + ' |')
ab = [r for r in Rs if 'ablation' in r]
if ab:
    a = ab[0]['ablation']
    L.append(f"\n## Ablations (seed {ab[0]['seed']} only, pooled detection)\n\n| Variant | AUROC | at/before onset | missed | false alarms |\n|---|---|---|---|---|")
    for k, v in a.items():
        if isinstance(v, dict) and 'auroc' in v:
            L.append(f"| {k} | {v['auroc']:.2f} | {v['detected']:.2f} | {v['missed']:.2f} | {v['false_alarm']:.2f} |")
    L.append(f"\nDistilled attribution model, cosine similarity to Integrated Gradients on calibration data: {a['distilled_cosine_calib']:.3f}\n")
    L.append('### Closed-loop ablations (QoE per chunk)\n\n| Scenario | xguard default (dwell 6, MPC) | ' + ' | '.join(a['closed_loop']) + ' |\n|---|' + '---|' * (len(a['closed_loop']) + 1))
    for k in SCN:
        L.append(f"| {k} | {ab[0]['perf'][k]['xguard']['qoe_mean']:.2f} | " + ' | '.join('%.2f' % a['closed_loop'][c][k]['qoe_mean'] for c in a['closed_loop']) + ' |')
    L.append('\n### Per-decision cost (microseconds, numpy on one CPU core)\n\n| Operation | µs |\n|---|---|')
    for k, v in a['overhead_us'].items():
        if k != 'mpc': L.append(f'| {k} | {v:.0f} |')
    L.append('\n### Attribution mass by feature group (Integrated Gradients, seed 0)\n\n| Scenario | ' + ' | '.join(ab[0]['attr_groups']['train']) + ' |\n|' + '---|' * 7)
    for k, v in ab[0]['attr_groups'].items(): L.append(f'| {k} | ' + ' | '.join('%.3f' % x for x in v.values()) + ' |')
    L.append('\n### Share of decisions per bitrate level (seed 0; levels 0.5, 1.5, 4, 8, 16, 35 Mbit/s)\n\n| Scenario | ' + ' | '.join(f'L{i}' for i in range(6)) + ' |\n|' + '---|' * 7)
    for k, v in ab[0]['action_hist'].items(): L.append(f'| {k} | ' + ' | '.join('%.2f' % x for x in v) + ' |')
open(f'{OUT}/RESULTS.md', 'w').write('\n'.join(L) + '\n')

# ---- figures
C = {'rl_unguarded': '#b5493b', 'mpc_only': '#5b7083', 'xguard': '#1f6f8b', 'input_ood_guard': '#c28a2c', 'ensemble_guard': '#7a6aa8', 'oracle': '#9aa5ad'}
N = {'rl_unguarded': 'Learned (unguarded)', 'mpc_only': 'RobustMPC only', 'xguard': 'XGuard (explanation drift)', 'input_ood_guard': 'Input-OOD guard',
     'ensemble_guard': 'Ensemble guard', 'oracle': 'Oracle (per-session best)'}
fig, ax = plt.subplots(figsize=(12, 4.6)); w = 0.14
for j, m in enumerate(C):
    mu = [np.mean([r['perf'][k][m]['qoe_mean'] for r in Rs]) for k in SCN]; sd = [np.std([r['perf'][k][m]['qoe_mean'] for r in Rs]) for k in SCN]
    ax.bar(np.arange(len(SCN)) + (j - 2.5) * w, mu, w, yerr=sd, color=C[m], label=N[m], error_kw=dict(lw=0.8, capsize=1.5))
ax.set_xticks(range(len(SCN))); ax.set_xticklabels([LAB[k] for k in SCN], fontsize=9); ax.axhline(0, color='k', lw=0.6)
ax.set_ylabel('Mean QoE per chunk'); ax.set_title(f'Closed-loop QoE by scenario ({len(Rs)} seeds, bars = std across seeds)', loc='left', fontsize=11)
ax.legend(fontsize=8, ncol=3, frameon=False); ax.spines[['top', 'right']].set_visible(False); ax.set_ylim(bottom=max(ax.get_ylim()[0], -12))
fig.tight_layout(); fig.savefig(f'{OUT}/fig_qoe.png', dpi=160); plt.close(fig)

try:
    roc = pickle.load(open(f'{OUT}/roc.pkl', 'rb')); fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for d, c, n in [('xguard', '#1f6f8b', 'XGuard (explanation drift)'), ('input_ood', '#c28a2c', 'Input OOD'), ('ensemble', '#7a6aa8', 'Ensemble disagreement')]:
        f, t, _ = roc_curve(roc['label'], roc[d]); ax.plot(f, t, color=c, lw=2, label=f'{n} (AUROC {auc(f, t):.2f})')
    ax.plot([0, 1], [0, 1], color='#bbb', lw=1, ls='--'); ax.set_xlabel('False-positive rate'); ax.set_ylabel('True-positive rate')
    ax.set_title('Predicting failing sessions (seed 0)', loc='left', fontsize=11); ax.legend(fontsize=8, frameon=False, loc='lower right'); ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig_roc.png', dpi=160); plt.close(fig)
    c = pickle.load(open(f'{OUT}/case.pkl', 'rb')); BR = np.array([0.5, 1.5, 4, 8, 16, 35]); x = np.arange(48)
    fig, axs = plt.subplots(3, 1, figsize=(8.5, 6.6), sharex=True)
    axs[0].step(x, BR[c['rl']['A']], where='post', color=C['rl_unguarded'], label='Learned (unguarded)'); axs[0].step(x, BR[c['guard']['acts']], where='post', color=C['xguard'], label='XGuard')
    axs[0].set_yscale('log'); axs[0].set_ylabel('Bitrate (Mbit/s)'); axs[0].legend(fontsize=8, frameon=False, ncol=2)
    axs[0].set_title(f"Case study: {c['scenario']} session (seed 0)", loc='left', fontsize=11)
    axs[1].plot(x, c['tr'], color='#444', label='Drift CUSUM (unguarded run)'); axs[1].axhline(c['h'], color='#b5493b', ls='--', lw=1, label='Calibrated threshold')
    axs[1].axvline(c['onset'], color='#888', ls=':', label='Failure onset'); axs[1].set_ylabel('Drift statistic'); axs[1].legend(fontsize=8, frameon=False)
    for r, n, col in [(c['rl'], 'Learned (unguarded)', C['rl_unguarded']), (c['guard'], 'XGuard', C['xguard']), (c['mpc'], 'RobustMPC', C['mpc_only'])]:
        axs[2].plot(x, np.cumsum(r['q']), color=col, label=n)
    fb = c['guard']['modes'] > 0
    axs[2].fill_between(x, *axs[2].get_ylim(), where=fb, color='#1f6f8b', alpha=0.08, step='post', label='Fallback in control')
    axs[2].set_ylabel('Cumulative QoE'); axs[2].set_xlabel('Chunk index (4 s each)'); axs[2].legend(fontsize=8, frameon=False)
    for a_ in axs: a_.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig_case.png', dpi=160); plt.close(fig)
except FileNotFoundError:
    pass
print('\n'.join(L))
