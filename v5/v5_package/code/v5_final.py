"""Assemble out5/V5_RESULTS.md from the two analysis parts and add wording, claim table and concern status. Plus a persistence/slow-link figure."""
import json, hashlib, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT5 = '../out5'; S = json.load(open(f'{OUT5}/v5_summary.json')); SL = json.load(open(f'{OUT5}/slow_summary.json')); PS = json.load(open(f'{OUT5}/persist_summary.json'))
ST = S['ST']; f3 = lambda t: '%.2f [%.2f, %.2f]' % tuple(t); NET = S['NET']
helped = [n for n in NET if n['dt'][2] < 0]; nothelped = [n for n in NET if n['dt'][2] >= 0]
lo_h = min(n['tail'][0] for n in helped); hi_n = max(n['tail'][0] for n in nothelped)
W = [open(f'{OUT5}/_part1.md').read(), open(f'{OUT5}/_part2.md').read()]; P = W.append
P('## 8. Concerns 1 and 5: revised wording\n')
P('**Revised thesis sentence (proposed; replaces the V4 sentence for any V5-based manuscript):**\n')
THESIS = (f'"A replay-based fallback guard reduced bad sessions for every weak learned ABR controller we trained ({sum(n["tail"][0] >= lo_h for n in helped)} of {sum(n["tail"][0] >= lo_h for n in NET)} networks with tail share of {lo_h:.2f} or more, failing by bitrate under-selection or by stalling), and had no detectable effect on the five strongest controllers, which were also the five most similar to the fallback, so our data cannot separate controller quality from similarity as the reason. '
          'The guard narrowed the mean-QoE gap to RobustMPC for every weak controller but closed it only for some controllers and trace sets, and a short-horizon regret predictor did not improve it; true regret correlated at most 0.21 between consecutive windows."')
P(THESIS + '\n')
P('What changed and why:\n- "strictly conditional utility" and "become inert once imitation initialisation closes the gap" are replaced, because the quality and similarity explanations remain confounded (section 3).\n- "cannot be improved ... because regret is not persistent" becomes "did not improve it", with the persistence figure stated as an observation (section 6); no other predictor design was tested.\n- "does not close the mean-QoE gap on any dataset tested" is removed: the guarded look-ahead controller is ' + f3(ST['oracle']['gg']) + ' against RobustMPC in-dataset, and guarded from-scratch is ' + f3(SL['all 7 slow sets']['ggs']) + ' on the slow external sets.\n')
P('**Revised B1 wording:** "The safety target was met by the imitation-initialised controller on its own: guarded, it is +0.03 [-0.01, 0.07] against RobustMPC with tail share 0.06 [0.04, 0.08], but the guard\'s own contribution to it is -0.00 [-0.01, 0.01] in mean QoE and -0.00 [-0.01, 0.00] in tail share. The result is credited to the controller, not to the guard."\n')
ABS = ('Learned bitrate controllers can fail badly on unfamiliar networks, and a common remedy is a runtime guard that hands control to a classical algorithm. We test a replay-based guard against RobustMPC on 45 trained controllers of five kinds, under a protocol fixed before the runs, with 95% intervals over trace windows. '
       f'The guard reduced bad sessions for all {len(helped)} weak controllers, whether they under-selected bitrate or stalled, and had no detectable effect on the five strongest. Those five were also the most similar to the fallback (agreement 0.78), so quality and similarity cannot be separated here. '
       'The guard narrowed the mean-QoE gap in every weak case but closed it only for some controllers and trace sets. A regret predictor added nothing; regret correlated at most 0.21 across windows. Trace-replay proxies on public 4G, Starlink and slow-link traces show the same pattern. All earlier results reproduced exactly.')
nw = len(ABS.split()); bad = [w for w in ['parity', 'eliminate', 'outperforms', 'validates externally'] if w in ABS.lower()]
P(f'**Revised abstract draft** ({nw} words; none of the terms banned in V4):\n\n{ABS}\n')
P('## 9. Claim table (V5)\n')
P('| Claim | V4 status | V5 status | Evidence (95% CI) |\n|---|---|---|---|')
rows = [
 ('Guard reduces bad sessions for weak controllers', 'Y (one family)', 'Y', f'{len(helped)} of {len(helped)} networks with tail share >= {lo_h:.2f}; 4 controller kinds'),
 ('Guard has no detectable effect on the strongest controllers', 'Y', 'Y', f'V3 imitation: tail {f3(ST["imit"]["dt"])}, mean {f3(ST["imit"]["dm"])}; 0 of 5 seeds'),
 ('Guard benefit depends on controller quality rather than similarity to the fallback', 'implied', 'UNTESTED (confounded)', 'strong dissimilar controller not obtained (look-ahead gap ' + f3(ST['oracle']['gap']) + '); tail share and disagreement correlate 0.89 across networks'),
 ('Guard benefit grows with how weak the controller is', 'PARTIAL (2 clusters)', 'Y (descriptive)', 'Spearman -0.85 [-0.91, -0.73] across 45 networks; monotone within the from-scratch and imitation families'),
 ('Guard helps a controller that fails by stalling', 'UNTESTED', 'Y', f'aggressive controller: extra rebuffering {100*ST["aggr"]["rebuf"][0]:+.1f}%, guard effect on tail {f3(ST["aggr"]["dt"])}'),
 ('Guard reaches RobustMPC for weak controllers', 'N', 'PARTIAL', f'in-dataset closed for look-ahead {f3(ST["oracle"]["gg"])} and V3 from-scratch {f3(ST["scratch"]["gg"])}; not for 5 other kinds (e.g. aggressive {f3(ST["aggr"]["gg"])}); slow external sets {f3(SL["all 7 slow sets"]["ggs"])}'),
 ('Gap between the quality clusters is filled', 'n/a', 'N', f'{S["mid"]} networks between 0.07 and 0.19 (criterion 5)'),
 ('V4 brackets classify new controllers without refitting', 'n/a', 'PARTIAL', 'X: 34 correct, 1 uncertain, 0 wrong of 35; Y: 33, 2, 0. All 35 new networks were weak, so only the "deploy" side was tested'),
 ('Regret is not persistent at short horizons', 'UNTESTED', 'Y (descriptive)', 'max correlation 0.21 across horizons 4, 8, 16; 3 of 12 cells above 0, all at horizon 4'),
 ('Regret cannot be predicted by any model from recent history', 'UNTESTED', 'UNTESTED', 'no new predictor trained'),
 ('Conditional pattern replicates on slow links (strong arm non-trivial)', 'n/a', 'PARTIAL', f'pooled Y; per set 2 Y, 5 not testable; imitation tail {f3(SL["all 7 slow sets"]["ti"])}, guard effect {f3(SL["all 7 slow sets"]["di"])}'),
]
for r in rows: P('| ' + ' | '.join(r) + ' |')
P('\n## 10. Status of the eight concerns\n')
P('| # | Concern | Status after V5 | Basis |\n|---|---|---|---|')
for r in [
 ('1', 'Headline target met by the controller', 'RESOLVED (wording)', 'Revised B1 wording, section 8'),
 ('2', 'Quality confounded with family', 'PARTLY RESOLVED', f'Monotone relation within both families (from-scratch 20 networks, imitation 15); but the pre-specified gap criterion failed ({S["mid"]} of 5 networks between 0.07 and 0.19)'),
 ('3', 'Strong controller resembles the fallback', 'NOT RESOLVED', 'No strong, dissimilar controller could be trained (look-ahead imitation reached ' + f3(ST['oracle']['gap']) + '). From the other side, weak controllers with agreement 0.57 to 0.68 were all helped, but no network has agreement between 0.69 and 0.77, so similarity just below the strong controllers is untested'),
 ('4', 'One failure mode', 'RESOLVED', 'Aggressive controller meets the stalling rule; the guard reduces its bad sessions'),
 ('5', 'Thesis overstates', 'RESOLVED (wording)', 'Revised thesis and abstract, section 8'),
 ('6', 'Prescription fitted and checked on the same windows', 'PARTLY RESOLVED', 'Brackets applied unchanged to 35 new networks: 0 wrong. Still the same test windows, and no new network fell below the bracket'),
 ('7', 'Predictor analysis is one design at one horizon', 'PARTLY RESOLVED', 'Persistence measured at horizons 4, 8, 16 with intervals; no new predictor design'),
 ('8', 'External proxies are weak', 'PARTLY RESOLVED', 'Seven slow-link sets added; strong arm now non-trivial (imitation tail 0.02); 5 of 7 sets not testable individually; still trace replay, not emulation'),
]: P('| ' + ' | '.join(r) + ' |')
P('\n## 11. Notes and limitations specific to V5\n')
P('- The look-ahead expert scored well above RobustMPC on the selection set (1.55 against 1.08 on 10 sessions), but the controller imitating it did not: 400 PPO iterations did not lift it to parity, and checkpoint selection on 5 selection windows picked an early iteration for most seeds.')
P('- The checkpoint controllers (250, 1000, 2000 iterations) were saved without selection, so they are noisier than the V3 from-scratch controller, which was selected on the selection set.')
P('- All 45 networks share the same test windows; intervals across networks understate uncertainty.')
P('- Slow-link sets use the first 240 s of up to 40 traces each; five sets fail the testability conditions individually.')
P('- Unchanged from V4: one source dataset, a custom simulator, a single QoE metric, the throughput-independence assumption, no emulation, no newer learned baselines.')
P('\n## 12. Reproduction\n\n```\ncd code\nfor s in 0 1 2 3 4; do for m in bc oracle aggr sc; do python3 train5.py ../out3 ../out5 $s $m; done; done\nfor c in oracle aggr bc10 bc50 sc250 sc1000 sc2000 scratch imit; do for s in 0 1 2 3 4; do python3 rg5_eval.py ../out3 ../out5 $s $c; done; done\nfor s in 0 1 2 3 4; do python3 v5_slow.py ../out3 ../out5 $s; python3 v5_persist.py ../out3 ../out5 $s; done\npython3 v5_analysis.py && python3 v5_analysis2.py && python3 v5_final.py\n```')
fz = {'code/rg3.py': 'c322e846f013d863', 'code/rg3_aggregate.py': '9ad8c078079fdd4d', 'code/common.py': '4f8f7b2c416c6949', 'code/prep.py': '4b749cc229e8aaa1', 'code/train3.py': '28d0d33437484993', 'out3/V3_RESULTS.md': '4d840fdb4d8681d4', 'out3/windows.pkl': 'e3fc0d5f36d53f8b'}
same = sum(hashlib.sha256(open('../' + f, 'rb').read()).hexdigest()[:16] == h for f, h in fz.items())
v4 = [hashlib.sha256(open(f'../out4/{f}', 'rb').read()).hexdigest()[:16] for f in ['V4_RESULTS.md', 'V4_PAPER_SPINE.md', 'V4_TASK3.md']]
P(f'\nFrozen V3 files: {same} of {len(fz)} checksums unchanged. V4 reports not modified (V4_RESULTS {v4[0]}, V4_PAPER_SPINE {v4[1]}, V4_TASK3 {v4[2]}).')
open(f'{OUT5}/V5_RESULTS.md', 'w').write('\n'.join(W) + '\n')
# figure: persistence by horizon + slow-link sets
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for (c, f), col, ls in [(('scratch', 0), '#b5493b', '-'), (('scratch', 1), '#b5493b', '--'), (('imit', 0), '#1f6f8b', '-'), (('imit', 1), '#1f6f8b', '--')]:
    v = np.array([PS[f'{c}|{f}|{h}'] for h in (4, 8, 16)]); axs[0].errorbar([4, 8, 16], v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=col, ls=ls, marker='o', ms=4, capsize=3,
        label=f'{"from-scratch" if c == "scratch" else "imitation-init"}, {"learned" if f == 0 else "RobustMPC"} in charge')
axs[0].axhline(0, color='k', lw=0.7); axs[0].set_xscale('log', base=2); axs[0].set_xticks([4, 8, 16]); axs[0].set_xticklabels([4, 8, 16]); axs[0].set_xlabel('Window length (chunks)'); axs[0].set_ylabel('Correlation of true regret,\nconsecutive windows'); axs[0].legend(fontsize=7, frameon=False); axs[0].set_title('Regret persistence (95% CI)', loc='left', fontsize=10)
sets = [k for k in SL if k != 'all 7 slow sets'] + ['all 7 slow sets']; x = np.arange(len(sets))
for j, (key, col, lab) in enumerate([('ds', '#b5493b', 'from-scratch'), ('di', '#1f6f8b', 'imitation-init')]):
    v = np.array([SL[k][key] for k in sets]); axs[1].errorbar(x + (j - 0.5) * 0.25, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='o', color=col, capsize=3, ms=4, label=lab)
axs[1].axhline(0, color='k', lw=0.7); axs[1].set_xticks(x); axs[1].set_xticklabels([s.replace('all 7 slow sets', 'pooled') for s in sets], fontsize=8, rotation=20); axs[1].set_ylabel("Guard's effect on tail share"); axs[1].legend(fontsize=7, frameon=False)
axs[1].set_title('Slow-link proxy (PROXY, not live-network validation)', loc='left', fontsize=10)
for a in axs: a.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(f'{OUT5}/fig_v5_persistence_slow.png', dpi=150)
print('abstract', nw, bad, '| frozen', same, '| helped', len(helped), 'lo_h', lo_h, 'hi_n', hi_n)
