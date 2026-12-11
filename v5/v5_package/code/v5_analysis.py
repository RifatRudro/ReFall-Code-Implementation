"""V5 analysis. Uses the vendored bootstrap. Writes out5/V5_RESULTS.md and figures."""
import json, glob, hashlib, numpy as np, lib_v3 as L
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
OUT3, OUT4, OUT5 = '../out3', '../out4', '../out5'; BSEED = 20261122
L.load_results(OUT3); SCN = L.SCN; V3 = L.Rs; T1 = [json.load(open(f'{OUT4}/rg4_task1_seed{s}.json')) for s in range(5)]
L.rng = np.random.RandomState(BSEED); cl = lambda k: np.array(V3[0]['clusters'][k]); f3 = lambda t: '%.2f [%.2f, %.2f]' % tuple(t)
CT = ['sc250', 'sc1000', 'sc2000', 'scratch', 'aggr', 'bc10', 'bc50', 'imit', 'oracle']
NM = {'sc250': 'from-scratch, 250 it.', 'sc1000': 'from-scratch, 1000 it.', 'sc2000': 'from-scratch, 2000 it.', 'scratch': 'from-scratch, V3 (selected)', 'aggr': 'aggressive (weak stall penalty)',
      'bc10': 'imitation of RobustMPC, 10 episodes', 'bc50': 'imitation of RobustMPC, 50 episodes', 'imit': 'imitation-init, V3', 'oracle': 'imitation of look-ahead expert + PPO'}
FAM = {'sc250': 'scratch', 'sc1000': 'scratch', 'sc2000': 'scratch', 'scratch': 'scratch', 'aggr': 'aggr', 'bc10': 'imit', 'bc50': 'imit', 'imit': 'imit', 'oracle': 'oracle'}
EV = {c: [json.load(open(f'{OUT5}/ev_{c}_seed{s}.json')) for s in range(5)] for c in CT}
mpcq = lambda s, k: np.array([x['q'] for x in V3[s]['sessions'][k]['mpc']]); mpcrb = lambda s, k: np.array([x['rebuf'] for x in V3[s]['sessions'][k]['mpc']])


def U(c, s, k, f): return np.array([x[f] for x in EV[c][s]['sessions'][k]['u']])


def Gd(c, s, k, f):
    if c == 'scratch': return np.array([x[f] for x in V3[s]['sessions'][k]['rg_replay']])
    if c == 'imit': return np.array([x[f] for x in T1[s]['sessions'][k]['imit_rg_replay']])
    return np.array([x[f] for x in EV[c][s]['sessions'][k]['g']])


# consistency: V3 controllers rerun here must match the frozen unguarded results
chk = max(np.abs(U(c, s, k, 'q') - np.array([x['q'] for x in V3[s]['sessions'][k][m]])).max() for c, m in [('scratch', 'rl'), ('imit', 'rl_imit')] for s in range(5) for k in SCN)


def q(fn, seeds=range(5)):
    """Average over the 7 scenarios of a per-session quantity (seed-averaged), CI from bootdist over windows."""
    v = {k: np.mean([fn(s, k) for s in seeds], 0) for k in SCN}; d = np.mean([L.bootdist(v[k], cl(k)) for k in SCN], 0)
    return float(np.mean([v[k].mean() for k in SCN])), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def stats(c, seeds=range(5)):
    tl = lambda s, k: (U(c, s, k, 'q') < mpcq(s, k) - 0.5).astype(float); tg = lambda s, k: (Gd(c, s, k, 'q') < mpcq(s, k) - 0.5).astype(float)
    return dict(gap=q(lambda s, k: U(c, s, k, 'q') - mpcq(s, k), seeds), tail=q(tl, seeds), agree=q(lambda s, k: U(c, s, k, 'agree'), seeds), above=q(lambda s, k: U(c, s, k, 'above'), seeds),
                rebuf=q(lambda s, k: (U(c, s, k, 'rebuf') - mpcrb(s, k)) / 192.0, seeds), lev=q(lambda s, k: U(c, s, k, 'lev'), seeds),
                dt=q(lambda s, k: tg(s, k) - tl(s, k), seeds), dm=q(lambda s, k: Gd(c, s, k, 'q') - U(c, s, k, 'q'), seeds), fb=q(lambda s, k: Gd(c, s, k, 'fb'), seeds),
                gg=q(lambda s, k: Gd(c, s, k, 'q') - mpcq(s, k), seeds), tg=q(tg, seeds))


ST = {c: stats(c) for c in CT}; NET = [dict(c=c, s=s, **stats(c, [s])) for c in CT for s in range(5)]
helps = lambda x: x['dt'][2] < 0
W = []; P = W.append
P('# V5_RESULTS: addressing the major concerns of the V4 review\n')
P(f'Protocol: `out5/V5_PROTOCOL.md`, written before any V5 run. V3 and V4 files are unchanged. Intervals: 95%, vendored `bootdist()`, 4000 resamples over trace windows, seed {BSEED}, average of the 7 frozen test scenarios unless stated. 5 seeds per controller type.\n')
P(f'Consistency check: the V3 from-scratch and imitation controllers rerun by the V5 evaluation script match the frozen per-session results with max abs. difference {chk:.1e}.\n')
P('## 1. Controllers (seed-averaged)\n')
P('| Controller | gap to RobustMPC | tail share | agreement with RobustMPC | picks higher than RobustMPC | extra rebuffering (share of playback) | guard effect on tail share | guard effect on mean QoE | RobustMPC in charge | guarded gap to RobustMPC |\n|---|---|---|---|---|---|---|---|---|---|')
for c in CT:
    x = ST[c]; P(f'| {NM[c]} | {f3(x["gap"])} | {f3(x["tail"])} | {f3(x["agree"])} | {f3(x["above"])} | {100*x["rebuf"][0]:+.1f}% [{100*x["rebuf"][1]:.1f}, {100*x["rebuf"][2]:.1f}] | {f3(x["dt"])} | {f3(x["dm"])} | {f3(x["fb"])} | {f3(x["gg"])} |')
P('\n"Agreement" is the share of chunks in which the controller picks exactly the bitrate RobustMPC would pick in the same state. "Extra rebuffering" is the controller\'s rebuffering time minus RobustMPC\'s, as a share of the 192 s of video.\n')
# ---- concern 2: dose-response
mid = [n for n in NET if 0.07 < n['tail'][0] < 0.19]
P('## 2. Concern 2: is the gap between the two clusters filled?\n')
P(f'{len(NET)} trained networks now span unguarded tail shares from {min(n["tail"][0] for n in NET):.2f} to {max(n["tail"][0] for n in NET):.2f}. {len(mid)} lie strictly between 0.07 and 0.19 (pre-specified criterion: at least 5): **{"FILLED" if len(mid) >= 5 else "NOT FILLED"}**.\n')
P('| Family | networks | tail-share range | guard helps (tail interval below 0) | Spearman: tail share vs guard effect on tail share |\n|---|---|---|---|---|')
for fam, lab in [('scratch', 'from-scratch (checkpoints + V3)'), ('imit', 'imitation of RobustMPC (10, 50 episodes + V3)'), ('aggr', 'aggressive'), ('oracle', 'look-ahead imitation')]:
    nn = [n for n in NET if FAM[n['c']] == fam]; r = spearmanr([n['tail'][0] for n in nn], [n['dt'][0] for n in nn])[0] if len(nn) >= 8 else float('nan')
    P(f'| {lab} | {len(nn)} | {min(n["tail"][0] for n in nn):.2f} to {max(n["tail"][0] for n in nn):.2f} | {sum(helps(n) for n in nn)} of {len(nn)} | {r:.2f}' + (' (too few networks)' if np.isnan(r) else '') + ' |')
ra = spearmanr([n['tail'][0] for n in NET], [n['dt'][0] for n in NET])[0]
brng = np.random.RandomState(BSEED + 1); bs = []
for _ in range(2000):
    ix = brng.randint(len(NET), size=len(NET)); bs.append(spearmanr([NET[i]['tail'][0] for i in ix], [NET[i]['dt'][0] for i in ix])[0])
P(f'\nAll {len(NET)} networks: Spearman {ra:.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}] (bootstrap over networks; networks share test windows, so this interval understates uncertainty).')
P('\nNetworks inside the old gap:\n\n| Network | tail share | guard effect on tail share | guard helps |\n|---|---|---|---|')
for n in sorted(mid, key=lambda n: n['tail'][0]): P(f'| {NM[n["c"]]}, seed {n["s"]} | {n["tail"][0]:.2f} | {f3(n["dt"])} | {"Y" if helps(n) else "N"} |')
# ---- concern 3
o, im = ST['oracle'], ST['imit']
dag = q(lambda s, k: U('oracle', s, k, 'agree') - U('imit', s, k, 'agree'))
strong = o['gap'][2] >= 0; dissim = dag[2] < 0
P('\n## 3. Concern 3: quality or similarity to the fallback?\n')
P(f'- Look-ahead-imitation controller: gap to RobustMPC {f3(o["gap"])}; tail share {f3(o["tail"])}; agreement with RobustMPC {f3(o["agree"])}. V3 imitation controller: gap {f3(im["gap"])}; agreement {f3(im["agree"])}. Difference in agreement: {f3(dag)}.')
P(f'- STRONG (gap interval includes 0 or is positive): **{"yes" if strong else "no"}**. DISSIMILAR (agreement lower than the V3 imitation controller, interval excludes 0): **{"yes" if dissim else "no"}**.')
if strong and dissim:
    rd = ('supports "benefit depends on quality": the guard is inert on a strong controller that is unlike the fallback' if not helps(o)
          else 'supports "inert only when the controller resembles the fallback": the guard helps a strong but dissimilar controller')
    P(f'- Guard effect on this controller: tail share {f3(o["dt"])}, mean QoE {f3(o["dm"])}. Pre-specified reading: **{rd}**.')
else:
    P(f'- The pre-specified test is **NOT AVAILABLE** ({"the controller is not strong" if not strong else "the controller is not dissimilar"}). For the record, the guard\'s effect on it is {f3(o["dt"])} in tail share and {f3(o["dm"])} in mean QoE.')
X = np.array([[1, n['tail'][0], 1 - n['agree'][0]] for n in NET]); y = np.array([n['dt'][0] for n in NET]); beta = np.linalg.lstsq(X, y, rcond=None)[0]; bb = []
for _ in range(2000):
    ix = brng.randint(len(NET), size=len(NET)); bb.append(np.linalg.lstsq(X[ix], y[ix], rcond=None)[0])
bb = np.array(bb); r_ta = np.corrcoef(X[:, 1], X[:, 2])[0, 1]
P(f'- Descriptive regression across {len(NET)} networks, guard effect on tail share = a + b·(unguarded tail share) + c·(disagreement with RobustMPC): b = {beta[1]:.2f} [{np.percentile(bb[:, 1], 2.5):.2f}, {np.percentile(bb[:, 1], 97.5):.2f}], c = {beta[2]:.2f} [{np.percentile(bb[:, 2], 2.5):.2f}, {np.percentile(bb[:, 2], 97.5):.2f}]. Tail share and disagreement correlate {r_ta:.2f} across networks, which limits how well the two can be separated.')
hi_ag = sorted(NET, key=lambda n: -n['agree'][0]); lowq_sim = [n for n in NET if n['agree'][0] >= np.median([m['agree'][0] for m in NET]) and n['tail'][0] > 0.19]
P(f'- Controllers that resemble RobustMPC but are weak (agreement above the median of all networks and tail share above 0.19): {len(lowq_sim)} networks; the guard helps {sum(helps(n) for n in lowq_sim)} of them.' + (' These are the cases that separate the two accounts from the other side.' if lowq_sim else ' None exists, so that side of the comparison is empty.'))
# ---- concern 4
a = ST['aggr']; stall = a['rebuf'][1] > 0 and a['gap'][2] < 0
P('\n## 4. Concern 4: a different failure mode\n')
P(f'- Aggressive controller: gap to RobustMPC {f3(a["gap"])}, tail share {f3(a["tail"])}, extra rebuffering {100*a["rebuf"][0]:+.1f}% [{100*a["rebuf"][1]:.1f}, {100*a["rebuf"][2]:.1f}] of playback, picks a higher bitrate than RobustMPC in {f3(a["above"])} of chunks (V3 from-scratch: {f3(ST["scratch"]["above"])}; extra rebuffering {100*ST["scratch"]["rebuf"][0]:+.1f}%).')
P(f'- Counts as a stalling failure by the pre-specified rule (more rebuffering than RobustMPC, interval excludes 0, and below RobustMPC in QoE): **{"yes" if stall else "no"}**.')
P(f'- Guard effect: tail share {f3(a["dt"])}, mean QoE {f3(a["dm"])}; RobustMPC in charge {f3(a["fb"])}; guarded gap to RobustMPC {f3(a["gg"])}. {"The guard reduces bad sessions for a controller that fails by stalling as well as for one that fails by under-selecting." if (stall and helps(a)) else "The guard does not detectably reduce bad sessions for this controller." if stall else "Because the controller does not meet the stalling rule, this is not evidence about a second failure mode."}')
# ---- concern 6
P('\n## 5. Concern 6: the V4 brackets applied to new controllers, without refitting\n')
new = [n for n in NET if n['c'] not in ('scratch', 'imit')]
P('| Rule | bracket (fitted in V4 on 10 networks) | correct | uncertain (inside bracket) | wrong | wrong cases |\n|---|---|---|---|---|---|')
for key, lo, hi, lab in [('tail', 0.07, 0.19, 'X: unguarded tail share'), ('fb', 0.15, 0.29, 'Y: intervention rate')]:
    c = u = w = 0; wr = []
    for n in new:
        v = n[key][0]; pr = 'Y' if v > hi else 'N' if v < lo else 'U'; ob = 'Y' if helps(n) else 'N'
        if pr == 'U': u += 1
        elif pr == ob: c += 1
        else: w += 1; wr.append(f'{n["c"]} seed {n["s"]} ({v:.2f}, predicted {pr}, observed {ob})')
    P(f'| {lab} | [{lo:.2f}, {hi:.2f}] | {c} of {len(new)} | {u} | {w} | {"; ".join(wr) if wr else "none"} |')
P(f'\nThe {len(new)} networks are new controllers of seven kinds, including two kinds not used to fit the brackets (aggressive, look-ahead imitation). They are evaluated on the same test windows as the fitting networks, so this is out-of-sample in controllers, not in data.')
open(f'{OUT5}/_part1.md', 'w').write('\n'.join(W) + '\n'); json.dump(dict(ST={c: ST[c] for c in CT}, NET=NET, strong=bool(strong), dissim=bool(dissim), stall=bool(stall), mid=len(mid)), open(f'{OUT5}/v5_summary.json', 'w'))
# ---- figure
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2)); COL = {'scratch': '#b5493b', 'imit': '#1f6f8b', 'aggr': '#d9902f', 'oracle': '#4aa89a'}; FL = {'scratch': 'From-scratch family', 'imit': 'Imitation-of-RobustMPC family', 'aggr': 'Aggressive', 'oracle': 'Look-ahead imitation'}
for ax, xk, xl in [(axs[0], 'tail', 'Unguarded tail share'), (axs[1], 'agree', 'Agreement with RobustMPC'), (axs[2], 'fb', 'Share of chunks with RobustMPC in charge')]:
    for fam in COL:
        nn = [n for n in NET if FAM[n['c']] == fam]; x = [n[xk][0] for n in nn]; yv = np.array([n['dt'][0] for n in nn])
        ax.errorbar(x, yv, yerr=[yv - [n['dt'][1] for n in nn], [n['dt'][2] for n in nn] - yv], fmt='o', color=COL[fam], ms=4, capsize=2, lw=0.8, label=FL[fam])
    ax.axhline(0, color='k', lw=0.7); ax.set_xlabel(xl); ax.set_ylabel("Guard's effect on tail share"); ax.spines[['top', 'right']].set_visible(False)
axs[0].axvspan(0.07, 0.19, color='#eee', zorder=0); axs[2].axvspan(0.15, 0.29, color='#eee', zorder=0); axs[0].legend(fontsize=7, frameon=False); axs[0].set_title(f'V5: guard effect across {len(NET)} trained networks (95% CI; grey: V4 brackets)', loc='left', fontsize=10)
fig.tight_layout(); fig.savefig(f'{OUT5}/fig_v5_networks.png', dpi=150); print(open(f'{OUT5}/_part1.md').read())
