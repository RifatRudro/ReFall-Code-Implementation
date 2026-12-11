"""V5 analysis, part 2: regret persistence across horizons and the slow-link external proxy. Writes out5/_part2.md."""
import json, numpy as np, lib_v3 as L
from scipy.stats import pearsonr
OUT5 = '../out5'; BSEED = 20261123; rng = np.random.RandomState(BSEED); f3 = lambda t: '%.2f [%.2f, %.2f]' % tuple(t)
W = []; P = W.append
# ---------------------------------------------------------------- persistence
rows = [r for s in range(5) for r in json.load(open(f'{OUT5}/persist_seed{s}.json'))]
P('## 6. Concern 7: is regret persistent at any horizon?\n')
P(f'True regret (RobustMPC minus learned controller, per chunk, from ground-truth branching) in one window against true regret in the next window of the same session, on the 7 test scenarios (every 8th session), 5 seeds. Values clipped to ±6 as in V3. Intervals: bootstrap over trace windows, 2000 resamples, seed {BSEED}. Horizon 32 was listed in the protocol but cannot be computed: a 48-chunk session holds only one full 32-chunk window.\n')
P('| Controller | in charge | horizon | window pairs | corr(true regret now, true regret next) | corr(replay estimate now, true regret next) | corr(replay estimate now, true regret now) |\n|---|---|---|---|---|---|---|')
pers = {}
for ctrl, cn in [('scratch', 'from-scratch'), ('imit', 'imitation-init')]:
    for force, fn in [(0, 'learned'), (1, 'RobustMPC')]:
        for h in (4, 8, 16):
            R = [r for r in rows if r[0] == ctrl and r[3] == force and r[4] == h]; key = np.array([hash((r[1], r[2])) for r in R]); ids = np.unique(key); wh = {i: np.where(key == i)[0] for i in ids}
            a = np.clip([r[5] for r in R], -6, 6); b = np.clip([r[6] for r in R], -6, 6); m = np.clip([r[7] for r in R], -6, 6)

            def ci(x, y):
                out = []
                for _ in range(2000):
                    ix = np.concatenate([wh[i] for i in ids[rng.randint(len(ids), size=len(ids))]])
                    if x[ix].std() > 0 and y[ix].std() > 0: out.append(pearsonr(x[ix], y[ix])[0])
                return pearsonr(x, y)[0], np.percentile(out, 2.5), np.percentile(out, 97.5)
            c1, c2, c3 = ci(a, b), ci(m, b), ci(m, a); pers[(ctrl, force, h)] = c1
            P(f'| {cn} | {fn} | {h} | {len(R)} | {f3(c1)} | {f3(c2)} | {f3(c3)} |')
mx = max(v[0] for v in pers.values()); sig = [k for k, v in pers.items() if v[1] > 0]
P(f'\nLargest persistence correlation across the 12 cells: {mx:.2f}. Cells whose interval lies above 0: {len(sig)} of 12' + (' (' + ', '.join(f'{c}/{"learned" if f == 0 else "RobustMPC"}/h={h}' for c, f, h in sig) + ')' if sig else '') + '.')
P('Reading: the middle column is what a replay-triggered guard relies on (past replay regret predicting future regret); the last column is replay accuracy for the same window. No new predictor was trained, so this bounds what history-based prediction can achieve but does not test other predictor designs.\n')
json.dump({f'{k[0]}|{k[1]}|{k[2]}': v for k, v in pers.items()}, open(f'{OUT5}/persist_summary.json', 'w'))
# ---------------------------------------------------------------- slow-link proxy
L.Rs = [json.load(open(f'{OUT5}/slow_seed{s}.json')) for s in range(5)]; L.rng = np.random.RandomState(BSEED + 1); sm, arr = L.sm, L.arr; R0 = L.Rs[0]; SETS = list(R0['meta'])
cl = lambda k: np.array(R0['clusters'][k]); ind = lambda k, m: np.mean([(arr(r, k, m) < arr(r, k, 'mpc') - 0.5).astype(float) for r in L.Rs], 0)


def q(fn, scn):
    d = np.mean([L.bootdist(fn(k), cl(k)) for k in scn], 0); return float(np.mean([fn(k).mean() for k in scn])), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


P('## 7. Concerns 4 and 8: slow-link external proxy\n')
P('**PROXY — not live-network validation.** The two V3 controllers and the frozen guard, unmodified, on ABRBench slow-link sets (up to 40 traces per set, first 240 s of each, one session per trace). Intervals: bootstrap over traces. No threshold was applied or refitted.\n')
P('| Set | traces | mean throughput (Mbit/s) | seconds below 0.1 Mbit/s | RobustMPC QoE/chunk |\n|---|---|---|---|---|')
for k in SETS: m = R0['meta'][k]; P(f'| {k} | {m["traces"]} | {m["mean_mbps"]:.1f} | {100*m["zero_share"]:.1f}% | {f3(q(lambda s: sm(s, "mpc"), [k]))} |')
P('\n| Set | controller | gap to RobustMPC | tail share | guard effect on tail share | guard effect on mean QoE | guarded gap to RobustMPC | replicates? |\n|---|---|---|---|---|---|---|---|')
ver = {}
for name, scn in [(k, [k]) for k in SETS] + [('all 7 slow sets', SETS)]:
    gs, gi = q(lambda k: sm(k, 'rl') - sm(k, 'mpc'), scn), q(lambda k: sm(k, 'rl_imit') - sm(k, 'mpc'), scn); ts, ti = q(lambda k: ind(k, 'rl'), scn), q(lambda k: ind(k, 'rl_imit'), scn)
    ds, di = q(lambda k: ind(k, 'rg_replay') - ind(k, 'rl'), scn), q(lambda k: ind(k, 'imit_rg_replay') - ind(k, 'rl_imit'), scn)
    ms, mi = q(lambda k: sm(k, 'rg_replay') - sm(k, 'rl'), scn), q(lambda k: sm(k, 'imit_rg_replay') - sm(k, 'rl_imit'), scn)
    ggs, ggi = q(lambda k: sm(k, 'rg_replay') - sm(k, 'mpc'), scn), q(lambda k: sm(k, 'imit_rg_replay') - sm(k, 'mpc'), scn)
    a_ = gi[1] <= 0 <= gi[2] or gi[1] > 0; a2 = abs(gi[0]) <= 0.05; b_ = gs[2] < 0; c_ = ds[2] < 0; d_ = di[1] <= 0 <= di[2]
    v = 'NOT TESTABLE (imitation not near RobustMPC)' if not (a_ or a2) else 'NOT TESTABLE (from-scratch not below RobustMPC)' if not b_ else 'Y' if (a_ and c_ and d_) else 'PARTIAL' if (c_ or d_) else 'N'
    ver[name] = dict(v=v, gs=gs, gi=gi, ts=ts, ti=ti, ds=ds, di=di, ms=ms, mi=mi, ggs=ggs, ggi=ggi)
    P(f'| {name} | from-scratch | {f3(gs)} | {f3(ts)} | {f3(ds)} | {f3(ms)} | {f3(ggs)} | **{v}** |'); P(f'| | imitation-init | {f3(gi)} | {f3(ti)} | {f3(di)} | {f3(mi)} | {f3(ggi)} | |')
al = ver['all 7 slow sets']; cnt = {}
for k in SETS: cnt[ver[k]['v'].split(' (')[0]] = cnt.get(ver[k]['v'].split(' (')[0], 0) + 1
P(f'\nSame four-condition rule as V4 Task 3. By set: ' + ', '.join(f'{n} {v}' for v, n in cnt.items()) + f'. Pooled: {al["v"]}.')
P(f'- On slow links the imitation controller is no longer free of bad sessions: tail share {f3(al["ti"])} (it was 0.00 on the fast external sets). The guard changes it by {f3(al["di"])}, and changes its mean QoE by {f3(al["mi"])}. This is the first external test in which the strong-controller arm is not trivially satisfied.')
P(f'- From-scratch on slow links: gap {f3(al["gs"])}, tail share {f3(al["ts"])}; the guard changes tail share by {f3(al["ds"])} and mean QoE by {f3(al["ms"])}; guarded from-scratch is {f3(al["ggs"])} against RobustMPC.')
P('- Limitation: these are curated public traces replayed in the same simulator; throughput on most sets is below the training range, where every controller including RobustMPC stalls; only the first 240 s of each trace was used.\n')
json.dump({k: v for k, v in ver.items()}, open(f'{OUT5}/slow_summary.json', 'w'))
open(f'{OUT5}/_part2.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))
