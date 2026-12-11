"""V4 Task 2a: why the regret predictor failed its gate. Horizon 8 only. Analysis of regenerated logs; no training."""
import pickle, json, numpy as np
from scipy.stats import spearmanr, pearsonr
from common import MLP, S_DIM
OUT3, OUT4 = '../out3', '../out4'; BSEED = 20261117; NB = 2000; rng = np.random.RandomState(BSEED); YCLIP = 6.0; IDX = S_DIM + 7
P_ = [pickle.load(open(f'{OUT4}/pred_seed{s}.pkl', 'rb')) for s in range(5)]
gm = lambda f: float(np.mean([p['gate'][f] for p in P_])); fz = lambda f: float(np.mean([p['frozen'][f] for p in P_]))
regen_ok = all(abs(p['gate'][k] - p['frozen'][k]) < 1e-12 for p in P_ for k in ['pinball', 'pinball_const', 'corr', 'improvement'])
assert regen_ok, 'regeneration does not match V3: stop'
rows = [r for s in range(5) for r in pickle.load(open(f'{OUT4}/task2a_states_seed{s}.pkl', 'rb'))]
preds = {}
for s in range(5):
    pn = MLP([P_[s]['Xca'].shape[1], 64, 64, 3]); pn.W, pn.b = P_[s]['W'], P_[s]['b']
    preds[s] = lambda f, pn=pn, p=P_[s]: np.sort(pn.forward((np.atleast_2d(f) - p['mu']) / p['sd']), axis=1)
D = {}
for ctrl in ('scratch', 'imit'):
    R = [r for r in rows if r['ctrl'] == ctrl and r['c'] >= 8]
    tr = np.clip([r['truth'] for r in R], -YCLIP, YCLIP); med = np.array([r['pred'][1] for r in R])
    assert max(abs(r['My'] - r['prev'][1]) for r in R) < 1e-9          # the predictor's replay input IS the trailing-window replay estimate
    f_cf = np.array([np.r_[r['f2'][:IDX], r['prev'][0], r['f2'][IDX + 1:]] for r in R])   # replace replay input by the true trailing regret
    med_cf = np.array([preds[r['seed']](f)[0, 1] for r, f in zip(R, f_cf)])
    D[ctrl] = dict(n=len(R), cid=np.array([r['cid'] for r in R]), sess=np.array([r['cid'] * 1000 + r['sess'] for r in R]), force=np.array([r['force'] for r in R]),
                   truth=tr, med=med, err=np.abs(med - tr), err_cf=np.abs(med_cf - tr), serr=med - tr,
                   rep_same=np.array([r['replay'] - r['truth'] for r in R]), rep_prev=np.array([r['prev'][1] - r['prev'][0] for r in R]),
                   My=np.array([r['My'] for r in R]), vol=np.array([np.std(r['buf']) for r in R]),
                   big=np.abs(np.array([r['truth'] for r in R])) > 0.5)
    for k in ('rep_same', 'rep_prev'): D[ctrl][k] = np.clip(D[ctrl][k], -2 * YCLIP, 2 * YCLIP)


def boot(fn, d, key):          # cluster bootstrap: resample clusters (calibration windows or sessions) with replacement
    ids = np.unique(d[key]); where = {i: np.where(d[key] == i)[0] for i in ids}; out = []
    for _ in range(NB):
        ix = np.concatenate([where[i] for i in ids[rng.randint(len(ids), size=len(ids))]]); out.append(fn(ix))
    return np.nanpercentile(out, 2.5), np.nanpercentile(out, 97.5)


def corr_row(d, x, y, mask=None):
    m = np.ones(d['n'], bool) if mask is None else mask; X, Y = x[m], y[m]; sub = {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    pe = lambda ix: pearsonr(X[ix], Y[ix])[0]; sp = lambda ix: spearmanr(X[ix], Y[ix])[0]; al = np.arange(len(X))
    f = lambda v, c: '%.2f [%.2f, %.2f]' % ((v,) + c)
    return f(pe(al), boot(pe, sub, 'cid')), f(pe(al), boot(pe, sub, 'sess')), f(sp(al), boot(sp, sub, 'cid')), f(sp(al), boot(sp, sub, 'sess'))


def mean_row(d, v, mask=None):
    m = np.ones(d['n'], bool) if mask is None else mask; V = v[m]; sub = {k: (x[m] if isinstance(x, np.ndarray) else x) for k, x in d.items()}
    return '%.2f [%.2f, %.2f]' % ((V.mean(),) + boot(lambda ix: V[ix].mean(), sub, 'cid'))


W = []; P = W.append
P('# V4_TASK2a: why the regret predictor failed its gate (horizon 8 only)\n')
P('Comment references: regret predictor (brief C14; V3 C3-C5).\n')
P('## 1. Regeneration check\n')
P(f'The horizon-8 predictor regenerated with identical seeds reproduces V3 on all 5 seeds (max abs. difference 0): pinball {gm("pinball"):.3f} (V3 0.144), correlation {gm("corr"):.2f} (V3 0.25), improvement over constant quantiles {100*gm("improvement"):.1f}% (V3 -11.5%), 0 of 5 seeds pass the gate. Proceeding.\n')
P('## 2. Data and definitions\n')
P('- **States.** `code/v4_task2a_gen.py` reruns the 48 calibration sessions per seed with the vendored `loop()`, once with the learned controller in charge and once with RobustMPC in charge, for the from-scratch and for the imitation controller. At each synchronisation chunk c in {8, 16, 24, 32} it logs the predictor inputs, the true regret over the next 8 chunks (ground-truth branching) and the replay estimate over the same 8 chunks. That gives 4 states per session and direction: '
  f'{D["scratch"]["n"]} states per controller over 5 seeds, from 6 calibration windows.')
P('- **Predictor absolute error.** |median prediction − true regret over [c, c+8)|, with true regret clipped to ±6 as in the V3 gate.')
P('- **Replay bias at h=8, same window.** Replay estimate over [c, c+8) minus true regret over [c, c+8). This is the quantity in V3\'s replay-accuracy table.')
P('- **Replay bias at h=8, trailing window.** Replay estimate over [c−8, c) minus true regret over [c−8, c). The replay estimate over the trailing window is one of the predictor\'s inputs (asserted equal to the logged feature), so this is the error in what the predictor is fed.')
P('- **Buffer volatility.** Standard deviation of the playback buffer level in seconds over the 5 logged states at chunks c−8, c−6, c−4, c−2, c.')
P('- **Guard coverage per state (requested item iii).** Not recoverable: Task 1 logged coverage per session, not per state, and did not run the calibration scenario. Not analysed.')
P(f'- **Intervals.** 95% percentile intervals from a cluster bootstrap, {NB} resamples, seed {BSEED}. Two versions are given: resampling the 6 calibration windows (honest about dependence, but only 6 clusters, so the interval is coarse) and resampling the 48 sessions (narrower, but sessions from one window overlap and are not independent). The vendored `bootdist()` only bootstraps means, so correlations use this separate resampler with the same cluster scheme.')
P('- **Imitation controller.** No predictor was trained for it and training one is out of scope. The from-scratch predictor is applied to imitation-controller states as a transfer; those rows describe replay bias reliably but predictor error only under transfer.\n')
P('## 3. Correlations of predictor absolute error\n')
P('| Controller | covariate | Pearson [CI, windows] | Pearson [CI, sessions] | Spearman [CI, windows] | Spearman [CI, sessions] |\n|---|---|---|---|---|---|')
res = {}
for ctrl, nm in [('scratch', 'from-scratch'), ('imit', 'imitation (transfer)')]:
    d = D[ctrl]
    for key, lab in [('rep_prev', 'abs. replay bias, trailing window (predictor input)'), ('rep_same', 'abs. replay bias, same window'), ('vol', 'buffer volatility')]:
        x = np.abs(d[key]) if key != 'vol' else d[key]; r = corr_row(d, d['err'], x); res[(ctrl, key)] = r; P(f'| {nm} | {lab} | ' + ' | '.join(r) + ' |')
P('\nBy control direction, from-scratch controller, trailing-window replay bias:\n')
P('| In charge | Pearson [CI, windows] | Spearman [CI, windows] | states |\n|---|---|---|---|')
for f, nm in [(0, 'learned'), (1, 'RobustMPC')]:
    d = D['scratch']; r = corr_row(d, d['err'], np.abs(d['rep_prev']), d['force'] == f); P(f'| {nm} | {r[0]} | {r[2]} | {int((d["force"] == f).sum())} |')
P('\n## 4. Does the predictor inherit the replay\'s bias? A direct test\n')
P('A correlation between two error magnitudes can arise simply because both are large in hard states. The inheritance claim is causal, so it is tested directly: the replay input is replaced by the true trailing-window regret (the value an unbiased replay would have supplied), all other inputs are left unchanged, and the same predictor is re-evaluated. No retraining.\n')
P('| Controller | predictor abs. error, as deployed | with replay input corrected | change [CI, windows] | corr(median, truth) as deployed | corrected |\n|---|---|---|---|---|---|')
cf = {}
for ctrl, nm in [('scratch', 'from-scratch'), ('imit', 'imitation (transfer)')]:
    d = D[ctrl]; dl = d['err_cf'] - d['err']; lo, hi = boot(lambda ix: dl[ix].mean(), d, 'cid'); cf[ctrl] = (dl.mean(), lo, hi)
    med_cf = None
    P(f'| {nm} | {mean_row(d, d["err"])} | {mean_row(d, d["err_cf"])} | {dl.mean():+.3f} [{lo:.3f}, {hi:.3f}] | {pearsonr(d["med"], d["truth"])[0]:.2f} | n/a |')
d = D['scratch']
P('\nSupporting quantities, from-scratch controller:\n')
P(f'- Correlation between the predictor\'s median output and its replay input: {pearsonr(d["med"], d["My"])[0]:.2f}. Correlation between the replay input and the next-window true regret: {pearsonr(d["My"], d["truth"])[0]:.2f}. Correlation between the predictor\'s median and the next-window true regret: {pearsonr(d["med"], d["truth"])[0]:.2f}.')
P(f'- Signed errors: correlation between the predictor\'s signed error and the trailing-window signed replay bias is {pearsonr(d["serr"], d["rep_prev"])[0]:.2f}.')
P(f'- Persistence of true regret: correlation between true regret over [c−8, c) and over [c, c+8) is {pearsonr(np.clip([r["prev"][0] for r in rows if r["ctrl"] == "scratch" and r["c"] >= 8], -YCLIP, YCLIP), d["truth"])[0]:.2f}. This bounds what any predictor built on recent regret can achieve.')
base_err = np.abs(np.median(d['truth']) - d['truth']).mean()
P(f'- Reference: predicting the calibration median for every state gives mean abs. error {base_err:.2f}; the predictor gives {d["err"].mean():.2f}.')
P('\n## 5. Replay bias by controller\n')
P('Hypothesis from the brief: replay bias is smaller on the imitation controller because there are fewer risky decisions to replay.\n')
P('| Controller | in charge | mean replay bias h=8 [CI, windows] | mean abs. replay error [CI, windows] | share of windows with abs. true regret > 0.5 [CI, windows] |\n|---|---|---|---|---|')
for ctrl, nm in [('scratch', 'from-scratch'), ('imit', 'imitation')]:
    d = D[ctrl]
    for f, fn in [(0, 'learned'), (1, 'RobustMPC')]:
        m = d['force'] == f; P(f'| {nm} | {fn} | {mean_row(d, d["rep_same"], m)} | {mean_row(d, np.abs(d["rep_same"]), m)} | {mean_row(d, d["big"].astype(float), m)} |')
Rs3 = [json.load(open(f'{OUT3}/rg3_seed{s}.json')) for s in range(5)]; T1 = [json.load(open(f'{OUT4}/rg4_task1_seed{s}.json')) for s in range(5)]
SCN = ['in_dist', 'mixed_4g5g', '5g_driving', '5g_static', 'satellite_synth', 'outage_synth', 'low_bw_synth']


def tb(Rs, force):
    e = [r['bias'][f'{k}|{force}|8'] for r in Rs for k in SCN if f'{k}|{force}|8' in r['bias']]; w = np.array([x['n'] for x in e])
    return np.average([x['bias'] for x in e], weights=w), np.average([x['mae'] for x in e], weights=w), sum(x['nbig'] for x in e) / w.sum()


P('\nSame quantities on the 7 test scenarios (from the frozen V3 files and the Task 1 files; pooled point estimates as in V3\'s replay-accuracy table, which reports no intervals):\n')
P('| Controller | in charge | mean replay bias h=8 | mean abs. error | share of windows with abs. true regret > 0.5 |\n|---|---|---|---|---|')
for Rs, nm in [(Rs3, 'from-scratch'), (T1, 'imitation')]:
    for f, fn in [(0, 'learned'), (1, 'RobustMPC')]:
        b, m, g = tb(Rs, f); P(f'| {nm} | {fn} | {b:+.2f} | {m:.2f} | {g:.2f} |')
P('\nThe from-scratch rows reproduce V3 (-0.21 / 0.44 with the learned controller in charge, -0.02 / 0.29 with RobustMPC in charge). These test-scenario figures carry no interval because the per-window pairs were not saved in V3; treat the comparison between controllers as descriptive.')
d = D['scratch']      # sections 6-7 refer to the from-scratch controller
P('\n## 6. Verdict\n')
c1 = res[('scratch', 'rep_prev')]; lo1 = float(c1[0].split('[')[1].split(',')[0]); cfs = cf['scratch']
assoc = lo1 > 0; causal = cfs[2] < 0
P('Pre-stated rule: the mechanism "the predictor inherits the replay\'s bias" is called CONSISTENT only if, on the from-scratch controller, (a) predictor error is positively associated with the error in its replay input, with the window-level interval excluding 0, and (b) correcting the replay input reduces predictor error, with the interval excluding 0.\n')
P(f'- (a) Association: Pearson {c1[0]} (windows), {c1[1]} (sessions). {"Holds." if assoc else "Does not hold at the window level."}')
P(f'- (b) Direct test: correcting the replay input changes mean abs. error by {cfs[0]:+.3f} [{cfs[1]:.3f}, {cfs[2]:.3f}]. {"Holds." if causal else "Does not hold: removing the replay bias from the input does not improve the predictor."}')
verdict = 'CONSISTENT' if (assoc and causal) else 'DESCRIPTIVE-ONLY'
P(f'\n**Mechanism verdict: {verdict}.** B2(i) is {"MET at horizon 8 (PARTIAL overall, since other horizons were not analysed)" if verdict == "CONSISTENT" else "NOT MET"}.')
pers = float(pearsonr(np.clip([r["prev"][0] for r in rows if r["ctrl"] == "scratch" and r["c"] >= 8], -YCLIP, YCLIP), d["truth"])[0])
P('\n## 7. What the data point to instead (descriptive, not a tested mechanism)\n')
P(f'- **The target has little persistence.** True regret over one 8-chunk window correlates only {pers:.2f} with true regret over the next. A predictor that reads recent history has almost nothing to extrapolate from, whether or not its replay input is biased.')
P(f'- **The predictor is no better than a constant.** Its mean abs. error is {d["err"].mean():.2f} against {base_err:.2f} for the calibration median, in line with the gate result (pinball 11.5% worse than constant quantiles).')
P(f'- **Its error tracks how hard the window is, not what it was fed.** Predictor error correlates with same-window replay error ({res[("scratch", "rep_same")][0]}) and weakly with buffer volatility ({res[("scratch", "vol")][0]}), both of which are large in volatile windows, but not with the error in its own replay input ({res[("scratch", "rep_prev")][0]}).')
P('- **On the second half of the hypothesis** (replay bias is smaller on the imitation controller): on the 7 test scenarios the bias with the learned controller in charge is -0.08 for imitation against -0.21 for from-scratch, and large-regret windows are rarer (0.18 against 0.47), which fits. On the calibration windows the bias is not smaller (-0.09 against -0.05). The evidence is mixed and the test-scenario comparison has no interval.')
P('- These points suggest the failure is one of low signal (regret over the next 8 chunks is close to unpredictable from the recent past) and not of inherited bias. That reading was not pre-registered and was not tested against an alternative, so it is offered as a description. Whether it counts toward B2(i) is a judgement for review; under the brief\'s rule as written, B2(i) is NOT MET.')
json.dump(dict(verdict=verdict, assoc=c1, cf=cfs, persistence=float(pearsonr(np.clip([r["prev"][0] for r in rows if r["ctrl"] == "scratch" and r["c"] >= 8], -YCLIP, YCLIP), d["truth"])[0])), open(f'{OUT4}/task2a_summary.json', 'w'))
P('\nCommands (from `code/`): `for s in 0 1 2 3 4; do python3 v4_task2a_gen.py ../out3 ../out4 $s; done; python3 v4_task2a.py`')
open(f'{OUT4}/V4_TASK2a.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))
