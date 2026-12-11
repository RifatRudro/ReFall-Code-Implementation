"""XGuard-ABR evaluation: signature, drift monitor, safe switcher, baselines, ablations."""
import numpy as np, pickle, sys, json, time
from sklearn.cluster import KMeans
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from common import *

OUT = sys.argv[1]; PRIMARY = int(sys.argv[2]); ABL = len(sys.argv) > 3 and sys.argv[3] == 'abl'
SEEDS = [0, 1, 2, 3, 4]
ALPHA = 0.05          # target per-session false-alarm rate (conformal)
EW, SLACK, LOW, DWELL, K = 0.3, 0.5, 0.5, 6, 4
TRAIN_FILES, CALIB_FILES, TEST_FILES = 'train', 'calib', 'test'
wins = pickle.load(open(f'{OUT}/windows.pkl', 'rb'))
leg = lambda split: [w['thr'] for w in wins if w.get('split') == split]
nets = {s: MLP.load(f'{OUT}/policy_seed{s}.pkl') for s in SEEDS}
net = nets[PRIMARY]


def satellite(thr, rng):   # synthetic stand-in for LEO satellite: more capacity, dips at each 15 s reconfiguration
    t = thr * 2.5; ph = rng.randint(15)
    for s in range(ph, len(t), 15): t[s:s + 2] *= 0.08
    return t


def outage(thr, rng):      # synthetic: full outages of 8 s roughly every 45 s
    t = thr.copy(); s = rng.randint(20)
    while s < len(t): t[s:s + 8] = 0.0; s += 45 + rng.randint(-5, 6)
    return t


offs = lambda n: [int(i * 240 / n) for i in range(n)]
rs = np.random.RandomState(123)
SC = {
    'train': [(t, o) for t in leg(TRAIN_FILES) for o in offs(12)],
    'calib': [(t, o) for t in leg(CALIB_FILES) for o in offs(16)],
    'in_dist': [(t, o) for t in leg(TEST_FILES) for o in offs(16)],
    'mixed_4g5g': [(w['thr'], o) for w in wins if w['dom'] == 'mixed' for o in offs(3)],
    '5g_driving': [(w['thr'], o) for w in wins if w['dom'] == '5g' and w['mob'] == 'driving' for o in offs(3)],
    '5g_static': [(w['thr'], o) for w in wins if w['dom'] == '5g' and w['mob'] == 'static' for o in offs(2)],
    'satellite_synth': [(satellite(t.copy(), rs), o) for t in leg(TEST_FILES) for o in offs(16)],
    'outage_synth': [(outage(t.copy(), rs), o) for t in leg(TEST_FILES) for o in offs(16)],
    'low_bw_synth': [(t * 0.3, o) for t in leg(TEST_FILES) for o in offs(16)],
}
TESTS = [k for k in SC if k not in ('train', 'calib')]


def run_rl(thr, start, n=net):
    s = Session(thr, start); S, Aa, q, rb = [], [], [], []; sw = 0; done = False
    while not done:
        x = s.state(); a = int(np.argmax(n.forward(x[None])[0, :A]))
        r, rebuf, d, w, done = s.step(a); S.append(x); Aa.append(a); q.append(r); rb.append(rebuf); sw += w
    return dict(S=np.array(S), A=np.array(Aa), q=np.array(q), rebuf=np.array(rb), switches=sw)


t0 = time.time()
RL = {k: [run_rl(t, o) for t, o in v] for k, v in SC.items()}
MPC = {k: [run_classical(t, o, 'mpc') for t, o in v] for k, v in SC.items()}
BBA = {k: [run_classical(t, o, 'bba') for t, o in v] for k, v in SC.items()}
print('base runs', round(time.time() - t0), 's', flush=True)


def trail(x, n=8): c = np.cumsum(np.insert(x, 0, 0)); return (c[n:] - c[:-n]) / n


def onset(rl, mp):
    """Failure = session QoE more than 0.5/chunk below the classical fallback on the same trace.
    Onset = first chunk whose trailing-8-chunk QoE is >1.0 below the fallback's."""
    if rl['q'].mean() >= mp['q'].mean() - 0.5: return -1
    gap = trail(rl['q']) - trail(mp['q']); i = np.where(gap < -1.0)[0]
    return (int(i[0]) if len(i) else int(np.argmin(gap))) + 7


ON = {k: np.array([onset(r, m) for r, m in zip(RL[k], MPC[k])]) for k in SC}

# ----------------------------------------------------------------------------- signatures / raw scores
Str = np.concatenate([r['S'] for r in RL['train']]); Atr = np.concatenate([r['A'] for r in RL['train']])
BASE = Str.mean(0)
ATTR = {'ig': lambda S, A_, n=net: integrated_gradients(n, S, A_, BASE),
        'gxi': lambda S, A_, n=net: grad_x_input(n, S, A_, BASE),
        'occ': lambda S, A_, n=net: occlusion(n, S, A_, BASE)}


def fit_sig(X, k=K):
    km = KMeans(k, n_init=5, random_state=0).fit(X); sig = []
    for c in range(k):
        Xc = X[km.labels_ == c]
        if len(Xc) < 40: continue
        lw = LedoitWolf().fit(Xc); sig.append((lw.location_, lw.precision_))
    return sig


def sig_score(sig, X):
    X = np.atleast_2d(X)
    d = [np.einsum('ij,jk,ik->i', X - m, P, X - m) for m, P in sig]
    return np.sqrt(np.maximum(np.min(d, 0), 0))


def ens_score(S):
    P = np.stack([softmax(nets[s].forward(np.atleast_2d(S))[:, :A]) for s in SEEDS]); m = P.mean(0)
    return (P * (np.log(P + 1e-9) - np.log(m + 1e-9))).sum(-1).mean(0)


class Detector:
    def __init__(self, name, raw_fn, kind='cusum', alpha=ALPHA):
        self.name, self.raw, self.kind = name, raw_fn, kind
        cal = [raw_fn(r['S'], r['A']) for r in RL['calib']]
        allc = np.concatenate(cal); self.mu, self.sd = allc.mean(), allc.std() + 1e-9
        mx = np.sort([self.trace(c, pre=True).max() for c in cal]); n = len(mx)
        self.h = mx[min(int(np.ceil((1 - alpha) * (n + 1))) - 1, n - 1)]

    def trace(self, raw, pre=False):
        z = (raw - self.mu) / self.sd; e = 0.0; g = 0.0; out = np.empty(len(z))
        for i, zi in enumerate(z):
            e = EW * zi + (1 - EW) * e
            g = max(0.0, g + e - SLACK) if self.kind == 'cusum' else e
            out[i] = g
        return out

    def offline(self, k):
        tr = [self.trace(self.raw(r['S'], r['A'])) for r in RL[k]]
        al = np.array([int(np.argmax(t > self.h)) if (t > self.h).any() else -1 for t in tr])
        return al, np.array([t.max() for t in tr]), tr


def detection(det):
    res = {}; allmax, alllab = [], []
    for k in TESTS:
        al, mx, _ = det.offline(k); on = ON[k]; pos = on >= 0
        allmax += list(mx); alllab += list(pos.astype(int))
        lead = (on - al)[pos & (al >= 0)]
        res[k] = dict(n=len(on), collapse_rate=float(pos.mean()), alarm_rate=float((al >= 0).mean()),
                      detected=float(((al >= 0) & (al <= on))[pos].mean()) if pos.any() else None,
                      detected_strict=float(((al >= 0) & (al <= on - 7))[pos].mean()) if pos.any() else None,
                      missed=float((al < 0)[pos].mean()) if pos.any() else None,
                      false_alarm=float((al >= 0)[~pos].mean()) if (~pos).any() else None,
                      lead_median_chunks=float(np.median(lead)) if len(lead) else None)
    lab = np.array(alllab); mxa = np.array(allmax)
    al = np.concatenate([det.offline(k)[0] for k in TESTS]); on = np.concatenate([ON[k] for k in TESTS]); pos = on >= 0
    lead = (on - al)[pos & (al >= 0)]
    res['pooled'] = dict(n=len(lab), collapse_rate=float(pos.mean()), auroc=float(roc_auc_score(lab, mxa)),
                         detected=float(((al >= 0) & (al <= on))[pos].mean()),
                         detected_strict=float(((al >= 0) & (al <= on - 7))[pos].mean()),
                         missed=float((al < 0)[pos].mean()), false_alarm=float((al >= 0)[~pos].mean()),
                         lead_median_chunks=float(np.median(lead)) if len(lead) else None,
                         lead_mean_chunks=float(np.mean(lead)) if len(lead) else None)
    return res


sig_ig = fit_sig(normalise(ATTR['ig'](Str, Atr))); sig_in = fit_sig(Str)
raw_xg = lambda S, A_: sig_score(sig_ig, normalise(ATTR['ig'](S, A_)))
raw_in = lambda S, A_: sig_score(sig_in, S)
raw_en = lambda S, A_: ens_score(S)
DET = {'xguard': Detector('xguard', raw_xg), 'input_ood': Detector('input_ood', raw_in),
       'ensemble': Detector('ensemble', raw_en)}
R = {'seed': PRIMARY, 'detection': {k: detection(d) for k, d in DET.items()}}
print('detection done', round(time.time() - t0), 's', flush=True)


# ----------------------------------------------------------------------------- closed-loop guard
def run_guard(thr, start, det, fallback='mpc', dwell=DWELL, trace=False):
    s = Session(thr, start); mpc = RobustMPC(); mode = 0; e = g = 0.0; cnt = 0
    q, rb, modes, gs, acts = [], [], [], [], []; sw = 0; hand = 0; done = False
    while not done:
        x = s.state(); a_rl = int(np.argmax(net.forward(x[None])[0, :A]))
        z = (det.raw(x[None], np.array([a_rl]))[0] - det.mu) / det.sd; e = EW * z + (1 - EW) * e
        a_fb = mpc.act(s) if fallback == 'mpc' else bba(s)
        if mode == 0:
            g = max(0.0, g + e - SLACK)
            if g > det.h: mode = 1; cnt = 0; hand += 1
        else:
            cnt = cnt + 1 if e < LOW else 0
            if cnt >= dwell: mode = 0; g = 0.0; hand += 1
        a = a_rl if mode == 0 else a_fb
        r, rebuf, d, w, done = s.step(a); q.append(r); rb.append(rebuf); sw += w; modes.append(mode); gs.append(g); acts.append(a)
    return dict(q=np.array(q), rebuf=np.array(rb), switches=sw, handovers=hand, fb_frac=float(np.mean(modes)),
                **(dict(g=np.array(gs), modes=np.array(modes), acts=np.array(acts)) if trace else {}))


def perf(runs):
    sq = np.array([r['q'].mean() for r in runs]); rb = sum(r['rebuf'].sum() for r in runs)
    d = dict(qoe_mean=float(sq.mean()), qoe_p5=float(np.percentile(sq, 5)),
             rebuf_ratio=float(rb / (rb + len(runs) * N_CHUNKS * CHUNK)), switches=float(np.mean([r['switches'] for r in runs])))
    if 'fb_frac' in runs[0]:
        d['fallback_frac'] = float(np.mean([r['fb_frac'] for r in runs])); d['handovers'] = float(np.mean([r['handovers'] for r in runs]))
    return d


G = {n: {k: [run_guard(t, o, d) for t, o in SC[k]] for k in TESTS} for n, d in DET.items()}
print('guards done', round(time.time() - t0), 's', flush=True)
R['perf'] = {}
for k in TESTS:
    orc = [r if r['q'].mean() >= m['q'].mean() else m for r, m in zip(RL[k], MPC[k])]
    R['perf'][k] = {'rl_unguarded': perf(RL[k]), 'mpc_only': perf(MPC[k]), 'bba_only': perf(BBA[k]),
                    'xguard': perf(G['xguard'][k]), 'input_ood_guard': perf(G['input_ood'][k]),
                    'ensemble_guard': perf(G['ensemble'][k]), 'oracle': perf(orc)}
R['perf']['train'] = {'rl_unguarded': perf(RL['train']), 'mpc_only': perf(MPC['train'])}
R['thresholds'] = {n: dict(h=float(d.h), mu=float(d.mu), sd=float(d.sd)) for n, d in DET.items()}
R['n_sig_clusters'] = len(sig_ig)

# attribution mass per feature group, per scenario
R['attr_groups'] = {}
for k in ['train'] + TESTS:
    S_ = np.concatenate([r['S'] for r in RL[k]]); A_ = np.concatenate([r['A'] for r in RL[k]])
    a = np.abs(normalise(ATTR['ig'](S_, A_))).mean(0)
    R['attr_groups'][k] = {gname: float(a[idx].sum()) for gname, idx in GROUPS.items()}
    R.setdefault('action_hist', {})[k] = (np.bincount(A_, minlength=A) / len(A_)).tolist()

if ABL:
    ab = {}
    # attribution method / clusters / detector type (offline detection metrics)
    for m in ['gxi', 'occ']:
        sg = fit_sig(normalise(ATTR[m](Str, Atr)))
        ab[f'attr_{m}'] = detection(Detector(m, lambda S, A_, sg=sg, m=m: sig_score(sg, normalise(ATTR[m](S, A_)))))['pooled']
    ab['attr_ig'] = R['detection']['xguard']['pooled']
    for k_ in [1, 2, 8]:
        sg = fit_sig(normalise(ATTR['ig'](Str, Atr)), k_)
        ab[f'clusters_{k_}'] = detection(Detector('k', lambda S, A_, sg=sg: sig_score(sg, normalise(ATTR['ig'](S, A_)))))['pooled']
    ab['fixed_threshold'] = detection(Detector('fx', raw_xg, kind='fixed'))['pooled']
    for al in [0.01, 0.10]:
        ab[f'alpha_{al}'] = detection(Detector('a', raw_xg, alpha=al))['pooled']
    # distilled attribution model
    X = np.concatenate([Str, np.eye(A)[Atr]], 1); Y = normalise(ATTR['ig'](Str, Atr))
    dm = MLP([S_DIM + A, 64, S_DIM], seed=0, out_scale=1.0); rr = np.random.RandomState(0)
    for ep in range(400):
        p = rr.permutation(len(X))
        for i in range(0, len(X), 256):
            b = p[i:i + 256]; o = dm.forward(X[b], cache=True); g, _ = dm.backward(2 * (o - Y[b]) / len(b)); dm.adam(g, 1e-3, clip=10)
    dist = lambda S, A_: dm.forward(np.concatenate([np.atleast_2d(S), np.eye(A)[np.atleast_1d(A_)]], 1))
    Sc = np.concatenate([r['S'] for r in RL['calib']]); Ac = np.concatenate([r['A'] for r in RL['calib']])
    yt = normalise(ATTR['ig'](Sc, Ac)); yp = dist(Sc, Ac)
    ab['distilled_cosine_calib'] = float(np.mean((yt * yp).sum(1) / (np.linalg.norm(yt, axis=1) * np.linalg.norm(yp, axis=1) + 1e-9)))
    sgd = fit_sig(dist(Str, Atr))
    ab['distilled'] = detection(Detector('d', lambda S, A_: sig_score(sgd, dist(S, A_))))['pooled']
    # closed-loop: dwell and fallback choice
    cl = {}
    for name, kw in [('dwell_2', dict(dwell=2)), ('dwell_12', dict(dwell=12)), ('fallback_bba', dict(fallback='bba'))]:
        cl[name] = {k: perf([run_guard(t, o, DET['xguard'], **kw) for t, o in SC[k]]) for k in TESTS}
    ab['closed_loop'] = cl
    # overhead (single decision)
    x = Str[:1]; a = Atr[:1]

    def tm(f, n=2000):
        t = time.perf_counter()
        for _ in range(n): f()
        return (time.perf_counter() - t) / n * 1e6
    ab['overhead_us'] = dict(policy=tm(lambda: net.forward(x)), ig32=tm(lambda: integrated_gradients(net, x, a, BASE), 500),
                             grad_x_input=tm(lambda: grad_x_input(net, x, a, BASE)), distilled=tm(lambda: dist(x, a)),
                             score=tm(lambda: sig_score(sig_ig, x)), mpc=tm(lambda: RobustMPC().act(Session(SC['calib'][0][0])) or 0, 50))
    R['ablation'] = ab
    # case study: session with collapse, alarm before onset, biggest guard gain
    best = None
    for k in ['5g_driving', '5g_static', 'mixed_4g5g', 'satellite_synth', 'outage_synth', 'low_bw_synth']:
        al = DET['xguard'].offline(k)[0]
        for i, (r, gq) in enumerate(zip(RL[k], G['xguard'][k])):
            if ON[k][i] >= 0 and 0 <= al[i] <= ON[k][i]:
                gain = gq['q'].mean() - r['q'].mean()
                if best is None or gain > best[0]: best = (gain, k, i)
    if best:
        _, k, i = best; t, o = SC[k][i]; gr = run_guard(t, o, DET['xguard'], trace=True)
        pickle.dump(dict(scenario=k, thr=np.roll(t, -o), rl=RL[k][i], mpc=MPC[k][i], guard=gr, h=DET['xguard'].h,
                         onset=int(ON[k][i]), tr=DET['xguard'].offline(k)[2][i]), open(f'{OUT}/case.pkl', 'wb'))
    # ROC data
    roc = {}
    for n, d in DET.items():
        mx = np.concatenate([d.offline(k)[1] for k in TESTS]); roc[n] = mx.tolist()
    roc['label'] = (np.concatenate([ON[k] for k in TESTS]) >= 0).astype(int).tolist()
    pickle.dump(roc, open(f'{OUT}/roc.pkl', 'wb'))
json.dump(R, open(f'{OUT}/results_seed{PRIMARY}.json', 'w'), indent=1)
print('done', round(time.time() - t0), 's')
