"""RegretGuard, revised evaluation: file-level split, stronger controller, replay-bias measurement,
dependent-throughput sensitivity, ablations, BOLA baseline, predictor comparison, overhead, per-session outputs."""
import numpy as np, pickle, sys, json, time, copy
from common import *

OUT = sys.argv[1]; PRIMARY = int(sys.argv[2]); MODE = sys.argv[3] if len(sys.argv) > 3 else 'std'   # std | abl | fast
FAST = MODE == 'fast'; ABL = MODE in ('abl', 'fast')
SEEDS = [0, 1, 2, 3, 4]
H, BUDGET, ALPHA_SIDE, GAMMA = 8, 0.5, 0.10, 0.02
MIN_DWELL, BACK_RUN = 4, 4
wins = pickle.load(open(f'{OUT}/windows.pkl', 'rb'))
leg = lambda split: [w for w in wins if w.get('split') == split]
nets = {s: MLP.load(f'{OUT}/policy_seed{s}.pkl') for s in SEEDS}
net = nets[PRIMARY]
act_rl = lambda x: int(np.argmax(net.forward(x[None])[0, :A]))


def satellite(thr, rng):
    t = thr * 2.5; ph = rng.randint(15)
    for s in range(ph, len(t), 15): t[s:s + 2] *= 0.08
    return t


def outage(thr, rng):
    t = thr.copy(); s = rng.randint(20)
    while s < len(t): t[s:s + 8] = 0.0; s += 45 + rng.randint(-5, 6)
    return t


offs = lambda n: [int(i * 240 / n) for i in range(n)]
rs = np.random.RandomState(123)
SC = {   # each entry: (throughput, start offset, window id used as the bootstrap cluster)
    'calib': [(w['thr'], o, w['id']) for w in leg('calib') for o in offs(8)],
    'in_dist': [(w['thr'], o, w['id']) for w in leg('test') for o in offs(8)],
    'mixed_4g5g': [(w['thr'], o, w['id']) for w in wins if w['dom'] == 'mixed' for o in offs(2)],
    '5g_driving': [(w['thr'], o, w['id']) for w in wins if w['dom'] == '5g' and w['mob'] == 'driving' for o in offs(2)],
    '5g_static': [(w['thr'], o, w['id']) for w in wins if w['dom'] == '5g' and w['mob'] == 'static' for o in offs(1)],
    'satellite_synth': [(satellite(w['thr'].copy(), rs), o, w['id']) for w in leg('test') for o in offs(8)],
    'outage_synth': [(outage(w['thr'].copy(), rs), o, w['id']) for w in leg('test') for o in offs(8)],
    'low_bw_synth': [(w['thr'] * 0.3, o, w['id']) for w in leg('test') for o in offs(8)],
}
TESTS = [k for k in SC if k != 'calib']
if FAST: SC = {k: v[::9] for k, v in SC.items()}
NF = S_DIM + 7; PROBE = [NF - 2, NF - 1]


def features(x, a_rl, a_fb):
    P = np.stack([softmax(nets[s].forward(x[None])[:, :A])[0] for s in SEEDS]); m = P.mean(0)
    dis = float((P * (np.log(P + 1e-9) - np.log(m + 1e-9))).sum(-1).mean())
    p = softmax(net.forward(x[None])[:, :A])[0]; ent = float(-(p * np.log(p + 1e-9)).sum())
    xu = x.copy(); xu[2:10] *= 2.0; xd = x.copy(); xd[2:10] *= 0.5
    return np.concatenate([x, [a_rl, a_fb, a_fb - a_rl, dis, ent, act_rl(xu) - a_rl, a_rl - act_rl(xd)]])


def clone(s):
    c = copy.copy(s); c.thr_h = s.thr_h.copy(); c.dl_h = s.dl_h.copy(); return c


def branch_regret(s, mpc):
    n = min(H, N_CHUNKS - s.c); a, b = clone(s), clone(s); m2 = copy.deepcopy(mpc); qf = qr = 0.0
    for _ in range(n):
        qf += a.step(m2.act(a))[0]; qr += b.step(act_rl(b.state()))[0]
    return (qf - qr) / n


def collect(sessions, every, rng):
    X, Y = [], []
    for i, (thr, o, *_) in enumerate(sessions):
        s = Session(thr, o); mpc = RobustMPC(); done = False; ph = rng.randint(every)
        while not done:
            x = s.state(); a_rl = act_rl(x); a_fb = mpc.act(s)
            if s.c % every == ph and s.c < N_CHUNKS - 1:
                X.append(features(x, a_rl, a_fb)); Y.append(branch_regret(s, copy.deepcopy(mpc).undo()))
            done = s.step(a_rl if i % 2 == 0 else a_fb)[4]
    return np.array(X), np.array(Y)


t0 = time.time(); rng = np.random.RandomState(1000 + PRIMARY)
tr = [w['thr'] for w in leg('train')]
aug = [(tr[rng.randint(len(tr))] * np.exp(rng.uniform(-1.2, 1.4)), rng.randint(240)) for _ in range(30 if FAST else 260)]
Xtr, Ytr = collect(aug, 2, rng); Xca, Yca = collect(SC['calib'], 2, rng)
print(f'labels: train {len(Ytr)} calib {len(Yca)}  {time.time()-t0:.0f}s', flush=True)
QS = np.array([0.1, 0.5, 0.9]); YCLIP = 6.0
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6


def fit_predictor(mask=None):
    Xm = Xtr.copy(); Xc = Xca.copy()
    if mask: Xm[:, mask] = 0; Xc[:, mask] = 0
    pn = MLP([NF, 64, 64, 3], seed=PRIMARY, out_scale=0.1); Yc = np.clip(Ytr, -YCLIP, YCLIP); rr = np.random.RandomState(PRIMARY); E = 60 if FAST else 300
    for ep in range(E):
        p = rr.permutation(len(Xm))
        for i in range(0, len(Xm), 128):
            b = p[i:i + 128]; o = pn.forward((Xm[b] - mu) / sd, cache=True); e = Yc[b][:, None] - o
            g, _ = pn.backward(np.where(e > 0, -QS, 1 - QS) / len(b)); pn.adam(g, 1e-3 * (1 - 0.8 * ep / E), clip=5)

    def predict(f):
        f = np.atleast_2d(f).copy()
        if mask: f[:, mask] = 0
        return np.sort(pn.forward((f - mu) / sd), axis=1)
    pc = predict(Xca)
    return predict, np.sort(pc[:, 0] - Yca), np.sort(Yca - pc[:, 2])


PRED = {'probe': fit_predictor()}
if ABL: PRED['noprobe'] = fit_predictor(PROBE)
cq = lambda arr, a: arr[min(int(np.ceil((1 - a) * (len(arr) + 1))) - 1, len(arr) - 1)]


class Shadow(Session):
    def __init__(self): self.starts = []; self.rates = []; self.lin = 0.0; self.ramp = False

    def observe(self, t_start, rate): self.starts.append(t_start); self.rates.append(max(rate, 1e-3))

    def sync(self, s):
        self.t, self.buf, self.c, self.last = s.t, s.buf, s.c, s.last; self.thr_h = s.thr_h.copy(); self.dl_h = s.dl_h.copy()

    def download(self, size):
        rem = size / PAYLOAD; t = self.t; i = max(int(np.searchsorted(self.starts, t, side='right')) - 1, 0); n = len(self.starts)
        while True:
            end = self.starts[i + 1] if i + 1 < n else np.inf; cap = (end - t) * self.rates[i]
            if rem <= cap or t - self.t > 120: return min(t + rem / self.rates[i] - self.t, 120.0) + RTT
            rem -= cap; t = end; i += 1


class ACI:
    def __init__(self): self.a_lo = ALPHA_SIDE; self.a_hi = ALPHA_SIDE

    def update(self, lb, ub, y):
        self.a_lo = float(np.clip(self.a_lo + GAMMA * (ALPHA_SIDE - (y < lb)), 0.002, 0.5))
        self.a_hi = float(np.clip(self.a_hi + GAMMA * (ALPHA_SIDE - (y > ub)), 0.002, 0.5))


def run_guard(thr, start, use_rep=True, use_pred=True, aci=None, hrep=H, budget=BUDGET, ramp=False, pred='probe', bias=None):
    predict, LO, HI = PRED[pred]
    s = Session(thr, start, ramp); mpc = RobustMPC(); sh = Shadow(); mpc_sh = None
    mode = 0; since = 0; back = 0; last_sync = -99; d_hist = []; y_hist = []; pend = []; truth = None
    q, rb, modes = [], [], []; sw = hand = 0; done = False
    while not done:
        x = s.state(); a_rl = act_rl(x); a_fb = mpc.act(s); lb = ub = med = None
        if use_pred:
            p = predict(features(x, a_rl, a_fb))[0]; med = p[1]
            a_lo, a_hi = (aci.a_lo, aci.a_hi) if aci else (ALPHA_SIDE, ALPHA_SIDE)
            lb = p[0] - cq(LO, a_lo); ub = p[2] + cq(HI, a_hi)
        recent = d_hist[-min(hrep, since):] if since >= MIN_DWELL else []
        M = float(np.mean(recent)) if recent else 0.0
        switch = False
        if since >= MIN_DWELL and bias is None:
            if mode == 0:
                switch = (use_pred and lb > 0) or (use_rep and M > budget)
            else:
                back = back + 1 if (use_pred and med < 0) else 0
                switch = (use_pred and back >= BACK_RUN and not (use_rep and M < -budget)) or (use_rep and M > budget / 2)
        if switch: mode = 1 - mode; since = 0; back = 0; hand += 1
        if use_rep and (since == 0 or s.c - last_sync >= hrep):
            if bias is not None and truth is not None and s.c - last_sync == H:
                bias.append((truth, float(np.mean(d_hist[-H:]))))
            sh.sync(s); mpc_sh = copy.deepcopy(mpc).undo(); last_sync = s.c
            if bias is not None: truth = branch_regret(s, copy.deepcopy(mpc).undo()) if s.c <= N_CHUNKS - H else None
        t_start = s.t
        if use_pred: pend.append((s.c, lb, ub, hand))
        r, rebuf, d, w, done = s.step(a_rl if mode == 0 else a_fb)
        q.append(r); rb.append(rebuf); sw += w; modes.append(mode); since += 1
        if use_rep:
            sh.observe(t_start, s.thr_h[-1])
            a_sh = mpc_sh.act(sh) if mode == 0 else act_rl(sh.state())
            dq = sh.step(a_sh)[0] - r; d_hist.append(dq); y_hist.append(dq if mode == 0 else -dq)
            if aci and pend and s.c - pend[0][0] >= H:
                c0, l0, u0, h0 = pend.pop(0)
                if h0 == hand: aci.update(l0, u0, float(np.mean(y_hist[-H:])))
        if use_pred and pend and s.c - pend[0][0] > H: pend.pop(0)
    return dict(q=float(np.mean(q)), lin=s.lin / N_CHUNKS, rebuf=float(np.sum(rb)), fb=float(np.mean(modes)), hand=hand)


def run_plain(thr, start, kind, ramp=False):
    if kind != 'rl':
        r = run_classical(thr, start, kind, ramp); return dict(q=float(r['q'].mean()), lin=r['lin'], rebuf=float(r['rebuf'].sum()))
    s = Session(thr, start, ramp); q, rb = [], []; done = False
    while not done:
        r, rebuf, d, w, done = s.step(act_rl(s.state())); q.append(r); rb.append(rebuf)
    return dict(q=float(np.mean(q)), lin=s.lin / N_CHUNKS, rebuf=float(np.sum(rb)))


VAR = {'rg_replay': dict(use_pred=False), 'rg_pred': dict(use_rep=False), 'rg_full': dict(aci=True)}
if ABL:
    VAR.update({'rg_full_static': dict(), 'rg_full_noprobe': dict(aci=True, pred='noprobe'), 'rg_replay_h4': dict(use_pred=False, hrep=4),
                'rg_replay_h16': dict(use_pred=False, hrep=16), 'rg_replay_b0.25': dict(use_pred=False, budget=0.25), 'rg_replay_b1.0': dict(use_pred=False, budget=1.0)})
R = {'seed': PRIMARY, 'sessions': {}, 'coverage': {}, 'bias': {}, 'clusters': {k: [c for _, _, c in SC[k]] for k in SC}}
for k in SC:
    R['sessions'][k] = {m: [run_plain(t, o, m) for t, o, _ in SC[k]] for m in ['rl', 'mpc', 'bola', 'bba']}
    for v, kw in VAR.items():
        kw = dict(kw); aci = ACI() if kw.pop('aci', False) else None
        R['sessions'][k][v] = [run_guard(t, o, aci=aci, **kw) for t, o, _ in SC[k]]
    if k != 'calib':   # sensitivity: simulator in which measured throughput depends on the download (violates replay's assumption)
        for m in ['rl', 'mpc']: R['sessions'][k][m + '@dep'] = [run_plain(t, o, m, True) for t, o, _ in SC[k]]
        R['sessions'][k]['rg_replay@dep'] = [run_guard(t, o, use_pred=False, ramp=True) for t, o, _ in SC[k]]
        R['sessions'][k]['rg_full@dep'] = [run_guard(t, o, aci=ACI(), ramp=True) for t, o, _ in SC[k]]
        Xt, Yt = collect(SC[k][::2], 8, np.random.RandomState(5)); predict, LO, HI = PRED['probe']; pt = predict(Xt)
        lb = pt[:, 0] - cq(LO, ALPHA_SIDE); ub = pt[:, 2] + cq(HI, ALPHA_SIDE)
        R['coverage'][k] = dict(n=int(len(Yt)), interval=float(np.mean((Yt >= lb) & (Yt <= ub))), corr_median=float(np.corrcoef(pt[:, 1], np.clip(Yt, -YCLIP, YCLIP))[0, 1]))
        for tag, rp in [('exo', False), ('dep', True)]:   # replay estimate vs ground-truth branching, learned controller in charge
            b = []; [run_guard(t, o, use_pred=False, ramp=rp, bias=b) for t, o, _ in SC[k][::3]]; b = np.array(b); tr_, me = np.clip(b[:, 0], -YCLIP, YCLIP), np.clip(b[:, 1], -YCLIP, YCLIP)
            big = np.abs(tr_) > BUDGET
            R['bias'][k + '@' + tag] = dict(n=int(len(b)), corr=float(np.corrcoef(tr_, me)[0, 1]), mean_bias=float(np.mean(me - tr_)), mae=float(np.mean(np.abs(me - tr_))),
                                            sign_agree=float(np.mean(np.sign(tr_[big]) == np.sign(me[big]))) if big.any() else None)
    print(k, {m: round(np.mean([x['q'] for x in v]), 2) for m, v in R['sessions'][k].items()}, f'{time.time()-t0:.0f}s', flush=True)

if ABL:   # predictor family comparison (offline) and per-decision cost
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    Xt, Yt = collect([x for k in TESTS for x in SC[k][::4]], 6, np.random.RandomState(9)); Ytc = np.clip(Yt, -YCLIP, YCLIP)
    pm = PRED['probe'][0](Xt); gb = np.stack([HGB(loss='quantile', quantile=q, max_iter=200, learning_rate=0.05).fit(Xtr, np.clip(Ytr, -YCLIP, YCLIP)).predict(Xt) for q in QS], 1)
    pin = lambda p: float(np.mean(np.maximum(QS * (Ytc[:, None] - p), (QS - 1) * (Ytc[:, None] - p))))
    R['predictor_cmp'] = dict(n=int(len(Yt)), mlp=dict(corr=float(np.corrcoef(pm[:, 1], Ytc)[0, 1]), pinball=pin(pm)), gbm=dict(corr=float(np.corrcoef(gb[:, 1], Ytc)[0, 1]), pinball=pin(gb)),
                              constant=dict(pinball=pin(np.tile(np.quantile(np.clip(Ytr, -YCLIP, YCLIP), QS), (len(Yt), 1)))))
    ss = SC['in_dist'][:6]

    def per_dec(f):
        t = time.perf_counter(); [f(t_, o) for t_, o, _ in ss]; return (time.perf_counter() - t) / (len(ss) * N_CHUNKS) * 1e3
    R['overhead_ms'] = dict(learned=per_dec(lambda t, o: run_plain(t, o, 'rl')), robustmpc=per_dec(lambda t, o: run_plain(t, o, 'mpc')),
                            rg_replay=per_dec(lambda t, o: run_guard(t, o, use_pred=False)), rg_full=per_dec(lambda t, o: run_guard(t, o, aci=ACI())))
json.dump(R, open(f'{OUT}/rg2_seed{PRIMARY}{"_fast" if FAST else ""}.json', 'w'))
print('done', round(time.time() - t0), 's')
