"""RegretGuard: counterfactual shadow replay + quantile regret predictor + adaptive conformal bounds + switching."""
import numpy as np, pickle, sys, json, time, copy
from common import *

OUT = sys.argv[1]; PRIMARY = int(sys.argv[2]); FAST = len(sys.argv) > 3 and sys.argv[3] == 'fast'
SEEDS = [0, 1, 2, 3, 4]
H = 8                  # prediction / replay horizon (chunks)
BUDGET = 0.5           # tolerated regret, QoE per chunk (same as the failure definition)
ALPHA_SIDE = 0.10      # target miscoverage per side of the conformal regret interval
GAMMA = 0.02           # adaptive-conformal step size
MIN_DWELL, BACK_RUN, RESYNC = 4, 4, 8
wins = pickle.load(open(f'{OUT}/windows.pkl', 'rb'))
leg = lambda split: [w['thr'] for w in wins if w.get('split') == split]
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
rs = np.random.RandomState(123)     # identical scenario construction to evaluate.py
SC = {
    'train': [(t, o) for t in leg('train') for o in offs(12)],
    'calib': [(t, o) for t in leg('calib') for o in offs(16)],
    'in_dist': [(t, o) for t in leg('test') for o in offs(16)],
    'mixed_4g5g': [(w['thr'], o) for w in wins if w['dom'] == 'mixed' for o in offs(3)],
    '5g_driving': [(w['thr'], o) for w in wins if w['dom'] == '5g' and w['mob'] == 'driving' for o in offs(3)],
    '5g_static': [(w['thr'], o) for w in wins if w['dom'] == '5g' and w['mob'] == 'static' for o in offs(2)],
    'satellite_synth': [(satellite(t.copy(), rs), o) for t in leg('test') for o in offs(16)],
    'outage_synth': [(outage(t.copy(), rs), o) for t in leg('test') for o in offs(16)],
    'low_bw_synth': [(t * 0.3, o) for t in leg('test') for o in offs(16)],
}
TESTS = [k for k in SC if k not in ('train', 'calib')]
if FAST: SC = {k: v[::12] for k, v in SC.items()}


# ----------------------------------------------------------------------------- features
def features(x, a_rl, a_fb):
    P = np.stack([softmax(nets[s].forward(x[None])[:, :A])[0] for s in SEEDS]); m = P.mean(0)
    dis = float((P * (np.log(P + 1e-9) - np.log(m + 1e-9))).sum(-1).mean())
    p = softmax(net.forward(x[None])[:, :A])[0]; ent = float(-(p * np.log(p + 1e-9)).sum())
    xu = x.copy(); xu[2:10] *= 2.0; xd = x.copy(); xd[2:10] *= 0.5        # headroom probes
    return np.concatenate([x, [a_rl, a_fb, a_fb - a_rl, dis, ent, act_rl(xu) - a_rl, a_rl - act_rl(xd)]])


def clone(s):
    c = copy.copy(s); c.thr_h = s.thr_h.copy(); c.dl_h = s.dl_h.copy(); return c


def branch_regret(s, mpc):
    """True regret from this state: mean per-chunk QoE of fallback minus learned controller over next H chunks."""
    n = min(H, N_CHUNKS - s.c)
    a, b = clone(s), clone(s); m2 = copy.deepcopy(mpc); qf = qr = 0.0
    for _ in range(n):
        qf += a.step(m2.act(a))[0]; qr += b.step(act_rl(b.state()))[0]
    return (qf - qr) / n


def collect(sessions, every, rng):
    """States from sessions controlled by RL or the fallback (alternating), with branched regret labels."""
    X, Y = [], []
    for i, (thr, o) in enumerate(sessions):
        s = Session(thr, o); mpc = RobustMPC(); done = False; ph = rng.randint(every)
        while not done:
            x = s.state(); a_rl = act_rl(x); a_fb = mpc.act(s)
            if s.c % every == ph and s.c < N_CHUNKS - 1:
                # branch uses a copy of the fallback's predictor state *before* this decision's bookkeeping repeats
                m0 = copy.deepcopy(mpc).undo()
                X.append(features(x, a_rl, a_fb)); Y.append(branch_regret(s, m0))
            done = s.step(a_rl if i % 2 == 0 else a_fb)[4]
    return np.array(X), np.array(Y)


t0 = time.time(); rng = np.random.RandomState(1000 + PRIMARY)
tr = leg('train')
aug = [(tr[rng.randint(len(tr))] * np.exp(rng.uniform(-1.2, 1.4)), rng.randint(240)) for _ in range(30 if FAST else 260)]
Xtr, Ytr = collect(aug, 2, rng)
Xca, Yca = collect(SC['calib'], 3, rng)
print(f'labels: train {len(Ytr)} calib {len(Yca)}  mean regret train {Ytr.mean():.2f} calib {Yca.mean():.2f}  {time.time()-t0:.0f}s', flush=True)

# ----------------------------------------------------------------------------- quantile regret predictor
QS = np.array([0.1, 0.5, 0.9]); YCLIP = 6.0
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
pred_net = MLP([Xtr.shape[1], 64, 64, 3], seed=PRIMARY, out_scale=0.1)
Yc = np.clip(Ytr, -YCLIP, YCLIP); rr = np.random.RandomState(PRIMARY)
for ep in range(60 if FAST else 300):
    p = rr.permutation(len(Xtr))
    for i in range(0, len(Xtr), 128):
        b = p[i:i + 128]; o = pred_net.forward((Xtr[b] - mu) / sd, cache=True); e = Yc[b][:, None] - o
        g, _ = pred_net.backward(np.where(e > 0, -QS, 1 - QS) / len(b)); pred_net.adam(g, 1e-3 * (1 - 0.8 * ep / 300), clip=5)
predict = lambda f: np.sort(pred_net.forward(((np.atleast_2d(f) - mu) / sd)), axis=1)
pc = predict(Xca)
LO = np.sort(pc[:, 0] - Yca); HI = np.sort(Yca - pc[:, 2])       # conformal scores (CQR, one per side)
cq = lambda arr, a: arr[min(int(np.ceil((1 - a) * (len(arr) + 1))) - 1, len(arr) - 1)] if a > 0 else arr[-1]
pinball = float(np.mean(np.maximum(QS * (Yca[:, None] - pc), (QS - 1) * (Yca[:, None] - pc))))
print(f'predictor: calib pinball {pinball:.3f}  raw 80% coverage {np.mean((Yca>=pc[:,0])&(Yca<=pc[:,2])):.2f}  c_lo {cq(LO,ALPHA_SIDE):.2f} c_hi {cq(HI,ALPHA_SIDE):.2f}  {time.time()-t0:.0f}s', flush=True)


# ----------------------------------------------------------------------------- shadow replay
class Shadow(Session):
    """Replays a controller on the throughput actually observed (assumed independent of the chosen bitrate)."""

    def __init__(self): self.starts = []; self.rates = []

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


def run_guard(thr, start, variant, aci=None):
    """variant: 'replay' (tier 1 only), 'pred' (tier 2 + static conformal), 'full' (tiers 1-3)."""
    use_rep = variant in ('replay', 'full'); use_pred = variant in ('pred', 'full')
    s = Session(thr, start); mpc = RobustMPC(); sh = Shadow(); mpc_sh = None
    mode = 0; since = 0; back = 0; last_sync = -99; d_hist = []; y_hist = []; pend = []
    q, rb, modes = [], [], []; sw = hand = 0; done = False
    while not done:
        x = s.state(); a_rl = act_rl(x); a_fb = mpc.act(s); lb = ub = med = None
        if use_pred:
            p = predict(features(x, a_rl, a_fb))[0]; med = p[1]
            a_lo, a_hi = (aci.a_lo, aci.a_hi) if aci else (ALPHA_SIDE, ALPHA_SIDE)
            lb = p[0] - cq(LO, a_lo); ub = p[2] + cq(HI, a_hi)
        recent = d_hist[-min(H, since):] if since >= MIN_DWELL else []
        M = float(np.mean(recent)) if recent else 0.0        # measured advantage of the *other* controller
        switch = False
        if since >= MIN_DWELL:
            if mode == 0:
                switch = (use_pred and lb > 0) or (use_rep and M > BUDGET)
            else:
                back = back + 1 if (use_pred and med < 0) else 0
                switch = (use_pred and back >= BACK_RUN and not (use_rep and M < -BUDGET)) or (use_rep and M > BUDGET / 2)
        if switch: mode = 1 - mode; since = 0; back = 0; hand += 1
        if use_rep and (since == 0 or s.c - last_sync >= RESYNC):
            sh.sync(s); mpc_sh = copy.deepcopy(mpc).undo(); last_sync = s.c
        t_start = s.t
        if use_pred: pend.append((s.c, lb, ub, hand))
        r, rebuf, d, w, done = s.step(a_rl if mode == 0 else a_fb)
        q.append(r); rb.append(rebuf); sw += w; modes.append(mode); since += 1
        if use_rep:
            sh.observe(t_start, s.thr_h[-1])
            a_sh = mpc_sh.act(sh) if mode == 0 else act_rl(sh.state())
            dq = sh.step(a_sh)[0] - r; d_hist.append(dq); y_hist.append(dq if mode == 0 else -dq)   # y = fallback - learned
            if aci and pend and s.c - pend[0][0] >= H:
                c0, l0, u0, h0 = pend.pop(0)
                if h0 == hand: aci.update(l0, u0, float(np.mean(y_hist[-H:])))
        if use_pred and pend and s.c - pend[0][0] > H: pend.pop(0)
    return dict(q=np.array(q), rebuf=np.array(rb), switches=sw, handovers=hand, fb_frac=float(np.mean(modes)))


def run_plain(thr, start, kind):
    if kind == 'mpc': return run_classical(thr, start, 'mpc')
    s = Session(thr, start); q, rb = [], []; sw = 0; done = False
    while not done:
        r, rebuf, d, w, done = s.step(act_rl(s.state())); q.append(r); rb.append(rebuf); sw += w
    return dict(q=np.array(q), rebuf=np.array(rb), switches=sw)


def perf(runs, mpc_runs):
    sq = np.array([r['q'].mean() for r in runs]); mq = np.array([m['q'].mean() for m in mpc_runs]); rbt = sum(r['rebuf'].sum() for r in runs)
    d = dict(qoe_mean=float(sq.mean()), qoe_p5=float(np.percentile(sq, 5)), rebuf_ratio=float(rbt / (rbt + len(runs) * N_CHUNKS * CHUNK)),
             fail_rate=float((sq < mq - BUDGET).mean()), worst_gap=float((sq - mq).min()), switches=float(np.mean([r['switches'] for r in runs])))
    if 'fb_frac' in runs[0]:
        d['fallback_frac'] = float(np.mean([r['fb_frac'] for r in runs])); d['handovers'] = float(np.mean([r['handovers'] for r in runs]))
    return d


R = {'seed': PRIMARY, 'n_train_labels': int(len(Ytr)), 'n_calib_labels': int(len(Yca)), 'calib_pinball': pinball, 'perf': {}, 'coverage': {}, 'aci_final': {}}
for k in TESTS:
    rl = [run_plain(t, o, 'rl') for t, o in SC[k]]; mp = [run_plain(t, o, 'mpc') for t, o in SC[k]]
    orc = [r if r['q'].mean() >= m['q'].mean() else m for r, m in zip(rl, mp)]
    R['perf'][k] = {'rl_unguarded': perf(rl, mp), 'mpc_only': perf(mp, mp), 'oracle': perf(orc, mp)}
    for v in ['replay', 'pred', 'full']:
        aci = ACI() if v == 'full' else None       # adaptive state persists across the sessions of a scenario (a deployment stream)
        R['perf'][k]['rg_' + v] = perf([run_guard(t, o, v, aci) for t, o in SC[k]], mp)
        if aci: R['aci_final'][k] = [aci.a_lo, aci.a_hi]
    # static conformal coverage against true (branched) regret, on a subsample of states
    Xt, Yt = collect(SC[k][::2], 8, np.random.RandomState(5)); pt = predict(Xt)
    lb = pt[:, 0] - cq(LO, ALPHA_SIDE); ub = pt[:, 2] + cq(HI, ALPHA_SIDE)
    R['coverage'][k] = dict(n=int(len(Yt)), interval=float(np.mean((Yt >= lb) & (Yt <= ub))), lower=float(np.mean(Yt >= lb)), upper=float(np.mean(Yt <= ub)),
                            mean_true_regret=float(Yt.mean()), corr_median=float(np.corrcoef(pt[:, 1], np.clip(Yt, -YCLIP, YCLIP))[0, 1]))
    print(k, {m: round(d['qoe_mean'], 2) for m, d in R['perf'][k].items()}, 'cov', round(R['coverage'][k]['interval'], 2), f'{time.time()-t0:.0f}s', flush=True)
json.dump(R, open(f'{OUT}/rg_seed{PRIMARY}{"_fast" if FAST else ""}.json', 'w'), indent=1)
print('done', round(time.time() - t0), 's')
