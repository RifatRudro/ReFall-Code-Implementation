"""Frozen protocol v3. One script, one configuration, all seeds.
Independent (from-scratch) learned controller; selection / calibration / test sets disjoint by drive;
replay-based switching; redesigned regret predictor behind a pre-declared gate; ensemble-uncertainty guard;
replay accuracy in both control directions and several horizons; per-session outputs for bootstrap statistics."""
import numpy as np, pickle, sys, json, time, copy
import common
from common import *

OUT = sys.argv[1]; PRIMARY = int(sys.argv[2]); FAST = len(sys.argv) > 3
SEEDS = [0, 1, 2, 3, 4]
H, BUDGET, ALPHA_SIDE, GAMMA, MIN_DWELL, BACK_RUN = 8, 0.5, 0.10, 0.02, 4, 4
GATE_PINBALL, GATE_CORR = 0.10, 0.30      # predictor tier is used in closed loop only if it clears both on calibration data
BOLA_GP, BOLA_QMAX = 3.0, 15.0            # tuned on the selection set
wins = pickle.load(open(f'{OUT}/windows.pkl', 'rb'))
leg = lambda split: [w for w in wins if w.get('split') == split]
nets = {s: MLP.load(f'{OUT}/policy_scratch_seed{s}.pkl') for s in SEEDS}
net = nets[PRIMARY]; imit = MLP.load(f'{OUT}/policy_imit_seed{PRIMARY}.pkl')
act_rl = lambda x, n=None: int(np.argmax((n or net).forward(x[None])[0, :A]))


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
SC = {
    'select': [(w['thr'], o, w['id']) for w in leg('select') for o in offs(8)],
    'calib': [(w['thr'], o, w['id']) for w in leg('calib') for o in offs(8)],
    'in_dist': [(w['thr'], o, w['id']) for w in leg('test') for o in offs(8)],
    'mixed_4g5g': [(w['thr'], o, w['id']) for w in wins if w['dom'] == 'mixed' for o in offs(2)],
    '5g_driving': [(w['thr'], o, w['id']) for w in wins if w['dom'] == '5g' and w['mob'] == 'driving' for o in offs(2)],
    '5g_static': [(w['thr'], o, w['id']) for w in wins if w['dom'] == '5g' and w['mob'] == 'static' for o in offs(1)],
    'satellite_synth': [(satellite(w['thr'].copy(), rs), o, w['id']) for w in leg('test') for o in offs(8)],
    'outage_synth': [(outage(w['thr'].copy(), rs), o, w['id']) for w in leg('test') for o in offs(8)],
    'low_bw_synth': [(w['thr'] * 0.3, o, w['id']) for w in leg('test') for o in offs(8)],
}
TESTS = [k for k in SC if k not in ('select', 'calib')]; REAL = TESTS[:4]
if FAST: SC = {k: v[::9] for k, v in SC.items()}


def features(x, a_rl, a_fb):
    P = np.stack([softmax(nets[s].forward(x[None])[:, :A])[0] for s in SEEDS]); m = P.mean(0)
    dis = float((P * (np.log(P + 1e-9) - np.log(m + 1e-9))).sum(-1).mean())
    p = P[SEEDS.index(PRIMARY)]; ent = float(-(p * np.log(p + 1e-9)).sum())
    xu = x.copy(); xu[2:10] *= 2.0; xd = x.copy(); xd[2:10] *= 0.5
    return np.concatenate([x, [a_rl, a_fb, a_fb - a_rl, dis, ent, act_rl(xu) - a_rl, a_rl - act_rl(xd)]])


DIS = S_DIM + 3


def clone(s):
    c = copy.copy(s); c.thr_h = s.thr_h.copy(); c.dl_h = s.dl_h.copy(); return c


def branch_regret(s, mpc, n=H):
    """Ground truth: mean per-chunk QoE of the fallback minus the learned controller over the next n chunks, from this state."""
    n = min(n, N_CHUNKS - s.c); a, b = clone(s), clone(s); m2 = copy.deepcopy(mpc); qf = qr = 0.0
    for _ in range(n):
        qf += a.step(m2.act(a))[0]; qr += b.step(act_rl(b.state()))[0]
    return (qf - qr) / n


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


cq = lambda arr, a: arr[min(int(np.ceil((1 - a) * (len(arr) + 1))) - 1, len(arr) - 1)]
PRED = None; ENS = None


def loop(thr, start, rule=None, force=None, hrep=H, budget=BUDGET, bias=None, labels=None, aci=None, rng=None):
    """rule: None (forced controller) | 'replay' | 'full' | 'ens'.  force: 0 learned in charge, 1 fallback in charge."""
    shadow_on = rule in ('replay', 'full') or bias is not None or labels is not None
    s = Session(thr, start); mpc = RobustMPC(); sh = Shadow(); mpc_sh = None
    mode = force or 0; since = 0; back = 0; last_sync = -99; y_hist = []; gaps = []; rbs = []; pend = []; truth = None
    e = g = 0.0; cnt = 0; q, modes = [], []; rb = 0.0; hand = 0; first = -1; done = False; ph = rng.randint(2) if labels is not None else 0
    while not done:
        x = s.state(); a_rl = act_rl(x); a_fb = mpc.act(s)
        ry = y_hist[-min(hrep, since):] if since >= MIN_DWELL else []
        My = float(np.mean(ry)) if ry else 0.0; M = My if mode == 0 else -My       # M: measured advantage of the controller not in charge
        need_f = rule in ('full', 'ens') or labels is not None
        if need_f:
            f = features(x, a_rl, a_fb)
            f2 = np.concatenate([f, [My, min(since, H) / H, float(np.mean(gaps[-4:])) if gaps else 0.0, float(np.mean(rbs[-4:])) if rbs else 0.0, mode]])
        if labels is not None and s.c % 2 == ph and s.c < N_CHUNKS - 1:
            labels.append((f2, branch_regret(s, copy.deepcopy(mpc).undo())))
        switch = False; lb = ub = None
        if rule == 'ens':
            mu_, sd_, h_ = ENS; e = 0.3 * (f[DIS] - mu_) / sd_ + 0.7 * e
            if mode == 0:
                g = max(0.0, g + e - 0.5); switch = g > h_
            else:
                cnt = cnt + 1 if e < 0.5 else 0; switch = cnt >= 6
            if switch: g = 0.0; cnt = 0
        elif rule in ('replay', 'full'):
            if rule == 'full':
                predict, LO, HI = PRED; p = predict(f2)[0]
                lb = p[0] - cq(LO, aci.a_lo if aci else ALPHA_SIDE); ub = p[2] + cq(HI, aci.a_hi if aci else ALPHA_SIDE)
            if since >= MIN_DWELL:
                if mode == 0:
                    switch = M > budget or (rule == 'full' and lb > 0)
                else:
                    back = back + 1 if (rule == 'full' and p[1] < 0) else 0
                    switch = M > budget / 2 or (rule == 'full' and back >= BACK_RUN and not M < -budget)
        if switch:
            mode = 1 - mode; since = 0; back = 0; hand += 1
            if first < 0: first = s.c
        if shadow_on and (since == 0 or s.c - last_sync >= hrep):
            if bias is not None and truth is not None and s.c - last_sync == hrep: bias.append((truth, float(np.mean(y_hist[-hrep:]))))
            sh.sync(s); mpc_sh = copy.deepcopy(mpc).undo(); last_sync = s.c
            truth = branch_regret(s, copy.deepcopy(mpc).undo(), hrep) if (bias is not None and s.c <= N_CHUNKS - hrep) else None
        t_start = s.t
        if rule == 'full': pend.append((s.c, lb, ub, hand))
        r, rebuf, d, w, done = s.step(a_rl if mode == 0 else a_fb)
        q.append(r); rb += rebuf; modes.append(mode); since += 1; gaps.append(abs(a_fb - a_rl)); rbs.append(rebuf)
        if shadow_on:
            sh.observe(t_start, s.thr_h[-1])
            dq = sh.step(mpc_sh.act(sh) if mode == 0 else act_rl(sh.state()))[0] - r; y_hist.append(dq if mode == 0 else -dq)
            if rule == 'full' and aci and pend and s.c - pend[0][0] >= H:
                c0, l0, u0, h0 = pend.pop(0)
                if h0 == hand: aci.update(l0, u0, float(np.mean(y_hist[-H:])))
        if rule == 'full' and pend and s.c - pend[0][0] > H: pend.pop(0)
    q = np.array(q)
    return dict(q=float(q.mean()), lin=s.lin / N_CHUNKS, rebuf=rb, fb=float(np.mean(modes)), hand=hand, first=first,
                seg=[float(q[:8].mean()), float(q[8:24].mean()), float(q[24:].mean())])


def plain(thr, start, kind):
    s = Session(thr, start); mpc = RobustMPC(); q = []; rb = 0.0; done = False
    while not done:
        a = (act_rl(s.state()) if kind == 'rl' else act_rl(s.state(), imit) if kind == 'rl_imit' else mpc.act(s) if kind == 'mpc'
             else bola(s, BOLA_GP, BOLA_QMAX) if kind == 'bola' else bba(s))
        r, rebuf, d, w, done = s.step(a); q.append(r); rb += rebuf
    q = np.array(q)
    return dict(q=float(q.mean()), lin=s.lin / N_CHUNKS, rebuf=rb, seg=[float(q[:8].mean()), float(q[8:24].mean()), float(q[24:].mean())])


t0 = time.time(); rng = np.random.RandomState(1000 + PRIMARY)
R = {'seed': PRIMARY, 'sessions': {}, 'clusters': {k: [c for _, _, c in SC[k]] for k in SC}, 'bias': {}, 'coverage': {}}

# ---- regret predictor v2 (replay regret and short history as inputs), labels from branched rollouts with the shadow running
tr = [w['thr'] for w in leg('train')]
aug = [(tr[rng.randint(len(tr))] * np.exp(rng.uniform(-1.2, 1.4)), rng.randint(240)) for _ in range(24 if FAST else 220)]
lab = []; [loop(t, o, force=i % 2, labels=lab, rng=rng) for i, (t, o) in enumerate(aug)]
Xtr = np.array([a for a, _ in lab]); Ytr = np.array([b for _, b in lab])
lab = []; [loop(t, o, force=i % 2, labels=lab, rng=rng) for i, (t, o, _) in enumerate(SC['calib'])]
Xca = np.array([a for a, _ in lab]); Yca = np.array([b for _, b in lab])
QS = np.array([0.1, 0.5, 0.9]); YCLIP = 6.0; mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
pn = MLP([Xtr.shape[1], 64, 64, 3], seed=PRIMARY, out_scale=0.1); Yc = np.clip(Ytr, -YCLIP, YCLIP); rr = np.random.RandomState(PRIMARY); E = 60 if FAST else 300
for ep in range(E):
    p = rr.permutation(len(Xtr))
    for i in range(0, len(Xtr), 128):
        b = p[i:i + 128]; o = pn.forward((Xtr[b] - mu) / sd, cache=True); e_ = Yc[b][:, None] - o
        g_, _ = pn.backward(np.where(e_ > 0, -QS, 1 - QS) / len(b)); pn.adam(g_, 1e-3 * (1 - 0.8 * ep / E), clip=5)
predict = lambda f: np.sort(pn.forward((np.atleast_2d(f) - mu) / sd), axis=1)
# split calibration states: first half checks the gate, second half supplies conformal scores
half = len(Yca) // 2; pc = predict(Xca); Ycc = np.clip(Yca, -YCLIP, YCLIP)
pin = lambda p_, y: float(np.mean(np.maximum(QS * (y[:, None] - p_), (QS - 1) * (y[:, None] - p_))))
const = np.tile(np.quantile(Yc, QS), (half, 1))
gate = dict(pinball=pin(pc[:half], Ycc[:half]), pinball_const=pin(const, Ycc[:half]), corr=float(np.corrcoef(pc[:half, 1], Ycc[:half])[0, 1]))
gate['improvement'] = 1 - gate['pinball'] / gate['pinball_const']; gate['passed'] = bool(gate['improvement'] >= GATE_PINBALL and gate['corr'] >= GATE_CORR)
PRED = (predict, np.sort(pc[half:, 0] - Yca[half:]), np.sort(Yca[half:] - pc[half:, 2]))
R['predictor_gate'] = gate; R['n_labels'] = [int(len(Ytr)), int(len(Yca))]
print('predictor gate', {k: round(v, 3) if isinstance(v, float) else v for k, v in gate.items()}, f'{time.time()-t0:.0f}s', flush=True)

# ---- ensemble-uncertainty guard calibration (disagreement, EWMA + CUSUM, conformal threshold at 5% per session)
dz = []
for t, o, _ in SC['calib']:
    s = Session(t, o); mpc = RobustMPC(); done = False; dd = []
    while not done:
        x = s.state(); a = act_rl(x); dd.append(features(x, a, mpc.act(s))[DIS]); done = s.step(a)[4]
    dz.append(np.array(dd))
mu_e = float(np.concatenate(dz).mean()); sd_e = float(np.concatenate(dz).std() + 1e-9); mx = []
for dd in dz:
    e_ = g_ = 0.0; m_ = 0.0
    for v in dd: e_ = 0.3 * (v - mu_e) / sd_e + 0.7 * e_; g_ = max(0.0, g_ + e_ - 0.5); m_ = max(m_, g_)
    mx.append(m_)
ENS = (mu_e, sd_e, cq(np.sort(mx), 0.05))

VAR = {'rg_replay': dict(rule='replay'), 'ens_guard': dict(rule='ens')}
if gate['passed']: VAR['rg_full'] = dict(rule='full', aci=True)
ABLV = {'rg_replay_h4': dict(rule='replay', hrep=4), 'rg_replay_h16': dict(rule='replay', hrep=16),
        'rg_replay_b0.25': dict(rule='replay', budget=0.25), 'rg_replay_b1.0': dict(rule='replay', budget=1.0)}
for k in SC:
    R['sessions'][k] = {m: [plain(t, o, m) for t, o, _ in SC[k]] for m in ['rl', 'rl_imit', 'mpc', 'bola', 'bba']}
    for v, kw in {**VAR, **(ABLV if k in REAL + ['select'] else {})}.items():
        kw = dict(kw); aci = ACI() if kw.pop('aci', False) else None
        R['sessions'][k][v] = [loop(t, o, aci=aci, **kw) for t, o, _ in SC[k]]
    if k in TESTS:
        lab = []; [loop(t, o, force=i % 2, labels=lab, rng=np.random.RandomState(5)) for i, (t, o, _) in enumerate(SC[k][::3])]
        Xt = np.array([a for a, _ in lab]); Yt = np.array([b for _, b in lab]); pt = predict(Xt); Ytc = np.clip(Yt, -YCLIP, YCLIP)
        lb = pt[:, 0] - cq(PRED[1], ALPHA_SIDE); ub = pt[:, 2] + cq(PRED[2], ALPHA_SIDE)
        R['coverage'][k] = dict(n=int(len(Yt)), interval=float(np.mean((Yt >= lb) & (Yt <= ub))), corr=float(np.corrcoef(pt[:, 1], Ytc)[0, 1]),
                                pinball=pin(pt, Ytc), pinball_const=pin(np.tile(np.quantile(Yc, QS), (len(Yt), 1)), Ytc))
        for force in (0, 1):
            for h in (4, 8, 16, 32):
                b = []; [loop(t, o, force=force, hrep=h, bias=b) for t, o, _ in SC[k][::4]]; b = np.array(b)
                if len(b) < 5: continue
                tr_, me = np.clip(b[:, 0], -YCLIP, YCLIP), np.clip(b[:, 1], -YCLIP, YCLIP); big = np.abs(tr_) > BUDGET
                R['bias'][f'{k}|{force}|{h}'] = dict(n=int(len(b)), corr=float(np.corrcoef(tr_, me)[0, 1]), bias=float(np.mean(me - tr_)), mae=float(np.mean(np.abs(me - tr_))),
                                                     sign=float(np.mean(np.sign(tr_[big]) == np.sign(me[big]))) if big.any() else None, nbig=int(big.sum()))
    print(k, {m: round(np.mean([x['q'] for x in v]), 2) for m, v in R['sessions'][k].items()}, f'{time.time()-t0:.0f}s', flush=True)
json.dump(R, open(f'{OUT}/rg3_seed{PRIMARY}{"_fast" if FAST else ""}.json', 'w'))
print('done', round(time.time() - t0), 's')
