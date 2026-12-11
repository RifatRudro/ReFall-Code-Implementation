"""Stronger learned controller: imitation warm start from RobustMPC, then PPO fine-tuning.
The variant (imitation only / fine-tuned) is selected on the calibration windows, never on test data."""
import numpy as np, pickle, sys, time, copy
from common import *
OUT = sys.argv[1]; seed = int(sys.argv[2]); KIND = sys.argv[3]   # 'scratch' (no imitation) or 'imit'
ITERS = 2500 if KIND == 'scratch' else 800
wins = pickle.load(open(f'{OUT}/windows.pkl', 'rb'))
train = [w['thr'] for w in wins if w.get('split') == 'train']; calib = [w['thr'] for w in wins if w.get('split') == 'select']   # selection set, disjoint from calibration and test
rng = np.random.RandomState(seed); t0 = time.time()


def sample_trace():
    t = train[rng.randint(len(train))].copy()
    if rng.rand() < 0.3:
        u = train[rng.randint(len(train))]; k = rng.randint(60, 180); t = np.concatenate([t[:k], u[k:]])
    return t * np.exp(rng.uniform(-0.4, 0.4)), rng.randint(len(t))


def greedy_eval(n, traces):
    out = []
    for t in traces:
        for o in range(0, 240, 30):
            s = Session(t, o); q = []; done = False
            while not done:
                r, _, _, _, done = s.step(int(np.argmax(n.forward(s.state()[None])[0, :A]))); q.append(r)
            out.append(np.mean(q))
    return float(np.mean(out))


# ---- stage 1: imitation of RobustMPC on augmented training traces
S, Aa, G = [], [], []
for e in range(500 if KIND == 'imit' else 0):
    thr, st = sample_trace(); s = Session(thr, st); mpc = RobustMPC(); done = False; rs = []; n0 = len(S)
    while not done:
        x = s.state(); a = mpc.act(s); r, _, _, _, done = s.step(a); S.append(x); Aa.append(a); rs.append(max(r, -12.0) / 4.0)
    g = 0.0; ret = []
    for r in reversed(rs): g = r + 0.99 * g; ret.append(g)
    G += ret[::-1]
S = np.array(S); Aa = np.array(Aa); G = np.array(G)
net = MLP([S_DIM, 64, 64, A + 1], seed=seed)
for ep in range(80 if KIND == 'imit' else 0):
    p = rng.permutation(len(S))
    for i in range(0, len(S), 256):
        b = p[i:i + 256]; out = net.forward(S[b], cache=True); pi = softmax(out[:, :A]); oh = np.zeros_like(pi); oh[np.arange(len(b)), Aa[b]] = 1
        g, _ = net.backward(np.concatenate([pi - oh, (0.5 * (out[:, A] - G[b]))[:, None]], 1) / len(b)); net.adam(g, 1e-3 * (1 - 0.8 * ep / 80))
acc = float((np.argmax(net.forward(S)[:, :A], 1) == Aa).mean()) if KIND == 'imit' else float('nan')
bc = copy.deepcopy(net); bc_cal = greedy_eval(bc, calib)
print(f'seed {seed} start: agreement {acc:.2f}  select QoE {bc_cal:.3f}  {time.time()-t0:.0f}s', flush=True)

# ---- stage 2: PPO fine-tuning
NENV, GAMMA, LAM, CLIP = 32, 0.99, 0.95, 0.2
best, best_cal = bc, bc_cal
for it in range(ITERS):
    if KIND == 'imit': ent_c = 0.01 * (1 - it / ITERS) + 0.002; lr = 3e-4 * (1 - 0.7 * it / ITERS)
    else: ent_c = 0.05 * (1 - it / ITERS) + 0.003; lr = 1e-3 * (1 - 0.7 * it / ITERS)
    S, Aa, R, V, LP = [], [], [], [], []
    for e in range(NENV):
        thr, st = sample_trace(); s = Session(thr, st); done = False; rs = []
        while not done:
            x = s.state(); p, v = policy(net, x); a = rng.choice(A, p=p[0]); q, rebuf, d, w, done = s.step(a)
            S.append(x); Aa.append(a); V.append(v[0]); LP.append(np.log(p[0, a] + 1e-12)); rs.append(max(q, -12.0))
        R.append(rs)
    S = np.array(S); Aa = np.array(Aa); V = np.array(V).reshape(NENV, -1); LP = np.array(LP); R = np.array(R) / 4.0
    adv = np.zeros_like(R); last = 0
    for t in reversed(range(R.shape[1])):
        nv = V[:, t + 1] if t + 1 < R.shape[1] else 0.0
        delta = R[:, t] + GAMMA * nv - V[:, t]; last = delta + GAMMA * LAM * last; adv[:, t] = last
    ret = (adv + V).ravel(); adv = adv.ravel(); adv = (adv - adv.mean()) / (adv.std() + 1e-8); n = len(S)
    for ep in range(4):
        perm = rng.permutation(n)
        for i in range(0, n, 512):
            b = perm[i:i + 512]; out = net.forward(S[b], cache=True); pi = softmax(out[:, :A]); v = out[:, A]
            lp = np.log(pi[np.arange(len(b)), Aa[b]] + 1e-12); ratio = np.exp(lp - LP[b])
            active = ((ratio * adv[b]) <= (np.clip(ratio, 1 - CLIP, 1 + CLIP) * adv[b]) + 1e-12)
            oh = np.zeros_like(pi); oh[np.arange(len(b)), Aa[b]] = 1; Hh = -(pi * np.log(pi + 1e-12)).sum(1, keepdims=True)
            dlog = (-(adv[b] * ratio) * active)[:, None] * (oh - pi) + ent_c * pi * (np.log(pi + 1e-12) + Hh)
            g, _ = net.backward(np.concatenate([dlog, (v - ret[b])[:, None]], 1) / len(b)); net.adam(g, lr)
    if (it + 1) % 100 == 0:     # checkpoint selection on calibration windows
        cal = greedy_eval(net, calib); print(f'seed {seed} it {it+1} select QoE {cal:.3f}  {time.time()-t0:.0f}s', flush=True)
        if cal > best_cal: best, best_cal = copy.deepcopy(net), cal
mpc_cal = float(np.mean([run_classical(t, o, 'mpc')['q'].mean() for t in calib for o in range(0, 240, 30)]))
print(f'seed {seed} selected select-set QoE {best_cal:.3f} (imitation only {bc_cal:.3f}, RobustMPC {mpc_cal:.3f})', flush=True)
best.save(f'{OUT}/policy_{KIND}_seed{seed}.pkl')
