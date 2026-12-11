"""V5 controllers. Same training split and augmentation as train3.py. Modes: sc (from-scratch with checkpoints), bc (imitation of
RobustMPC from few episodes), oracle (imitation of a look-ahead expert + PPO fine-tuning), aggr (from-scratch, weak rebuffer penalty)."""
import numpy as np, pickle, sys, time, copy
import common
from common import *
OUT3, OUT5, seed, MODE = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
wins = pickle.load(open(f'{OUT3}/windows.pkl', 'rb'))
train = [w['thr'] for w in wins if w.get('split') == 'train']; select = [w['thr'] for w in wins if w.get('split') == 'select']
rng = np.random.RandomState(seed + {'sc': 0, 'bc': 100, 'oracle': 200, 'aggr': 300}[MODE]); t0 = time.time()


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


_C = common._COMBOS


def oracle_act(s):
    """Look-ahead expert: exhaustive search over the next 5 chunks using the TRUE future throughput of this trace."""
    Hh = min(5, N_CHUNKS - s.c); combos = _C if Hh == 5 else np.unique(_C[:, :Hh], axis=0); n = len(combos)
    t = np.full(n, min(s.t, s.T - 2.0)); buf = np.full(n, s.buf); last = np.full(n, s.last); tot = np.zeros(n); cum = s.cum
    for k in range(Hh):
        a = combos[:, k]; i = np.minimum(t.astype(int), s.T - 1); base = cum[i] + (t - i) * (cum[i + 1] - cum[i]); target = base + SIZES[s.c + k, a] / PAYLOAD
        j = np.clip(np.searchsorted(cum, target, side='left'), 1, len(cum) - 1); lo, hi = cum[j - 1], cum[j]
        te = (j - 1) + np.where(hi > lo, (target - lo) / np.maximum(hi - lo, 1e-12), 1.0); d = np.maximum(te - t, 1e-3) + RTT
        rebuf = np.maximum(d - buf, 0); buf = np.maximum(buf - d, 0) + CHUNK; t = t + d + np.maximum(buf - BUF_CAP, 0); buf = np.minimum(buf, BUF_CAP); t = np.minimum(t, s.T - 2.0)
        tot += LOGQ[a] - REBUF_PEN * rebuf - np.abs(LOGQ[a] - LOGQ[last]); last = a
    return int(combos[np.argmax(tot), 0])


def bc(net, episodes, expert, epochs=80):
    S, Aa, G = [], [], []
    for e in range(episodes):
        thr, st = sample_trace(); s = Session(thr, st); mpc = RobustMPC(); done = False; rs = []
        while not done:
            x = s.state(); a = mpc.act(s) if expert == 'mpc' else oracle_act(s); r, _, _, _, done = s.step(a); S.append(x); Aa.append(a); rs.append(max(r, -12.0) / 4.0)
        g = 0.0; ret = []
        for r in reversed(rs): g = r + 0.99 * g; ret.append(g)
        G += ret[::-1]
    S = np.array(S); Aa = np.array(Aa); G = np.array(G)
    for ep in range(epochs):
        p = rng.permutation(len(S))
        for i in range(0, len(S), 256):
            b = p[i:i + 256]; out = net.forward(S[b], cache=True); pi = softmax(out[:, :A]); oh = np.zeros_like(pi); oh[np.arange(len(b)), Aa[b]] = 1
            g, _ = net.backward(np.concatenate([pi - oh, (0.5 * (out[:, A] - G[b]))[:, None]], 1) / len(b)); net.adam(g, 1e-3 * (1 - 0.8 * ep / epochs))
    return float((np.argmax(net.forward(S)[:, :A], 1) == Aa).mean())


def ppo(net, iters, lr0, ent0, ent1, rebuf_scale=1.0, on_iter=None):
    NENV, GAMMA, LAM, CLIP = 32, 0.99, 0.95, 0.2
    for it in range(iters):
        ent_c = ent0 * (1 - it / iters) + ent1; lr = lr0 * (1 - 0.7 * it / iters); S, Aa, R, V, LP = [], [], [], [], []
        for e in range(NENV):
            thr, st = sample_trace(); s = Session(thr, st); done = False; rs = []
            while not done:
                x = s.state(); p, v = policy(net, x); a = rng.choice(A, p=p[0]); q, rebuf, d, w, done = s.step(a)
                S.append(x); Aa.append(a); V.append(v[0]); LP.append(np.log(p[0, a] + 1e-12)); rs.append(max(q + (1 - rebuf_scale) * REBUF_PEN * rebuf, -12.0))
            R.append(rs)
        S = np.array(S); Aa = np.array(Aa); V = np.array(V).reshape(NENV, -1); LP = np.array(LP); R = np.array(R) / 4.0; adv = np.zeros_like(R); last = 0
        for t in reversed(range(R.shape[1])):
            nv = V[:, t + 1] if t + 1 < R.shape[1] else 0.0
            delta = R[:, t] + GAMMA * nv - V[:, t]; last = delta + GAMMA * LAM * last; adv[:, t] = last
        ret = (adv + V).ravel(); adv = adv.ravel(); adv = (adv - adv.mean()) / (adv.std() + 1e-8); n = len(S)
        for ep in range(4):
            perm = rng.permutation(n)
            for i in range(0, n, 512):
                b = perm[i:i + 512]; out = net.forward(S[b], cache=True); pi = softmax(out[:, :A]); v = out[:, A]
                lp = np.log(pi[np.arange(len(b)), Aa[b]] + 1e-12); ratio = np.exp(lp - LP[b]); active = ((ratio * adv[b]) <= (np.clip(ratio, 1 - CLIP, 1 + CLIP) * adv[b]) + 1e-12)
                oh = np.zeros_like(pi); oh[np.arange(len(b)), Aa[b]] = 1; Hh = -(pi * np.log(pi + 1e-12)).sum(1, keepdims=True)
                dlog = (-(adv[b] * ratio) * active)[:, None] * (oh - pi) + ent_c * pi * (np.log(pi + 1e-12) + Hh)
                g, _ = net.backward(np.concatenate([dlog, (v - ret[b])[:, None]], 1) / len(b)); net.adam(g, lr)
        if on_iter: on_iter(it + 1)


save = lambda n, name: n.save(f'{OUT5}/policy_{name}_seed{seed}.pkl')
net = MLP([S_DIM, 64, 64, A + 1], seed=seed)
if MODE == 'sc':
    ppo(net, 2000, 1e-3, 0.05, 0.003, on_iter=lambda it: save(net, f'sc{it}') if it in (250, 1000, 2000) else None)
elif MODE == 'bc':
    for n_ep in (10, 50):
        net = MLP([S_DIM, 64, 64, A + 1], seed=seed); acc = bc(net, n_ep, 'mpc'); save(net, f'bc{n_ep}'); print(f'bc{n_ep} agreement on training states {acc:.2f}', flush=True)
elif MODE == 'oracle':
    acc = bc(net, 500, 'oracle'); best = [copy.deepcopy(net), greedy_eval(net, select), 0]; print(f'oracle imitation: agreement {acc:.2f} select QoE {best[1]:.3f} {time.time()-t0:.0f}s', flush=True)

    def chk(it):
        if it % 100 == 0:
            c = greedy_eval(net, select); print(f'it {it} select QoE {c:.3f}', flush=True)
            if c > best[1]: best[0], best[1], best[2] = copy.deepcopy(net), c, it
    ppo(net, 400, 3e-4, 0.01, 0.002, on_iter=chk); save(best[0], 'oracle'); print(f'selected iteration {best[2]} select QoE {best[1]:.3f}', flush=True)
elif MODE == 'aggr':
    ppo(net, 800, 1e-3, 0.05, 0.003, rebuf_scale=0.2); save(net, 'aggr')
print(f'seed {seed} {MODE} done {time.time()-t0:.0f}s', flush=True)
