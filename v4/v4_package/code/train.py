"""Train the learned ABR controller with PPO on the legacy (LTE/3G) training windows."""
import numpy as np, pickle, sys, time
from common import *

OUT = sys.argv[1]; seed = int(sys.argv[2]); ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 400
wins = pickle.load(open(f'{OUT}/windows.pkl', 'rb'))
train = [w['thr'] for w in wins if w.get('split') == 'train']
rng = np.random.RandomState(seed)


def sample_trace():
    """Augmentation: random window, start offset, throughput scaling, and splicing two windows."""
    t = train[rng.randint(len(train))].copy()
    if rng.rand() < 0.3:
        u = train[rng.randint(len(train))]; k = rng.randint(60, 180); t = np.concatenate([t[:k], u[k:]])
    return t * np.exp(rng.uniform(-0.4, 0.4)), rng.randint(len(t))


net = MLP([S_DIM, 64, 64, A + 1], seed=seed)
NENV, GAMMA, LAM, CLIP = 32, 0.99, 0.95, 0.2
t0 = time.time(); log = []
for it in range(ITERS):
    ent_c = 0.05 * (1 - it / ITERS) + 0.003; lr = 1e-3 * (1 - 0.7 * it / ITERS)
    S, Aa, R, V, LP = [], [], [], [], []; epq = []
    for e in range(NENV):
        thr, st = sample_trace(); s = Session(thr, st); done = False; rs = []
        while not done:
            x = s.state(); p, v = policy(net, x); a = rng.choice(A, p=p[0])
            q, rebuf, d, w, done = s.step(a)
            S.append(x); Aa.append(a); V.append(v[0]); LP.append(np.log(p[0, a] + 1e-12))
            rs.append(max(q, -12.0))  # clip extreme stalls for training stability
        epq.append(np.mean(rs)); R.append(rs)
    S = np.array(S); Aa = np.array(Aa); V = np.array(V).reshape(NENV, -1); LP = np.array(LP); R = np.array(R) / 4.0
    adv = np.zeros_like(R); last = 0
    for t in reversed(range(R.shape[1])):
        nv = V[:, t + 1] if t + 1 < R.shape[1] else 0.0
        delta = R[:, t] + GAMMA * nv - V[:, t]; last = delta + GAMMA * LAM * last; adv[:, t] = last
    ret = (adv + V).ravel(); adv = adv.ravel(); adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = len(S)
    for ep in range(4):
        perm = rng.permutation(n)
        for i in range(0, n, 512):
            b = perm[i:i + 512]
            out = net.forward(S[b], cache=True); pi = softmax(out[:, :A]); v = out[:, A]
            lp = np.log(pi[np.arange(len(b)), Aa[b]] + 1e-12); ratio = np.exp(lp - LP[b])
            active = ((ratio * adv[b]) <= (np.clip(ratio, 1 - CLIP, 1 + CLIP) * adv[b]) + 1e-12)
            dlp = -(adv[b] * ratio) * active
            oh = np.zeros_like(pi); oh[np.arange(len(b)), Aa[b]] = 1
            H = -(pi * np.log(pi + 1e-12)).sum(1, keepdims=True)
            dlog = dlp[:, None] * (oh - pi) + ent_c * pi * (np.log(pi + 1e-12) + H)
            dout = np.concatenate([dlog, (1.0 * (v - ret[b]))[:, None]], 1) / len(b)
            g, _ = net.backward(dout); net.adam(g, lr)
    log.append(np.mean(epq))
    if it % 25 == 0 or it == ITERS - 1:
        print(f'seed {seed} it {it} mean QoE/chunk {np.mean(log[-25:]):.3f}  {time.time()-t0:.0f}s', flush=True)
net.save(f'{OUT}/policy_seed{seed}.pkl'); pickle.dump(log, open(f'{OUT}/trainlog_seed{seed}.pkl', 'wb'))
