"""XGuard-ABR pilot: simulator, numpy MLP, PPO, classical ABR baselines, attributions.
Pure numpy (no deep-learning framework needed)."""
import numpy as np, itertools, pickle

# ----------------------------------------------------------------------------- video / QoE
BITRATES = np.array([0.5, 1.5, 4.0, 8.0, 16.0, 35.0])   # Mbit/s, six levels
A = len(BITRATES)
CHUNK = 4.0            # seconds per chunk
N_CHUNKS = 48
BUF_CAP = 60.0
RTT = 0.08
PAYLOAD = 0.95
HIST = 8
LOGQ = np.log(BITRATES / BITRATES[0])
REBUF_PEN = LOGQ[-1]
RAMP_T, RAMP_RHO = 0.4, 0.25   # Pensieve QoE_log convention: penalty = utility of top level
_rng = np.random.RandomState(7)
VBR = np.exp(_rng.normal(0, 0.15, N_CHUNKS))            # fixed per-chunk size variation
SIZES = np.outer(VBR, BITRATES) * CHUNK                  # Mbit, [chunk, level]
S_DIM = 2 + HIST + HIST + A + 1                          # 25
FEATS = (['last_quality', 'buffer'] + [f'thr_t-{HIST-1-i}' for i in range(HIST)] +
         [f'dl_t-{HIST-1-i}' for i in range(HIST)] + [f'next_size_{i}' for i in range(A)] + ['remaining'])
GROUPS = {'last_quality': [0], 'buffer': [1], 'throughput_hist': list(range(2, 10)),
          'delay_hist': list(range(10, 18)), 'next_sizes': list(range(18, 24)), 'remaining': [24]}


class Session:
    """One video session over a 1-second throughput trace (Mbit/s). Pensieve-style dynamics."""

    def __init__(self, thr, start=0, ramp=False):
        self.ramp = ramp; self.lin = 0.0
        thr = np.roll(np.asarray(thr, dtype=np.float64), -int(start))
        self.cum = np.concatenate([[0.0], np.cumsum(np.tile(thr, 12))])   # Mbit delivered by time t
        self.T = len(self.cum) - 1
        self.t = 0.0; self.buf = 0.0; self.c = 0; self.last = 1
        self.thr_h = np.zeros(HIST); self.dl_h = np.zeros(HIST)

    def _cum_at(self, t):
        i = int(t); f = t - i
        return self.cum[i] + f * (self.cum[i + 1] - self.cum[i])

    def download(self, size):
        t0 = min(self.t, self.T - 2.0)
        base = self._cum_at(t0); need = size / PAYLOAD
        if self.ramp:   # throughput depends on the download: first RAMP_T seconds deliver only RAMP_RHO of capacity
            avail = RAMP_RHO * (self._cum_at(min(t0 + RAMP_T, self.T - 1.0)) - base)
            target = base + need / RAMP_RHO if need <= avail else base + need + (1 - RAMP_RHO) / RAMP_RHO * avail
        else:
            target = base + need
        j = int(np.searchsorted(self.cum, target, side='left'))
        if j >= len(self.cum):
            return 120.0
        lo, hi = self.cum[j - 1], self.cum[j]
        t_end = (j - 1) + ((target - lo) / (hi - lo) if hi > lo else 1.0)
        return max(t_end - t0, 1e-3) + RTT

    def state(self):
        s = np.empty(S_DIM)
        s[0] = LOGQ[self.last] / LOGQ[-1]
        s[1] = self.buf / 10.0
        s[2:10] = self.thr_h / 10.0
        s[10:18] = self.dl_h / 10.0
        s[18:24] = SIZES[min(self.c, N_CHUNKS - 1)] / 100.0
        s[24] = (N_CHUNKS - self.c) / N_CHUNKS
        return s

    def step(self, a):
        size = SIZES[self.c, a]
        d = self.download(size)
        self.t += d
        rebuf = max(d - self.buf, 0.0)
        self.buf = max(self.buf - d, 0.0) + CHUNK
        if self.buf > BUF_CAP:
            self.t += self.buf - BUF_CAP; self.buf = BUF_CAP
        q = LOGQ[a] - REBUF_PEN * rebuf - abs(LOGQ[a] - LOGQ[self.last])
        self.thr_h = np.roll(self.thr_h, -1); self.thr_h[-1] = size / max(d - RTT, 1e-3)
        self.dl_h = np.roll(self.dl_h, -1); self.dl_h[-1] = d
        self.lin += BITRATES[a] - BITRATES[-1] * rebuf - abs(BITRATES[a] - BITRATES[self.last])
        switched = int(a != self.last)
        self.last = a; self.c += 1
        return q, rebuf, d, switched, self.c >= N_CHUNKS


# ----------------------------------------------------------------------------- numpy MLP
class MLP:
    def __init__(self, sizes, seed=0, out_scale=0.1):
        r = np.random.RandomState(seed)
        self.W = [r.randn(i, o) * np.sqrt(1.0 / i) for i, o in zip(sizes[:-1], sizes[1:])]
        self.W[-1] *= out_scale
        self.b = [np.zeros(o) for o in sizes[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]; self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.k = 0

    def forward(self, x, cache=False):
        hs = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.tanh(x)
            hs.append(x)
        if cache:
            self.hs = hs
        return x

    def backward(self, dout):
        """Returns (param grads, d/d input) for cached forward."""
        gW, gb = [], []
        d = dout
        for i in reversed(range(len(self.W))):
            if i < len(self.W) - 1:
                d = d * (1 - self.hs[i + 1] ** 2)
            gW.append(self.hs[i].T @ d); gb.append(d.sum(0))
            d = d @ self.W[i].T
        return gW[::-1] + gb[::-1], d

    def adam(self, grads, lr, clip=1.0):
        n = np.sqrt(sum((g ** 2).sum() for g in grads))
        if n > clip:
            grads = [g * clip / n for g in grads]
        self.k += 1
        ps = self.W + self.b
        for i, (p, g) in enumerate(zip(ps, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g; self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            p -= lr * (self.m[i] / (1 - 0.9 ** self.k)) / (np.sqrt(self.v[i] / (1 - 0.999 ** self.k)) + 1e-8)

    def save(self, path): pickle.dump((self.W, self.b), open(path, 'wb'))

    @staticmethod
    def load(path):
        W, b = pickle.load(open(path, 'rb'))
        m = MLP([W[0].shape[0]] + [w.shape[1] for w in W]); m.W, m.b = W, b
        return m


def softmax(l):
    l = l - l.max(-1, keepdims=True); e = np.exp(l); return e / e.sum(-1, keepdims=True)


def policy(net, s):
    out = net.forward(np.atleast_2d(s)); return softmax(out[:, :A]), out[:, A]


# ----------------------------------------------------------------------------- attributions
def grad_logit(net, x, a):
    """d logit_a / d x for a batch x [n, S_DIM], actions a [n]."""
    net.forward(x, cache=True)
    dout = np.zeros((len(x), A + 1)); dout[np.arange(len(x)), a] = 1.0
    return net.backward(dout)[1]


def integrated_gradients(net, x, a, base, steps=32):
    x = np.atleast_2d(x); a = np.atleast_1d(a)
    al = (np.arange(steps) + 0.5) / steps
    pts = base[None, None, :] + al[None, :, None] * (x[:, None, :] - base[None, None, :])
    g = grad_logit(net, pts.reshape(-1, x.shape[1]), np.repeat(a, steps)).reshape(len(x), steps, -1).mean(1)
    return g * (x - base[None, :])


def grad_x_input(net, x, a, base):
    x = np.atleast_2d(x)
    return grad_logit(net, x, np.atleast_1d(a)) * (x - base[None, :])


def occlusion(net, x, a, base):
    x = np.atleast_2d(x); a = np.atleast_1d(a); n = len(x)
    ref = net.forward(x)[np.arange(n), a]
    out = np.zeros_like(x)
    for j in range(x.shape[1]):
        xx = x.copy(); xx[:, j] = base[j]
        out[:, j] = ref - net.forward(xx)[np.arange(n), a]
    return out


def normalise(attr):
    return attr / (np.abs(attr).sum(-1, keepdims=True) + 1e-9)


# ----------------------------------------------------------------------------- classical ABR
def bba(sess, reservoir=5.0, cushion=20.0):
    b = sess.buf
    if b <= reservoir: return 0
    if b >= reservoir + cushion: return A - 1
    target = BITRATES[0] + (BITRATES[-1] - BITRATES[0]) * (b - reservoir) / cushion
    return int(np.searchsorted(BITRATES, target, side='right') - 1)


def bola(sess, gp=3.0, qmax=15.0):
    """BOLA-basic (Spiteri et al. 2016): maximise (V*(utility + gp) - buffer_in_chunks) / size."""
    Q = sess.buf / CHUNK; V = (qmax - 1) / (LOGQ[-1] + gp)
    score = (V * (LOGQ + gp) - Q) / BITRATES
    return int(np.argmax(score)) if score.max() > 0 else 0


_COMBOS = np.array(list(itertools.product(range(A), repeat=5)))


class RobustMPC:
    """RobustMPC (Yin et al. 2015): harmonic-mean throughput, discounted by recent max error, horizon 5."""

    def __init__(self): self.pred_hist = []; self.err = []

    def undo(self):
        """Roll back the bookkeeping of the most recent act() so a copy can re-decide from the same state."""
        if self.pred_hist:
            self.pred_hist.pop()
            if self.pred_hist and self.err: self.err.pop()
        return self

    def act(self, sess):
        h = sess.thr_h[sess.thr_h > 0][-5:]
        if len(h) == 0:
            return 1
        if self.pred_hist:
            self.err.append(abs(self.pred_hist[-1] - h[-1]) / max(h[-1], 1e-6))
        hm = len(h) / np.sum(1.0 / np.maximum(h, 1e-6))
        self.pred_hist.append(hm)
        pred = hm / (1 + (max(self.err[-5:]) if self.err else 0.0))
        H = min(5, N_CHUNKS - sess.c)
        combos = _COMBOS[:, :H] if H == 5 else np.unique(_COMBOS[:, :H], axis=0)
        buf = np.full(len(combos), sess.buf); last = np.full(len(combos), sess.last); tot = np.zeros(len(combos))
        for k in range(H):
            a = combos[:, k]
            d = SIZES[sess.c + k, a] / (pred * PAYLOAD) + RTT
            rebuf = np.maximum(d - buf, 0); buf = np.minimum(np.maximum(buf - d, 0) + CHUNK, BUF_CAP)
            tot += LOGQ[a] - REBUF_PEN * rebuf - np.abs(LOGQ[a] - LOGQ[last]); last = a
        return int(combos[np.argmax(tot), 0])


def run_classical(thr, start, kind, ramp=False):
    s = Session(thr, start, ramp); mpc = RobustMPC(); q = []; rb = []; sw = 0
    done = False
    while not done:
        a = bba(s) if kind == 'bba' else bola(s) if kind == 'bola' else mpc.act(s)
        r, rebuf, d, w, done = s.step(a); q.append(r); rb.append(rebuf); sw += w
    return dict(q=np.array(q), rebuf=np.array(rb), switches=sw, time=s.t, lin=s.lin / N_CHUNKS)
