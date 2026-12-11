"""V5 evaluation of one controller type for one seed on the 7 frozen test scenarios: unguarded run with agreement against RobustMPC,
and the frozen replay guard (vendored loop). 'scratch' and 'imit' are the V3 controllers (unguarded agreement only; guard results exist)."""
import sys, json, time, numpy as np, lib_v3 as L
from common import MLP, BITRATES, A
OUT3, OUT5, s, ctrl = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
L.init(OUT3, s); net = {'scratch': L.net, 'imit': L.imit}.get(ctrl) or MLP.load(f'{OUT5}/policy_{ctrl}_seed{s}.pkl'); L.net = net; t0 = time.time()


def unguarded(thr, o):
    se = L.Session(thr, o); mpc = L.RobustMPC(); q = []; rb = 0.0; ag = 0; lev = 0; up = 0; done = False
    while not done:
        a = L.act_rl(se.state()); am = mpc.act(se); ag += a == am; up += a > am; lev += a
        r, rebuf, d, w, done = se.step(a); q.append(r); rb += rebuf
    n = len(q); return dict(q=float(np.mean(q)), rebuf=rb, agree=ag / n, above=up / n, lev=lev / n)


R = {'seed': s, 'ctrl': ctrl, 'sessions': {}}
for k in L.TESTS:
    R['sessions'][k] = {'u': [unguarded(t, o) for t, o, _ in L.SC[k]]}
    if ctrl not in ('scratch', 'imit'): R['sessions'][k]['g'] = [L.loop(t, o, rule='replay') for t, o, _ in L.SC[k]]
json.dump(R, open(f'{OUT5}/ev_{ctrl}_seed{s}.json', 'w')); print(ctrl, s, 'done', round(time.time() - t0), 's')
