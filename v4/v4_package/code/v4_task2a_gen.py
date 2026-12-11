"""V4 Task 2a data: per-state logs on the calibration sessions, horizon 8 only. No training.
For every calibration session, both control directions and both learned controllers, one call of the vendored loop()
with labels= and bias= yields, at each synchronisation chunk c in {0, 8, 16, 24, 32}:
  the predictor's input features, the true regret over [c, c+8) (ground-truth branching), and the replay estimate over [c, c+8).
The regenerated h=8 predictor (weights from out4/pred_seed{s}.pkl) is applied to the features."""
import sys, pickle, numpy as np, lib_v3 as L
from common import MLP, S_DIM
OUT3, OUT4, s = sys.argv[1], sys.argv[2], int(sys.argv[3])
L.init(OUT3, s); P = pickle.load(open(f'{OUT4}/pred_seed{s}.pkl', 'rb'))
pn = MLP([P['Xca'].shape[1], 64, 64, 3]); pn.W, pn.b = P['W'], P['b']
predict = lambda f: np.sort(pn.forward((np.atleast_2d(f) - P['mu']) / P['sd']), axis=1)
assert np.abs(predict(P['Xca']) - P['pc']).max() == 0.0          # regenerated predictor reproduces its saved calibration outputs


class Zero:                                                      # makes loop() log labels at even chunks, so they align with sync chunks
    def randint(self, n): return 0


rows = []; scratch = L.net
for ctrl in ('scratch', 'imit'):
    L.net = scratch if ctrl == 'scratch' else L.imit
    for i, (t, o, cid) in enumerate(L.SC['calib']):
        for force in (0, 1):
            lab, b = [], []; L.loop(t, o, force=force, labels=lab, bias=b, rng=Zero())
            assert len(lab) == 24 and len(b) == 5
            for j in range(5):
                c = 8 * j; f2, y = lab[c // 2]; truth, meas = b[j]; assert abs(y - truth) < 1e-9
                rows.append(dict(seed=s, ctrl=ctrl, force=force, cid=int(cid), sess=i, c=c, truth=float(truth), replay=float(meas), pred=predict(f2)[0].tolist(),
                                 buf=[float(lab[k][0][1] * 10.0) for k in range(max(0, c // 2 - 4), c // 2 + 1)], My=float(f2[S_DIM + 7]),
                                 prev=(float(b[j - 1][0]), float(b[j - 1][1])) if j else None, f2=np.asarray(f2, dtype=float)))
pickle.dump(rows, open(f'{OUT4}/task2a_states_seed{s}.pkl', 'wb')); print(s, len(rows))
