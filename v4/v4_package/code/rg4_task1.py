"""V4 Task 1: replay guard on the imitation-initialised controller. Frozen protocol v3, guard parameters untouched.
Uses the vendored verbatim harness (lib_v3). The learned controller everywhere in the guard (controller in charge,
shadow replay, ground-truth branching) is the imitation-initialised network of the same seed."""
import sys, json, time, numpy as np, lib_v3 as L
OUT3, OUT4, s = sys.argv[1], sys.argv[2], int(sys.argv[3])
L.init(OUT3, s)
assert (L.H, L.BUDGET, L.ALPHA_SIDE, L.GAMMA, L.MIN_DWELL, L.BACK_RUN) == (8, 0.5, 0.10, 0.02, 4, 4)
L.net = L.imit                      # act_rl(), loop() and branch_regret() now use out3/policy_imit_seed{s}.pkl
t0 = time.time(); TESTS = L.TESTS; SC = L.SC
R = {'seed': s, 'sessions': {}, 'clusters': {k: [c for _, _, c in SC[k]] for k in TESTS}, 'bias': {}}
for k in TESTS:
    R['sessions'][k] = {'imit_rg_replay': [L.loop(t, o, rule='replay') for t, o, _ in SC[k]],
                        'rl_imit_recheck': [L.plain(t, o, 'rl_imit') for t, o, _ in SC[k]]}
    for force in (0, 1):            # replay accuracy against ground-truth branching, same subsample and clipping as rg3.py
        for h in (4, 8, 16, 32):
            b = []; [L.loop(t, o, force=force, hrep=h, bias=b) for t, o, _ in SC[k][::4]]; b = np.array(b)
            if len(b) < 5: continue
            tr_, me = np.clip(b[:, 0], -6.0, 6.0), np.clip(b[:, 1], -6.0, 6.0); big = np.abs(tr_) > L.BUDGET
            R['bias'][f'{k}|{force}|{h}'] = dict(n=int(len(b)), corr=float(np.corrcoef(tr_, me)[0, 1]), bias=float(np.mean(me - tr_)), mae=float(np.mean(np.abs(me - tr_))),
                                                 sign=float(np.mean(np.sign(tr_[big]) == np.sign(me[big]))) if big.any() else None, nbig=int(big.sum()))
    print(k, round(np.mean([x['q'] for x in R['sessions'][k]['imit_rg_replay']]), 3), f'{time.time()-t0:.0f}s', flush=True)
json.dump(R, open(f'{OUT4}/rg4_task1_seed{s}.json', 'w')); print('done', round(time.time() - t0), 's')
