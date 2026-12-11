"""Pre-flight check 4: regenerate the h=8 regret predictor with identical seeds via the vendored verbatim block; save calibration-state logs."""
import sys, json, pickle, numpy as np, lib_v3 as L
OUT3, OUT4, s = sys.argv[1], sys.argv[2], int(sys.argv[3])
L.init(OUT3, s); ns = L.regen_predictor()
frozen = json.load(open(f'{OUT3}/rg3_seed{s}.json'))['predictor_gate']
pickle.dump(dict(gate=ns['gate'], frozen=frozen, n_labels=ns['R']['n_labels'], Xca=ns['Xca'], Yca=ns['Yca'], pc=ns['pc'], Xtr=ns['Xtr'], Ytr=ns['Ytr'],
                 mu=ns['mu'], sd=ns['sd'], W=ns['pn'].W, b=ns['pn'].b, half=ns['half']), open(f'{OUT4}/pred_seed{s}.pkl', 'wb'))
print(s, {k: (ns['gate'][k], frozen[k]) for k in frozen})
