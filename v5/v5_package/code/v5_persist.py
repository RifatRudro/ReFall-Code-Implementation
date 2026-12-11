"""V5 analysis 5: persistence of true regret across consecutive windows at horizons 4-32 (test scenarios, V3 controllers). No training."""
import sys, json, numpy as np, lib_v3 as L
OUT3, OUT5, s = sys.argv[1], sys.argv[2], int(sys.argv[3]); L.init(OUT3, s); scratch = L.net; out = []
for ctrl in ('scratch', 'imit'):
    L.net = scratch if ctrl == 'scratch' else L.imit
    for k in L.TESTS:
        for i, (t, o, cid) in enumerate(L.SC[k][::8]):
            for force in (0, 1):
                for h in (4, 8, 16):
                    b = []; L.loop(t, o, force=force, hrep=h, bias=b)
                    for j in range(len(b) - 1): out.append((ctrl, k, int(cid), force, h, float(b[j][0]), float(b[j + 1][0]), float(b[j][1])))
json.dump(out, open(f'{OUT5}/persist_seed{s}.json', 'w')); print(s, len(out))
