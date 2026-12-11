"""Spot check without the vendored library: execute the frozen rg3.py's own definitions (lines 1-165, read from the frozen
file at run time), point its learned controller at the imitation weights, and rerun one scenario of the guarded-imitation run."""
import sys, json, numpy as np
OUT3, OUT4, s, k = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
src = '\n'.join(open('rg3.py').read().split('\n')[:165]); sys.argv = ['rg3.py', OUT3, str(s)]
ns = {'__name__': 'rg3_frozen'}; exec(compile(src, 'rg3.py', 'exec'), ns)
ns['net'] = ns['imit']
mine = np.array([ns['loop'](t, o, rule='replay')['q'] for t, o, _ in ns['SC'][k]])
ref = np.array([x['q'] for x in json.load(open(f'{OUT4}/rg4_task1_seed{s}.json'))['sessions'][k]['imit_rg_replay']])
json.dump(dict(scenario=k, seed=s, n=len(mine), mean_direct=float(mine.mean()), mean_vendored=float(ref.mean()), max_abs_diff=float(np.abs(mine - ref).max())), open(f'{OUT4}/spotcheck.json', 'w'))
print(open(f'{OUT4}/spotcheck.json').read())
