"""Pre-flight integrity check for V4. Writes out4/V4_INTEGRITY.md. Modifies no frozen file."""
import json, glob, re, subprocess, shutil, os, pickle, hashlib, numpy as np
OUT3, OUT4, TMP = '../out3', '../out4', '/tmp/v3check'
md = open(f'{OUT3}/V3_RESULTS.md').read()
Rs = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT3}/rg3_seed?.json'))]
SCN = ['in_dist', 'mixed_4g5g', '5g_driving', '5g_static', 'satellite_synth', 'outage_synth', 'low_bw_synth']; REAL = SCN[:4]
q = lambda r, k, m, f='q': np.array([x[f] for x in r['sessions'][k][m]])
smean = lambda k, m: float(np.mean([q(r, k, m) for r in Rs], 0).mean())          # independent of the harness code
dmean = lambda k, a, b: float((np.mean([q(r, k, a) for r in Rs], 0) - np.mean([q(r, k, b) for r in Rs], 0)).mean())
f2 = lambda v: '%.2f' % v
secs = [s for s in md.split('\n## ')[1:]]
tables = lambda s: [[c.strip() for c in ln.strip().strip('|').split('|')] for ln in s.split('\n') if ln.startswith('|') and not ln.startswith('|---')]
lead = lambda c: re.sub(r'\[.*?\]', '', c).replace('*', '').strip()
rows_of = lambda i: tables(secs[i])
checks = []     # (section, row label, column, printed, recomputed)


def cmp(sec, label, col, printed, val): checks.append((sec, label, col, printed.strip(), val))


# A. controller vs RobustMPC
T = rows_of(0)[1:]
for row in T:
    k = row[0].replace('*', '')
    if k in ['select', 'calib'] + SCN: e = [f2(dmean(k, 'rl', 'mpc')), f2(dmean(k, 'rl_imit', 'mpc'))]
    else: e = [f2(np.mean([dmean(s, 'rl', 'mpc') for s in SCN])), f2(np.mean([dmean(s, 'rl_imit', 'mpc') for s in SCN]))]
    for j in (0, 1): cmp('controller vs RobustMPC', k, j + 1, lead(row[j + 1]), e[j])
# B. mean QoE
T = rows_of(1); M = T[0][1:-1]
orc = lambda k: float(np.mean([np.maximum(q(r, k, 'rl'), q(r, k, 'mpc')).mean() for r in Rs]))
for row in T[1:]:
    k = row[0].replace('*', '')
    e = [f2(smean(k, m)) for m in M] + [f2(orc(k))] if k in SCN else [f2(np.mean([smean(s, m) for s in SCN])) for m in M] + [f2(np.mean([orc(s) for s in SCN]))]
    for j, v in enumerate(e): cmp('mean QoE', k, j + 1, row[j + 1], v)
# C. paired differences (point estimates in columns 1, 3, 5)
T = rows_of(2)[1:]; pr = [(1, 'rg_replay', 'mpc'), (3, 'rg_replay', 'rl'), (5, 'ens_guard', 'rl')]
for row in T:
    k = row[0].replace('*', ''); scn = [k] if k in SCN else (REAL if 'real' in k else SCN)
    for c, a, b in pr: cmp('paired differences', k, c, lead(row[c]), f2(np.mean([dmean(s, a, b) for s in scn])))
# D. tail share
T = rows_of(3); M = ['rl'] + T[0][2:]
tail = lambda k, m: float(np.mean([(q(r, k, m) < q(r, k, 'mpc') - 0.5).mean() for r in Rs]))
for row in T[1:]:
    k = row[0].replace('*', '')
    for j, m in enumerate(M): cmp('tail share', k, j + 1, row[j + 1], f2(tail(k, m) if k in SCN else np.mean([tail(s, m) for s in SCN])))
# E. replay accuracy
T = rows_of(4)[1:]
for row in T:
    force = 0 if row[0] == 'learned' else 1; h = int(row[1])
    e = [r['bias'][f'{k}|{force}|{h}'] for r in Rs for k in SCN if f'{k}|{force}|{h}' in r['bias']]; w = np.array([x['n'] for x in e])
    sg = [(x['sign'], x['nbig']) for x in e if x['sign'] is not None]
    exp = ['%d per seed' % int(w.sum() / len(Rs)), f2(np.average([x['corr'] for x in e], weights=w)), '%+.2f' % np.average([x['bias'] for x in e], weights=w),
           f2(np.average([x['mae'] for x in e], weights=w)), f2(np.average([a for a, _ in sg], weights=[b for _, b in sg]))]
    for j, v in enumerate(exp): cmp('replay accuracy', f'{row[0]} h={h}', j + 2, row[j + 2], v)
# F. predictor gate and coverage
T = rows_of(5); g = lambda f: float(np.mean([r['predictor_gate'][f] for r in Rs]))
exp = ['%.3f' % g('pinball'), '%.3f' % g('pinball_const'), '%.1f%%' % (100 * g('improvement')), f2(g('corr')), '%d of %d' % (sum(r['predictor_gate']['passed'] for r in Rs), len(Rs))]
for row, v in zip(T[1:6], exp): cmp('predictor gate', row[0], 1, row[1], v)
for row in T[7:]:
    k = row[0]; c = lambda f: float(np.mean([r['coverage'][k][f] for r in Rs]))
    for j, v in enumerate([f2(c('interval')), f2(c('corr')), '%.3f vs %.3f' % (c('pinball'), c('pinball_const'))]): cmp('predictor coverage', k, j + 1, row[j + 1], v)
# G. ablations
T = rows_of(6); AV = T[0][1:]
for row in T[1:]:
    k = row[0].replace('*', '')
    for j, m in enumerate(AV): cmp('ablations', k, j + 1, row[j + 1], f2(smean(k, m) if k in ['select'] + REAL else np.mean([smean(s, m) for s in REAL])))
# H. session segments
for row in rows_of(7)[1:]:
    k, m = row[0], row[1]; sg = np.mean([np.array([x['seg'] for x in r['sessions'][k][m]]).mean(0) for r in Rs], 0)
    for j in range(3): cmp('session segments', f'{k} {m}', j + 2, row[j + 2], f2(sg[j]))
    if m == 'rg_replay':
        fs = np.concatenate([q(r, k, m, 'first') for r in Rs]); cmp('session segments', f'{k} {m}', 5, row[5], '%.1f' % fs[fs >= 0].mean()); cmp('session segments', f'{k} {m}', 6, row[6], '%.0f%%' % (100 * (fs < 0).mean()))
bad1 = [c for c in checks if c[3] != c[4]]

# ---- 2. rerun the unchanged aggregator into a temp directory and diff
shutil.rmtree(TMP, ignore_errors=True); os.makedirs(TMP)
for f in glob.glob(f'{OUT3}/rg3_seed?.json'): shutil.copy(f, TMP)
before = hashlib.sha256(open(f'{OUT3}/V3_RESULTS.md', 'rb').read()).hexdigest()
subprocess.run(['python3', 'rg3_aggregate.py', TMP], check=True, capture_output=True)
new = open(f'{TMP}/V3_RESULTS.md').read(); after = hashlib.sha256(open(f'{OUT3}/V3_RESULTS.md', 'rb').read()).hexdigest()
difflines = [(i + 1, a, b) for i, (a, b) in enumerate(zip(md.split('\n'), new.split('\n'))) if a != b]
same2 = new == md

# ---- 3. vendored library equivalence
import lib_v3 as L
L.init(OUT3, 0); R0 = Rs[0]; eq = {}
for m, fn in [('rl', lambda t, o: L.plain(t, o, 'rl')), ('mpc', lambda t, o: L.plain(t, o, 'mpc')), ('rl_imit', lambda t, o: L.plain(t, o, 'rl_imit')), ('rg_replay', lambda t, o: L.loop(t, o, rule='replay'))]:
    mine = np.array([fn(t, o)['q'] for t, o, _ in L.SC['in_dist']]); eq[m] = (float(mine.mean()), float(q(R0, 'in_dist', m).mean()), float(np.abs(mine - q(R0, 'in_dist', m)).max()))
L.load_results(OUT3); L.rng = np.random.RandomState(0)
cl = np.array(L.Rs[0]['clusters']['select']); s0 = L.f3(L.stat(L.sm('select', 'rl') - L.sm('select', 'mpc'), cl))
frozen_first = lead(rows_of(0)[1][1]) + ' ' + re.search(r'\[.*?\]', rows_of(0)[1][1]).group(0)
SEED = 20261114; L.rng = np.random.RandomState(SEED); p_new = L.f3(L.pooled('rg_replay', 'mpc', L.SCN))
frozen_pool = [r for r in rows_of(2) if 'all scenarios' in r[0]][0][1]
num = lambda s: np.array([float(x) for x in re.findall(r'-?\d+\.\d+', s)])
tol = float(np.abs(num(p_new) - num(frozen_pool)).max())

# ---- 4. predictor regenerability
P = [pickle.load(open(f'{OUT4}/pred_seed{s}.pkl', 'rb')) for s in range(5)]
pdiff = max(abs(p['gate'][k] - p['frozen'][k]) for p in P for k in ['pinball', 'pinball_const', 'corr', 'improvement']); ppass = all(p['gate']['passed'] == p['frozen']['passed'] for p in P)
gm = lambda f: float(np.mean([p['gate'][f] for p in P]))

sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]
ok1, ok2 = not bad1, same2 and before == after
ok3 = max(v[2] for v in eq.values()) == 0.0 and s0 == frozen_first and tol <= 0.011
ok4 = pdiff < 1e-12 and ppass
W = ['# V4_INTEGRITY: pre-flight integrity check\n', f'Overall: **{"PASS" if ok1 and ok2 and ok3 and ok4 else "FAIL"}**. No frozen file was modified (V3_RESULTS.md sha256 identical before and after: {before == after}).\n',
     '| Check | Result |\n|---|---|',
     f'| 1. Point estimates recomputed from `out3/rg3_seed*.json` with independent code | {"PASS" if ok1 else "FAIL"}: {len(checks) - len(bad1)} of {len(checks)} cells match to printed precision |',
     f'| 2. `rg3_aggregate.py` rerun unchanged to `{TMP}`, diffed against frozen `V3_RESULTS.md` | {"PASS: byte-identical, including every interval and Holm p-value" if ok2 else "FAIL: %d lines differ" % len(difflines)} |',
     f'| 3. Vendored `code/lib_v3.py` equivalence | {"PASS" if ok3 else "FAIL"} |',
     f'| 4. h=8 predictor regenerated with identical seeds | {"PASS" if ok4 else "FAIL"}: max abs. difference in gate statistics {pdiff:.1e} |\n',
     '## 1. Point estimates\n', '| Section of V3_RESULTS.md | cells checked | mismatches |\n|---|---|---|']
for s in dict.fromkeys(c[0] for c in checks): W.append(f'| {s} | {sum(c[0] == s for c in checks)} | {sum(c[0] == s for c in bad1)} |')
if bad1: W += ['\nMismatched cells:\n', '| section | row | column | printed | recomputed |\n|---|---|---|---|---|'] + [f'| {a} | {b} | {c} | {d} | {e} |' for a, b, c, d, e in bad1]
W.append('\nNot covered by check 1: confidence-interval bounds and Holm p-values (they depend on the bootstrap stream; covered by check 2).')
W += ['\n## 2. Interval reproduction\n', f'Command: `python3 code/rg3_aggregate.py {TMP}` on copies of the five frozen JSON files. Lines differing from the frozen file: {len(difflines)}.']
if difflines: W += ['\n| line | frozen | rerun |\n|---|---|---|'] + [f'| {i} | `{a}` | `{b}` |' for i, a, b in difflines[:40]]
W += ['\n## 3. Vendored library\n', '`code/lib_v3.py` is generated by `code/make_lib_v3.py`, which copies source lines byte-for-byte from the frozen scripts; each vendored function was asserted to be a substring of the frozen source.\n',
      '(a) QoE per chunk, scenario `in_dist`, seed 0, recomputed by running the vendored `plain()` and `loop()`:\n', '| method | vendored mean | frozen JSON mean | max abs. per-session difference |\n|---|---|---|---|']
W += [f'| {m} | {v[0]:.6f} | {v[1]:.6f} | {v[2]:.1e} |' for m, v in eq.items()]
W += [f'\n(b) Paired difference with interval. With the stream seeded as in V3 (`RandomState(0)`), the first interval V3 computes (from-scratch − RobustMPC on `select`) is `{s0}` from the vendored `stat()`; the frozen file prints `{frozen_first}`.',
      f'With a fresh explicit seed ({SEED}), vendored `pooled()` gives replay guard − RobustMPC over all scenarios = `{p_new}`; the frozen file prints `{frozen_pool}`. Largest difference {tol:.2f} (tolerance: second decimal).']
W += ['\n## 4. Predictor regenerability (horizon 8)\n', 'Command: `python3 code/v4_regen_pred.py out3 out4 <seed>` for seeds 0-4; executes rg3.py lines 168-193 verbatim.\n',
      '| seed | pinball (regenerated / frozen) | constant pinball | correlation | passed gate |\n|---|---|---|---|---|']
W += [f"| {i} | {p['gate']['pinball']:.6f} / {p['frozen']['pinball']:.6f} | {p['gate']['pinball_const']:.6f} / {p['frozen']['pinball_const']:.6f} | {p['gate']['corr']:.6f} / {p['frozen']['corr']:.6f} | {p['gate']['passed']} / {p['frozen']['passed']} |" for i, p in enumerate(P)]
W.append(f"\nMean over seeds: pinball {gm('pinball'):.3f} (V3: 0.144), correlation {gm('corr'):.2f} (V3: 0.25), improvement {100*gm('improvement'):.1f}% (V3: -11.5%). Calibration-state logs and predictor weights saved to `out4/pred_seed{{0-4}}.pkl` for Task 2a.")
W += ['\n## Frozen-file checksums (sha256, first 16 hex digits)\n', '| file | sha256 |\n|---|---|'] + [f'| {f} | {sha("../" + f)} |' for f in ['code/rg3.py', 'code/rg3_aggregate.py', 'code/common.py', 'code/prep.py', 'code/train3.py', 'out3/V3_RESULTS.md', 'out3/windows.pkl'] + [f'out3/rg3_seed{i}.json' for i in range(5)]]
W += ['\n## Caveats\n', '- Checks 3(a) and 4 are deterministic reruns on the same machine and numpy version (2.5.3); bit-exact equality is not guaranteed on other platforms.',
      '- Check 3(a) reran one scenario for one seed, as specified. The other scenarios and seeds are taken from the frozen JSON files, not rerun.',
      '- `REPO_MAP` exists as `REPO_MAP.md`, not `REPO_MAP.txt`.']
open(f'{OUT4}/V4_INTEGRITY.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))
