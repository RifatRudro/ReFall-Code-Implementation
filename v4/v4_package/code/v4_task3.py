"""V4 Task 3: external proxy. Runs the EXISTING controllers and the EXISTING replay guard, unmodified, on external traces.
No retraining, no threshold fitting. Trace files are parsed as plain text (two float columns) and never executed."""
import sys, json, glob, os, time, numpy as np, lib_v3 as L
OUT3, OUT4, s = sys.argv[1], sys.argv[2], int(sys.argv[3]); EXT = '../ext'; WIN = 240
SETS = {'abrbench4g_ood_ghent': f'{EXT}/abrbench/trace/ABRBench-4G+/Ghent/*', 'abrbench4g_ood_lab': f'{EXT}/abrbench/trace/ABRBench-4G+/Lab/*',
        'starlink_us': f'{EXT}/sse/data/starlink_holdout30/us/test/*.trace', 'starlink_osn': f'{EXT}/sse/data/starlink_holdout30/osn/test/*.trace',
        'starlink_vic': f'{EXT}/sse/data/starlink_holdout30/vic/test/*.trace'}


def load(path):
    """Two columns (time s, Mbit/s) -> 1-second grid: mean within each second, forward-fill empty seconds."""
    a = np.loadtxt(path, ndmin=2); t = a[:, 0] - a[0, 0]; sec = np.floor(t).astype(int); n = sec.max() + 1
    tot = np.bincount(sec, a[:, 1], n); cnt = np.bincount(sec, minlength=n); thr = np.full(n, np.nan); thr[cnt > 0] = tot[cnt > 0] / cnt[cnt > 0]
    for i in range(1, n):
        if np.isnan(thr[i]): thr[i] = thr[i - 1]
    return np.clip(thr, 0, None)


def windows(thr):
    """Consecutive non-overlapping 240-s windows; a remainder of at least 120 s is kept; a trace shorter than 240 s is used whole if at least 60 s."""
    if len(thr) < WIN: return [thr] if len(thr) >= 60 else []
    w = [thr[i:i + WIN] for i in range(0, len(thr) - WIN + 1, WIN)]; r = len(thr) % WIN
    return w + ([thr[-r:]] if r >= 120 else [])


L.init(OUT3, s); scratch, imit = L.net, L.imit; t0 = time.time()
R = {'seed': s, 'sessions': {}, 'clusters': {}, 'meta': {}}
for name, pat in SETS.items():
    files = sorted(glob.glob(pat)); sess = []; cl = []
    for ci, f in enumerate(files):
        for w in windows(load(f)): sess.append(w); cl.append(ci)
    allthr = np.concatenate(sess)
    R['meta'][name] = dict(traces=len(files), sessions=len(sess), mean_mbps=float(allthr.mean()), median_mbps=float(np.median(allthr)), zero_share=float((allthr < 0.1).mean()))
    R['clusters'][name] = cl; out = {}
    L.net = scratch
    out['rl'] = [L.plain(w, 0, 'rl') for w in sess]; out['mpc'] = [L.plain(w, 0, 'mpc') for w in sess]; out['rl_imit'] = [L.plain(w, 0, 'rl_imit') for w in sess]
    out['rg_replay'] = [L.loop(w, 0, rule='replay') for w in sess]
    L.net = imit; out['imit_rg_replay'] = [L.loop(w, 0, rule='replay') for w in sess]; L.net = scratch
    R['sessions'][name] = out
    print(name, R['meta'][name], {m: round(np.mean([x['q'] for x in v]), 2) for m, v in out.items()}, f'{time.time()-t0:.0f}s', flush=True)
json.dump(R, open(f'{OUT4}/ext_seed{s}.json', 'w')); print('done')
