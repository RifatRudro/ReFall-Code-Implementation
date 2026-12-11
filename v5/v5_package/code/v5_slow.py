"""V5 analysis 6: V3 controllers and the frozen guard, unmodified, on ABRBench slow-link sets. PROXY, not live-network validation."""
import sys, json, glob, numpy as np, lib_v3 as L
OUT3, OUT5, s = sys.argv[1], sys.argv[2], int(sys.argv[3]); B = '../ext/abrbench/trace'
SETS = {'fcc16': f'{B}/ABRBench-3G/FCC-16/test/*', 'fcc18': f'{B}/ABRBench-3G/FCC-18/test/*', 'oboe': f'{B}/ABRBench-3G/Oboe/test/*', 'puffer21': f'{B}/ABRBench-3G/Puffer-21/test/*',
        'puffer22': f'{B}/ABRBench-3G/Puffer-22/test/*', 'hsr_ood': f'{B}/ABRBench-3G/HSR/*', 'norway3g': f'{B}/ABRBench-4G+/Norway3G/test/*'}


def load(path):
    a = np.loadtxt(path, ndmin=2); t = a[:, 0] - a[0, 0]; sec = np.floor(t).astype(int); n = sec.max() + 1
    tot = np.bincount(sec, a[:, 1], n); cnt = np.bincount(sec, minlength=n); thr = np.full(n, np.nan); thr[cnt > 0] = tot[cnt > 0] / cnt[cnt > 0]
    for i in range(1, n):
        if np.isnan(thr[i]): thr[i] = thr[i - 1]
    return np.clip(np.nan_to_num(thr), 0, None)


L.init(OUT3, s); scratch, imit = L.net, L.imit; R = {'seed': s, 'sessions': {}, 'clusters': {}, 'meta': {}}
for name, pat in SETS.items():
    files = sorted(glob.glob(pat))[:40]; sess = [w[:240] for w in (load(f) for f in files) if len(w) >= 60]
    al = np.concatenate(sess); R['meta'][name] = dict(traces=len(sess), mean_mbps=float(al.mean()), median_mbps=float(np.median(al)), zero_share=float((al < 0.1).mean()))
    R['clusters'][name] = list(range(len(sess))); o = {}; L.net = scratch
    o['rl'] = [L.plain(w, 0, 'rl') for w in sess]; o['mpc'] = [L.plain(w, 0, 'mpc') for w in sess]; o['rl_imit'] = [L.plain(w, 0, 'rl_imit') for w in sess]; o['rg_replay'] = [L.loop(w, 0, rule='replay') for w in sess]
    L.net = imit; o['imit_rg_replay'] = [L.loop(w, 0, rule='replay') for w in sess]; L.net = scratch; R['sessions'][name] = o
    print(name, R['meta'][name], {m: round(np.mean([x['q'] for x in v]), 2) for m, v in o.items()}, flush=True)
json.dump(R, open(f'{OUT5}/slow_seed{s}.json', 'w'))
