"""Build 1-second throughput windows from the Irish 5G dataset (download traces)."""
import pandas as pd, glob, numpy as np, pickle, sys, os
root = sys.argv[1]; out = sys.argv[2]
W = 240  # window length (s)
wins = []
for mob in ['Static', 'Driving']:
    for f in sorted(glob.glob(f'{root}/Download/{mob}/*.csv')):
        x = pd.read_csv(f)
        t = pd.to_datetime(x['Timestamp'], format='%Y.%m.%d_%H.%M.%S')
        sec = (t - t.iloc[0]).dt.total_seconds().astype(int)
        thr = pd.to_numeric(x['DL_bitrate'], errors='coerce') / 1000.0  # kbit/s -> Mbit/s
        is5g = (x['NetworkMode'] == '5G').astype(float)
        df = pd.DataFrame({'sec': sec, 'thr': thr, 'g': is5g}).groupby('sec').mean()
        df = df.reindex(range(int(sec.max()) + 1)).ffill().fillna(0.0)
        thr = df['thr'].values; g = df['g'].values
        for s in range(0, len(thr) - W + 1, W):
            frac = g[s:s + W].mean()
            dom = 'legacy' if frac <= 0.2 else ('5g' if frac >= 0.8 else 'mixed')
            wins.append(dict(file=os.path.basename(f), mob=mob.lower(), start=s, frac5g=frac, dom=dom,
                             thr=thr[s:s + W].astype(np.float32)))
# file-level split of the legacy (LTE/3G) domain: no drive contributes windows to more than one split
SPLIT = {'train': ['2020.02.13_13.03.24', '2020.02.14_07.29.00', '2019.12.14_10.16.30', '2019.12.16_12.27.05', '2020.02.27_20.35.57'],
         'select': ['2019.12.16_07.22.43', '2019.12.16_11.49.59', '2020.02.27_17.30.15'],   # checkpoint/model selection only
         'calib': ['2020.02.14_09.38.22', '2020.01.16_07.26.43'],
         'test': ['2020.02.13_15.02.01', '2019.12.17_07.32.39', '2020.02.14_12.58.17']}
legacy = [w for w in wins if w['dom'] == 'legacy']
for w in legacy:
    w['split'] = [s for s, fs in SPLIT.items() if any(f in w['file'] for f in fs)][0]
for i, w in enumerate(wins): w['id'] = i
pickle.dump(wins, open(out, 'wb'))
df = pd.DataFrame([{k: v for k, v in w.items() if k != 'thr'} | {'mean': w['thr'].mean(), 'zero': (w['thr'] < 0.1).mean()} for w in wins])
print(df.groupby(['mob', 'dom']).agg(n=('mean', 'size'), files=('file', 'nunique'), mean=('mean', 'mean'), med=('mean', 'median'), zero=('zero', 'mean')))
print({s: [round(float(w['thr'].mean()), 1) for w in legacy if w['split'] == s] for s in ['train', 'select', 'calib', 'test']})
