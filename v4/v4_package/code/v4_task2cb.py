"""V4 Tasks 2c and 2b. Analysis only; calls the vendored v3 harness (bootdist, stat, pooled, holm, fr, sm, arr)."""
import json, hashlib, numpy as np, lib_v3 as L
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT3, OUT4 = '../out3', '../out4'; BSEED = 20261115
L.load_results(OUT3); SCN, REAL = L.SCN, L.REAL; NEW = 'imit_rg_replay'
for r, t in zip(L.Rs, [json.load(open(f'{OUT4}/rg4_task1_seed{s}.json')) for s in range(5)]):
    for k in SCN: r['sessions'][k][NEW] = t['sessions'][k][NEW]
ALL = L.Rs; L.rng = np.random.RandomState(BSEED); sm, f3, arr = L.sm, L.f3, L.arr
cl = lambda k: np.array(ALL[0]['clusters'][k]); ci = lambda d: (np.percentile(d, 2.5), np.percentile(d, 97.5))
ind = lambda k, m: np.mean([(arr(r, k, m) < arr(r, k, 'mpc') - 0.5).astype(float) for r in L.Rs], 0)


def avg_ci(fn, scn=SCN):       # scenario-averaged quantity; fn(k) returns a per-session vector (already seed-averaged)
    d = np.mean([L.bootdist(fn(k), cl(k)) for k in scn], 0); return (float(np.mean([fn(k).mean() for k in scn])),) + ci(d)


CT = [('from-scratch', 'rl', 'rg_replay'), ('imitation-initialised', 'rl_imit', NEW)]
row = {}
for name, u, g in CT:
    row[name] = dict(tail=avg_ci(lambda k: ind(k, u)), gap=avg_ci(lambda k: sm(k, u) - sm(k, 'mpc')), dmean=avg_ci(lambda k: sm(k, g) - sm(k, u)),
                     dtail=avg_ci(lambda k: ind(k, g) - ind(k, u)), fb=avg_ci(lambda k: sm(k, g, 'fb')), hand=avg_ci(lambda k: sm(k, g, 'hand')))
W = []; P = W.append
P('# V4_TASK2c: guard benefit versus controller quality\n')
P('Comment references: guard versus controller quality (brief C12; no single V3 comment, closest are V3 C1-C2).\n')
P(f'All intervals: 95%, vendored `bootdist()`, 4000 resamples over trace windows, average of the 7 test scenarios, bootstrap seed {BSEED}. No training and no new closed-loop runs.\n')
P('## 1. Controller-level table\n')
P('| Controller | unguarded tail share | unguarded mean gap to RobustMPC | guard effect on mean QoE | guard effect on tail share | RobustMPC in charge (share of chunks) | hand-overs per session |\n|---|---|---|---|---|---|---|')
for name, _, _ in CT:
    x = row[name]; P(f'| {name} | {f3(x["tail"])} | {f3(x["gap"])} | {f3(x["dmean"])} | {f3(x["dtail"])} | {f3(x["fb"])} | {f3(x["hand"])} |')
P('| RobustMPC (parity reference) | 0.00 by definition | 0.00 by definition | 0 by construction, not measured | 0 by construction, not measured | not applicable | not applicable |')
P('\nThe RobustMPC row is not a measurement. A guard that switches between RobustMPC and RobustMPC cannot change the outcome, so its effect is zero by construction. Only two points are measured.\n')
# ---- supplementary: per-seed controllers (10 points) and scenario cells (14 points)
P('## 1b. Supplementary resolution: the same quantities per trained controller (10 controllers = 2 families x 5 seeds)\n')
P('Each row is one trained network, averaged over the 7 test scenarios. Intervals: bootstrap over windows within that seed. These 10 points are not independent of the two rows above; they show the spread inside each family.\n')
P('| Controller | seed | unguarded tail share | unguarded gap to RobustMPC | guard effect on mean QoE | guard effect on tail share | RobustMPC in charge |\n|---|---|---|---|---|---|---|')
pts = []
for name, u, g in CT:
    for i, r in enumerate(ALL):
        L.Rs = [r]
        t = avg_ci(lambda k: ind(k, u)); gp = avg_ci(lambda k: sm(k, u) - sm(k, 'mpc')); dm = avg_ci(lambda k: sm(k, g) - sm(k, u)); dt = avg_ci(lambda k: ind(k, g) - ind(k, u)); fb = avg_ci(lambda k: sm(k, g, 'fb'))
        pts.append(dict(fam=name, seed=i, tail=t, gap=gp, dmean=dm, dtail=dt, fb=fb)); P(f'| {name} | {i} | {f3(t)} | {f3(gp)} | {f3(dm)} | {f3(dt)} | {f3(fb)} |')
L.Rs = ALL
P('\n## 1c. Supplementary resolution: scenario cells (14 cells = 2 families x 7 scenarios, seeds averaged)\n')
P('| Controller | scenario | unguarded tail share | guard effect on tail share | guard effect on mean QoE | RobustMPC in charge |\n|---|---|---|---|---|---|')
cells = []
for name, u, g in CT:
    for k in SCN:
        t = avg_ci(lambda s: ind(s, u), [k]); dt = avg_ci(lambda s: ind(s, g) - ind(s, u), [k]); dm = avg_ci(lambda s: sm(s, g) - sm(s, u), [k]); fb = avg_ci(lambda s: sm(s, g, 'fb'), [k])
        cells.append(dict(fam=name, k=k, tail=t, dtail=dt, dmean=dm, fb=fb)); P(f'| {name} | {k} | {f3(t)} | {f3(dt)} | {f3(dm)} | {f3(fb)} |')
sig = lambda x: x[2] < 0            # tail-share reduction with interval excluding 0
from scipy.stats import spearmanr
xs = np.array([p['tail'][0] for p in pts]); yt = np.array([p['dtail'][0] for p in pts]); ym = np.array([p['dmean'][0] for p in pts]); xf = np.array([p['fb'][0] for p in pts])
P('\n## 2. Shape\n')
a, b_ = row['from-scratch'], row['imitation-initialised']
P(f'- Measured: at unguarded tail share {a["tail"][0]:.2f} the guard changes tail share by {f3(a["dtail"])} and mean QoE by {f3(a["dmean"])}; at {b_["tail"][0]:.2f} it changes them by {f3(b_["dtail"])} and {f3(b_["dmean"])}.')
P('- The data are consistent with "guard benefit decreases as controller quality rises, reaching zero at parity". They are equally consistent with a step (no benefit below some tail share, benefit above it) or a smooth decline; two measured points cannot tell these apart.')
P(f'- Across the 10 trained controllers, Spearman correlation between unguarded tail share and the guard\'s tail-share effect is {spearmanr(xs, yt)[0]:.2f}, and with its mean-QoE effect {spearmanr(xs, ym)[0]:.2f}. No interval is given: the 10 points fall into two tight clusters (tail share {xs[5:].min():.2f}-{xs[5:].max():.2f} for imitation, {xs[:5].min():.2f}-{xs[:5].max():.2f} for from-scratch), so the correlation mostly restates the difference between families.')
ws = [p for p in pts if p['fam'] == 'from-scratch']
P(f'- Within the from-scratch family alone (5 seeds, tail share {min(p["tail"][0] for p in ws):.2f} to {max(p["tail"][0] for p in ws):.2f}), the guard\'s tail-share interval excludes 0 for {sum(sig(p["dtail"]) for p in ws)} of 5 seeds; within the imitation family, for {sum(sig(p["dtail"]) for p in pts if p["fam"] != "from-scratch")} of 5.')
P('- Not established: the shape between tail shares of roughly 0.08 and 0.17, where no trained controller falls; whether the relationship holds for other controller families; and whether the from-scratch result reflects controller quality in general or its specific failure (never selecting the top bitrates).')
P('\n## 3. Intervention rate as a covariate\n')
P(f'- RobustMPC is in charge for {f3(a["fb"])} of chunks on the from-scratch controller and {f3(b_["fb"])} on the imitation controller; hand-overs per session are {f3(a["hand"])} and {f3(b_["hand"])}.')
P(f'- Across the 10 trained controllers, Spearman correlation between unguarded tail share and intervention rate is {spearmanr(xs, xf)[0]:.2f} (same two-cluster caveat). Ranges: imitation {xf[5:].min():.2f}-{xf[5:].max():.2f}, from-scratch {xf[:5].min():.2f}-{xf[:5].max():.2f}.')
ok_cells = [c for c in cells if sig(c['dtail'])]; no_cells = [c for c in cells if not sig(c['dtail'])]
P(f'- Across the 14 scenario cells, the guard\'s tail-share reduction excludes 0 in {len(ok_cells)} cells (intervention rate {min(c["fb"][0] for c in ok_cells):.2f} to {max(c["fb"][0] for c in ok_cells):.2f}) and not in {len(no_cells)} (intervention rate {min(c["fb"][0] for c in no_cells):.2f} to {max(c["fb"][0] for c in no_cells):.2f}). The ranges {"do not overlap" if min(c["fb"][0] for c in ok_cells) > max(c["fb"][0] for c in no_cells) else "overlap"}.')
hi_no = max(no_cells, key=lambda c: c['fb'][0])
lo_ok = min(ok_cells, key=lambda c: c['fb'][0])
P(f'- Usability: the intervention rate separates the two controller families and the scenario cells, but narrowly: the highest rate without a detectable reduction is {hi_no["fb"][0]:.2f} (`{hi_no["fam"]} / {hi_no["k"]}`, tail-share effect {f3(hi_no["dtail"])}) and the lowest with one is {lo_ok["fb"][0]:.2f} (`{lo_ok["fam"]} / {lo_ok["k"]}`). It is not zero when the guard is useless (13% on imitation with no benefit). It is usable as a coarse screen, not as a guarantee. It is also only observable after the guard is deployed; unguarded tail share needs a RobustMPC shadow run instead.')
P('\n## 4. Candidate thresholds for the prescription (Task 4, section 6)\n')
x_lo = max(c['tail'][0] for c in no_cells if c['dtail'][2] >= 0); x_hi = min(c['tail'][0] for c in ok_cells)
ctl_lo = max(p['tail'][0] for p in pts if not sig(p['dtail'])); ctl_hi = min(p['tail'][0] for p in pts if sig(p['dtail']))
fb_lo = max(p['fb'][0] for p in pts if not sig(p['dtail'])); fb_hi = min(p['fb'][0] for p in pts if sig(p['dtail']))
P('| Threshold | Candidate | Label | Evidence |\n|---|---|---|---|')
P(f'| X: deploy the guard if unguarded tail share exceeds X | X between {ctl_lo:.2f} and {ctl_hi:.2f}; candidate X = {round((ctl_lo + ctl_hi) / 2, 2):.2f} | EMPIRICAL bracket, ASSERTED point | Controller level: every trained controller with tail share <= {ctl_lo:.2f} (5 imitation seeds) shows no tail-share reduction; every one with tail share >= {ctl_hi:.2f} (5 from-scratch seeds) shows a reduction whose interval excludes 0. No controller lies between, so any X in the bracket fits equally; the midpoint is a convention. |')
P(f'| X, scenario-cell cross-check | cells with a detectable reduction have unguarded tail share >= {x_hi:.2f}; cells without go up to {x_lo:.2f} | EMPIRICAL, does not give a clean cut | The cell ranges {"overlap" if x_lo >= x_hi else "do not overlap"}: per-scenario tail share alone does not determine whether the guard helps. |')
P(f'| Y: the controller needs the guard if RobustMPC is in charge for more than Y% of chunks | Y between {100*fb_lo:.0f}% and {100*fb_hi:.0f}%; candidate Y = {round(100 * (fb_lo + fb_hi) / 2):.0f}% | EMPIRICAL bracket, ASSERTED point | Controller level: intervention rate is at most {100*fb_lo:.0f}% for the 5 imitation seeds and at least {100*fb_hi:.0f}% for the 5 from-scratch seeds. Same gap, same caveat. |')
P('| Do not expect a mean-QoE gain over RobustMPC from guarding | no threshold | EMPIRICAL | Guarded from-scratch is -0.06 [-0.16, 0.02] against RobustMPC (V3); guarded imitation is +0.03 [-0.01, 0.07] with a guard contribution of -0.00 [-0.01, 0.01] (Task 1). |')
P('\nAll thresholds were derived on the 7 test scenarios. They have not been verified on data that played no part in deriving them, so at this point they are fitted, not validated. A held-out check needs scenarios or controllers not used here.')
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, key, yl in [(axs[0], 'dtail', "Guard's effect on tail share"), (axs[1], 'dmean', "Guard's effect on mean QoE per chunk")]:
    for fam, col in [('from-scratch', '#b5493b'), ('imitation-initialised', '#1f6f8b')]:
        pp = [p for p in pts if p['fam'] == fam]; x = [p['tail'][0] for p in pp]; y = np.array([p[key][0] for p in pp])
        ax.errorbar(x, y, yerr=[y - [p[key][1] for p in pp], [p[key][2] for p in pp] - y], fmt='o', color=col, capsize=3, ms=5, label=fam + ' (one point per seed)')
    ax.plot([0], [0], marker='D', color='#555', ls='none', label='RobustMPC (zero by construction)'); ax.axhline(0, color='k', lw=0.7)
    ax.set_xlabel('Unguarded tail share (sessions > 0.5 QoE/chunk below RobustMPC)'); ax.set_ylabel(yl); ax.spines[['top', 'right']].set_visible(False)
axs[0].legend(fontsize=7, frameon=False); axs[0].set_title('Guard effect versus controller quality (95% CI over windows)', loc='left', fontsize=10)
fig.tight_layout(); fig.savefig(f'{OUT4}/fig_task2c.png', dpi=160)
P(f'\nFigure: `out4/fig_task2c.png`. Command: `python3 code/v4_task2cb.py` (from `code/`).')
open(f'{OUT4}/V4_TASK2c.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))

# =============================================================================== Task 2b
BS2 = 20261116; L.rng = np.random.RandomState(BS2); W = []; P = W.append
AB = [('rg_replay_h4', 'horizon 4 (frozen: 8)'), ('rg_replay_h16', 'horizon 16'), ('rg_replay_b0.25', 'budget 0.25 (frozen: 0.5)'), ('rg_replay_b1.0', 'budget 1.0')]
P('# V4_TASK2b: is the ablation null informative?\n')
P('Comment references: ablation null (brief C15; V3 C10-C11).\n')
P(f'Data: frozen V3 results only. The ablations were run in V3 on the **from-scratch** controller, on the 4 real-trace scenarios. Intervals: vendored `bootdist()`, 4000 resamples over trace windows, bootstrap seed {BS2}.\n')
P('## 1. Difference from the frozen guard, mean QoE per chunk\n')
P('| Variant | in_dist | mixed_4g5g | 5g_driving | 5g_static | average of 4 real-trace scenarios |\n|---|---|---|---|---|---|')
res = {}
for m, nm in AB:
    per = [L.stat(sm(k, m) - sm(k, 'rg_replay'), cl(k)) for k in REAL]
    ds = np.mean([L.bootdist(sm(k, m) - sm(k, 'rg_replay'), cl(k)) for k in REAL], 0); pt = float(np.mean([(sm(k, m) - sm(k, 'rg_replay')).mean() for k in REAL]))
    seedd = np.array([np.mean([(arr(r, k, m) - arr(r, k, 'rg_replay')).mean() for k in REAL]) for r in ALL])
    res[m] = dict(pt=pt, lo=np.percentile(ds, 2.5), hi=np.percentile(ds, 97.5), se=float(ds.std(ddof=1)), seedd=seedd, per=per)
    P(f'| {nm} | ' + ' | '.join(f3(x) for x in per) + f' | {pt:.2f} [{res[m]["lo"]:.2f}, {res[m]["hi"]:.2f}] |')
ps = [x[3] for m, _ in AB for x in res[m]['per']]; hp = L.holm(ps); nsig_raw = sum(not (x[1] <= 0 <= x[2]) for m, _ in AB for x in res[m]['per']); nsig_holm = int((hp < 0.05).sum())
P(f'\nPer-scenario cells: {nsig_raw} of 16 intervals exclude 0 before correction; {nsig_holm} of 16 remain below 0.05 after Holm adjustment across the 16 cells (smallest adjusted p = {hp.min():.3f}). The uncorrected per-scenario effects have opposite signs in different scenarios and cancel in the average.')
P('\n## 2. Minimum detectable effect\n')
P('Two methods, because the design has two sources of variation.\n')
P('- **Window method (matches the V3 intervals).** Standard error = standard deviation of the bootstrap distribution of the 4-scenario average difference (seeds averaged, windows resampled). Minimum detectable effect at two-sided 5% significance and 80% power = (1.960 + 0.842) x standard error.')
P('- **Seed method (answers "at 5 seeds").** The 5 per-seed average differences are treated as the sample. Standard error = their standard deviation / sqrt(5). Minimum detectable effect = (t(0.975, 4 df) + t(0.80, 4 df)) x standard error = (2.776 + 0.941) x standard error. This treats the windows as fixed, so it measures seed-to-seed reproducibility only.\n')
P('| Variant | observed difference [95% CI] | MDE, window method | per-seed differences | mean over seeds, seed SE | MDE, seed method |\n|---|---|---|---|---|---|')
for m, nm in AB:
    x = res[m]; se_s = x['seedd'].std(ddof=1) / np.sqrt(5); x['mde_w'] = 2.802 * x['se']; x['mde_s'] = 3.717 * se_s
    P(f'| {nm} | {x["pt"]:.2f} [{x["lo"]:.2f}, {x["hi"]:.2f}] | {x["mde_w"]:.2f} | ' + ', '.join('%+.2f' % v for v in x['seedd']) + f' | {x["seedd"].mean():+.2f}, {se_s:.3f} | {x["mde_s"]:.2f} |')
ref = L.pooled('rg_replay', 'rl', REAL); refa = L.pooled('rg_replay', 'rl', SCN)
mw = max(res[m]['mde_w'] for m, _ in AB); mn = min(res[m]['mde_w'] for m, _ in AB); ms_ = max(res[m]['mde_s'] for m, _ in AB)
P('\n## 3. Conclusion\n')
allnull = all(res[m]['lo'] <= 0 <= res[m]['hi'] for m, _ in AB)
P(f'- {"All four averaged difference intervals include 0." if allnull else "Not all averaged difference intervals include 0."}')
P(f'- The window-method minimum detectable effect is {mn:.2f} to {mw:.2f} QoE per chunk, and the seed-method value is {min(res[m]["mde_s"] for m, _ in AB):.2f} to {ms_:.2f}. The statement the data support is: "no ablation changes mean QoE on real traces by more than about {mw:.2f}", not "the parameters have no effect".')
P(f'- Scale for comparison: the guard\'s entire benefit over the unguarded from-scratch controller on the same 4 scenarios is {f3(ref)} ({f3(refa)} over all 7). The minimum detectable effects are {100*mn/ref[0]:.0f}% to {100*mw/ref[0]:.0f}% of that benefit.')
P(f'- **Verdict: UNDERPOWERED for tuning sensitivity.** The design can detect an ablation effect only if it is roughly as large as the guard\'s whole real-trace benefit. It rules out large effects (above about {mw:.2f}); it cannot distinguish "insensitive" from "sensitive at a fraction of the guard\'s benefit". The V3 statement that ablations show insensitivity should be weakened accordingly.')
P('- The two methods give similar values, so neither seeds nor windows alone is the bottleneck at this effect size.')
P('- What would change the verdict: more independent windows per scenario and more seeds together; either alone shrinks only one of the two figures.')
P('\n## 4. Context on the guard being inert for the imitation controller\n')
P('The guard\'s own effect on the imitation controller is null (Task 1), so a guard that rarely intervenes on a strong controller would be expected to be insensitive to its parameters there. That reasoning does not apply to the ablations above: they were run on the from-scratch controller, where the guard is in charge of control for about a third of chunks and has a detectable effect. The null here therefore cannot be attributed to an idle guard, and it is also not evidence for the conditional-benefit account; that account rests on Task 1 and Task 2c. No ablation was run on the imitation controller.')
P(f'\nCommand: `python3 code/v4_task2cb.py` (from `code/`).')
open(f'{OUT4}/V4_TASK2b.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))
