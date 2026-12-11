"""V4 Task 2d: held-out validation of the conditional-benefit prescription. Analysis only (out3/, out4/ Task 1 JSON); no runs."""
import json, hashlib, numpy as np, lib_v3 as L
OUT3, OUT4 = '../out3', '../out4'; BSEED = 20261118
L.load_results(OUT3); SCN = L.SCN; NEW = 'imit_rg_replay'
for r, t in zip(L.Rs, [json.load(open(f'{OUT4}/rg4_task1_seed{s}.json')) for s in range(5)]):
    for k in SCN: r['sessions'][k][NEW] = t['sessions'][k][NEW]
ALL = L.Rs; L.rng = np.random.RandomState(BSEED); sm, arr = L.sm, L.arr
cl = lambda k: np.array(ALL[0]['clusters'][k]); f3 = lambda t: '%.2f [%.2f, %.2f]' % t
ind = lambda k, m: np.mean([(arr(r, k, m) < arr(r, k, 'mpc') - 0.5).astype(float) for r in L.Rs], 0)
FAM = [('from-scratch', 'rl', 'rg_replay'), ('imitation', 'rl_imit', NEW)]


def q(fn, scn):
    d = np.mean([L.bootdist(fn(k), cl(k)) for k in scn], 0); return float(np.mean([fn(k).mean() for k in scn])), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def net_stats(scn, seeds=range(5)):
    """Per trained network (family x seed), averaged over the scenarios in scn: unguarded tail share, guard effect on tail share with CI, intervention rate."""
    out = []
    for fam, u, g in FAM:
        for s in seeds:
            L.Rs = [ALL[s]]
            out.append(dict(fam=fam, seed=s, tail=q(lambda k: ind(k, u), scn)[0], dt=q(lambda k: ind(k, g) - ind(k, u), scn), fb=q(lambda k: sm(k, g, 'fb'), scn)[0]))
    L.Rs = ALL; return out


helps = lambda x: x['dt'][2] < 0          # observed: the guard's tail-share reduction has a 95% CI excluding 0


def fit(nets, key):
    pos = [n[key] for n in nets if helps(n)]; neg = [n[key] for n in nets if not helps(n)]
    lo = max(neg) if neg else None; hi = min(pos) if pos else None
    return lo, hi, (lo is not None and hi is not None and lo < hi)


def predict(v, lo, hi, sep):
    if not sep: return 'no bracket'
    return 'Y' if v > hi else 'N' if v < lo else 'uncertain'


W = []; P = W.append
P('# V4_TASK2d: held-out validation of the conditional-benefit prescription\n')
P('Comment references: guard versus controller quality (brief C12; closest V3 C1-C2).\n')
P(f'Analysis of existing files only (`out3/rg3_seed*.json`, `out4/rg4_task1_seed*.json`). No training, no closed-loop runs. Intervals: vendored `bootdist()`, 4000 resamples over trace windows, seed {BSEED}.\n')
P('Definitions used throughout:\n- **Guard helps (observed)**: the 95% interval of the guard\'s effect on tail share lies entirely below 0.\n- **Bracket**: lower endpoint = largest value among controllers where the guard does not help; upper endpoint = smallest value among controllers where it helps. A bracket exists only if lower < upper.\n- **Prediction**: Y above the upper endpoint, N below the lower endpoint, "uncertain" inside the bracket.\n')
full = net_stats(SCN)
res = {}
for key, title, unit in [('tail', '2d-1. Leave-one-seed-out, threshold X on unguarded tail share', ''), ('fb', '2d-3. Leave-one-seed-out, threshold Y on intervention rate (share of chunks with RobustMPC in charge)', '')]:
    P(f'## {title}\n')
    P('| Fold (held-out seed) | fitted bracket (8 networks) | held-out family | held-out value | guard effect on tail share | observed helps | predicted | correct |\n|---|---|---|---|---|---|---|---|')
    tally = dict(correct=0, wrong=0, uncertain=0); widths = []
    for s in range(5):
        tr = [n for n in full if n['seed'] != s]; lo, hi, sep = fit(tr, key); widths.append((lo, hi))
        for n in [n for n in full if n['seed'] == s]:
            pr = predict(n[key], lo, hi, sep); ob = 'Y' if helps(n) else 'N'
            c = 'uncertain' if pr == 'uncertain' else ('Y' if pr == ob else 'N'); tally['uncertain' if pr == 'uncertain' else ('correct' if pr == ob else 'wrong')] += 1
            P(f'| {s} | [{lo:.2f}, {hi:.2f}] | {n["fam"]} | {n[key]:.2f} | {f3(n["dt"])} | {ob} | {pr} | {c} |')
    res[key] = tally; res[key + '_br'] = widths
    P(f'\nResult: {tally["correct"]} of 10 held-out controllers predicted correctly, {tally["uncertain"]} uncertain (inside the fitted bracket), {tally["wrong"]} wrong. Fitted brackets range from [{min(w[0] for w in widths):.2f}, {min(w[1] for w in widths):.2f}] to [{max(w[0] for w in widths):.2f}, {max(w[1] for w in widths):.2f}]. The bracket on all 10 networks is [{fit(full, key)[0]:.2f}, {fit(full, key)[1]:.2f}].\n')
    if key == 'tail':
        P('What this validation does and does not test:\n- It tests whether the bracket is stable when one seed is removed, and whether a new seed of an **already-seen family** is classified correctly.\n- It does not test a new controller family. Every fold trains on 4 from-scratch and 4 imitation networks and tests on one of each, and the two families sit in separate clusters, so the task is easy by construction.\n- The held-out controllers are evaluated on the same test windows as the fitting controllers. They are held out by seed, not by data.\n- Leave-one-family-out, the harder test, cannot be run: with one family removed the remaining networks are all of one class and no bracket exists.\n')
        # ---- 2d-2
        P('## 2d-2. Leave-one-scenario-out (scenario level)\n')
        P('For each held-out scenario the bracket is refitted on the 10 networks using only the other 6 scenarios. The held-out scenario\'s family-level tail share (seeds averaged) is then compared with that bracket.\n')
        P('| Held-out scenario | bracket from other 6 scenarios | family | held-out tail share | guard effect on tail share in that scenario | observed helps | predicted | correct |\n|---|---|---|---|---|---|---|---|')
        t2 = dict(correct=0, wrong=0, uncertain=0, nobr=0); wrong = []
        for k in SCN:
            lo, hi, sep = fit(net_stats([s for s in SCN if s != k]), 'tail')
            for fam, u, g in FAM:
                tl = q(lambda s: ind(s, u), [k])[0]; dt = q(lambda s: ind(s, g) - ind(s, u), [k]); ob = 'Y' if dt[2] < 0 else 'N'; pr = predict(tl, lo, hi, sep)
                kind = 'nobr' if pr == 'no bracket' else 'uncertain' if pr == 'uncertain' else 'correct' if pr == ob else 'wrong'; t2[kind] += 1
                if kind == 'wrong': wrong.append((k, fam, tl, dt, pr))
                P(f'| {k} | ' + (f'[{lo:.2f}, {hi:.2f}]' if sep else f'none (neg max {lo:.2f}, pos min {hi:.2f})') + f' | {fam} | {tl:.2f} | {f3(dt)} | {ob} | {pr} | {"Y" if kind == "correct" else "N" if kind == "wrong" else kind} |')
        res['scn'] = t2; res['scn_wrong'] = wrong
        P(f'\nResult: {t2["correct"]} of 14 scenario-family cells predicted correctly, {t2["uncertain"]} uncertain, {t2["wrong"]} wrong' + (f', {t2["nobr"]} with no bracket' if t2['nobr'] else '') + '.')
        if wrong: P('Wrong cells: ' + '; '.join(f'`{f} / {k}` (tail share {tl:.2f}, guard effect {f3(dt)}, predicted {pr})' for k, f, tl, dt, pr in wrong) + '.')
        P('The known counterexample from Task 2c is `from-scratch / in_dist`: tail share 0.13, guard effect -0.00 [-0.02, 0.02].')
        dec = t2['correct'] + t2['wrong']
        P(f'Reading: {"the rule does not transfer cleanly to single scenarios" if (t2["wrong"] or t2["uncertain"] >= 3) else "the rule transfers to single scenarios in this data"}. Of the {dec} cells with a definite prediction, {t2["correct"]} are correct; the remaining {t2["uncertain"]} fall inside the bracket. A single scenario has few windows (8 for `in_dist` and the three synthetic ones), so both its tail share and its guard-effect interval are noisy; a controller can have a tail share inside or above the bracket in one scenario without a detectable guard effect there. The prescription is a controller-level rule, averaged over scenarios, not a per-scenario rule.\n')
sx, sy, sc = res['tail'], res['fb'], res['scn']
P('## Comparison of X and Y as held-out predictors\n')
P(f'- X (tail share): {sx["correct"]} correct, {sx["uncertain"]} uncertain, {sx["wrong"]} wrong out of 10.\n- Y (intervention rate): {sy["correct"]} correct, {sy["uncertain"]} uncertain, {sy["wrong"]} wrong out of 10.')
better = 'Y is the more stable held-out predictor' if (sy['wrong'], sy['uncertain']) < (sx['wrong'], sx['uncertain']) else 'X is the more stable held-out predictor' if (sx['wrong'], sx['uncertain']) < (sy['wrong'], sy['uncertain']) else 'X and Y are comparable'
P(f'- {better} in this leave-one-seed-out test. The difference rests on at most a few networks near a bracket edge and should not be over-read. Y can be observed only after the guard is deployed; X needs only a RobustMPC shadow run.\n')
fx, fy = fit(full, 'tail'), fit(full, 'fb')
nn = f'{sx["correct"]} of 10 held-out controllers correct, {sx["uncertain"]} uncertain, {sx["wrong"]} wrong'; mm = f'{sy["correct"]} of 10 correct, {sy["uncertain"]} uncertain, {sy["wrong"]} wrong'
P('## 2d-4. Prescription for the paper spine (Task 4, section 6)\n')
para = (f'"If the unguarded controller\'s tail share exceeds roughly {round((fx[0] + fx[1]) / 2, 2):.2f} (bracket [{fx[0]:.2f}, {fx[1]:.2f}]; leave-one-seed-out: {nn}), or if the guard\'s intervention rate exceeds roughly {round(100 * (fy[0] + fy[1]) / 2):.0f}% '
        f'(bracket [{100*fy[0]:.0f}%, {100*fy[1]:.0f}%]; leave-one-seed-out: {mm}), the controller is likely to benefit from the guard through fewer bad sessions. Below these brackets the guard had no detectable effect and should not be deployed in the expectation of a mean-QoE gain. '
        'The point values are conventions; only the brackets are identifiable from this data, and a controller inside a bracket cannot be classified. The rule was validated across seeds of two controller families on shared test windows, not on a new family, new traces or a single scenario (leave-one-scenario-out: '
        f'{sc["correct"]} of 14 cells correct, {sc["uncertain"]} uncertain, {sc["wrong"]} wrong)."')
P(para)
P('\nDifferences from the wording proposed in the brief: accuracy is given as counts with the uncertain cases separate, because a percentage would hide them; "inert" is replaced by "no detectable effect"; and the validation scope is stated in the last sentence.\n')
seed_pass = sx['wrong'] == 0 and sx['correct'] >= 8; seed_any = sx['wrong'] == 0; scn_pass = sc['wrong'] == 0 and sc['uncertain'] <= 2
v = 'MET' if (seed_pass and sy['wrong'] == 0 and scn_pass) else 'PARTIAL' if seed_any else 'NOT MET'
P('## 2d-5. B2(iii) verdict\n')
P(f'**{v}.**\n')
P(f'- Leave-one-seed-out on X: no wrong predictions: {"yes" if sx["wrong"] == 0 else "no"}; {sx["uncertain"]} of 10 controllers fall inside the bracket and are not classified.')
P(f'- Leave-one-seed-out on Y: {sy["correct"]} correct, {sy["uncertain"]} uncertain, {sy["wrong"]} wrong.')
P(f'- Leave-one-scenario-out: {sc["correct"]} correct, {sc["uncertain"]} uncertain, {sc["wrong"]} wrong of 14: {"passes" if scn_pass else "noisy or failing"}.')
P('- The prescription is a bracket, not a point, and the paper must say so. The validation is of bracket stability within two known families; it is weaker than a test on unseen controllers or unseen traces, and should be described as such.')
json.dump(dict(X=sx, Y=sy, scn={k: v_ for k, v_ in sc.items()}, bracket_X=fx[:2], bracket_Y=fy[:2], verdict=v, paragraph=para), open(f'{OUT4}/task2d_summary.json', 'w'))
P('\nCommand: `python3 code/v4_task2d.py` (from `code/`).')
open(f'{OUT4}/V4_TASK2d.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))
fz = {'code/rg3.py': 'c322e846f013d863', 'code/rg3_aggregate.py': '9ad8c078079fdd4d', 'code/common.py': '4f8f7b2c416c6949', 'code/prep.py': '4b749cc229e8aaa1', 'code/train3.py': '28d0d33437484993', 'out3/V3_RESULTS.md': '4d840fdb4d8681d4', 'out3/windows.pkl': 'e3fc0d5f36d53f8b',
      **{f'out3/rg3_seed{i}.json': h for i, h in enumerate(['2d6b5c01ecfc8474', 'cab5a2b3bfddc67b', '4b295d979ae44928', '4df3a40d738b945f', '7e13aae234db2ac7'])}}
print('\nfrozen unchanged:', sum(hashlib.sha256(open('../' + f, 'rb').read()).hexdigest()[:16] == h for f, h in fz.items()), 'of', len(fz), '| V4_TASK2d.md sha', hashlib.sha256(open(f'{OUT4}/V4_TASK2d.md', 'rb').read()).hexdigest()[:16])
