"""V4 Task 3 aggregation: qualitative replication of the conditional-benefit pattern on external traces. No thresholds are applied or fitted."""
import json, hashlib, subprocess, numpy as np, lib_v3 as L
OUT4 = '../out4'; BSEED = 20261119
L.Rs = [json.load(open(f'{OUT4}/ext_seed{s}.json')) for s in range(5)]; L.rng = np.random.RandomState(BSEED); sm, arr = L.sm, L.arr; R0 = L.Rs[0]
cl = lambda k: np.array(R0['clusters'][k]); f3 = lambda t: '%.2f [%.2f, %.2f]' % t
ind = lambda k, m: np.mean([(arr(r, k, m) < arr(r, k, 'mpc') - 0.5).astype(float) for r in L.Rs], 0)


def q(fn, scn):
    d = np.mean([L.bootdist(fn(k), cl(k)) for k in scn], 0); return float(np.mean([fn(k).mean() for k in scn])), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


GROUPS = [('ABRBench-4G+ OOD: Ghent', ['abrbench4g_ood_ghent']), ('ABRBench-4G+ OOD: Lab', ['abrbench4g_ood_lab']), ('ABRBench-4G+ OOD, both sets', ['abrbench4g_ood_ghent', 'abrbench4g_ood_lab']),
          ('Starlink: US', ['starlink_us']), ('Starlink: OSN', ['starlink_osn']), ('Starlink: VIC', ['starlink_vic']), ('Starlink, three locations', ['starlink_us', 'starlink_osn', 'starlink_vic'])]
S = {}
for name, scn in GROUPS:
    S[name] = dict(gap_s=q(lambda k: sm(k, 'rl') - sm(k, 'mpc'), scn), gap_i=q(lambda k: sm(k, 'rl_imit') - sm(k, 'mpc'), scn),
                   tail_s=q(lambda k: ind(k, 'rl'), scn), tail_i=q(lambda k: ind(k, 'rl_imit'), scn),
                   dt_s=q(lambda k: ind(k, 'rg_replay') - ind(k, 'rl'), scn), dt_i=q(lambda k: ind(k, 'imit_rg_replay') - ind(k, 'rl_imit'), scn),
                   dm_s=q(lambda k: sm(k, 'rg_replay') - sm(k, 'rl'), scn), dm_i=q(lambda k: sm(k, 'imit_rg_replay') - sm(k, 'rl_imit'), scn),
                   fb_s=q(lambda k: sm(k, 'rg_replay', 'fb'), scn), fb_i=q(lambda k: sm(k, 'imit_rg_replay', 'fb'), scn),
                   mpc=q(lambda k: sm(k, 'mpc'), scn), n=sum(R0['meta'][k]['sessions'] for k in scn), tr=sum(R0['meta'][k]['traces'] for k in scn))


def verdict(x):
    strict = x['gap_i'][1] <= 0 <= x['gap_i'][2] or x['gap_i'][1] > 0; practical = abs(x['gap_i'][0]) <= 0.05
    weak_helped = x['dt_s'][2] < 0; strong_inert = x['dt_i'][1] <= 0 <= x['dt_i'][2]
    weak_is_weak = x['gap_s'][2] < 0
    if not (strict or practical): return 'NOT TESTABLE', strict, practical, weak_helped, strong_inert, weak_is_weak
    full = weak_helped and strong_inert and weak_is_weak
    return ('Y' if (full and strict) else 'PARTIAL' if (full or weak_helped or strong_inert) else 'N'), strict, practical, weak_helped, strong_inert, weak_is_weak


W = []; P = W.append
P('# V4_TASK3: external proxies (GitHub only)\n')
P('**Every result in this file is a PROXY — not live-network validation.** The existing controllers and the existing replay guard were run unmodified in the same trace-driven simulator on throughput traces from other sources. Nothing was retrained, refitted or installed.\n')
P('## 1. Per-subtask verdicts\n')
P('| Subtask | Verdict | What was found |\n|---|---|---|')
P(f'| 3b: 4G out-of-distribution (brief C8; V3 C12, data) | **DATASET FOUND** | `luopeng69131/ABRBench` ships ABRBench-4G+ with two out-of-distribution trace sets withheld by source: Ghent ({R0["meta"]["abrbench4g_ood_ghent"]["traces"]} traces) and Lab ({R0["meta"]["abrbench4g_ood_lab"]["traces"]} traces). |')
P(f'| 3a: Starlink (brief C6; V3 C12, data) | **PARTIAL** | The full StarNet measurement set is hosted on SharePoint, not GitHub, and was not downloaded. `luopeng69131/SafeSABR-dashjs-emulation` ships a 30-trace hold-out subset processed from StarNet (10 traces each from three measurement locations: US, OSN, VIC), which was used. No simulated generator was needed. |')
P('| 3c: packet-level (brief C13; V3 C13, simulator validation) | **NOT FOUND** | No packet capture exists in the repository or sibling directories, and no replay engine (Mahimahi `mm-link`, `tcpreplay`, `tshark`) is installed. Nothing was installed. |')
P('\nLimitation for 3c: Packet-level testbed evaluation is out of scope; trace-replay proxy not obtained.\n')
P('## 2. Data and protocol\n')
P('| Trace set | traces | sessions | mean throughput (Mbit/s) | median | share of seconds below 0.1 Mbit/s | RobustMPC mean QoE/chunk [95% CI] |\n|---|---|---|---|---|---|---|')
for k, m in R0['meta'].items(): P(f'| {k} | {m["traces"]} | {m["sessions"]} | {m["mean_mbps"]:.1f} | {m["median_mbps"]:.1f} | {100*m["zero_share"]:.1f}% | {f3(q(lambda s: sm(s, "mpc"), [k]))} |')
P('\n- Each trace is resampled to a 1-second grid (mean within each second, forward-fill), then cut into consecutive non-overlapping 240-second windows; a remainder of at least 120 s is kept, and a trace shorter than 240 s is used whole. One session per window, start offset 0.')
P('- Controllers: `out3/policy_scratch_seed{0-4}.pkl` and `out3/policy_imit_seed{0-4}.pkl`, unmodified. Guard: frozen parameters (H=8, BUDGET=0.5, MIN_DWELL=4). QoE and video model: `code/common.py`, unchanged (six levels, 0.5 to 35 Mbit/s).')
P(f'- Intervals: 95%, vendored `bootdist()`, 4000 resamples over **traces** (all windows of a trace stay together), 5 seeds averaged per session, seed {BSEED}. Pooled rows weight trace sets equally.')
P('- Split: no training or fitting was done on these traces, so every trace is held out. Starlink results are reported per measurement location as well as pooled. ABRBench\'s own train/test sets were not used; only its OOD sets.')
P('- The maximum possible QoE per chunk is 4.25 (top bitrate, no stalls, no switches).\n')
P('## 3. Qualitative replication table\n')
P('Rule stated before reading the results. "Replicates" = Y requires all of: (a) the imitation controller is at parity with RobustMPC (interval of the difference includes 0 or is positive); (b) the from-scratch controller is below RobustMPC (interval excludes 0); (c) the guard reduces the from-scratch tail share (interval excludes 0); (d) the guard does not change the imitation tail share (interval includes 0). If (a) fails strictly but the gap is within 0.05 QoE per chunk, the row can be at most PARTIAL. If the imitation controller is further than that from parity, the row is NOT TESTABLE.\n')
P('| Trace set | Controller | gap to RobustMPC | tail share on new traces | guard effect on tail share | guard effect on mean QoE | RobustMPC in charge | replicates conditional pattern? |\n|---|---|---|---|---|---|---|---|')
V = {}
for name, _ in GROUPS:
    x = S[name]; v = verdict(x); V[name] = v
    P(f'| {name} | from-scratch | {f3(x["gap_s"])} | {f3(x["tail_s"])} | {f3(x["dt_s"])} | {f3(x["dm_s"])} | {f3(x["fb_s"])} | **{v[0]}** |')
    P(f'| | imitation-initialised | {f3(x["gap_i"])} | {f3(x["tail_i"])} | {f3(x["dt_i"])} | {f3(x["dm_i"])} | {f3(x["fb_i"])} | |')
P('\nConditions behind each verdict:\n')
P('| Trace set | (a) imitation at parity, strict | (a) within 0.05 | (b) from-scratch below RobustMPC | (c) guard reduces from-scratch tail | (d) guard leaves imitation tail unchanged | verdict |\n|---|---|---|---|---|---|---|')
yn = lambda b: 'yes' if b else 'no'
for name, _ in GROUPS: v = V[name]; P(f'| {name} | {yn(v[1])} | {yn(v[2])} | {yn(v[5])} | {yn(v[3])} | {yn(v[4])} | {v[0]} |')
g4, gs = S['ABRBench-4G+ OOD, both sets'], S['Starlink, three locations']
P('\n## 4. Reading\n')
P(f'- **4G out-of-distribution (PROXY — not live-network validation).** Verdict {V["ABRBench-4G+ OOD, both sets"][0]}. From-scratch is {f3(g4["gap_s"])} against RobustMPC with tail share {f3(g4["tail_s"])}; the guard changes that tail share by {f3(g4["dt_s"])} and mean QoE by {f3(g4["dm_s"])}. Imitation is {f3(g4["gap_i"])} against RobustMPC with tail share {f3(g4["tail_i"])}; the guard changes it by {f3(g4["dt_i"])}. Limitation: these are curated public traces replayed in the same simulator, with throughput far above the training range (mean 31 and 47 Mbit/s against about 11).')
P(f'- **Starlink (PROXY — not live-network validation).** Verdict {V["Starlink, three locations"][0]}. From-scratch is {f3(gs["gap_s"])} against RobustMPC with tail share {f3(gs["tail_s"])}; the guard changes that tail share by {f3(gs["dt_s"])} and mean QoE by {f3(gs["dm_s"])}. Imitation is {f3(gs["gap_i"])} against RobustMPC with tail share {f3(gs["tail_i"])}; the guard changes it by {f3(gs["dt_i"])}. Limitation: only 30 traces from one processed subset; link capacity (139 to 198 Mbit/s on average) is 4 to 6 times the top bitrate of the frozen video model, so RobustMPC scores {f3(gs["mpc"])} of a possible 4.25 and bitrate selection is close to trivial. This tests the "conservative cap" failure of the from-scratch controller and little else; it says nothing about Starlink-specific difficulties such as handover stalls at high bitrates.')
P('- **Common cause.** On both external sets the from-scratch controller loses to RobustMPC with almost no stalling (under 0.3 s of rebuffering per session on the Starlink sets), so the loss comes from selecting lower bitrates than the link supports, as on the in-dataset `5g_static` scenario. The replication is therefore of one failure mode on fast links, not of several independent ones. The slow-link and outage regimes, where V3 found the guard weakest, are not represented in these external traces.')
P('- **Condition (d) holds trivially.** The imitation controller has no session more than 0.5 below RobustMPC on any external set (tail share 0.00), so there is nothing for the guard to remove. "No detectable effect on the strong controller" is true here but uninformative about what the guard would do if that controller had occasional bad sessions. The guard still takes control for 8% to 22% of chunks on the imitation controller, with a mean-QoE effect between 0.00 and +0.02.')
P('- **Mean QoE.** The guard does not bring the from-scratch controller up to RobustMPC on these sets: guarded from-scratch remains ' + f3(q(lambda k: sm(k, 'rg_replay') - sm(k, 'mpc'), ['abrbench4g_ood_ghent', 'abrbench4g_ood_lab'])) + ' (4G) and ' + f3(q(lambda k: sm(k, 'rg_replay') - sm(k, 'mpc'), ['starlink_us', 'starlink_osn', 'starlink_vic'])) + ' (Starlink) against RobustMPC.')
P('\n## 5. Thresholds\n')
P('The brackets [0.07, 0.19] on unguarded tail share and [0.15, 0.29] on intervention rate were NOT transferred to and NOT refitted on these traces. No threshold was applied anywhere in this file. The tail shares and intervention rates above are reported as descriptions only; no statement is made about whether they fall inside or outside the brackets, and this file supports no claim that the thresholds or the prescription validate externally.\n')
ok4, oks = V['ABRBench-4G+ OOD, both sets'][0], V['Starlink, three locations'][0]
P('## 6. Limitation paragraph for the paper spine (Task 4, section 7)\n')
P(f'"External evidence is limited to trace-replay proxies in the same simulator, not live-network validation. The existing controllers and guard were run unmodified on two public trace collections: the out-of-distribution sets of ABRBench-4G+ ({g4["tr"]} traces, {g4["n"]} sessions) and a 30-trace Starlink subset processed from StarNet ({gs["n"]} sessions). '
  f'The qualitative pattern — the guard reduces bad sessions for the weak from-scratch controller and has no detectable effect on the imitation-initialised controller — {"replicated on both" if ok4 == oks == "Y" else "replicated on the 4G set (" + ok4 + ") and on the Starlink subset (" + oks + ")"}. '
  'Both collections are fast links on which the from-scratch controller fails in a single way (it under-selects bitrate), and on the Starlink subset link capacity is several times the top bitrate of our video model, so these proxies do not probe slow or outage-prone links, where the guard was weakest in our own data. '
  'The numeric thresholds of the prescription were neither transferred to nor refitted on the external traces. The full StarNet dataset was not used, no packet-level or emulation experiment was run, and no newer learned controller was evaluated."')
P('\n## 7. Commands and provenance\n')
P('GitHub searches (`gh search repos "<query>" --limit 6-8`): "ABRBench-4G", "ABRBench", "4G LTE throughput traces ABR", "starlink throughput traces ABR", "SafeSABR", "starlink trace video streaming bitrate", "LEO satellite throughput trace generator", "starlink dataset throughput", "starlink measurement iperf dataset", "starlink on the road dataset", "starlink traces mahimahi", "LEO satellite trace generator bandwidth". Only "ABRBench" and "SafeSABR" returned repositories.\n')
P('```\ngit clone --depth 1 https://github.com/luopeng69131/ABRBench.git ext/abrbench                      # commit 6dad3acf\ngit clone --depth 1 https://github.com/luopeng69131/SafeSABR.git ext/safesabr                    # commit ceff2b03, ships no traces\ngit clone --depth 1 --filter=blob:none --no-checkout https://github.com/ConnectedSystemsLab/StarNet.git ext/starnet   # file listing only; data is on SharePoint\ngit clone --depth 1 --filter=blob:none --no-checkout https://github.com/luopeng69131/SafeSABR-dashjs-emulation.git ext/sse   # commit c0b2ac48; data/starlink_holdout30 checked out\ncd code && for s in 0 1 2 3 4; do python3 v4_task3.py ../out3 ../out4 $s; done && python3 v4_task3_agg.py\n```\n')
P('- Local check for 3c: `which mm-link mm-delay tcpreplay tshark` (none found); `find / -name "*.pcap*"` (no capture files).')
P('- Licences: SafeSABR-dashjs-emulation is Apache-2.0. ABRBench has no licence file in the repository; its README describes the traces as curated versions of public collections. Check terms before redistributing either.')
P('- External traces were read as two-column text only. No code from the external repositories was executed.')
open(f'{OUT4}/V4_TASK3.md', 'w').write('\n'.join(W) + '\n'); print('\n'.join(W))
fz = {'code/rg3.py': 'c322e846f013d863', 'code/rg3_aggregate.py': '9ad8c078079fdd4d', 'code/common.py': '4f8f7b2c416c6949', 'code/prep.py': '4b749cc229e8aaa1', 'code/train3.py': '28d0d33437484993', 'out3/V3_RESULTS.md': '4d840fdb4d8681d4', 'out3/windows.pkl': 'e3fc0d5f36d53f8b',
      **{f'out3/rg3_seed{i}.json': h for i, h in enumerate(['2d6b5c01ecfc8474', 'cab5a2b3bfddc67b', '4b295d979ae44928', '4df3a40d738b945f', '7e13aae234db2ac7'])}}
print('\nfrozen unchanged:', sum(hashlib.sha256(open('../' + f, 'rb').read()).hexdigest()[:16] == h for f, h in fz.items()), 'of', len(fz), '| sha', hashlib.sha256(open(f'{OUT4}/V4_TASK3.md', 'rb').read()).hexdigest()[:16])
