# V4_TASK3: external proxies (GitHub only)

**Every result in this file is a PROXY — not live-network validation.** The existing controllers and the existing replay guard were run unmodified in the same trace-driven simulator on throughput traces from other sources. Nothing was retrained, refitted or installed.

## 1. Per-subtask verdicts

| Subtask | Verdict | What was found |
|---|---|---|
| 3b: 4G out-of-distribution (brief C8; V3 C12, data) | **DATASET FOUND** | `luopeng69131/ABRBench` ships ABRBench-4G+ with two out-of-distribution trace sets withheld by source: Ghent (40 traces) and Lab (61 traces). |
| 3a: Starlink (brief C6; V3 C12, data) | **PARTIAL** | The full StarNet measurement set is hosted on SharePoint, not GitHub, and was not downloaded. `luopeng69131/SafeSABR-dashjs-emulation` ships a 30-trace hold-out subset processed from StarNet (10 traces each from three measurement locations: US, OSN, VIC), which was used. No simulated generator was needed. |
| 3c: packet-level (brief C13; V3 C13, simulator validation) | **NOT FOUND** | No packet capture exists in the repository or sibling directories, and no replay engine (Mahimahi `mm-link`, `tcpreplay`, `tshark`) is installed. Nothing was installed. |

Limitation for 3c: Packet-level testbed evaluation is out of scope; trace-replay proxy not obtained.

## 2. Data and protocol

| Trace set | traces | sessions | mean throughput (Mbit/s) | median | share of seconds below 0.1 Mbit/s | RobustMPC mean QoE/chunk [95% CI] |
|---|---|---|---|---|---|---|
| abrbench4g_ood_ghent | 40 | 75 | 30.6 | 29.3 | 1.4% | 3.37 [3.19, 3.54] |
| abrbench4g_ood_lab | 61 | 73 | 47.5 | 43.2 | 0.0% | 3.79 [3.68, 3.90] |
| starlink_us | 10 | 30 | 198.3 | 206.7 | 0.0% | 4.04 [3.94, 4.10] |
| starlink_osn | 10 | 26 | 176.9 | 175.0 | 0.0% | 4.09 [4.08, 4.10] |
| starlink_vic | 10 | 22 | 138.9 | 130.0 | 0.0% | 4.09 [4.07, 4.10] |

- Each trace is resampled to a 1-second grid (mean within each second, forward-fill), then cut into consecutive non-overlapping 240-second windows; a remainder of at least 120 s is kept, and a trace shorter than 240 s is used whole. One session per window, start offset 0.
- Controllers: `out3/policy_scratch_seed{0-4}.pkl` and `out3/policy_imit_seed{0-4}.pkl`, unmodified. Guard: frozen parameters (H=8, BUDGET=0.5, MIN_DWELL=4). QoE and video model: `code/common.py`, unchanged (six levels, 0.5 to 35 Mbit/s).
- Intervals: 95%, vendored `bootdist()`, 4000 resamples over **traces** (all windows of a trace stay together), 5 seeds averaged per session, seed 20261119. Pooled rows weight trace sets equally.
- Split: no training or fitting was done on these traces, so every trace is held out. Starlink results are reported per measurement location as well as pooled. ABRBench's own train/test sets were not used; only its OOD sets.
- The maximum possible QoE per chunk is 4.25 (top bitrate, no stalls, no switches).

## 3. Qualitative replication table

Rule stated before reading the results. "Replicates" = Y requires all of: (a) the imitation controller is at parity with RobustMPC (interval of the difference includes 0 or is positive); (b) the from-scratch controller is below RobustMPC (interval excludes 0); (c) the guard reduces the from-scratch tail share (interval excludes 0); (d) the guard does not change the imitation tail share (interval includes 0). If (a) fails strictly but the gap is within 0.05 QoE per chunk, the row can be at most PARTIAL. If the imitation controller is further than that from parity, the row is NOT TESTABLE.

| Trace set | Controller | gap to RobustMPC | tail share on new traces | guard effect on tail share | guard effect on mean QoE | RobustMPC in charge | replicates conditional pattern? |
|---|---|---|---|---|---|---|---|
| ABRBench-4G+ OOD: Ghent | from-scratch | -0.32 [-0.44, -0.16] | 0.38 [0.28, 0.50] | -0.38 [-0.50, -0.26] | 0.31 [0.23, 0.38] | 0.63 [0.56, 0.70] | **Y** |
| | imitation-initialised | 0.01 [-0.02, 0.04] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.02 [0.00, 0.05] | 0.20 [0.15, 0.26] | |
| ABRBench-4G+ OOD: Lab | from-scratch | -0.60 [-0.69, -0.52] | 0.68 [0.54, 0.82] | -0.68 [-0.82, -0.56] | 0.49 [0.41, 0.56] | 0.80 [0.76, 0.84] | **PARTIAL** |
| | imitation-initialised | -0.05 [-0.06, -0.04] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] | 0.01 [0.00, 0.02] | 0.21 [0.16, 0.25] | |
| ABRBench-4G+ OOD, both sets | from-scratch | -0.46 [-0.53, -0.37] | 0.53 [0.45, 0.63] | -0.53 [-0.63, -0.45] | 0.40 [0.34, 0.45] | 0.71 [0.67, 0.75] | **PARTIAL** |
| | imitation-initialised | -0.02 [-0.04, -0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.03] | 0.20 [0.17, 0.24] | |
| Starlink: US | from-scratch | -0.76 [-0.80, -0.70] | 0.93 [0.80, 1.00] | -0.93 [-1.00, -0.80] | 0.65 [0.58, 0.69] | 0.87 [0.81, 0.90] | **Y** |
| | imitation-initialised | -0.00 [-0.02, 0.03] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [-0.00, 0.00] | 0.08 [0.02, 0.15] | |
| Starlink: OSN | from-scratch | -0.80 [-0.81, -0.80] | 1.00 [1.00, 1.00] | -1.00 [-1.00, -1.00] | 0.69 [0.68, 0.69] | 0.90 [0.89, 0.91] | **PARTIAL** |
| | imitation-initialised | -0.02 [-0.03, -0.01] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] | 0.14 [0.08, 0.20] | |
| Starlink: VIC | from-scratch | -0.80 [-0.81, -0.78] | 1.00 [1.00, 1.00] | -1.00 [-1.00, -1.00] | 0.69 [0.67, 0.69] | 0.90 [0.90, 0.91] | **PARTIAL** |
| | imitation-initialised | -0.03 [-0.05, -0.02] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.01] | 0.22 [0.11, 0.34] | |
| Starlink, three locations | from-scratch | -0.79 [-0.80, -0.77] | 0.98 [0.93, 1.00] | -0.98 [-1.00, -0.93] | 0.67 [0.65, 0.69] | 0.89 [0.87, 0.90] | **PARTIAL** |
| | imitation-initialised | -0.02 [-0.03, -0.01] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] | 0.15 [0.10, 0.19] | |

Conditions behind each verdict:

| Trace set | (a) imitation at parity, strict | (a) within 0.05 | (b) from-scratch below RobustMPC | (c) guard reduces from-scratch tail | (d) guard leaves imitation tail unchanged | verdict |
|---|---|---|---|---|---|---|
| ABRBench-4G+ OOD: Ghent | yes | yes | yes | yes | yes | Y |
| ABRBench-4G+ OOD: Lab | no | yes | yes | yes | yes | PARTIAL |
| ABRBench-4G+ OOD, both sets | no | yes | yes | yes | yes | PARTIAL |
| Starlink: US | yes | yes | yes | yes | yes | Y |
| Starlink: OSN | no | yes | yes | yes | yes | PARTIAL |
| Starlink: VIC | no | yes | yes | yes | yes | PARTIAL |
| Starlink, three locations | no | yes | yes | yes | yes | PARTIAL |

## 4. Reading

- **4G out-of-distribution (PROXY — not live-network validation).** Verdict PARTIAL. From-scratch is -0.46 [-0.53, -0.37] against RobustMPC with tail share 0.53 [0.45, 0.63]; the guard changes that tail share by -0.53 [-0.63, -0.45] and mean QoE by 0.40 [0.34, 0.45]. Imitation is -0.02 [-0.04, -0.00] against RobustMPC with tail share 0.00 [0.00, 0.00]; the guard changes it by 0.00 [0.00, 0.00]. Limitation: these are curated public traces replayed in the same simulator, with throughput far above the training range (mean 31 and 47 Mbit/s against about 11).
- **Starlink (PROXY — not live-network validation).** Verdict PARTIAL. From-scratch is -0.79 [-0.80, -0.77] against RobustMPC with tail share 0.98 [0.93, 1.00]; the guard changes that tail share by -0.98 [-1.00, -0.93] and mean QoE by 0.67 [0.65, 0.69]. Imitation is -0.02 [-0.03, -0.01] against RobustMPC with tail share 0.00 [0.00, 0.00]; the guard changes it by 0.00 [0.00, 0.00]. Limitation: only 30 traces from one processed subset; link capacity (139 to 198 Mbit/s on average) is 4 to 6 times the top bitrate of the frozen video model, so RobustMPC scores 4.07 [4.04, 4.10] of a possible 4.25 and bitrate selection is close to trivial. This tests the "conservative cap" failure of the from-scratch controller and little else; it says nothing about Starlink-specific difficulties such as handover stalls at high bitrates.
- **Common cause.** On both external sets the from-scratch controller loses to RobustMPC with almost no stalling (under 0.3 s of rebuffering per session on the Starlink sets), so the loss comes from selecting lower bitrates than the link supports, as on the in-dataset `5g_static` scenario. The replication is therefore of one failure mode on fast links, not of several independent ones. The slow-link and outage regimes, where V3 found the guard weakest, are not represented in these external traces.
- **Condition (d) holds trivially.** The imitation controller has no session more than 0.5 below RobustMPC on any external set (tail share 0.00), so there is nothing for the guard to remove. "No detectable effect on the strong controller" is true here but uninformative about what the guard would do if that controller had occasional bad sessions. The guard still takes control for 8% to 22% of chunks on the imitation controller, with a mean-QoE effect between 0.00 and +0.02.
- **Mean QoE.** The guard does not bring the from-scratch controller up to RobustMPC on these sets: guarded from-scratch remains -0.06 [-0.09, -0.01] (4G) and -0.11 [-0.12, -0.11] (Starlink) against RobustMPC.

## 5. Thresholds

The brackets [0.07, 0.19] on unguarded tail share and [0.15, 0.29] on intervention rate were NOT transferred to and NOT refitted on these traces. No threshold was applied anywhere in this file. The tail shares and intervention rates above are reported as descriptions only; no statement is made about whether they fall inside or outside the brackets, and this file supports no claim that the thresholds or the prescription validate externally.

## 6. Limitation paragraph for the paper spine (Task 4, section 7)

"External evidence is limited to trace-replay proxies in the same simulator, not live-network validation. The existing controllers and guard were run unmodified on two public trace collections: the out-of-distribution sets of ABRBench-4G+ (101 traces, 148 sessions) and a 30-trace Starlink subset processed from StarNet (78 sessions). The qualitative pattern — the guard reduces bad sessions for the weak from-scratch controller and has no detectable effect on the imitation-initialised controller — replicated on the 4G set (PARTIAL) and on the Starlink subset (PARTIAL). Both collections are fast links on which the from-scratch controller fails in a single way (it under-selects bitrate), and on the Starlink subset link capacity is several times the top bitrate of our video model, so these proxies do not probe slow or outage-prone links, where the guard was weakest in our own data. The numeric thresholds of the prescription were neither transferred to nor refitted on the external traces. The full StarNet dataset was not used, no packet-level or emulation experiment was run, and no newer learned controller was evaluated."

## 7. Commands and provenance

GitHub searches (`gh search repos "<query>" --limit 6-8`): "ABRBench-4G", "ABRBench", "4G LTE throughput traces ABR", "starlink throughput traces ABR", "SafeSABR", "starlink trace video streaming bitrate", "LEO satellite throughput trace generator", "starlink dataset throughput", "starlink measurement iperf dataset", "starlink on the road dataset", "starlink traces mahimahi", "LEO satellite trace generator bandwidth". Only "ABRBench" and "SafeSABR" returned repositories.

```
git clone --depth 1 https://github.com/luopeng69131/ABRBench.git ext/abrbench                      # commit 6dad3acf
git clone --depth 1 https://github.com/luopeng69131/SafeSABR.git ext/safesabr                    # commit ceff2b03, ships no traces
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/ConnectedSystemsLab/StarNet.git ext/starnet   # file listing only; data is on SharePoint
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/luopeng69131/SafeSABR-dashjs-emulation.git ext/sse   # commit c0b2ac48; data/starlink_holdout30 checked out
cd code && for s in 0 1 2 3 4; do python3 v4_task3.py ../out3 ../out4 $s; done && python3 v4_task3_agg.py
```

- Local check for 3c: `which mm-link mm-delay tcpreplay tshark` (none found); `find / -name "*.pcap*"` (no capture files).
- Licences: SafeSABR-dashjs-emulation is Apache-2.0. ABRBench has no licence file in the repository; its README describes the traces as curated versions of public collections. Check terms before redistributing either.
- External traces were read as two-column text only. No code from the external repositories was executed.
