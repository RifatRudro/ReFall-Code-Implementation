# ReFall external trace collections

All collections were replayed through the controllers and the frozen guard without retraining or re-tuning.
These are trace-replay proxies, not live-network measurements.

## Folders
- `raw/`: the trace files as obtained from their sources (only the folders used in the paper).
- `processed/`: the exact 240 s sessions fed to the simulator, one CSV per trace set
  (`session_id`, `trace_file` relative to this folder, `cluster` = trace used for the bootstrap, `seconds`, then Mbit/s per second).
  Session counts match the saved experiment results.

## Collections

| Group | Trace set | Source | Traces | Sessions | Construction |
|---|---|---|---|---|---|
| 1 (V4) | 4G Ghent, 4G Lab | ABRBench-4G+ (out-of-distribution sets) | 40, 61 | 75, 73 | consecutive 240 s windows; remainder kept if at least 120 s |
| 2 (V4) | Starlink US, OSN, VIC | SafeSABR-dashjs-emulation, `data/starlink_holdout30` (processed from StarNet) | 10 each | 30, 26, 22 | as group 1 |
| 3 (V5) | FCC-16, FCC-18, Oboe, Puffer-21, Puffer-22, HSR, Norway 3G | ABRBench-3G / ABRBench-4G+ | up to 40 per set (first 40 test files) | 272 | first 240 s of each trace |
| 4 (V6, added after the pre-specified protocol) | Lumos4G, Lumos5G, Solis Wi-Fi | ABRBench-4G+ (train and test folders) | 175, 121, 80 | one per trace | first 240 s of each trace |
| 4 (V6) | Mahimahi cellular (AT&T, T-Mobile, Verizon; LTE, UMTS, EVDO) | Mahimahi repository, `traces/*.down` | 8 | 22 | packet-delivery times converted to Mbit/s per second (1500-byte packets); consecutive 240 s windows, remainder kept if at least 120 s |

ABRBench `.pitree-trace` and Starlink `.trace` files hold two columns (time in s, throughput in Mbit/s); they are averaged per
second and empty seconds are filled forward. Loaders: `code/v4_task3.py`, `code/v5_slow.py`, `code/v6_external.py`.

## Sources, versions and licences
- ABRBench: github.com/luopeng69131/ABRBench, commit 6dad3acf72d5e37b593b14df9432a085193abce9. The repository does not include
  a licence file; check the authors' terms before redistributing these traces publicly. The original sets are FCC (FCC-16, FCC-18),
  Oboe, Puffer (Puffer-21, Puffer-22), high-speed rail (HSR), Norway 3G, Ghent, Lumos4G, Lumos5G and Solis Wi-Fi, as packaged by ABRBench.
- Starlink hold-out: github.com/luopeng69131/SafeSABR-dashjs-emulation, commit c0b2ac48f2c96f3531f055b83b82f4a9b94156f2,
  Apache License 2.0 (copy included). Processed from the StarNet measurements (Liu et al.).
- Mahimahi traces: github.com/ravinet/mahimahi, commit f1346c38c415abfc98626dd82450f49a57033603, GNU GPL v3 (copy included).
  Recorded with the Saturator tool described in Winstein, Sivaraman and Balakrishnan, NSDI 2013.
