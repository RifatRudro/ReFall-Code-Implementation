# ReFall primary dataset: Irish 5G production traces

## Contents
- `5G-production-dataset.zip`: the dataset exactly as published by Raca et al. (github.com/uccmisl/5Gdataset,
  commit 306d92eba81cb4f1195d8b8eba625666a02a10ec). Only the `Download/Static` and `Download/Driving` CSV files were used.
- `LICENSE`: the dataset licence (GNU GPL v3), from the source repository.
- `SOURCE_README_5Gdataset.md`: the source repository README.
- `processed/windows.pkl`: the 179 windows used in the paper, produced by `code/prep.py` (frozen protocol).
  Each entry has `thr` (Mbit/s, one value per second), `file`, `mob` (static/driving), `start`, `frac5g`, `dom` (label) and `split`.
- `processed/windows_240s.csv`: the same windows as CSV, one row per window.
- `processed/split_summary.csv`: windows and recordings per label and split.

## Processing (prep.py)
Download throughput traces are cut into 240 s windows at 1 s resolution. A window is labelled legacy if at most 20% of its
samples are 5G, 5G if at least 80% are, and mixed otherwise. Legacy windows are split by drive recording, so no recording
contributes to more than one partition:

| Label | Split | Windows | Recordings |
|---|---|---|---|
| legacy | train | 15 | 5 |
| legacy | select | 5 | 3 |
| legacy | calib | 6 | 2 |
| legacy | test | 8 | 3 |
| mixed | (test scenarios only) | 43 | 13 |
| 5G | (test scenarios only) | 102 | 17 |

No 5G window is used for training. The seven test scenarios (in-distribution, mixed 4G/5G, 5G driving, 5G static, and the
satellite, outage and low-bandwidth transformations of the legacy test windows) are built in memory by `rg3.py` / `lib_v3.py`.

## Citation
D. Raca, D. Leahy, C. J. Sreenan and J. J. Quinlan. Beyond Throughput, The Next Generation: A 5G Dataset with Channel and
Context Metrics. ACM MMSys 2020.
