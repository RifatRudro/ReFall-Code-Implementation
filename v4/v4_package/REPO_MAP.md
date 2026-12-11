# REPO_MAP

Discovery only. Nothing was modified. Root: `/home/claude/xguard`. All paths below are relative to it.
`out/` and `out2/` hold superseded experiments; only `out3/` and the v3 scripts are the frozen protocol.

## 1. Frozen protocol and configuration

There is no separate config file. The protocol is defined by constants in three scripts.

| Item | Where | Value |
|---|---|---|
| Seeds | `code/rg3.py` line 10, `SEEDS` | 0, 1, 2, 3, 4 |
| Splits by drive | `code/prep.py` line 22, `SPLIT` | train 5 files (15 windows), select 3 files (5), calib 2 files (6), test 3 files (8) |
| Window length | `code/prep.py`, `W` | 240 s, 1 s resolution, labelled legacy / mixed / 5g by share of 5G samples |
| Guard parameters | `code/rg3.py` line 11 | `H=8`, `BUDGET=0.5`, `MIN_DWELL=4`, `BACK_RUN=4`, `ALPHA_SIDE=0.10`, `GAMMA=0.02` |
| Predictor gate | `code/rg3.py` line 12 | pinball improvement >= 10% and correlation >= 0.30 on held-out calibration states |
| BOLA parameters | `code/rg3.py` line 13 | `gp=3.0`, `qmax=15.0` (tuned on select) |
| QoE definition | `code/common.py`, `Session.step` | per chunk: log(bitrate / 0.5) − 4.25 × rebuffer seconds − abs(change in log bitrate) |
| Video model | `code/common.py` lines 6–20 | 6 levels 0.5–35 Mbit/s, 48 chunks of 4 s, 60 s buffer cap, synthetic chunk sizes (fixed seed 7) |
| Session counts | `code/rg3.py` line 35, `SC` | select 40, calib 48, in_dist 64, mixed_4g5g 86, 5g_driving 66, 5g_static 69, each synthetic 64 |

## 2. Controllers

| Controller | Result key | Implementation | Trained weights |
|---|---|---|---|
| From-scratch RL (PPO, numpy MLP) | `rl` | training `code/train3.py ... scratch`; inference `act_rl` in `code/rg3.py` | `out3/policy_scratch_seed{0-4}.pkl` |
| Imitation-initialised RL | `rl_imit` | training `code/train3.py ... imit`; inference `plain(..., 'rl_imit')` in `code/rg3.py` | `out3/policy_imit_seed{0-4}.pkl` |
| RobustMPC | `mpc` | `RobustMPC` class in `code/common.py` | none |
| Replay guard | `rg_replay` (+ `_h4`, `_h16`, `_b0.25`, `_b1.0`) | `loop(rule='replay')` and `Shadow` class in `code/rg3.py` | none |
| Ensemble guard | `ens_guard` | `loop(rule='ens')` in `code/rg3.py`; calibration block just above `VAR` | none |
| Regret predictor (gated out) | `rg_full`, absent from results | training and gate block in `code/rg3.py`; `loop(rule='full')` | not saved to disk |
| BOLA | `bola` | `bola()` in `code/common.py` | none |
| BBA | `bba` | `bba()` in `code/common.py` | none |

## 3. Traces and scenarios

- Raw data: `data/g5/ex/5G-production-dataset/Download/{Static,Driving}/*.csv` (Irish 5G dataset, GitHub copy).
- Processed windows: `out3/windows.pkl`, written by `code/prep.py`. Each window carries `thr`, `file`, `mob`, `dom`, `split`, `id`.
- Scenarios are not stored as files. They are built in memory by `SC` in `code/rg3.py`:
  - `select`, `calib`, `in_dist`: legacy (LTE/3G) windows of the matching split.
  - `mixed_4g5g`, `5g_driving`, `5g_static`: all windows with that label, from any drive.
  - `satellite_synth`, `outage_synth`, `low_bw_synth`: the `in_dist` windows transformed by `satellite()`, `outage()` or scaling by 0.3, with `RandomState(123)`.

## 4. Evaluation harness

| Function | Where |
|---|---|
| QoE per chunk | `Session.step` in `code/common.py`; session means stored as `q` by `plain()` and `loop()` in `code/rg3.py` |
| Cluster bootstrap over windows (4000 resamples) | `bootdist()` and `stat()` in `code/rg3_aggregate.py` |
| Scenario-averaged paired difference | `pooled()` in `code/rg3_aggregate.py` |
| Holm correction | `holm()` in `code/rg3_aggregate.py` |
| Tail share (> 0.5 below RobustMPC) | lambda `fr` in `code/rg3_aggregate.py`; point estimate only |
| Replay accuracy against ground truth | `branch_regret()` and the `bias=` path of `loop()` in `code/rg3.py` |

## 5. Outputs

- Per-seed raw results: `out3/rg3_seed{0-4}.json`. Keys: `sessions[scenario][method]` (list of per-session dicts with `q`, `lin`, `rebuf`, `fb`, `hand`, `first`, `seg`), `clusters`, `bias`, `coverage`, `predictor_gate`, `n_labels`.
- Aggregated tables: `out3/V3_RESULTS.md`, and figure `out3/fig_v3.png`, both written by `code/rg3_aggregate.py`.
- Logs: `out3/rg{0-4}.log`, `out3/tr_{scratch,imit}{0-4}.log`.

## 6. Mismatches between the brief and the repo (need a decision before Task 1)

1. **Comment numbering differs.** The brief's Comment 14 (predictor), 15 (ablation null), 12 (guard vs controller quality), 6 (Starlink), 8 (4G) and 13 (packet-level) do not match `V3_RESULTS.md`, where the predictor is Comments 3–5, ablations are 10–11, data is 12, simulator validation is 13, metric fairness is 6 and the dependence model is 8. I will follow the brief's task descriptions and cite V3's numbering.
2. **Task 1 needs a new script, not only markdown.** `rg3.py` hard-wires the from-scratch network into `act_rl`, `loop()` and the shadow replay. Guarding the imitation controller needs a new file (proposed `code/rg4_task1.py`) that reuses `loop()` with the imitation weights. No existing file would be edited.
3. **Harness functions cannot be imported.** `rg3_aggregate.py` and `rg3.py` run top to bottom on import. New analysis scripts would have to load their functions without executing the module body (for example by extracting the function source), or copy them verbatim.
4. **Exact reproduction of V3 intervals.** Point estimates reproduce exactly from the JSON files. The intervals depend on one shared random stream consumed in call order, so they reproduce exactly only by rerunning `rg3_aggregate.py` unchanged. Any new interval will differ in the second decimal by resampling noise unless the stream is replayed in the same order.
5. **No interval exists for tail share.** The harness reports it as a point estimate. Task 1 requires an interval, so one must be built from `bootdist()`.
6. **Task 2a inputs do not exist.** Per-state predictor errors and calibration-state logs were never saved, and the predictor weights were not written to disk. The predictor was trained for horizon 8 only, so per-horizon results at 4, 16 and 32 would need new predictors. Rerunning with the same seeds should regenerate the horizon-8 predictor deterministically; the other horizons are new training, which the brief may or may not intend.
7. **B1 condition (i) was already true in V3.** The V3 replay guard's interval against RobustMPC (−0.16 to 0.02) already includes zero. The brief also quotes that all-scenario interval as the real-trace one; the real-trace interval is −0.15 to 0.03.
8. **Tail-share figures.** The brief's 0.23 is the ensemble guard's average; the unguarded from-scratch controller is 0.24.
9. **Task 3 access.** Zenodo is blocked from this workspace and only GitHub and package registries are reachable. Mahimahi is not installed. I will check for GitHub copies of Starlink and 4G trace sets when that task starts.
