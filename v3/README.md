# XGuard-ABR pilot

Pure-numpy implementation (no deep-learning framework needed; requires numpy, pandas, scikit-learn, matplotlib).

    git clone https://github.com/uccmisl/5Gdataset && unzip 5Gdataset/5G-production-dataset.zip -d data
    python3 code/prep.py data/5G-production-dataset out/windows.pkl      # windows + splits
    for s in 0 1 2 3 4; do python3 code/train.py out $s 2000; done       # PPO controller, ~4 min/seed
    python3 code/evaluate.py out 0 abl                                   # seed 0 with ablations
    for s in 1 2 3 4; do python3 code/evaluate.py out $s; done
    python3 code/aggregate.py out                                        # RESULTS.md + figures

Files: common.py (simulator, MLP, attributions, BBA, RobustMPC), train.py, evaluate.py (signature,
drift monitor, switcher, baselines, ablations), aggregate.py.

Deviations from the planned workflow are listed in the chat summary and matter for interpretation:
the Irish 4G and Starlink datasets were not reachable, so the training domain is the LTE/3G portion
of the Irish 5G dataset's download traces and the satellite scenario is synthetic.

## RegretGuard (second experiment)

    for s in 0 1 2 3 4; do python3 code/regretguard.py out $s; done      # ~5 min/seed, needs the trained policies
    python3 code/rg_aggregate.py out                                     # REGRETGUARD_RESULTS.md + fig_regretguard.png

regretguard.py: shadow replay of the other controller on observed throughput, a quantile regret predictor
(numpy MLP, pinball loss) trained on branched-rollout labels, conformalised bounds with online adaptation,
and the switching rule. Variants: replay only, predictor only, full.

## Revised evaluation (third experiment, outputs in out2/)

    python3 code/prep.py data/5G-production-dataset out2/windows.pkl     # file-level split
    for s in 0 1 2 3 4; do python3 code/train2.py out2 $s; done          # imitation of RobustMPC + PPO fine-tuning
    for s in 0 1 2; do python3 code/regretguard2.py out2 $s abl; done    # with ablations, ~11 min/seed
    for s in 3 4; do python3 code/regretguard2.py out2 $s; done
    python3 code/rg2_aggregate.py out2                                   # REVISED_RESULTS.md + fig_revised.png

Note: prep.py now writes the file-level split; the first two experiments (out/) used earlier versions of the split.

## Frozen protocol v3 (fourth experiment, outputs in out3/) -- the one to cite

    python3 code/prep.py data/5G-production-dataset out3/windows.pkl     # train / select / calib / test, disjoint by drive
    for s in 0 1 2 3 4; do python3 code/train3.py out3 $s scratch; python3 code/train3.py out3 $s imit; done
    for s in 0 1 2 3 4; do python3 code/rg3.py out3 $s; done             # ~6.5 min/seed
    python3 code/rg3_aggregate.py out3                                   # V3_RESULTS.md + fig_v3.png

prep.py now writes the v3 split; earlier experiments (out/, out2/) used earlier splits and are kept for the record only.
