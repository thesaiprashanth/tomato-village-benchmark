# Legacy Upstream Baseline Scripts (Historical Audit Reference Only)

**WARNING — DO NOT USE FOR LEAKAGE-FREE BENCHMARKING.**

The files in this folder preserve the original pre-audit training and evaluation scripts (`dataset.py`, `models.py`, `train.py`, `evaluate.py`, `utils.py`, `plots.py`) alongside their logged outputs in `outputs/` (`evaluation_results.csv`, `comparison_table.tex`, `training_history_*.csv`, `config_*.json`).

They were evaluated directly on the raw 8-class `Tomato-Village` directory structure (`dataset/{train,val,test}`) **before** identifying offline augmentation (`_1.._7`) and burst-cluster leakage across splits, and differed in several experimental details from the locked `training/` benchmark:

- **Classes:** 8 classes (including `Pottassium Deficiency` with only 8 leaked test images) vs. 7 primary classes + separate exploratory LOCO evaluation.
- **Data Splits:** Original leaked single split vs. leakage-free 5-fold `StratifiedGroupKFold` (`1,970` conservative burst clusters).
- **Training Seeds:** Single seed (`42`) vs. 3 independent seeds (`42, 123, 2026`).
- **BatchNorm Phase 1:** Backbone `BatchNorm` remained in `train()` mode during Phase 1 rather than frozen `eval()` mode (`set_backbone_batchnorm_mode`).
- **Artifact Coverage:** Saved single-seed outputs exist on disk for `mobilenet_v3_large`, `efficientnet_b0`, and `resnet18` (`92.41%`, `93.06%`, `91.54%`); `densenet121` (`90.67%` reported in the original draft) had no surviving checkpoint/history CSV at audit time (`RESEARCH_AUDIT.md`).

For descriptive comparison only, the legacy single-split accuracies (`90.67%–93.06%`, Macro F1 `0.8853–0.9073`) contrast sharply with the leakage-free 5-fold benchmark (`78.84%–80.75%`, Macro F1 `0.6267–0.6492` fold-mean; `0.6321–0.6697` 3-seed OOF ensemble) once multi-factor differences above are controlled for.

All new experiments must use `training/train.py`, `training/run_primary_experiment.py`, and `manifests/`.
