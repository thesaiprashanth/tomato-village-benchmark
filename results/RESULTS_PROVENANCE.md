# Results Provenance Mapping

This document traces every manuscript table, figure, and quantitative claim directly to the reproducible code and machine-readable artifacts stored in this repository.

## 1. Raw Experimental Run Outputs

| Experiment Series | Runs | Location Pattern | Notes |
|---|---:|---|---|
| Primary 7-Class Baseline (`ce`, 4 CNNs × 5 Folds × 3 Seeds) | 60 | `results/metrics/ce/{model}/fold_{1..5}/seed_{42,123,2026}/` | Trained on Apple M5 MacBook Pro (16 GB unified memory, macOS 26.4.1, PyTorch 2.16.0 MPS FP32). Evaluated centrally under PyTorch 2.16.0. Non-`.pth` artifacts (`config.json`, `training_history.csv`, `training.log`, `training_complete.json`, `run_status.json`, `val_*`, `test_*`) preserved in full. |
| Class-Imbalance Ablation (`effective_ce`, $\beta=0.999$, ResNet18 × 5 Folds × 3 Seeds) | 15 | `imbalance_mitigation/effective_number_loss/resnet18/fold_{1..5}/seed_{42,123,2026}/` | Trained on Apple M2 MacBook Air (8 GB unified memory, macOS 26.3, PyTorch 2.13.0 MPS FP32). Evaluated under PyTorch 2.16.0. |
| Binary Model Checkpoints (`.pth`) | 75 | Not tracked in Git (see `.gitignore` & `docs/code_availability.md`) | Excluded by default to keep Git lightweight; per-checkpoint SHA-256 checksums and exact parameter counts remain recorded in each run's `training_complete.json` and `test_metrics.json`. |

## 2. Dataset Audit & Split Provenance

| Artifact / Claim | Machine-Readable Source | Generating / Verifying Script |
|---|---|---|
| Raw split counts (`4,525` images + `1` non-image file) & cross-split leakage counts (`282` leaked test images in 5 classes) | `dataset_audit/validation/class_distribution_audit.csv`, `dataset_audit/reports/RESEARCH_AUDIT.md` | Verified against `dataset_audit/burst_clustering/source_image_groups.csv` |
| Duplicate pairs (`2,422` `_1.._7` offline variants, Cat A/B burst pairs, `40` Cat C borderline pairs) | `dataset_audit/duplicate_detection/suspected_duplicate_pairs.csv` | Verified offline audit (`DATASET_FORENSIC_AUDIT.md`) |
| Primary manifest (`2,094` originals, `1,970` conservative clusters) & Exploratory manifest (`9` Potassium Deficiency originals, `8` clusters) | `manifests/cleaned_dataset.csv`, `manifests/potassium_exploratory_manifest.csv`, `manifests/original_images.csv`, `manifests/burst_clusters.csv`, `manifests/excluded_images.csv` | `manifests/generate_leakage_free_splits.py` |
| Five-fold `StratifiedGroupKFold` rotations (`10,470` rows, 0 group leakage) | `manifests/fold_splits/five_fold_assignments.csv`, `manifests/fold_splits/cross_validation_splits.csv`, `manifests/fold_splits/split_metadata.json`, `dataset_audit/validation/SPLIT_VALIDATION_REPORT.md` | `manifests/verify_leakage.py` |

## 3. Manuscript Tables & Derived Metrics

| Manuscript Artifact | Source Artifact(s) in Repo | Regenerating Script |
|---|---|---|
| Architecture Comparison (Table: fold-avg Mean ± SD, 15-run min/max, inter-seed SD, OOF 3-seed ensemble) | `evaluation/metrics/architecture_test_summary.csv`, `results/tables/architecture_test_summary.csv`, `evaluation/metrics/test_60_runs_summary.csv` | `evaluation/statistical_analysis.py` |
| Cluster-Bootstrap 95% CIs ($B=2,000$ over `1,970` clusters) | `evaluation/bootstrap/cluster_bootstrap_ci.csv`, `evaluation/bootstrap/cluster_bootstrap_full.json`, `results/tables/cluster_bootstrap_ci.csv` | `evaluation/statistical_analysis.py` |
| Per-Class Performance (Precision, Recall, F1, OvR ROC-AUC) | `evaluation/metrics/per_class_test_summary.csv`, `results/tables/per_class_test_summary.csv` | `evaluation/statistical_analysis.py` |
| Pooled Confusion Matrices | `evaluation/confusion_matrices/pooled_confusion_matrices.json` | `evaluation/statistical_analysis.py` |
| All-6 Pairwise Comparisons (Obuchowski 1998 Clustered McNemar + Naive McNemar + Holm–Bonferroni + Paired $\Delta$ CIs) | `evaluation/statistical_tests/pairwise_all6_obuchowski.csv`, `evaluation/statistical_tests/pairwise_mcnemar_holm.csv`, `results/tables/pairwise_all6_obuchowski.csv` | `evaluation/extra_rigor_checks.py`, `evaluation/statistical_analysis.py` |
| Class-Imbalance Mitigation (Fold-$k$ val $\tau^*$, $\tau=0.50$, $\tau=1.00$, ResNet18 `effective_ce`, & paired $\Delta$ CIs) | `imbalance_mitigation/logit_adjustment/imbalance_mitigation_summary.csv`, `imbalance_mitigation/logit_adjustment/imbalance_mitigation_results.json`, `evaluation/bootstrap/imbalance_paired_diff_cis.csv`, `results/tables/imbalance_mitigation_summary.csv`, `results/tables/imbalance_paired_diff_cis.csv` | `imbalance_mitigation/imbalance_mitigation_analysis.py`, `evaluation/extra_rigor_checks.py` |
| Category C Borderline Split Sensitivity & Intra-Cluster Agreement | `evaluation/metrics/cat_c_sensitivity.csv`, `results/tables/cat_c_sensitivity.csv` | `evaluation/extra_rigor_checks.py` |
| Quantitative Grad-CAM Leaf-Foreground Energy & Spatial Enrichment | `explainability/gradcam/gradcam_audit_results.json` | `explainability/gradcam/gradcam_and_potassium.py` (requires raw images + `.pth` locally) |
| Potassium Deficiency Exploratory Closed-Set & LOCO Evaluation (`9` images, `8` clusters) | `open_set_evaluation/potassium_deficiency/potassium_exploratory_results.json` | `explainability/gradcam/gradcam_and_potassium.py` (requires raw images + `.pth` locally) |
| Complexity, Parameter Counts, Checkpoints Sizes, MPS & CPU Latencies | `benchmarking/computational_complexity/latency_and_complexity.csv`, `benchmarking/latency/latency_and_complexity.json`, `results/tables/latency_and_complexity.csv` | `benchmarking/latency/latency_and_complexity.py` |

## 4. Manuscript Figures

| Figure | Repo Location | Regenerating Script | Public Availability Note |
|---|---|---|---|
| Figure 1: Training & validation convergence curves | `results/figures/fig1_training_curves.{pdf,png}` | `supplementary/generate_springer_figures.py` | Fully regenerable from committed `results/metrics/ce/` logs |
| Figure 2: Pooled 3-seed OOF confusion matrices | `results/figures/fig2_confusion_matrices.{pdf,png}` | `supplementary/generate_springer_figures.py` | Fully regenerable from `evaluation/confusion_matrices/` |
| Figure 3: Per-class F1 & recall breakdown | `results/figures/fig3_per_class_f1.{pdf,png}` | `supplementary/generate_springer_figures.py` | Fully regenerable from `evaluation/metrics/per_class_test_summary.csv` |
| Figure 4: Macro OvR ROC curves | `results/figures/fig4_roc_curves.{pdf,png}` | `supplementary/generate_springer_figures.py` | Fully regenerable from committed `results/metrics/ce/` `test_predictions.csv` |
| Figure 5: Accuracy–Latency–GFLOPs Pareto frontier | `results/figures/fig5_efficiency_pareto.{pdf,png}` | `supplementary/generate_springer_figures.py` | Fully regenerable from `evaluation/metrics/` + `benchmarking/` |
| Figure 6: Grad-CAM sample visualizations | **Omitted from public repo** | `explainability/gradcam/gradcam_and_potassium.py` | Contains raw Tomato-Village leaf image crops; excluded because upstream dataset declares no redistribution license. Quantitative JSON metrics are published in `explainability/gradcam/gradcam_audit_results.json`. |
| Figure 7: Class-imbalance mitigation comparison | `results/figures/fig7_imbalance_mitigation.{pdf,png}` | `imbalance_mitigation/generate_imbalance_figure.py` | Fully regenerable from `imbalance_mitigation/logit_adjustment/imbalance_mitigation_results.json` |
