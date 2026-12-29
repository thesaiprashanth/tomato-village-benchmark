# Leakage-Free Benchmarking of Deep Convolutional Networks for Tomato Leaf Disease Classification

> **Companion Research Repository** for:
> *"Leakage-Free Comparative Evaluation and Explainability Analysis of Transfer Learning Convolutional Neural Networks for Tomato Leaf Disease and Nutrient Deficiency Classification"*
> *(Authors: Sai Prashanth M, Mohan M — Department of Computer Science and Engineering (AI & ML), SRM Institute of Science and Technology, Ramapuram Campus, Chennai, India)*

[![Python 3.12.6](https://img.shields.io/badge/Python-3.12.6-blue.svg)](https://www.python.org/downloads/release/python-3126/)
[![PyTorch 2.16.0](https://img.shields.io/badge/PyTorch-2.16.0-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT & CC BY 4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-green.svg)](LICENSE)

---

## 1. Abstract

Supervised plant-disease benchmarks frequently overestimate generalization when offline-augmented variants or burst photographs from the same specimen cross train/validation/test boundaries. A forensic audit of the public **Tomato-Village** dataset (`4,525` image files) reveals that **2,422 files** are `_1`..`_7` offline-augmented variants scattered across partitions—leaking **100% (282 / 282)** of held-out test samples in five augmented classes back to training or validation stems—alongside near-duplicate same-session camera bursts. Eliminating all offline variants yields **2,103 original camera captures**, isolating **9 Potassium Deficiency captures (8 clusters)** into an exploratory open-set stress test and grouping **2,094 primary 7-class images** into **1,970 conservative burst clusters**. Under leak-free five-fold `StratifiedGroupKFold` across three independent seeds (`60` baseline runs spanning MobileNetV3-Large, EfficientNet-B0, ResNet18, and DenseNet121) plus a 15-run `effective_ce` ResNet18 ablation and post-hoc logit prior adjustment, DenseNet121 achieves the highest fold-averaged Macro F1 (`0.6492 ± 0.0272`; 3-seed OOF ensemble `0.6697`, accuracy `81.71%`). Obuchowski cluster-adjusted McNemar tests (`Holm–Bonferroni`) show no statistically significant pairwise accuracy differences at $\alpha = 0.05$, reframing architecture choice around compute–latency–recall trade-offs (`3.18–11.89 ms` MPS forward latency; `4.27–13.72 ms` end-to-end JPEG latency).

## 2. Research Motivation

- Existing multi-class tomato leaf benchmarks derived from `Tomato-Village` report single-split accuracies above 90% without verifying stem or perceptual-hash independence between `train`, `val`, and `test`.
- When offline augmentations (`_1.._7`) of the same leaf photo appear in multiple splits, neural networks memorize leaf geometry, background creases, and lighting rather than pathological symptoms.
- This repository publishes the full forensic audit, leakage-free manifests, reproducible 60-run + 15-run experimental outputs, cluster-aware statistical code, Grad-CAM quantitative foreground audit, open-set Potassium Deficiency stress test, and edge latency profiling scripts.

## 3. Main Contributions

1. **Forensic Dataset Audit & Leakage-Free Splits:** Identifies 2,422 cross-split `_1.._7` offline variants, merges EXIF/perceptual-hash camera bursts and 40 borderline Category C pairs into `1,970` conservative groups over `2,094` primary 7-class captures, and provides automated zero-leakage verification (`manifests/verify_leakage.py`).
2. **Rigorous Multi-Seed Grouped CV Benchmark (`60` Baseline + `15` Ablation Runs):** Evaluates MobileNetV3-Large, EfficientNet-B0, ResNet18, and DenseNet121 under identical two-phase transfer learning (`5` frozen epochs with backbone `BatchNorm` in `eval()` + `10` fine-tuning epochs) across `5` folds × `3` seeds (`42, 123, 2026`).
3. **Cluster-Aware Inference:** Implements cluster-bootstrap confidence intervals ($B=2,000$ over `1,970` groups), Obuchowski (1998) cluster-adjusted McNemar testing with empirical design-effect estimation, and Holm–Bonferroni correction (`evaluation/`).
4. **Controlled Class-Imbalance Analysis:** Compares post-hoc logit adjustment (selecting $\tau^*$ strictly on fold $k$'s validation split, plus fixed $\tau \in \{0.50, 1.00\}$) across all 4 CNNs and effective-number cross-entropy ($\beta=0.999$) on ResNet18 (`imbalance_mitigation/`).
5. **Explainability, Open-Set Fragility & Apple Silicon Profiling:** Quantifies Grad-CAM leaf-foreground energy vs. spatial enrichment (`explainability/`), evaluates out-of-distribution misrouting & Leave-One-Cluster-Out (LOCO) nearest-centroid recall on Potassium Deficiency (`open_set_evaluation/`), and benchmarks forward vs. end-to-end latency on Apple Silicon MPS and CPU (`benchmarking/`).

## 4. Dataset Description & Leakage Findings

Raw dataset source: [`mamta-joshi-gehlot/Tomato-Village`](https://github.com/mamta-joshi-gehlot/Tomato-Village) (Gehlot et al., *Multimedia Systems*, 2023; `4,525` images + `1` `desktop.ini` file). Note: raw images are **not redistributed** here (`docs/data_availability.md`).

| Class | Raw Train / Val / Test (Total) | Originals Kept | Excluded `_1.._7` Variants | Conservative Burst Clusters | Role in Benchmark |
|---|---:|---:|---:|---:|---|
| `Early_blight` | 347 / 99 / 50 (496) | 62 | 434 | 58 | Primary (7-class) |
| `Healthy` | 151 / 43 / 22 (216) | 216 | 0 | 198 | Primary (7-class) |
| `Late_blight` | 632 / 180 / 92 (904) | 113 | 791 | 98 | Primary (7-class) |
| `Leaf Miner` | 716 / 204 / 104 (1,024) | 1,024 | 0 | 969 | Primary (7-class) |
| `Magnesium Deficiency` | 654 / 187 / 95 (936) | 117 | 819 | 108 | Primary (7-class) |
| `Nitrogen Deficiency` | 251 / 72 / 37 (360) | 45 | 315 | 44 | Primary (7-class) |
| `Spotted Wilt Virus` | 361 / 103 / 53 (517) | 517 | 0 | 495 | Primary (7-class) |
| `Pottassium Deficiency` | 50 / 14 / 8 (72) | 9 | 63 | 8 | **Exploratory Open-Set / LOCO** |
| **Total** | **3,162 / 902 / 461 (4,525)** | **2,103** | **2,422** | **1,978** (`1,970` + `8`) | |

*(See `dataset_audit/` and `docs/dataset_protocol.md` for EXIF capture analysis, dHash/pHash thresholds, and the 40 Category C borderline merges.)*

## 5. Experimental Methodology & Architecture Details

- **Splitting (`manifests/fold_splits/`):** Fixed 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `conservative_group_id`. Every outer fold uses 3 train / 1 validation / 1 test fold; held-out test partitions remain isolated until after checkpoint freezing (`--skip_test_eval` default).
- **Two-Phase Schedule (`configs/LOCKED_EXPERIMENT_CONFIG.md`):** Batch size `16`, `224×224` input, `Adam`, `weight_decay=0.0`, `CosineAnnealingLR`, checkpoint selected strictly by validation Macro F1, `early_stopping_patience=10` starting at Epoch 6 (`15` epochs max):
  - **Phase 1 (Epochs 1–5):** Frozen backbone parameters (`lr=1e-3`, `eta_min=1e-6`), **backbone BatchNorm layers locked in `eval()`** so running statistics do not drift on frozen features.
  - **Phase 2 (Epochs 6–15):** Full network fine-tuning (`lr=1e-4`, `eta_min=1e-7`) with BatchNorm restored to `train()`.
- **Documented Model-Specific Asymmetries (`training/models.py`):**
  - `MobileNetV3-Large` uses `MobileNet_V3_Large_Weights.IMAGENET1K_V2` and retains its canonical `Linear(960->1280) + Hardswish + Dropout(0.2)` projection (`1,239,047` Phase-1 trainable params; `4,210,999` total).
  - `EfficientNet-B0`, `ResNet18`, and `DenseNet121` use `IMAGENET1K_V1` weights (`4,016,515`, `11,180,103`, `6,961,031` total params; `8,967`, `3,591`, `7,175` Phase-1 trainable params) with `Dropout(0.3) + Linear`.

## 6. Primary Benchmark & Latency Summary

| Architecture | Fold-Avg Val F1 | Fold-Avg Test F1 | Fold-Avg Test Acc | 3-Seed OOF F1 [95% Cluster-Boot CI] | OOF Acc | OOF Bal Acc | OOF ROC-AUC | GFLOPs | MPS Fwd / E2E (ms) | CPU Fwd / E2E (ms) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **DenseNet121** | 0.6754 ± 0.0441 | **0.6492 ± 0.0272** | **80.75% ± 1.56%** | **0.6697** [0.6342, 0.7010] | **81.71%** | **64.49%** | **0.9577** | 5.67 | 11.89 / 13.72 | 51.97 / 52.97 |
| **ResNet18** | 0.6679 ± 0.0289 | 0.6272 ± 0.0161 | 78.84% ± 1.90% | 0.6516 [0.6178, 0.6816] | 80.52% | 62.98% | 0.9440 | 3.63 | 4.39 / 5.72 | 19.67 / 20.05 |
| **EfficientNet-B0** | 0.6379 ± 0.0185 | 0.6297 ± 0.0144 | 80.23% ± 1.92% | 0.6394 [0.6064, 0.6695] | 81.09% | 63.06% | 0.9451 | 0.77 | 4.63 / 5.93 | 14.95 / 16.06 |
| **MobileNetV3-Large** | 0.6400 ± 0.0321 | 0.6267 ± 0.0287 | 79.47% ± 1.98% | 0.6321 [0.5957, 0.6662] | 79.94% | 60.29% | 0.9437 | **0.43** | **3.18 / 4.27** | **8.46 / 9.11** |

- **All-6 Pairwise Obuchowski Clustered McNemar Tests (`evaluation/statistical_tests/pairwise_all6_obuchowski.csv`):** Design effects `DEFF = 1.045–1.115`. Strongest nominal accuracy gap (`DenseNet121` vs `MobileNetV3-Large`, `+1.77%`, 95% CI `[+0.48%, +3.01%]`, $\Delta\text{Macro F1}=+0.0376$ `[+0.0092, +0.0655]`, `p_ob = 0.0135`) becomes `p_holm_obuchowski = 0.0810` after Holm–Bonferroni correction (`> 0.05` across all 6 pairs).
- **Class-Imbalance Analysis (`imbalance_mitigation/`):** Rare `Early_blight` (`62` originals) suffers low baseline recall (`6.5%–17.7%`). Post-hoc logit adjustment with fold-$k$ validation-tuned $\tau^*$ improves balanced accuracy across all four models (`+0.80` to `+5.73` percentage points) while reducing raw accuracy (`-0.43%` to `-1.77%`); fixed $\tau=0.50$ pushes DenseNet121 balanced accuracy to `69.13%` (OOF F1 `0.6724`), while $\tau=1.00$ degrades precision. On ResNet18 (`effective_ce`, $\beta=0.999$), Early Blight recall nearly doubles (`14.5% -> 27.4%`, paired $\Delta = +12.9\%$ `[+5.6%, +22.1%]`) and balanced accuracy rises `+3.75%` (`[+1.55%, +6.00%]`, $p_{\text{Ob}}=9.57 \times 10^{-4}$), though overall accuracy drops `-2.24%` (`80.52% -> 78.27%`). *Note: `effective_ce` was trained on M2 Air (PyTorch 2.13.0) rather than M5 Pro (PyTorch 2.16.0); all evaluations ran on M2 Air under PyTorch 2.16.0.*
- **Grad-CAM Foreground Audit (`explainability/gradcam/gradcam_audit_results.json`):** Mean CAM energy on segmented leaf foreground ranges from `69.6%` (`ResNet18`) to `83.1%` (`MobileNetV3-Large`) for correct Fold-1 predictions (enrichment `1.80x–2.24x`), establishing leaf-region focus rather than lesion-level localization.
- **Potassium Deficiency Exploratory Open-Set / LOCO (`open_set_evaluation/`):** Closed-set 7-class CNNs misroute all 9 originals (`45/45` fold predictions) with high false confidence (`mean 0.6752–0.8201`, peaking at `0.9993`). Under 8-cluster LOCO cosine nearest-centroid classification, Potassium recall remains low (`17.8%–37.8%`), confirming severe sample scarcity.

## 7. Repository Structure

```text
tomato-village-benchmark/
├── README.md, LICENSE, CITATION.cff, requirements.txt, environment.yml
├── configs/                # ExperimentConfig schema, locked protocol & per-model JSONs
├── dataset_audit/          # Provenance reports, duplicate pairs, burst clusters, validation
├── manifests/              # Original/cleaned/excluded/cluster CSVs & 5-fold splits + verify_leakage.py
├── training/               # Two-phase training pipeline, Colab setup, 14-test suite & legacy archive
├── evaluation/             # Evaluation scripts, pooled metrics, CIs, Obuchowski McNemar & unit tests
├── imbalance_mitigation/   # Effective-CE ResNet18 15 runs, logit adjustment outputs & Fig 7 script
├── explainability/gradcam/ # Quantitative Grad-CAM foreground audit script & JSON results
├── open_set_evaluation/    # Exploratory Potassium Deficiency closed-set & LOCO JSON results
├── benchmarking/           # MPS/CPU latency, GFLOPs, hardware feasibility report
├── results/                # 60 CE non-.pth run records, tables, Figures 1-5 & 7, provenance
├── supplementary/          # Publication figure regeneration script (generate_springer_figures.py)
└── docs/                   # Detailed methodology, reproduction, data/code availability & readiness
```

## 8. Installation, Data Acquisition & Quick Verification

```bash
git clone https://github.com/thesaiprashanth/tomato-village-benchmark.git
cd tomato-village-benchmark
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Verify leakage-free manifests, statistical tests, and regenerate Figures 1–5 & 7 without downloading raw images or retraining models:**
```bash
python manifests/verify_leakage.py
python evaluation/test_statistical_methods.py
python -m unittest discover -s training/tests -v
python evaluation/statistical_analysis.py
python evaluation/extra_rigor_checks.py
python imbalance_mitigation/imbalance_mitigation_analysis.py
python imbalance_mitigation/generate_imbalance_figure.py
python supplementary/generate_springer_figures.py
```

To obtain the raw dataset from upstream [`mamta-joshi-gehlot/Tomato-Village`](https://github.com/mamta-joshi-gehlot/Tomato-Village) and run local image-backed verification or training, follow `docs/data_availability.md` and `docs/reproduction_guide.md`.

## 9. Key Limitations

1. **Moderate sample size & severe class imbalance:** `2,094` originals across 7 classes with only `45` Nitrogen Deficiency and `62` Early Blight captures leads to high inter-fold variance on rare classes.
2. **Potassium Deficiency exclusion:** With only `8` conservative clusters (`9` photos), held-out fold evaluation is statistically underpowered; treated strictly as exploratory.
3. **White-paper detached-leaf acquisition:** Tomato-Village photographs detached leaves on light backgrounds, not in-field foliage under occlusion; latency figures measure Apple Silicon MPS/CPU forward and Pillow-JPEG times rather than Android/iOS NPUs.
4. **Checkpoints & hardware:** The `75` `.pth` checkpoints are omitted from Git (`docs/code_availability.md`), and the 15 `effective_ce` runs were trained on M2 Air (`PyTorch 2.13.0`) rather than M5 Pro (`PyTorch 2.16.0`), though evaluated uniformly under `PyTorch 2.16.0`.

## 10. Citation

If you use this codebase, audit manifests, or derived outputs, please cite both this benchmark (`CITATION.cff`) and the original Tomato-Village dataset publication:

- **Dataset citation:** Gehlot, M., Saxena, R. K., & Gandhi, G. C. (2023). *Tomato-Village: A dataset for end-to-end tomato disease detection in a real-world environment*. Multimedia Systems, 29, 3305–3328. DOI: `10.1007/s00530-023-01158-y`
- **Software citation:** See [`CITATION.cff`](CITATION.cff) for BibTeX/CFF metadata.
