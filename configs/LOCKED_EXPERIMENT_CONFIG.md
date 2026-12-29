# Locked Experiment V2 Configuration & Statistical Protocol

**Status:** **APPROVED & LOCKED** (Prompt 7 Finalization — ready for primary training upon explicit launch instruction).  
**Scope:** Seven-class leakage-free benchmark (`2,094` EXIF-verified original photographs grouped into `1,970` conservative `Cat A+B+C` clusters; `Pottassium Deficiency` isolated separately in `potassium_exploratory_manifest.csv`).

---

## 1. Locked Primary Benchmark Configuration

### 1.1 Settings Inherited Directly from Manuscript & Approved Experimental Protocol
| Parameter | Locked Value | Source Reference |
|---|---|---|
| Evaluated Architectures | `MobileNetV3-Large`, `EfficientNet-B0`, `ResNet18`, `DenseNet121` | Manuscript §III-C; Protocol §5.2 |
| Primary Classes | `7` (`Early_blight`, `Healthy`, `Late_blight`, `Leaf Miner`, `Magnesium Deficiency`, `Nitrogen Deficiency`, `Spotted Wilt Virus`) | Protocol §1 (Alternative C) |
| Cross-Validation Partition | Fixed 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `conservative_group_id` | `experiment_v2/splits/` |
| Outer-Fold Rotation | Fold $k \to \text{test}$, Fold $(k \bmod 5) + 1 \to \text{val}$, remaining 3 folds $\to \text{train}$ | Protocol §5.1 |
| Training Seeds | `42`, `123`, `2026` (identical split assignments across all seeds and models) | Protocol §5.1 (`60` primary runs) |
| Input Resolution & Eval Crop | `224 × 224` (`Resize(256) -> CenterCrop(224)` for val/test) | Manuscript §III-B; Protocol §5.3 |
| Training-Only Augmentation | `RandomResizedCrop(224, (0.8, 1.0))`, `RandomHorizontalFlip(0.5)`, `RandomRotation(15)`, `ColorJitter(0.2, 0.2, 0.2)`, ImageNet Normalize, `RandomErasing(0.2)` | Manuscript §III-B; Protocol §5.3 |
| Batch Size | `16` | `outputs/config_*.json`; Protocol §5.2 |
| Epoch Schedule | `15` max epochs (`5` frozen backbone + `10` full fine-tuning) | Manuscript §IV-A; Protocol §5.2 |
| Optimizer & Learning Rates | `Adam`; Phase 1 $\eta_1 = 1 \times 10^{-3}$, Phase 2 $\eta_2 = 1 \times 10^{-4}$ (fresh optimizer instantiated at Epoch 6) | Manuscript §IV-A; Protocol §5.2 |
| Learning-Rate Scheduler | `CosineAnnealingLR` (`eta_min_phase1 = 1e-6`, `eta_min_phase2 = 1e-7`) | Original `train.py`; Manuscript §IV-B |
| Added Classifier Dropout | `0.3` (`nn.Dropout(p=0.3)` before final `nn.Linear(..., 7)`) | Original `models.py`; Manuscript §III-C |
| Checkpoint Selection | Best validation Macro F1-score (`val_f1_macro`, `delta = 1e-4`) | Manuscript §IV-A; Protocol §5.2 |
| Compute Hardware & Precision | Apple Silicon MPS (`torch.device('mps')` when available), FP32 precision | Protocol §5 & §7 |

### 1.2 Newly Approved / Updated Implementation Decisions (Prompt 7)
| Parameter | Approved Value | Previous / Original Value | Rationale for Change / Lock |
|---|---|---|---|
| `weight_decay` | `0.0` | Implicit `0.0` in original `Adam(...)` | Unspecified in prior manuscript; locked explicitly to `0.0` for faithful baseline comparability without altering effective step sizes |
| `early_stopping_patience` | `10` | `5` in original `train.py` / manuscript | Original `patience=5` truncated `DenseNet121` at Epoch 9; combined with `start_epoch=6` over 15 epochs, `patience=10` guarantees all 4 CNNs complete 15 epochs comparably (Protocol §5.2) |
| `early_stopping_start_epoch` | `6` | Epoch `1` in original `train.py` | Prevents frozen Phase-1 epochs from triggering early termination prior to Phase-2 fine-tuning |
| Phase-1 Backbone BatchNorm | Kept in `eval()` mode throughout Phase 1 (`freeze_backbone_bn_in_phase1=True`); restored to `train()` in Phase 2 | Unintentionally left in `train()` mode in original `train.py` | Prevents ImageNet `running_mean`/`running_var` in frozen feature extractors from drifting onto the 16-sample training batches while weights are frozen |
| `num_workers` | `0` | `0` in original `train.py` | Preserves single-process deterministic execution on Apple MPS |
| Primary Loss & Imbalance Policy | `"ce"` baseline (`effective_ce`, $\beta=0.999$, strictly a separate controlled ablation) | Unweighted `CrossEntropyLoss`; `weighted_ce`/`weighted_sampler` tested in draft | Keeps primary benchmark clean while evaluating a single damped class-imbalance ablation without multiplying training cost ($240 \to 60+60$ runs); `weighted_ce` and `weighted_sampler` retired |
| Test-Set Isolation | `--skip_test_eval` default during training; explicit `evaluate.py` only after `training_complete.json` freeze check | `evaluate_test=True` auto-ran inside original draft `train.py` | Prevents premature access to held-out test metrics; SHA-256 verification ensures test evaluation only inspects frozen finalized checkpoints |

---

## 2. Architecture-Specific Specifications & Transparent Differences

All four architectures use official `torchvision` (`0.28.0`) ImageNet-pretrained weights (with hard failure on load error—zero random-init fallback):

| Architecture (`model_name`) | Weight Enum Identifier | Classifier Structure (`num_classes=7`) | Phase-1 Trainable Params | Total Params (FP32 MB) |
|---|---|---|---:|---:|
| `mobilenet_v3_large` | `MobileNet_V3_Large_Weights.IMAGENET1K_V2` | Retained canonical `classifier[0..2]` (`Linear(960->1280) + Hardswish + Dropout(0.2)`) + replaced `classifier[3]` (`Dropout(0.3) + Linear(1280, 7)`) | 1,239,047 | 4,210,999 (16.06 MB) |
| `efficientnet_b0` | `EfficientNet_B0_Weights.IMAGENET1K_V1` | Replaced `classifier` with `Dropout(0.3) + Linear(1280, 7)` | 8,967 | 4,016,515 (15.32 MB) |
| `resnet18` | `ResNet18_Weights.IMAGENET1K_V1` | Replaced `fc` with `Dropout(0.3) + Linear(512, 7)` | 3,591 | 11,180,103 (42.65 MB) |
| `densenet121` | `DenseNet121_Weights.IMAGENET1K_V1` | Replaced `classifier` with `Dropout(0.3) + Linear(1024, 7)` | 7,175 | 6,961,031 (26.55 MB) |

**Documented Fair-Comparison Disclosure:**
- `MobileNetV3-Large` preserves its standard two-layer `960 -> 1280 -> 7` classifier projection (trainable in Phase 1), yielding `1,239,047` Phase-1 trainable parameters (`~138×`–`345×` more than the single linear layer of the other three models) and sequential `Dropout(0.2)` + `Dropout(0.3)` layers, as well as `IMAGENET1K_V2` pretraining weights (`IMAGENET1K_V1` for the other three). Both match the original repository (`models.py`) and official `torchvision` defaults and must be explicitly disclosed in the manuscript.

---

## 3. Imbalance Handling Policy (Baseline vs. Controlled Ablation)

- **Primary Experiment (`60` runs):** `imbalance_strategy = "ce"` (ordinary unweighted `CrossEntropyLoss`) across `4 models × 5 folds × 3 seeds`.
- **Controlled Ablation (separate run directory):** `imbalance_strategy = "effective_ce"` with `effective_beta = 0.999`, using identical folds, seeds, architectures, schedule, and Phase-1 BatchNorm behavior. Class weights are computed **exclusively** from the active training fold's class counts and normalized to mean `1.0`. Selection/comparison between `ce` and `effective_ce` must be made on Validation Macro F1 / validation minority recall, never test metrics.

---

## 4. Statistical Analysis & Aggregation Safeguards

The 5-fold × 3-seed design produces `15` trained checkpoints per architecture (`60` total). Because outer training partitions overlap on `2/3` of training folds and seeds share identical data splits, **the 15 runs are NOT 15 independent test datasets**. Analysis must follow these strict rules:

1. **Across-Fold Summary ($n = 5$ Folds):** First average metrics across the 3 training seeds (`42, 123, 2026`) within each outer fold to obtain 5 fold-level values, then report `mean ± SD` across the 5 folds. **Do not treat across-fold SDs as independent-sample confidence intervals** (overlapping training sets correlate fold errors).
2. **Inter-Seed Variability ($n = 3$ Seeds):** Report the cross-seed SD (computed per fold and averaged, or across the 3 pooled OOF evaluations) separately to quantify stochastic optimization/augmentation variance.
3. **Pooled Out-of-Fold (OOF) Predictions ($N = 2,094$ Held-Out Images across $G = 1,970$ Clusters):**
   - Each outer test fold is disjoint; pooling `test_predictions.csv` across Folds `1..5` evaluates every image in the 7-class benchmark once.
   - Because each held-out image $i$ has 3 predicted probability vectors $\mathbf{p}_{i}^{(42)}, \mathbf{p}_{i}^{(123)}, \mathbf{p}_{i}^{(2026)}$ from the 3 seeds, **primary pooled OOF metrics** (Macro F1, Balanced Accuracy, Accuracy, OvR ROC-AUC, and confusion matrix) are computed from the **seed-averaged softmax probability vector** $\bar{\mathbf{p}}_i = \frac{1}{3}\sum_{s \in \{42,123,2026\}} \mathbf{p}_i^{(s)}$ with predicted class $\hat{y}_i = \arg\max_c \bar{p}_{i,c}$. Per-seed pooled OOF metrics (`mean ± SD` across the 3 seeds) will also be reported for transparency.
4. **Uncertainty Estimation (Cluster Bootstrap):** Compute 95% confidence intervals via cluster bootstrap ($B = 2,000$ resamples drawn with replacement over **`conservative_group_id`** `CONS_GRP_0001..CONS_GRP_1970`, never over individual images) on the seed-averaged pooled OOF predictions so same-burst images stay correlated.
5. **Paired Model Comparisons:** Compare pairs of architectures on the **exact same $N = 2,094$ pooled OOF images** using:
   - Exact/asymptotic **McNemar's test** on seed-averaged binary correctness (or per-seed consensus correctness) and **paired cluster-bootstrap difference CIs** (resampling `conservative_group_id`) for $\Delta\text{Macro F1}$ and $\Delta\text{Balanced Accuracy}$, applying **Holm-Bonferroni correction** ($\alpha = 0.05$) across all 6 pairwise comparisons.
