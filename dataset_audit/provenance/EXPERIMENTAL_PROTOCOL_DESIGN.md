# Leakage-Free Experimental Protocol Design

**Target Manuscript:** Comparative Evaluation of Transfer Learning-Based CNN Architectures for Tomato Leaf Disease Classification *(Revised for Journal of Plant Diseases and Protection, Springer Nature)*  
**Based On:** [`DATASET_FORENSIC_AUDIT.md`](file://<REPO_ROOT>/DATASET_FORENSIC_AUDIT.md), [`dataset_audit/source_image_groups.csv`](file://<REPO_ROOT>/dataset_audit/source_image_groups.csv), [`dataset_audit/class_distribution_audit.csv`](file://<REPO_ROOT>/dataset_audit/class_distribution_audit.csv), [`dataset_audit/suspected_duplicate_pairs.csv`](file://<REPO_ROOT>/dataset_audit/suspected_duplicate_pairs.csv)  
**Mode:** Strictly read-only experimental design and in-memory fold simulation. Zero dataset files, CSVs, scripts, or checkpoints were modified, and zero models were trained.

---

## 1. Recommended Primary Research Design

**Recommended Design:** **Alternative C — Seven-Class Leakage-Free Primary Benchmark + Separate Exploratory Few-Shot Analysis of Potassium Deficiency**, evaluated using **5-Fold `StratifiedGroupKFold`** on the **`2,103` original camera photographs** (excluding the `2,422` offline `_1.._7` augmented variants from partitioning and evaluation) grouped conservatively by **`Cat A+B+C` burst cluster (`1,978` total clusters; `1,970` across the 7 primary classes)**, across **3 independent training seeds (`42, 123, 2026`)**.

### Summary of Scope
- **Primary Quantitative Benchmark (7 Classes, `2,094` original photos / `1,970` conservative burst clusters):** Evaluates `Early_blight`, `Healthy`, `Late_blight`, `Leaf Miner`, `Magnesium Deficiency`, `Nitrogen Deficiency`, and `Spotted Wilt Virus`. Every class has at least **`44` independent source leaf clusters** (`8–9` independent test clusters per fold).
- **Secondary Exploratory Analysis (`Potassium Deficiency`, `9` original photos / `8` burst clusters):** Evaluates `Potassium Deficiency` separately under an explicit 8-class stress-test / few-shot probe without contaminating the 7-class early-stopping criterion or main comparative statistics.

---

## 2. Comparison of the Three Candidate Experimental Designs

| Dimension | Alternative A: 7-Class Only (Exclude Potassium Deficiency) | Alternative B: 8-Class Grouped CV (Potassium Treated as Few-Shot) | Alternative C: 7-Class Primary Benchmark + Exploratory Potassium Analysis *(Recommended)* |
|---|---|---|---|
| **Independent Sample Adequacy** | High (`min = 44` clusters in `Nitrogen Deficiency`; `8–9` per fold). | Broken for `Potassium Deficiency` (`8` clusters → `1–2` test clusters/fold, `min_val = 1`). | Primary benchmark has `min = 44` clusters; `n=8` class isolated cleanly. |
| **Early-Stopping Stability** | Stable: Validation Macro F1 averages across 7 classes each having `>= 8` validation leaves. | **Unstable:** A single validation leaf flip in `Potassium Deficiency` (`n=1` val leaf) swings its F1 by `0.67–1.00` and shifts total Validation Macro F1 by **`±0.08–0.125`**, corrupting checkpoint selection for *all* 8 classes. | Primary 7-class models have stable Validation Macro F1 selection; 8-class instability is explicitly measured and documented as an exploratory finding. |
| **Statistical Validity** | Valid per-class CIs, pooled out-of-fold McNemar tests, and `mean ± SD`. | Invalid statistical inference on `Potassium Deficiency` (`n=8` clusters across entire dataset); inflates Macro F1 variance across all models. | Statistically rigorous primary comparison + transparent exploratory reporting of the rare-class bottleneck. |
| **Continuity with Tomato-Village** | Drops 1 of 8 published classes, which reviewers familiar with Tomato-Village may question unless explained. | Retains all 8 classes, but primary comparative rankings become sensitive to 1–2 Potassium leaves. | **Best of both:** Explains *why* `Potassium Deficiency` (`n=8` leaves) cannot support parametric comparison while still evaluating it transparently in a dedicated section. |
| **Suitability for Springer Nature JPDP** | Good, provided removal is rigorously justified. | Poor if presented as a standard 8-class comparison without separating `n=8` instability. | **Highest suitability:** Demonstrates methodological rigor, statistical discipline, and practical agricultural awareness of data scarcity. |

---

## 3. Fold-Level Class Distribution Validation (`StratifiedGroupKFold`, `n_splits = 5`)

Simulations were executed in-memory using `sklearn.model_selection.StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on the original EXIF-verified photographs (`2,103` total across 8 classes; `2,094` across 7 classes). Every simulation verified **zero cluster overlap (`0%` leakage)** between train and test folds.

### 3.1 Measured 8-Class Simulation (`Cat A+B`: `2,017` clusters / `2,103` original images)

| Class | Fold 1 `(G / Img)` | Fold 2 `(G / Img)` | Fold 3 `(G / Img)` | Fold 4 `(G / Img)` | Fold 5 `(G / Img)` | Total `(G / Img)` | 3-Way Rotation `min Train / min Val / Test` (Groups) |
|---|---:|---:|---:|---:|---:|---:|---|
| `Early_blight` | 12 / 12 | 11 / 12 | 12 / 13 | 12 / 13 | 11 / 12 | 58 / 62 | `34 / 11 / [11..12]` |
| `Healthy` | 40 / 43 | 40 / 43 | 41 / 44 | 40 / 43 | 40 / 43 | 201 / 216 | `120 / 40 / [40..41]` |
| `Late_blight` | 20 / 23 | 21 / 23 | 20 / 22 | 21 / 23 | 20 / 22 | 102 / 113 | `61 / 20 / [20..21]` |
| `Leaf Miner` | 198 / 205 | 198 / 205 | 199 / 205 | 198 / 204 | 199 / 205 | 992 / 1,024 | `595 / 198 / [198..199]` |
| `Magnesium Deficiency` | 21 / 23 | 22 / 24 | 22 / 24 | 22 / 23 | 21 / 23 | 108 / 117 | `64 / 21 / [21..22]` |
| `Nitrogen Deficiency` | 8 / 9 | 9 / 9 | 9 / 9 | 9 / 9 | 9 / 9 | 44 / 45 | `26 / 8 / [8..9]` |
| **`Pottassium Deficiency`** | **2 / 2** | **2 / 2** | **1 / 1** | **1 / 2** | **2 / 2** | **8 / 9** | **`4 / 1 / [1..2]`** |
| `Spotted Wilt Virus` | 102 / 104 | 101 / 103 | 100 / 103 | 100 / 103 | 101 / 104 | 504 / 517 | `301 / 100 / [100..102]` |

### 3.2 Measured 7-Class Primary Benchmark (`Cat A+B+C` Conservative Grouping: `1,970` clusters / `2,094` original images)

| Class | Fold 1 `(G / Img)` | Fold 2 `(G / Img)` | Fold 3 `(G / Img)` | Fold 4 `(G / Img)` | Fold 5 `(G / Img)` | Total `(G / Img)` |
|---|---:|---:|---:|---:|---:|---:|
| `Early_blight` | 11 / 12 | 12 / 13 | 12 / 13 | 12 / 12 | 11 / 12 | 58 / 62 |
| `Healthy` | 41 / 44 | 39 / 43 | 39 / 43 | 40 / 43 | 39 / 43 | 198 / 216 |
| `Late_blight` | 20 / 23 | 19 / 22 | 20 / 23 | 19 / 22 | 21 / 23 | 99 / 113 |
| `Leaf Miner` | 195 / 205 | 194 / 205 | 193 / 204 | 193 / 205 | 194 / 205 | 969 / 1,024 |
| `Magnesium Deficiency` | 21 / 23 | 22 / 24 | 23 / 24 | 21 / 23 | 21 / 23 | 108 / 117 |
| `Nitrogen Deficiency` | 9 / 9 | 9 / 9 | 9 / 9 | 8 / 9 | 9 / 9 | 44 / 45 |
| `Spotted Wilt Virus` | 98 / 103 | 99 / 103 | 99 / 104 | 99 / 104 | 99 / 103 | 494 / 517 |
| **Fold Total** | **395 / 419** | **394 / 419** | **395 / 420** | **392 / 418** | **394 / 418** | **1,970 / 2,094** |

### 3.3 Feasibility Conclusion from Fold Simulations
- **7-Class Design:** Every fold has **392–395** independent source groups (**418–420** photos), and even the smallest class (`Nitrogen Deficiency`) retains **`8–9` test leaves per fold** (`26–27` training clusters, `8–9` validation clusters). This is statistically adequate for 5-fold grouped cross-validation.
- **8-Class Design:** `Potassium Deficiency` (`8` clusters) drops to **`1` cluster in Folds 3 & 4** (`min_val = 1`, `min_train = 4`). Therefore, a standard 8-class grouped comparison is **not statistically defensible** as the primary benchmark and must be separated into an exploratory analysis.

---

## 4. Borderline Burst Pair (`Category C`) Handling Policy

Forensic inspection identified **40 Category C pairs** ($\Delta t \le 15\text{s}$ and `min(dHash, pHash, orient_dHash) ∈ {11, 12}`):
- Distribution: `Leaf Miner` (`23` pairs, `10` cross-split), `Spotted Wilt Virus` (`10` pairs, `5` cross-split), `Late_blight` (`4` pairs, `0` cross-split), `Healthy` (`3` pairs, `2` cross-split), and `0` in `Early_blight`, `Magnesium`, `Nitrogen`, and `Potassium Deficiency`.
- Merging all 40 `Category C` pairs into burst super-clusters changes total clusters from `2,017` (`Cat A+B`) to **`1,978` (`Cat A+B+C`)** — a difference of only `39` clusters (`1.9%`), with **zero change** to `Early_blight`, `Magnesium Deficiency`, `Nitrogen Deficiency`, or `Potassium Deficiency`.

### Policy Comparison
1. **Treat as independent (`Cat A+B`):** Retains maximum cluster granularity (`2,017`), but risks leaking up to `17` potential same-leaf re-captures (plus zoomed pairs like `Potassium 111826/111833` where framing shifted slightly).
2. **Exclude ambiguous pairs:** Dropping up to `~80` photos unnecessarily removes valid field samples from `Leaf Miner` and `Spotted Wilt Virus` and introduces selection bias against re-framed leaves.
3. **Conservative grouping (`Cat A+B+C`) + Sensitivity Analysis *(Recommended)*:**
   - **Primary analysis:** Merge `Category C` pairs conservatively (`Cat A+B+C = 1,970` 7-class clusters) so **zero** borderline burst re-captures can cross fold boundaries.
   - **Sensitivity analysis:** Re-evaluate on `Cat A+B` (`2,009` 7-class clusters) for at least the top architecture (or full suite) to verify that Macro F1 and model rankings do not change beyond expected seed variance.

---

## 5. Proposed Training and Evaluation Protocol

### 5.1 Partitioning & Seed Architecture
- **Fixed Outer 5-Fold Partition (`fold_seed = 42`):** Construct the 5 `StratifiedGroupKFold` folds once from the deduplicated manifest (`Cat A+B+C`) and freeze them across all architectures, seeds, and ablations so pairwise statistical tests remain strictly paired.
- **3-Way Fold Rotation (No Test-Set Peeking):** For outer test fold $k \in \{1..5\}$:
  - **Test Fold:** Fold $k$ (`~20%` of clusters, never touched during training or checkpoint selection).
  - **Validation Fold:** Fold $(k \bmod 5) + 1$ (`~20%` of clusters, used solely for early stopping / best-checkpoint selection).
  - **Training Folds:** Remaining 3 folds (`~60%` of clusters).
- **Three Independent Training Seeds (`seed ∈ {42, 123, 2026}`):** Control weight initialization (classifier head), training batch shuffling (`DataLoader(generator=...)`), and stochastic training augmentations (`random`, `numpy`, `torch.manual_seed`, `torch.mps.manual_seed` / `torch.cuda.manual_seed_all`).
  - Total primary runs per architecture: `5 folds × 3 seeds = 15 runs` (`60` runs across all 4 CNNs).

### 5.2 Model Standardization & Training Schedule
- **Architectures:** `MobileNetV3-Large`, `EfficientNet-B0`, `ResNet18`, `DenseNet121` (all initialized from ImageNet pretrained weights, with classifier heads accurately documented as `Dropout(0.3) + Linear` — explicitly noting `MobileNetV3-Large`'s `960 → 1280 → 8` two-stage classifier).
- **Consistent Duration:** Train **every** architecture for the exact same schedule — **15 epochs** (`Phase 1: Epochs 1–5` frozen backbone with `Adam(lr=1e-3)` + `CosineAnnealingLR(T_max=5)`; `Phase 2: Epochs 6–15` full network unfrozen with `Adam(lr=1e-4)` + `CosineAnnealingLR(T_max=10)`), **disabling premature termination** (or setting `patience = 10` on Phase 2) so no model aborts unevenly (fixing the previous 9-epoch `DenseNet121` truncation).
- **Consistent Batch Size:** `batch_size = 16` (aligned across CLI defaults, configs, and manuscript).
- **Validation-Only Selection:** Best checkpoint per `(architecture, fold, seed)` selected strictly by highest **Validation Macro F1-score** on the validation fold.

### 5.3 Augmentation & Preprocessing Policy
- **Training Folds Only (Online):** `RandomResizedCrop(224, scale=(0.8, 1.0))`, `RandomHorizontalFlip(p=0.5)`, `RandomRotation(15°)`, `ColorJitter(0.2, 0.2, 0.2)`, `ToTensor()`, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`), `RandomErasing(p=0.2)`. Offline `_1.._7` variants are **excluded** to prevent `8×` class distortion.
- **Validation & Test Folds:** Deterministic `Resize(256) → CenterCrop(224) → ToTensor() → ImageNet Normalize`.

### 5.4 Evaluation Metrics & Outputs
For every `(architecture, fold, seed)`:
- **Aggregate metrics:** Macro F1-score (primary comparative metric), Balanced Accuracy (= Macro Recall), Overall Accuracy, Macro Precision, Macro One-vs-Rest ROC-AUC (computed from softmax probabilities).
- **Per-class metrics:** Precision, Recall, F1-score, and Support for every class (`Early_blight`, `Healthy`, `Late_blight`, `Leaf Miner`, `Magnesium Deficiency`, `Nitrogen Deficiency`, `Spotted Wilt Virus`).
- **Confusion matrices & ROC curves:** Out-of-fold summed confusion matrices (normalized and raw counts) and multi-class OvR ROC curves per architecture.
- **Qualitative Explainability Check (Grad-CAM):** Generate Grad-CAM overlays on misclassified and correctly classified test samples (especially `Healthy` vs `Leaf Miner` and `Spotted Wilt Virus` vs `Late_blight`) to verify attention falls on leaf lesions/veins rather than white-paper backdrop artifacts.

### 5.5 Class-Imbalance Handling & Ablation Experiments
Under the leakage-free 7-class benchmark, class imbalance is **`22.5 : 1`** (`992 : 44` clusters, or `22.0 : 1` under `Cat A+B+C`: `969 : 44`). Conduct a controlled ablation across all 4 architectures comparing:
1. **Baseline:** Standard unweighted `CrossEntropyLoss()`.
2. **Inverse Class-Frequency Weighting (or Effective-Number Weighting $\beta = 0.999$):** Computed strictly from each training fold's class distribution (never using validation/test counts!) to test whether minority recall (`Nitrogen Deficiency`, `Early_blight`) improves without degrading majority precision.
3. **Optional Exploratory Potassium Stress Test (Alternative C Secondary Section):** Evaluate (a) 8-class grouped CV (`n=8` Potassium clusters, documenting validation F1 instability) and/or (b) cosine-similarity few-shot prototyping on frozen 7-class embeddings for `Potassium Deficiency`.

---

## 6. Statistical Analysis Plan

1. **Cross-Fold & Cross-Seed Reporting:** Report `mean ± standard deviation` across the `5 folds` (first averaging over `3 seeds` per fold to avoid pseudo-replication of folds, and separately reporting inter-seed SD across the 3 seeds).
2. **Uncertainty Intervals for Out-of-Fold Metrics:**
   - Pool out-of-fold test predictions per seed (`n = 2,094` images across `1,970` clusters).
   - Compute **cluster-bootstrap 95% confidence intervals** (`B = 2,000` bootstrap resamples drawn over **`burst_cluster_id`**, NOT individual images, to account for within-cluster correlation when a cluster contains 2 burst photos) for Macro F1, Balanced Accuracy, Accuracy, and per-class F1.
3. **Pairwise Model Comparisons:**
   - Compare every pair among the 4 architectures (6 pairwise comparisons) using **exact/asymptotic McNemar's test** on pooled out-of-fold correctness (or cluster-level permutation test on per-cluster accuracy/Macro F1 across the 5 folds), applying **Holm-Bonferroni correction** for multiple testing ($\alpha = 0.05$).
4. **Full Logging & Environment Provenance:** Fix `setup_logger()` to attach handlers to the root logger, record full epoch-by-epoch CSVs and configs for all `60` runs, and freeze exact package versions (`pip freeze`).

---

## 7. Computational Benchmarking Protocol (Apple M2 / MPS)

To replace the unsynchronized `batch_size=32` timing bug in [`utils.py`](file://<REPO_ROOT>/utils.py#L193-L237), enforce the following reproducible protocol on Apple M2 Air (macOS):

1. **Hardware & Power Conditions:** Plugged into AC power, thermal baseline stabilized, minimal background processes; record macOS version, PyTorch version, Python version, and device (`mps` and `cpu` separately).
2. **Two Separate Regimes (Never Ambiguously Divided):**
   - **Real-Time Single-Image Latency (`batch_size = 1`):** Measures actual mobile/edge diagnostic delay for 1 leaf.
   - **Batched Throughput (`batch_size = 32`):** Reports samples/sec for server/batch processing separately.
3. **Explicit Synchronization & Timing Bounds:**
   - **Warm-up:** `25` untimed forward passes (including `torch.mps.synchronize()` after warm-up).
   - **Measurement:** `200` timed iterations per model at `batch_size = 1` (with `torch.mps.synchronize()` immediately before `start = time.perf_counter()` and immediately before `end = time.perf_counter()`).
4. **Preprocessing Separation:** Measure and report **both**:
   - **Model Forward-Pass Latency** (tensor already on `mps` device).
   - **End-to-End Inference Pipeline Latency** (JPEG disk read / PIL decode + `Resize(256)` + `CenterCrop(224)` + `ToTensor` + `Normalize` + host-to-MPS transfer + synchronized forward pass).
5. **Distributional Reporting & Complexity:** Report **median (ms), IQR (25th–75th), mean ± SD, and 95th percentile (p95)** instead of a single 5-run mean. Also report **CPU-only `batch_size = 1` latency**, **total & trainable parameters**, **MACs/FLOPs** (at `1×3×224×224`), **in-memory FP32 weight size (MB)**, and **serialized `.pth` checkpoint disk size (MiB)**.

---

## 8. Methodological Limitations

1. **Detached White-Paper Backdrop:** All Tomato-Village multiclass images depict detached single leaves on plain white paper. Models trained solely on this backdrop may rely on leaf-silhouette/background contrast and have not been validated against cluttered in-situ farm canopies.
2. **Single-Region, Single-Device Acquisition Window:** All `2,103` original photos were captured on one `realme GT Master Edition` smartphone over `3` consecutive days (`2022-03-23..25`) in Rajasthan, India; cultivar, regional, and camera-sensor generalization cannot be claimed from this dataset alone.
3. **Unrecorded Plant/Plot Grouping:** While same-leaf augmented copies (`Cat A`) and burst re-captures (`Cat B+C`) are rigorously grouped, leaves picked minutes apart from the same plant cannot be linked from EXIF alone.
4. **Severe Under-Representation of `Potassium Deficiency` (`n = 8` clusters):** Only 8 independent leaves exist, preventing statistically powered 8-class generalization claims without new data collection.
5. **M2 Air MPS vs. Field Edge Hardware:** Synchronized MPS latency benchmarks quantify Apple Silicon GPU efficiency, not ARM smartphone/microcontroller NPU latency unless separately exported and timed via ONNX/CoreML/TFLite.

---

## 9. Recommended Revised Paper Scope (Journal of Plant Diseases and Protection)

- **Reframe Title & Claims:** Replace unqualified *"Real-World"* claims with an accurate description of the benchmark: **detached field-collected leaves photographed under uniform paper-backdrop conditions** (e.g., *"Leakage-Free Comparative Evaluation and Explainability Analysis of Transfer Learning CNNs for Tomato Leaf Pathology"*).
- **Retain Explainability & Agronomic Depth:** Incorporate **Grad-CAM visual attribution analysis** (already built in the project's inference server) and **per-class agronomic error analysis** (examining why `Healthy` confuses with `Leaf Miner` and `Spotted Wilt Virus` with `Late Blight` once leakage is removed).
- **External Validation (Recommended Addition):** If available, test the revised checkpoints on an independent external tomato leaf dataset (e.g., PlantDoc tomato classes or field-captured test photos) to substantiate generalization beyond the white-paper backdrop.
- **Formatting:** Convert from `IEEEtran` (`paper/main.tex`) to **Springer Nature LaTeX (`sn-jnl`)** formatting required by *Journal of Plant Diseases and Protection*.

---

## Explicit Final Recommendation

**Use Alternative C: Seven-Class Primary Benchmark + Separate Exploratory Analysis of Potassium Deficiency**, implemented on **Approach B (`2,094` EXIF-verified original camera images, excluding the `2,422` `_1.._7` offline variants)**, grouped conservatively by **`Cat A+B+C` burst clusters (`1,970` primary clusters)** under **fixed 5-Fold `StratifiedGroupKFold`** across **3 independent training seeds (`42, 123, 2026`)**.

### Why This Design Should Be Used
1. **Eliminates 100% of Source-Image Leakage:** Guarantees zero augmented copies or burst re-captures cross train/validation/test folds (`0%` leakage vs. `61.17%` test leakage in the prior study).
2. **Prevents Validation Instability:** Excluding `Potassium Deficiency` (`8` clusters) from the primary 7-class early-stopping criterion prevents a single validation leaf from swinging Validation Macro F1 by `±0.125`, ensuring fair, reproducible checkpoint selection across all 4 CNNs.
3. **Preserves Scientific Transparency:** Instead of silently deleting `Potassium Deficiency`, Alternative C isolates `n=8` in an explicit exploratory/few-shot analysis, giving reviewers at *Journal of Plant Diseases and Protection* both a statistically powered 7-class benchmark (`mean ± SD`, cluster-bootstrap CIs, McNemar tests, imbalance ablations) and an honest empirical demonstration of the few-shot limitation in Tomato-Village.
