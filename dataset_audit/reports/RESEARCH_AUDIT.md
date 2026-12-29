# Scientific Reproducibility & Methodology Audit Report

**Target Manuscript:** *Comparative Evaluation of Transfer Learning-Based CNN Architectures for Real-World Tomato Leaf Disease Classification* ([`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex), [`paper/main.pdf`](file://<REPO_ROOT>/paper/main.pdf))  
**Target Venue:** *Journal of Plant Diseases and Protection* (Springer Nature)  
**Repository Audited:** `<REPO_ROOT>/`  
**Audit Date:** 2026-12-23  
**Audit Mode:** Strictly read-only inspection and lightweight verification of existing checkpoints (no source files, dataset files, or checkpoints modified; no training jobs run).

---

## 1. Executive Summary

While the four saved model checkpoints in [`checkpoints/`](file://<REPO_ROOT>/checkpoints/) **do reproduce** the exact test-set accuracy, macro precision, macro recall, macro F1, and One-vs-Rest ROC-AUC values reported in Table I of [`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex) and [`outputs/evaluation_results.csv`](file://<REPO_ROOT>/outputs/evaluation_results.csv), **the manuscript and experimental pipeline are NOT currently ready for submission to the *Journal of Plant Diseases and Protection*** without major experimental and methodological revisions.

Four **CRITICAL** issues undermine the scientific validity and reproducibility of the study:
1. **Severe Cross-Split Source-Image Data Leakage (`61.17%` of test images):** The Tomato-Village directory contains pre-augmented variants (`_<digit>` suffixes) derived from the same physical photographs distributed across `train/`, `val/`, and `test/`. Specifically, **282 of 461 test images (61.17%)** and **552 of 902 validation images (61.20%)** share the same base source filename stem with training images, alongside **104 exact-dHash (`distance = 0`)** and **668 near-duplicate (`distance 1..4`)** cross-split image pairs. Reported test metrics (~91–93%) therefore reflect memorization of near-identical source views rather than generalization to unseen leaves.
2. **Incomplete Training of DenseNet121 (Stopped at Epoch 9):** DenseNet121's training run aborted prior to completion, saving [`checkpoints/densenet121_best.pth`](file://<REPO_ROOT>/checkpoints/densenet121_best.pth) at **Epoch 9** (`best_val_f1 = 0.8891`) and failing to produce `training_history_densenet121.csv`, `config_densenet121.json`, or `densenet121_training_curves.png`. Comparing a 9-epoch DenseNet121 checkpoint against 15-epoch runs for the other three architectures invalidates the controlled comparison and renders the manuscript's architectural explanation for DenseNet121's lower score unsupported.
3. **Invalid Apple MPS Inference Latency Methodology:** [`measure_inference_latency`](file://<REPO_ROOT>/utils.py#L193-L237) synchronizes CUDA (`torch.cuda.synchronize()`) but **never calls `torch.mps.synchronize()`**, measures only 5 runs of `batch_size=32` divided by 32, and does not measure single-image (`batch_size=1`) execution. On Apple Silicon MPS, asynchronous kernel dispatch caused the script to measure host dispatch overhead rather than true inference latency (e.g., ResNet18 benchmarked under the buggy method yields `0.16–1.30 ms/sample`, whereas synchronized `batch_size=1` MPS execution takes a mean of **`7.41 ms`** and DenseNet121 takes **`34.26 ms`**).
4. **Empty Audit Logs & Unverified Training Provenance:** Both [`outputs/training.log`](file://<REPO_ROOT>/outputs/training.log) and [`outputs/evaluation.log`](file://<REPO_ROOT>/outputs/evaluation.log) (and their copies in `paper_assets/logs/`) are **0 bytes** due to a Python logging bug in [`setup_logger`](file://<REPO_ROOT>/utils.py#L61-L93), leaving the reported software/hardware environment (`Python 3.12.6`, `PyTorch 2.5.1`, `Torchvision 0.20.1`, `Apple M2 Air`) and per-epoch DenseNet121 history **unverified**.

In addition, the study uses a **single random seed (`42`)** with incomplete determinism, omits **per-class metrics** and **statistical variance/confidence intervals**, suffers from **14.22:1 class imbalance** (`Potassium Deficiency` has only **8** test samples), and contains several **contradictions between the manuscript text and the actual confusion matrices**.

---

## 2. Project Structure

| Path | Role | Audit Observations |
|---|---|---|
| [`dataset.py`](file://<REPO_ROOT>/dataset.py) | `ImageFolder` loaders & augmentations | Defines 8 classes; normalizes `Pottassium` → `Potassium`; `Resize(256)` is a no-op since all dataset images are already `256×256`. |
| [`models.py`](file://<REPO_ROOT>/models.py) | Model factory & parameter counting | Builds `MobileNetV3-Large`, `EfficientNet-B0`, `ResNet18`, `DenseNet121` with `Dropout(0.3) + Linear(..., 8)`. |
| [`train.py`](file://<REPO_ROOT>/train.py) | Two-phase training CLI | CLI default `--batch_size` is **`32`**, conflicting with `batch_size: 16` used in saved configs and manuscript. |
| [`evaluate.py`](file://<REPO_ROOT>/evaluate.py) | Independent test evaluator | Reconstructs models, loads `checkpoints/*_best.pth`, computes metrics, exports CSV/LaTeX/confusion matrices/misclassified images. |
| [`utils.py`](file://<REPO_ROOT>/utils.py) | Seeds, EarlyStopping, metrics, latency, LaTeX | Contains logger bug (0-byte logs), missing MPS sync in latency, incomplete seeding, and 7-column LaTeX spec for 8-column table. |
| [`plots.py`](file://<REPO_ROOT>/plots.py) | Matplotlib plotting helpers | Plots training curves, confusion matrices, comparative bar chart; **no ROC curve plotting** exists. |
| [`checkpoints/`](file://<REPO_ROOT>/checkpoints/) | Saved `.pth` weights | All 4 checkpoints present; DenseNet121 checkpoint stops at epoch 9. |
| [`outputs/`](file://<REPO_ROOT>/outputs/) | Logs, configs, CSVs, misclassified exports | Missing DenseNet121 config & history CSV; `training.log` and `evaluation.log` are 0 bytes. |
| [`paper/`](file://<REPO_ROOT>/paper/main.tex) | IEEE-formatted manuscript | Written for IEEE conference (`IEEEtran`), requires adaptation and empirical revision for Springer Nature JPDP. |
| [`paper_assets/`](file://<REPO_ROOT>/paper_assets/assets_report.md) | Frozen copies of paper figures/tables/logs | Mirrors `outputs/` and `plots/`; explicitly notes missing DenseNet121 training artifacts. |
| [`README.md`](file://<REPO_ROOT>/README.md) | Repository documentation | Contains placeholder/example LaTeX table (`98.40%`–`99.10%`) contradicting actual results (`90.67%`–`93.06%`). |
| [`requirements.txt`](file://<REPO_ROOT>/requirements.txt) | Unpinned minimum dependencies | Uses `>=` bounds only; no lockfile or `scikit-learn`/`torch` exact versions. |
| [`server.py`](file://<REPO_ROOT>/server.py), [`test_checkpoint.py`](file://<REPO_ROOT>/test_checkpoint.py), [`test_external_images.py`](file://<REPO_ROOT>/test_external_images.py) | Post-paper web app backend & verification scripts | Added after manuscript generation; implements Grad-CAM for web demo (not evaluated in manuscript). |
| `code/`, `models/` | Empty directories | Unused empty directories (`0` files). |
| Jupyter notebooks (`*.ipynb`) | None present | `0` `.ipynb` files exist in the repository. |

---

## 3. Dataset Integrity Audit

### 3.1 Split & Class Counts (Verified Directly on `<REPO_ROOT>/dataset/`)

| Class Folder | Normalized Label | `train/` | `val/` | `test/` | Total | Share |
|---|---|---:|---:|---:|---:|---:|
| `Early_blight` | `Early_blight` | 347 | 99 | 50 | 496 | 10.96% |
| `Healthy` | `Healthy` | 151 | 43 | 22 | 216 | 4.77% |
| `Late_blight` | `Late_blight` | 632 | 180 | 92 | 904 | 19.98% |
| `Leaf Miner` | `Leaf Miner` | 716 | 204 | 104 | 1,024 | 22.63% |
| `Magnesium Deficiency` | `Magnesium Deficiency` | 654* | 187 | 95 | 936 | 20.69% |
| `Nitrogen Deficiency` | `Nitrogen Deficiency` | 251 | 72 | 37 | 360 | 7.96% |
| `Pottassium Deficiency` | `Potassium Deficiency` | 50 | 14 | 8 | 72 | 1.59% |
| `Spotted Wilt Virus` | `Spotted Wilt Virus` | 361 | 103 | 53 | 517 | 11.43% |
| **Total Images** | **8 Classes** | **3,162** | **902** | **461** | **4,525** | **100.00%** |

*\*Note: `dataset/train/Magnesium Deficiency/` additionally contains 1 non-image OS metadata file (`desktop.ini`), bringing raw filesystem entry count to 4,526 while actual images total **4,525** (`3,162 + 902 + 461`).*

### 3.2 Image & Label Hygiene
- **Color space & integrity:** All **4,525** images are valid `RGB` JPEGs (`0` non-RGB, `0` corrupt files).
- **Resolution:** Every image (`4,525 / 4,525`) is already **`256 × 256`** pixels.
- **Label mapping consistency:** `datasets.ImageFolder.class_to_idx` produces the identical alphabetical index mapping `0..7` across `train/`, `val/`, and `test/`:
  `{'Early_blight': 0, 'Healthy': 1, 'Late_blight': 2, 'Leaf Miner': 3, 'Magnesium Deficiency': 4, 'Nitrogen Deficiency': 5, 'Pottassium Deficiency': 6, 'Spotted Wilt Virus': 7}`.
- **Augmentation isolation:** [`dataset.py`](file://<REPO_ROOT>/dataset.py#L43-L58) applies stochastic augmentations (`RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation`, `ColorJitter`, `RandomErasing`) exclusively to `train_dataset`, and deterministic `Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize` to `val_dataset` and `test_dataset` identically across all 4 architectures.

### 3.3 Findings

#### [CRITICAL] Finding D-1: Massive Cross-Split Source-Image Data Leakage via Pre-Augmented Copies
- **Location:** [`dataset/`](file://<REPO_ROOT>/dataset/) (`train/`, `val/`, `test/`) and [`dataset.py`](file://<REPO_ROOT>/dataset.py#L86-L100)
- **Evidence:**
  - Exact SHA-256 byte duplicates across splits: `0`.
  - However, **2,422 / 4,525 images (`53.5%`)** carry augmentation suffixes `_<digits>` (e.g., `IMG20220323100545.jpg`, `_1.jpg` ... `_7.jpg`) grouped around only **2,103 unique `(class, base_stem)` source photos**:
    - **`282 / 461` (`61.17%`)** of `test/` images share the exact base source filename stem with images in `train/`.
    - **`215 / 461` (`46.64%`)** of `test/` images share the exact base source filename stem with images in `val/`.
    - **`552 / 902` (`61.20%`)** of `val/` images share the exact base source filename stem with images in `train/`.
  - Perceptual difference hashing (64-bit `dHash`) independently confirms **`104` cross-split pairs with `Hamming distance = 0`** and **`668` cross-split pairs with `Hamming distance 1..4`** (e.g., `train/Early_blight/IMG20220323124302.jpg` vs `test/Early_blight/IMG20220323124302_5.jpg` and `_7.jpg`).
- **Why it matters scientifically:** Splitting pre-augmented derivatives of the same physical photograph across `train`, `val`, and `test` violates sample independence. The network sees rotated/cropped/color-shifted views of 61% of the test leaves during training, artificially inflating test accuracy, macro F1, and ROC-AUC while masking true generalization error. Reviewers at *Journal of Plant Diseases and Protection* routinely reject plant pathology benchmarks with augmented-split leakage.
- **Recommended correction:** Group all images by `(class, base_source_stem)` (verified further with perceptual hashing) and perform **group-stratified splitting** (`StratifiedGroupKFold` or grouped train/val/test split) so zero augmented variants of any source photograph cross split boundaries. Re-train and re-evaluate all 4 models on the leakage-free split, and report both the original public-split results (for dataset comparability) and the de-leaked grouped-split results.

#### [HIGH] Finding D-2: Severe Class Imbalance (14.22:1) & Underpowered Minority Test Support
- **Location:** [`dataset/`](file://<REPO_ROOT>/dataset/) and [`train.py`](file://<REPO_ROOT>/train.py#L184)
- **Evidence:** `Leaf Miner` contains `1,024` images (`104` test) while `Pottassium Deficiency` contains only `72` images (`50` train, `14` val, **`8` test**) and `Healthy` has `216` (`22` test). Training uses unweighted `nn.CrossEntropyLoss()` with no class weights or oversampling. In `test/`, a single sample in `Potassium Deficiency` shifts class recall by `12.5 percentage points` (`EfficientNet-B0` scored `5/8 = 62.50%` recall).
- **Why it matters scientifically:** Unweighted cross-entropy biases decision boundaries toward majority classes (`Leaf Miner`, `Magnesium Deficiency`, `Late_blight`), while `n = 8` test support makes minority-class F1 estimates statistically noisy.
- **Recommended correction:** Report per-class metrics with confidence intervals (or grouped cross-validation across folds so every source leaf is tested once), and evaluate class-balanced loss/weighted sampling as an ablation.

#### [LOW] Finding D-3: Dataset Count Discrepancy (`4,525` vs `4,526`) & `desktop.ini` Artifact
- **Location:** [`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex#L80), `dataset/train/Magnesium Deficiency/desktop.ini`
- **Evidence:** The manuscript claims `4,526 RGB leaf images`, whereas actual image files sum to `4,525` (`3,162 + 902 + 461`) plus `1` Windows `desktop.ini` file.
- **Why it matters scientifically:** Minor factual inaccuracy in dataset reporting.
- **Recommended correction:** State `4,525` valid RGB images (excluding non-image OS metadata `desktop.ini`).

#### [LOW] Finding D-4: Redundant `Resize(256)` Preprocessing & Directory Typo
- **Location:** [`dataset.py`](file://<REPO_ROOT>/dataset.py#L54), `dataset/*/Pottassium Deficiency`
- **Evidence:** All `4,525` images are natively `256 × 256`, making `transforms.Resize(256)` a no-op during validation/testing (though harmless if kept for external inputs). `Pottassium Deficiency` is misspelled on disk and normalized only in `class_names` ([`dataset.py`](file://<REPO_ROOT>/dataset.py#L103)), not in `CANONICAL_CLASSES` ([`dataset.py`](file://<REPO_ROOT>/dataset.py#L21-L30)), which uses `Early_blight`/`Late_blight` underscores instead of spaces.
- **Why it matters scientifically:** Clarifies preprocessing behavior and prevents downstream class-label mapping bugs.
- **Recommended correction:** Document native `256×256` resolution in the manuscript and align `CANONICAL_CLASSES` naming consistently.

---

## 4. Training Pipeline Audit

### 4.1 Verified Implementation Details
- **Pretrained weights & head replacement ([`models.py`](file://<REPO_ROOT>/models.py#L101-L169)):** Uses `*_Weights.DEFAULT` (ImageNet-1K V1/V2 depending on torchvision default) and replaces classifier heads with `nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, 8))`.
  - *Note:* For `MobileNetV3-Large`, [`models.py`](file://<REPO_ROOT>/models.py#L124-L128) replaces `model.classifier[3]` (keeping `Linear(960->1280) -> Hardswish -> Dropout(0.2)` intact before `Dropout(0.3) -> Linear(1280->8)`), whereas for `EfficientNet-B0`, `ResNet18`, and `DenseNet121`, the entire final `classifier` / `fc` layer is replaced by `Dropout(0.3) -> Linear(in_features, 8)`.
- **Two-phase protocol ([`train.py`](file://<REPO_ROOT>/train.py#L170-L241)):**
  - Phase 1 (Epochs 1–5): Backbone frozen (`freeze_backbone_flag=True`), `Adam(lr=1e-3)`, `CosineAnnealingLR(T_max=5, eta_min=1e-6)`.
  - Phase 2 (Epochs 6–15): All layers unfrozen (`unfreeze_backbone(model)`), **new** `Adam(lr=1e-4)` optimizer instantiated (resetting first/second moment estimates for the classifier head), `CosineAnnealingLR(T_max=10, eta_min=1e-7)`.
- **Loss & checkpoint selection:** `nn.CrossEntropyLoss()`, checkpoint saved on Validation Macro F1 improvement (`delta=1e-4`, `patience=5` in [`EarlyStopping`](file://<REPO_ROOT>/utils.py#L96-L148)).

### 4.2 Findings

#### [CRITICAL] Finding T-1: DenseNet121 Training Aborted After Epoch 9 (Incomplete Experimental Run)
- **Location:** [`checkpoints/densenet121_best.pth`](file://<REPO_ROOT>/checkpoints/densenet121_best.pth), [`outputs/`](file://<REPO_ROOT>/outputs/), [`paper_assets/assets_report.md`](file://<REPO_ROOT>/paper_assets/assets_report.md#L52-L59)
- **Evidence:**
  - `outputs/` and `paper_assets/` contain `config_*.json`, `training_history_*.csv`, and `*_training_curves.png` for `mobilenet_v3_large`, `efficientnet_b0`, and `resnet18`, **all trained for 15 epochs with `batch_size=16`**.
  - For `densenet121`, `config_densenet121.json`, `training_history_densenet121.csv`, and `densenet121_training_curves.png` are **missing** (explicitly acknowledged in `assets_report.md` as *"not generated prior to training completion/cancellation"*).
  - Inspecting [`checkpoints/densenet121_best.pth`](file://<REPO_ROOT>/checkpoints/densenet121_best.pth) reveals it was saved at **`epoch: 9`** (`best_val_f1: 0.88911`, `val_acc: 0.89800`) — i.e., after only **4** fine-tuning epochs (Epochs 6–9), compared to **10** fine-tuning epochs for the other models (saved at Epochs 12, 13, and 15).
- **Why it matters scientifically:** Benchmarking an incompletely trained model (9 epochs, truncated cosine schedule) against fully trained models (15 epochs) invalidates the comparative ranking and renders the paper's claim that DenseNet121 underperformed due to *"feature redundancy"* unsubstantiated. Moreover, `densenet121` hyperparameters (`batch_size`, `lr`, `seed`) cannot be verified from a saved config file.
- **Recommended correction:** Re-run the complete 15-epoch training protocol for DenseNet121 (and all models under the multi-seed revision) with full history and config logging.

#### [CRITICAL] Finding T-2: Empty Training & Evaluation Logs (0 Bytes) Prevent Environment & Run Verification
- **Location:** [`utils.py`](file://<REPO_ROOT>/utils.py#L61-L93), [`train.py`](file://<REPO_ROOT>/train.py#L332-L347), [`outputs/training.log`](file://<REPO_ROOT>/outputs/training.log), [`outputs/evaluation.log`](file://<REPO_ROOT>/outputs/evaluation.log)
- **Evidence:** `setup_logger()` configures handlers on a named logger `logging.getLogger("TomatoClassifier")`, while [`train.py`](file://<REPO_ROOT>/train.py#L157), [`evaluate.py`](file://<REPO_ROOT>/evaluate.py#L117), and [`utils.py`](file://<REPO_ROOT>/utils.py#L126) all call module-level `logging.info(...)` (the **root** logger). Consequently, `training.log` and `evaluation.log` are `0` bytes.
- **Why it matters scientifically:** The manuscript's claimed software stack (`Python 3.12.6`, `PyTorch 2.5.1`, `Torchvision 0.20.1`, `Apple M2 Air`, `MPS`) is **UNVERIFIED** from repository artifacts (the current local `Space/venv` runs PyTorch `2.13.0`, while `Tomato/venv` lacks `torch` installed).
- **Recommended correction:** Fix `setup_logger` to configure the root logger (or pass the logger object everywhere) and capture full verbatim run logs with hardware/package versions (`pip freeze` / `conda` / lockfile).

#### [HIGH] Finding T-3: Incomplete Random Seed Determinism & Single-Seed Evaluation
- **Location:** [`utils.py`](file://<REPO_ROOT>/utils.py#L28-L44), [`dataset.py`](file://<REPO_ROOT>/dataset.py#L106-L112), [`train.py`](file://<REPO_ROOT>/train.py#L135)
- **Evidence:**
  - `seed_everything(42)` seeds `random`, `PYTHONHASHSEED`, `np.random`, `torch.manual_seed`, and `torch.cuda`, but **does not call `torch.mps.manual_seed(seed)`** (MPS was the training device), does not pass `generator=torch.Generator().manual_seed(seed)` or `worker_init_fn` to `DataLoader`, and does not enable `torch.use_deterministic_algorithms(...)`.
  - All runs used a single seed (`42`), providing zero measure of run-to-run variance.
- **Why it matters scientifically:** On Apple MPS, unseeded MPS random generators and non-deterministic ops prevent exact bitwise reproduction, and single-seed comparisons cannot establish whether small gaps (`93.06%` vs `92.41%`, ~3 images out of 461!) are statistically significant or random noise.
- **Recommended correction:** Add `torch.mps.manual_seed(seed)` and `DataLoader` generator seeding, and run **3–5 independent random seeds** (reporting `mean ± SD` and statistical significance tests such as McNemar's test or paired bootstrap).

#### [MEDIUM] Finding T-4: `train.py` Default Hyperparameter Mismatch (`batch_size=32` vs `16`)
- **Location:** [`train.py`](file://<REPO_ROOT>/train.py#L132), [`train.py`](file://<REPO_ROOT>/train.py#L324), [`outputs/config_*.json`](file://<REPO_ROOT>/outputs/config_efficientnet_b0.json)
- **Evidence:** `train.py` defaults to `--batch_size 32`, whereas the three existing `config_*.json` files and [`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex#L132) record `batch_size = 16`. Running `python train.py --all` with defaults will **not** reproduce the manuscript configuration.
- **Why it matters scientifically:** Breaks one-command reproducibility from documented CLI instructions.
- **Recommended correction:** Align CLI defaults or provide explicit YAML/JSON experiment configs (`configs/*.yaml`) referenced in `README.md` and the manuscript.

#### [MEDIUM] Finding T-5: Unverified `MobileNetV3-Large` Architecture Mismatch vs Paper Description
- **Location:** [`models.py`](file://<REPO_ROOT>/models.py#L121-L128) vs [`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex#L110-L115)
- **Evidence:** `main.tex` states *"The original 1000-class classification head is replaced with a custom head comprising a Dropout layer (p = 0.3) and a dense Linear layer with 8 output nodes ... MobileNetV3-Large ... ($d_{\text{in}} = 960$)"*. In reality, `models.py` replaces only `model.classifier[3]` (`in_features = 1280`), retaining MobileNetV3-Large's internal `Linear(960->1280) + Hardswish + Dropout(0.2)` projection block **plus** an extra `Dropout(0.3) + Linear(1280->8)`.
- **Why it matters scientifically:** Misstates the actual architecture and parameter placement (`d_in` into the final linear layer is `1280`, not `960`).
- **Recommended correction:** Accurately describe `MobileNetV3-Large`'s two-layer classifier (`960 -> 1280 -> 8`) in the manuscript.

---

## 5. Evaluation Metrics Audit

### 5.1 Metric Calculation Verification
Using [`compute_metrics`](file://<REPO_ROOT>/utils.py#L150-L190) and [`evaluate.py`](file://<REPO_ROOT>/evaluate.py#L39-L66) on the 4 saved checkpoints (executed under PyTorch `2.13.0` on Apple MPS):

| Architecture | Paper / CSV Acc | Reproduced Acc | Paper / CSV Macro F1 | Reproduced Macro F1 | Reproduced Macro Prec | Reproduced Macro Rec | Reproduced OvR ROC-AUC | Misclassified Files Match? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **MobileNetV3-Large** | 92.41% | **92.41%** | 0.9073 | **0.9073** | 0.9349 | 0.8893 | 0.9951 | Yes (`35 / 461`) |
| **EfficientNet-B0** | 93.06% | **93.06%** | 0.9005 | **0.9005** | 0.9269 | 0.8861 | 0.9944 | Yes (`32 / 461`) |
| **ResNet18** | 91.54% | **91.54%** | 0.8915 | **0.8915** | 0.9130 | 0.8766 | 0.9932 | Yes (`39 / 461`) |
| **DenseNet121** | 90.67% | **90.67%** | 0.8853 | **0.8853** | 0.9040 | 0.8785 | 0.9946 | Yes (`43 / 461`) |

- **Macro averaging:** Verified genuine (`average="macro"` via `scikit-learn`).
- **ROC-AUC:** Verified computed from softmax probabilities (`y_prob`, `multi_class="ovr", average="macro"`), NOT hard predictions.
- **Parameter count & model size:** [`count_parameters`](file://<REPO_ROOT>/models.py#L31-L43) and [`estimate_model_size_mb`](file://<REPO_ROOT>/models.py#L46-L57) match Table I (`total_params * 4 / 1024^2` = FP32 weight memory only; disk `.pth` files are slightly larger due to BatchNorm buffers and pickle metadata: `16.27 MiB`, `15.61 MiB`, `42.73 MiB`, `27.13 MiB` in binary MiB).

### 5.2 Per-Class Test Results (Reproduced, Missing from Manuscript)

| Class (`test` support) | MobileNetV3-Large F1 (Rec) | EfficientNet-B0 F1 (Rec) | ResNet18 F1 (Rec) | DenseNet121 F1 (Rec) |
|---|---|---|---|---|
| `Early_blight` (`n=50`) | 0.9505 (96.00%) | 0.9600 (96.00%) | 0.9000 (90.00%) | 0.9057 (96.00%) |
| `Healthy` (`n=22`) | 0.7895 (68.18%) | 0.8372 (81.82%) | 0.7619 (72.73%) | 0.7895 (68.18%) |
| `Late_blight` (`n=92`) | 0.9263 (95.65%) | 0.9189 (92.39%) | 0.9111 (89.13%) | 0.9282 (91.30%) |
| `Leaf Miner` (`n=104`) | 0.9217 (96.15%) | 0.9378 (94.23%) | 0.9167 (95.19%) | 0.9058 (97.12%) |
| `Magnesium Deficiency` (`n=95`) | 0.9895 (98.95%) | 0.9895 (98.95%) | 0.9845 (100.00%) | 0.9677 (94.74%) |
| `Nitrogen Deficiency` (`n=37`) | 0.9474 (97.30%) | 0.9367 (100.00%) | 0.9610 (100.00%) | 0.9367 (100.00%) |
| `Potassium Deficiency` (`n=8`) | 0.9333 (87.50%) | **0.7692 (62.50%)** | 0.8571 (75.00%) | 0.8750 (87.50%) |
| `Spotted Wilt Virus` (`n=53`) | **0.8000 (71.70%)** | 0.8544 (83.02%) | 0.8400 (79.25%) | **0.7742 (67.92%)** |

---

## 6. Performance Benchmarking Audit

#### [CRITICAL] Finding P-1: Unsynchronized Asynchronous Apple MPS Latency Timing & Batch-32 Amortization
- **Location:** [`measure_inference_latency`](file://<REPO_ROOT>/utils.py#L193-L237)
- **Evidence:**
  - Lines 223–233 only synchronize CUDA (`if device.type == "cuda": torch.cuda.synchronize()`), completely omitting `torch.mps.synchronize()` on Apple Silicon MPS.
  - Timing measures a batch of `32` images (`batch_size = inputs.size(0)`) over only `5` runs after `2` warmups and divides by `32`.
  - Direct side-by-side verification on the same machine (`PyTorch 2.13.0`, MPS) demonstrates the distortion:

| Model | Reported Latency (`evaluation_results.csv`) | `utils.py` Re-run (`b=32`, unsynced) | **True Synced `b=1` MPS Mean** | **True Synced `b=1` MPS Median (p95)** |
|---|---:|---:|---:|---:|
| **ResNet18** | 1.30 ms | 0.16 ms | **7.41 ms** | 5.93 ms (12.38 ms) |
| **EfficientNet-B0** | 3.45 ms | 15.27 ms | **13.42 ms** | 12.16 ms (18.78 ms) |
| **MobileNetV3-Large** | 1.98 ms | 5.89 ms | **17.74 ms** | 10.02 ms (48.31 ms) |
| **DenseNet121** | 7.88 ms | 20.56 ms | **34.26 ms** | 30.79 ms (54.69 ms) |

- **Why it matters scientifically:** The manuscript reports `1.30–7.88 ms` per image and concludes that `MobileNetV3-Large` (`1.98 ms`) is faster than `EfficientNet-B0` (`3.45 ms`). Under proper synchronized `batch_size=1` MPS measurement, `MobileNetV3-Large` actually had a *higher* mean latency (`17.74 ms`) and high tail variance (`p95 = 48.31 ms`) compared to `EfficientNet-B0` (`13.42 ms` mean, `18.78 ms` p95), and absolute latencies are **4×–9× slower** than reported!
- **Recommended correction:** Rewrite `measure_inference_latency` to call `torch.mps.synchronize()` (for MPS) and `torch.cuda.synchronize()` (for CUDA) before and after every timed forward pass, benchmark explicitly at both `batch_size=1` (real-time single-leaf latency) and `batch_size=32` (throughput), use `≥ 20` warmup iterations and `≥ 100` timed iterations, and report **mean, median, and 95th percentile** (plus CPU latency and FLOPs/MACs).

---

## 7. Manuscript-Code Inconsistencies

| # | Severity | Manuscript Claim ([`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex)) | Actual Code / Verified Evidence |
|---|---|---|---|
| **I-1** | **HIGH** | Section V-B (L192): *"Leaf Miner damage was recognized with high accuracy (>96%) across all models"* | Reproduced Leaf Miner recall is **94.23%** on EfficientNet-B0 and **95.19%** on ResNet18; precision is **84.87%–93.33%**; F1 is **0.9058–0.9378**. Only MobileNetV3-Large (96.15%) and DenseNet121 (97.12%) exceed 96% recall. |
| **I-2** | **HIGH** | Section V-B (L192): *"Spotted Wilt Virus also showed minimal confusion"* | Confusion matrices show severe recall loss on Spotted Wilt Virus: **28.3% error (`38/53`)** on MobileNetV3-Large (`8` confused with Late Blight, `5` with Leaf Miner, `2` with Early Blight) and **32.1% error (`36/53`)** on DenseNet121. |
| **I-3** | **HIGH** | Section V-B (L191): *"Distinguishing Magnesium Deficiency from Nitrogen Deficiency presented occasional ambiguity"* | In reality, `MobileNetV3-Large` and `EfficientNet-B0` confused only **1 out of 132** combined samples between Magnesium and Nitrogen Deficiency; the dominant errors were **Healthy → Leaf Miner** (`7/22 = 31.8%` in MobileNetV3-Large) and **Potassium Deficiency → Nitrogen/Magnesium** (`3/8 = 37.5%` in EfficientNet-B0). |
| **I-4** | **MEDIUM** | [`utils.py`](file://<REPO_ROOT>/utils.py#L300) & [`outputs/comparison_table.tex`](file://<REPO_ROOT>/outputs/comparison_table.tex#L5): `\begin{tabular}{lcccccc}` | Table format declares **7 columns** (`l` + 6 `c`s) while the generated header and rows contain **8 columns** (causes LaTeX compilation failure if used verbatim; `main.tex` manually fixed it to `lccccccc`). |
| **I-5** | **MEDIUM** | [`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex#L110-L115): `MobileNetV3-Large` head described as `Dropout(0.3) + Linear(960, 8)` | [`models.py`](file://<REPO_ROOT>/models.py#L124-L128) keeps `Linear(960, 1280) + Hardswish + Dropout(0.2)` and replaces only `classifier[3]` with `Dropout(0.3) + Linear(1280, 8)`. |
| **I-6** | **MEDIUM** | [`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex#L80): `4,526 RGB leaf images` | Actual dataset contains **`4,525` RGB images** + `1` `desktop.ini` file. |
| **I-7** | **MEDIUM** | [`README.md`](file://<REPO_ROOT>/README.md#L143-L146): Example LaTeX table (`98.40%`–`99.10%` accuracy, `DenseNet121` best) | Completely fabricated/outdated placeholder metrics contradicting `evaluation_results.csv` (`90.67%`–`93.06%`). |
| **I-8** | **LOW** | [`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex#L132) (`batch_size=16`) vs [`train.py`](file://<REPO_ROOT>/train.py#L324) (`default=32`) | CLI default does not match the hyperparameter used in saved `config_*.json` runs. |

---

## 8. Scientific Validity Concerns

#### [CRITICAL] Finding S-1: Causal Attributions Without Empirical Evidence (Ablations, Grad-CAM, or Complete Training)
- **Location:** [`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex#L172-L206)
- **Evidence:** The manuscript makes mechanistic causal claims without ablation or visual attribution evidence:
  1. Claims MobileNetV3-Large's higher Macro F1 stems from *"Squeeze-and-Excitation (SE) attention modules, which dynamically recalibrate channel feature maps to emphasize subtle interveinal chlorosis cues"* — yet no non-SE ablation was run, and SE vs non-SE was not tested.
  2. Claims DenseNet121 underperformed due to *"feature redundancy"* across 121 layers — when DenseNet121 actually stopped training at **Epoch 9**!
  3. Claims EfficientNet-B0's accuracy comes from *"multi-scale MBConv layers capturing both localized lesion margins and broader leaf chlorosis"* — yet [`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex) contains zero Grad-CAM or saliency validation (`Grad-CAM` exists only in the later [`server.py`](file://<REPO_ROOT>/server.py) web backend and has never been quantitatively evaluated).
- **Recommended correction:** Remove speculative causal claims or support them with controlled ablations and quantitative/qualitative Grad-CAM attribution analysis on the de-leaked test set.

#### [HIGH] Finding S-2: Overstated "Real-World" Generalization & Deployment Claims
- **Location:** [`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex#L1-L39), [`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex#L198-L206)
- **Evidence:** The title and abstract emphasize *"Real-World Tomato Leaf Disease Classification"* and *"deployment ... in real-world agricultural environments"*, yet:
  1. All training/testing occurs on a single dataset with 61.17% cross-split source-image leakage (`256×256` pre-cropped images).
  2. No cross-dataset external validation (e.g., unseen field photos, PlantDoc, Taiwan Tomato, or local field captures) is reported in the manuscript.
  3. No mobile/edge hardware benchmark (CPU-only, CoreML/ONNX/TFLite, memory RAM peak, battery/thermal) was measured — only macOS MPS dispatch latency on an Apple M2 Air.
  4. Difference between EfficientNet-B0 (`93.06%`, `429/461`) and MobileNetV3-Large (`92.41%`, `426/461`) is **3 images out of 461**, well within single-seed sampling noise.
- **Recommended correction:** Tone down "real-world" deployment claims unless backed by cross-dataset/field evaluation and CPU/mobile runtime benchmarks, and perform statistical significance testing across multiple seeds/folds.

#### [MEDIUM] Finding S-3: Unassessed Novelty Positioning for Springer Nature JPDP
- **Location:** [`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex#L55-L61)
- **Evidence:** Standard fine-tuning of four off-the-shelf ImageNet CNNs (`MobileNetV3-Large`, `EfficientNet-B0`, `ResNet18`, `DenseNet121`) on a single public dataset with `CrossEntropyLoss` is typical of an undergraduate/conference benchmark, not a full Springer Nature journal contribution (*Journal of Plant Diseases and Protection*).
- **Recommended correction:** Strengthen the methodological contribution via (a) leakage-free grouped evaluation + cross-dataset field validation, (b) modern baselines (e.g., ConvNeXt-Tiny / ViT-Tiny / Swin-Tiny), (c) class-imbalance handling experiments, and (d) Grad-CAM explainability validation with agronomic error analysis.

---

## 9. Missing Experiments

To meet *Journal of Plant Diseases and Protection* standards, the following experiments are currently missing:
1. **Leakage-Free Grouped Split / 5-Fold StratifiedGroupKFold Evaluation:** Re-split Tomato-Village by unique source leaf stem (`2,103` groups) so zero pre-augmented copies cross splits.
2. **Complete 15-Epoch DenseNet121 Training:** Finish DenseNet121 training cleanly with full logs, curves, and saved config.
3. **Multi-Seed Reproducibility Runs (3–5 Seeds):** Report `mean ± standard deviation` and paired statistical significance tests (e.g., McNemar's test / bootstrap CIs) across architectures.
4. **Per-Class Performance Table & ROC Curves:** Report precision, recall, F1, and support for all 8 classes in the manuscript, plus multi-class OvR ROC curve figures (currently only scalar OvR AUC is computed; no ROC plots exist).
5. **Corrected Inference Benchmarking:** Synchronized MPS (`batch=1` and `batch=32`), CPU-only (`batch=1`), MACs/FLOPs, peak RAM, and serialized model weight sizes.
6. **Class-Imbalance Mitigation Ablation:** Compare unweighted `CrossEntropyLoss` vs class-weighted `CrossEntropyLoss` / Focal Loss / oversampling, especially given `n=8` test samples in `Potassium Deficiency`.
7. **External / Cross-Dataset Validation:** Test models on genuinely independent field images (e.g., PlantDoc tomato classes or newly collected field images) to substantiate real-world generalization claims.
8. **Explainable AI (Grad-CAM) Evaluation:** Port and systematically evaluate Grad-CAM localization (e.g., verifying whether models attend to necrotic lesions/serpentine mines vs background soil/sky artifacts — especially important given `31.8%` Healthy→Leaf Miner confusion!).

---

## 10. Reproducibility Assessment

| Capability | Current Status | Notes |
|---|---|---|
| **Reproduce Table I metrics from saved checkpoints** | **YES (Exact)** | [`evaluate.py`](file://<REPO_ROOT>/evaluate.py) reproduces `92.41%`, `93.06%`, `91.54%`, `90.67%` and `0.9073`, `0.9005`, `0.8915`, `0.8853` identically on current `Space/venv` (`PyTorch 2.13.0`, MPS). |
| **Reproduce training runs identically from code** | **NO / PARTIAL** | `training.log` is 0 bytes; `config_densenet121.json` is missing; CLI default `batch_size=32` differs from `16`; MPS RNG and DataLoader workers are not seeded; `Tomato/venv` lacks PyTorch installed (`Space/venv` must be used); exact `PyTorch 2.5.1` / `Python 3.12.6` environment is **UNVERIFIED** (no lockfile). |
| **Repeated experiments with independent seeds** | **SUPPORTED (Needs Fixes)** | `--seed` CLI arg exists in [`train.py`](file://<REPO_ROOT>/train.py#L327), but requires adding `torch.mps.manual_seed`, DataLoader seeding, and multi-seed aggregation scripts. |
| **Per-class evaluation** | **SUPPORTED (Unused)** | `sklearn.metrics.classification_report` is available in the environment and trivial to export from `evaluate.py`, though currently omitted. |
| **Statistical uncertainty estimation** | **NOT IMPLEMENTED** | No multi-seed variance, bootstrap confidence intervals, or McNemar significance testing scripts exist. |
| **Grad-CAM visualizations** | **PARTIAL (Web Backend Only)** | Implemented for single-image inference in [`server.py`](file://<REPO_ROOT>/server.py#L141-L213), not integrated into `evaluate.py` or `paper/main.tex`. |
| **Reproducible inference benchmarking** | **BROKEN** | [`measure_inference_latency`](file://<REPO_ROOT>/utils.py#L193-L237) lacks `torch.mps.synchronize()` and single-sample (`batch=1`) timing. |

---

## 11. Prioritized Recommendations

| Priority | Action | Target Files | Outcome |
|---|---|---|---|
| **1 (CRITICAL)** | De-leak the dataset by grouping all `4,525` images on `(class, base_stem)` + perceptual hash verification, creating a strict leakage-free `train/val/test` (or `StratifiedGroupKFold`) split, and removing `desktop.ini`. | `dataset.py`, split manifest script | Eliminates 61.17% test leakage and validates true generalization. |
| **2 (CRITICAL)** | Fix `measure_inference_latency` to synchronize `torch.mps.synchronize()` / `torch.cuda.synchronize()`, benchmark `batch_size=1` and `batch_size=32` with `20+` warmups and `100+` runs, and report mean/median/p95 + CPU latency + FLOPs. | [`utils.py`](file://<REPO_ROOT>/utils.py#L193-L237) | Produces scientifically valid hardware latency figures. |
| **3 (CRITICAL)** | Fix `setup_logger()` to attach handlers to the root logger, pin exact package versions (`requirements.lock`), align `--batch_size 16` default, and add `torch.mps.manual_seed` + DataLoader worker seeding. | [`utils.py`](file://<REPO_ROOT>/utils.py#L28-L93), [`dataset.py`](file://<REPO_ROOT>/dataset.py), [`train.py`](file://<REPO_ROOT>/train.py) | Enables full environment traceability and multi-seed determinism. |
| **4 (CRITICAL)** | Re-run full 15-epoch training for all 4 architectures (including complete `DenseNet121`) across 3–5 seeds on the de-leaked split. | [`train.py`](file://<REPO_ROOT>/train.py) | Fixes incomplete 9-epoch DenseNet121 comparison and adds statistical error bars. |
| **5 (HIGH)** | Add per-class metric exports, OvR ROC curve plots, bootstrap CIs / McNemar tests, and class-imbalance ablation (class-weighted loss). | [`evaluate.py`](file://<REPO_ROOT>/evaluate.py), [`plots.py`](file://<REPO_ROOT>/plots.py) | Resolves class imbalance visibility and strengthens statistical rigor. |
| **6 (HIGH)** | Integrate batch Grad-CAM generation & background-vs-leaf attribution checks into `evaluate.py`, plus external-dataset validation. | [`evaluate.py`](file://<REPO_ROOT>/evaluate.py), [`server.py`](file://<REPO_ROOT>/server.py) | Substantiates explainability and real-world generalization claims. |
| **7 (MEDIUM)** | Rewrite [`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex) and [`README.md`](file://<REPO_ROOT>/README.md) to fix all confusion-matrix inaccuracies, MobileNet head description, dataset count (`4,525`), `comparison_table.tex` column bug, and Springer Nature JPDP formatting. | [`paper/main.tex`](file://<REPO_ROOT>/paper/main.tex), [`utils.py`](file://<REPO_ROOT>/utils.py#L300), [`README.md`](file://<REPO_ROOT>/README.md) | Eliminates every manuscript-code contradiction. |

---

## Final Readiness Assessment

**Not yet ready for Springer Nature (*Journal of Plant Diseases and Protection*) submission.**  
The codebase is well-structured and cleanly separates data loading, models, training, and evaluation, which makes it **strongly positioned for a reproducibility-focused experimental revision** once the four critical blockers (cross-split source-image leakage, incomplete 9-epoch DenseNet121 training, unsynchronized MPS latency timing, and empty logging/unseeded MPS determinism) are corrected.
