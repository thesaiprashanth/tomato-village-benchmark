# Dataset Forensic Audit & Leakage Investigation Report

**Dataset Audited:** `<REPO_ROOT>/dataset` (`Tomato-Village` multiclass subset)  
**Target Manuscript:** *Comparative Evaluation of Transfer Learning-Based CNN Architectures for Real-World Tomato Leaf Disease Classification* (Revision for *Journal of Plant Diseases and Protection*, Springer Nature)  
**Audit Outputs Directory:** [`dataset_audit/`](file://<REPO_ROOT>/dataset_audit/)  
**Strict Mode:** Read-only forensic audit. Zero dataset images were modified, deleted, moved, or overwritten, and zero models were retrained.

---

## 1. Dataset Provenance

### Verified Provenance
- **Official Source & Publication:** *“Tomato-Village”: a dataset for end-to-end tomato disease detection in a real-world environment*, Mamta Gehlot, Rakesh Kumar Saxena, and Geeta Chhabra Gandhi, *Multimedia Systems* (Springer), 2023, DOI: `10.1007/s00530-023-01158-y` ([github.com/mamta-joshi-gehlot/Tomato-Village](https://github.com/mamta-joshi-gehlot/Tomato-Village)).
- **Collection Region & Scope:** According to the official repository README, field samples were collected in the **Jodhpur and Jaipur districts of Rajasthan, India**, and released in three variants: (a) multiclass classification, (b) multilabel classification, and (c) object detection.
- **Verified Acquisition Metadata in Local Dataset (`<REPO_ROOT>/dataset`):**
  - Inspection of EXIF headers across all **4,525** image files reveals that **exactly 2,103 images** (all `<no_suffix>` base filenames) retain original smartphone EXIF metadata:
    - **Device:** `realme` — `realme GT Master Edition` (`2,103 / 2,103` base files)
    - **Original Sensor Dimensions (EXIF tags):** `4624 × 3468` or `3468 × 4624` (subsequently downsampled/resized to `256 × 256` on disk)
    - **Capture Window:** **3 consecutive days** — `2022-03-23` (`698` photos), `2022-03-24` (`755` photos), and `2022-03-25` (`650` photos)
  - The remaining **2,422 images** (all carrying `_1` through `_7` suffixes) contain **zero EXIF metadata** (`0 / 2,422`), consistent with offline image processing/augmentation re-saves.
  - **Visual Acquisition Setting:** Direct visual inspection across all 8 classes ([`visual_augmented_variants.png`](file://<REPO_ROOT>/dataset_audit/visual_augmented_variants.png), [`visual_other_classes_backdrop.png`](file://<REPO_ROOT>/dataset_audit/visual_other_classes_backdrop.png)) confirms that the multiclass images depict **detached single leaves placed on a plain white paper tabletop** rather than in-situ field foliage with complex natural backgrounds.

### Remaining Provenance Uncertainties
- Whether multiple distinct leaves photographed minutes apart originated from the **same individual tomato plant** or **same farm plot** is **not encoded** in EXIF or filenames and remains **uncertain**.
- The exact random seed or script used by the upstream dataset distributor to partition the 4,525 files into `train/`, `val/`, and `test/` is **not present** in `<REPO_ROOT>/`.

---

## 2. Image Count Verification

| Metric | Manuscript Claim | Verified Count | Discrepancy Explanation |
|---|---:|---:|---|
| Training images | — | **3,162** | Plus 1 non-image OS file: `train/Magnesium Deficiency/desktop.ini` |
| Validation images | — | **902** | All valid RGB JPEGs (`256 × 256`) |
| Test images | — | **461** | All valid RGB JPEGs (`256 × 256`) |
| **Total images** | **4,526** | **4,525** | Manuscript counted `desktop.ini` (`4,525 + 1 = 4,526`) |

- **Corrupt / Non-RGB files:** `0` corrupt images, `0` non-RGB images. Every image is `256 × 256` RGB JPEG.

---

## 3. Exact Duplicate Analysis

- **SHA-256 Byte-Level Hashing across all 4,525 images:**
  - Exact duplicate groups **within** any single split: **`0`**
  - Exact duplicate groups **across** `train/`, `val/`, and `test/`: **`0`**
- **Interpretation:** The leakage in Tomato-Village is **not** caused by verbatim file copies (`SHA-256` collisions = 0). Instead, every derived variant was transformed (flipped, rotated, zoomed, or brightness/contrast-shifted) and re-encoded, altering raw file bytes while preserving the underlying source leaf.

---

## 4. Near-Duplicate Analysis

Forensic matching combined **dHash** (64-bit), **2D-DCT pHash** (64-bit), **8-way dihedral orientation-invariant dHash** (`0°, 90°, 180°, 270°` × mirror flip), **EXIF capture timestamps**, and **visual inspection**.

Full pair-level machine-readable evidence (`5,981` audited pairs) is saved in [`dataset_audit/suspected_duplicate_pairs.csv`](file://<REPO_ROOT>/dataset_audit/suspected_duplicate_pairs.csv):

| Pair Category | Count in CSV | Evidence Criteria | Verification Status |
|---|---:|---|---|
| **Offline Augmented Variants (`orig` ↔ `_1.._7`)** | **5,831** | Identical `(class, base_stem)`, EXIF stripped on `_1.._7`, orientation-invariant dHash `0..4` on flips/brightness variants | **Confirmed same-source (`Visually_Verified_Offline_Augmentation`)** |
| **Same-Leaf Burst Re-Captures (`orig` ↔ `orig`)** | **87** | Same class, EXIF $\Delta t \le 15\text{s}$, `min(dHash, pHash, orient_dHash) <= 10` | **Highly probable / visually confirmed on sampled pairs (`Cat_B`)** |
| **Borderline Burst Pairs (`orig` ↔ `orig`)** | **40** | Same class, EXIF $\Delta t \le 15\text{s}$, `min(dHash, pHash, orient_dHash) ∈ {11, 12}` | **Uncertain (`Cat_C`)** — requires visual inspection per pair |
| **Distant-Time Perceptual Hash Collisions** | **23** | Same class, $\Delta t > 60\text{s}$ (up to 2 days), `min(dHash, pHash) <= 6` | **Confirmed distinct leaves (`Cat_D`)** — false-positive hash collisions due to white-paper centering |

### Visual Verification Highlights
- [`visual_augmented_variants.png`](file://<REPO_ROOT>/dataset_audit/visual_augmented_variants.png): Visually confirms that suffixes `_1` through `_7` correspond to deterministic offline transforms of the exact same leaf:
  - `_1`: horizontal flip (`rot0_flip`, orientation-invariant `dHash = 0..4`)
  - `_2`: vertical flip (`rot180_flip`, orientation-invariant `dHash = 0..4`)
  - `_3`: rotation with black padding corners
  - `_4`: zoomed crop
  - `_5`, `_6`, `_7`: brightness/exposure/contrast shifts (`raw_pHash = 0..4`)
- [`visual_base_original_pairs.png`](file://<REPO_ROOT>/dataset_audit/visual_base_original_pairs.png) & [`visual_burst_A_vs_C.png`](file://<REPO_ROOT>/dataset_audit/visual_burst_A_vs_C.png):
  - Burst pairs within $\Delta t \le 15\text{s}$ and `min_hash <= 10` (e.g., `train/Spotted Wilt Virus/IMG20220325111723.jpg` vs `test/.../IMG20220325111725.jpg`, `2s` apart; `train/Early_blight/IMG20220324122018.jpg` vs `val/.../IMG20220324122015.jpg`, `3s` apart) are **visually confirmed photographs of the exact same leaf**.
  - Distant-time hash matches (e.g., `train/Leaf Miner/IMG20220325135224.jpg` vs `val/.../IMG20220323111911.jpg`, 2 days apart, `pHash = 6`) are **visually confirmed distinct leaves**, proving perceptual hashing alone cannot be used blindly.
- [`visual_potassium_burst_check.png`](file://<REPO_ROOT>/dataset_audit/visual_potassium_burst_check.png): Confirms `train/Pottassium Deficiency/IMG20220325110545.jpg` and `val/.../IMG20220325110547.jpg` (`2s`, `dHash=8`) are the same leaf, and reveals that `val/.../IMG20220325111826.jpg` and `train/.../IMG20220325111833.jpg` (`7s` apart, zoomed framing) also appear to be the **same physical leaf** despite `hash > 10`.

---

## 5. Filename Relationship Analysis

Every single one of the **4,525** image filenames follows strict realme smartphone timestamp conventions:
- **`2,103` files:** `IMGYYYYMMDDHHMMSS.jpg` (e.g., `IMG20220323100125.jpg`) — **100% retain EXIF metadata**.
- **`2,422` files:** `IMGYYYYMMDDHHMMSS_<1..7>.jpg` — **0% retain EXIF metadata**.

Crucially, offline augmentation (`×8` expansion: `orig + _1.._7`) was applied **asymmetrically to only 5 of the 8 classes** before train/val/test splitting:

| Class | Base Originals (`<no_suffix>`) | Variants (`_1.._7`) | Expansion Factor |
|---|---:|---:|---:|
| `Early_blight` | 62 | 434 (`62 × 7`) | **8×** |
| `Late_blight` | 113 | 791 (`113 × 7`) | **8×** |
| `Magnesium Deficiency` | 117 | 819 (`117 × 7`) | **8×** |
| `Nitrogen Deficiency` | 45 | 315 (`45 × 7`) | **8×** |
| `Pottassium Deficiency` | 9 | 63 (`9 × 7`) | **8×** |
| `Healthy` | 216 | 0 | **1×** (no offline aug) |
| `Leaf Miner` | 1,024 | 0 | **1×** (no offline aug) |
| `Spotted Wilt Virus` | 517 | 0 | **1×** (no offline aug) |

---

## 6. Source-Image Grouping Methodology

Candidate groups are cataloged in [`dataset_audit/source_image_groups.csv`](file://<REPO_ROOT>/dataset_audit/source_image_groups.csv) using four explicit evidence tiers:

- **Category A — Confirmed Same-Source Augmented Groups (`346` stem groups, `2,768` images):** Base `IMG*.jpg` + its `_1.._7` offline variants (confirmed via base stem + EXIF presence/absence + orientation-invariant hash + visual check).
- **Category B — Highly Probable Same-Source Burst Clusters (`75` multi-stem clusters merging `161` base stems):** Base originals in the same class captured within $\Delta t \le 15\text{s}$ with `min(dHash, pHash, orient_dHash) <= 10` (plus their `_1.._7` variants). Merging Category A + Category B reduces **`2,103` base stems** to **`2,017` burst clusters**.
- **Category C — Uncertain Relationships (`40` base pairs with $\Delta t \le 15\text{s}$ and `min_hash ∈ {11, 12}`, plus potential zoomed re-shots within `15s` such as `Potassium Deficiency 111826/111833`):** Left unmerged in the baseline `2,017` cluster graph unless visually audited, and flagged explicitly so uncertain merges are documented rather than guessed.
- **Category D — Independent Single Photographs:** Base originals with no `_1.._7` variants and no $\Delta t \le 15\text{s}$ hash-proximate burst match (`1,636` standalone single-photo groups; note that `23` distant-time hash matches were confirmed distinct leaves in Category D).

---

## 7. Per-Class Independent Sample Counts

Machine-readable summary saved in [`dataset_audit/class_distribution_audit.csv`](file://<REPO_ROOT>/dataset_audit/class_distribution_audit.csv):

| Disease Class | Raw Split (`Tr / Va / Te`) | Raw Total | Unique Base Stems (Cat. A) | Leaked Stems Across Splits | Test Images Leaked via Stem | Burst Clusters (Cat. A+B) | Leaked Burst Clusters |
|---|---|---:|---:|---:|---:|---:|---:|
| `Early_blight` | 347 / 99 / 50 | 496 | **62** | 60 (96.8%) | **50 / 50 (100%)** | **58** | 56 |
| `Healthy` | 151 / 43 / 22 | 216 | **216** | 0 (0.0%) | 0 / 22 (0%) | **201** | 5 |
| `Late_blight` | 632 / 180 / 92 | 904 | **113** | 107 (94.7%) | **92 / 92 (100%)** | **102** | 97 |
| `Leaf Miner` | 716 / 204 / 104 | 1,024 | **1,024** | 0 (0.0%) | 0 / 104 (0%) | **992** | 16 |
| `Magnesium Deficiency` | 654 / 187 / 95 | 936 | **117** | 109 (93.2%) | **95 / 95 (100%)** | **108** | 100 |
| `Nitrogen Deficiency` | 251 / 72 / 37 | 360 | **45** | 43 (95.6%) | **37 / 37 (100%)** | **44** | 42 |
| `Pottassium Deficiency` | 50 / 14 / 8 | 72 | **9** | 8 (88.9%) | **8 / 8 (100%)** | **8** | 7 |
| `Spotted Wilt Virus` | 361 / 103 / 53 | 517 | **517** | 0 (0.0%) | 0 / 53 (0%) | **504** | 5 |
| **Total** | **3,162 / 902 / 461** | **4,525** | **2,103** | **327** | **282 / 461 (61.17%)** | **2,017** | **328** |

- **Class Imbalance Ratios:**
  - Raw files: `1,024 : 72` = **14.22 : 1**
  - Independent Base Stems (Cat. A): `1,024 : 9` = **113.78 : 1**
  - Independent Burst Clusters (Cat. A+B): `992 : 8` = **124.00 : 1**

---

## 8. Leakage Assessment

1. **100% Test Leakage in All 5 Augmented Classes:** Every single test image (`282 / 282`) in `Early_blight`, `Late_blight`, `Magnesium Deficiency`, `Nitrogen Deficiency`, and `Pottassium Deficiency` is an offline variant (`_1.._7` or `orig`) whose source photograph has sibling variants inside `train/` and/or `val/`.
2. **Potassium Deficiency (`9` base photos / `8` burst clusters):** All `8` test images come from just `5` of the `9` source leaves (`IMG20220324115111`, `25110547`, `25111521`, `25111826`, `25112941`), **every one of which also has 3–6 copies in `train/`**. Zero genuinely unseen Potassium Deficiency leaves exist in the current test split.
3. **Additional Burst Re-Capture Leakage in Non-Augmented Classes:** Even in `Healthy`, `Leaf Miner`, and `Spotted Wilt Virus`, **26** burst-shot leaf groups span `train`/`val`/`test` (e.g., `train/Spotted Wilt Virus/IMG20220325111723.jpg` vs `test/.../IMG20220325111725.jpg`, `2s` apart).
4. **Why Previous Results Were Skewed:** This explains why the previous checkpoints scored `98.95%` F1 on `Magnesium Deficiency` and `100%` recall on `Nitrogen Deficiency` (100% leaked test sets), while dropping to `68%–83%` recall on `Healthy` and `Spotted Wilt Virus` (un-augmented classes with genuinely unseen test leaves).

---

## 9. Alternative Splitting Strategies

### Approach A: Source-Group-Aware Split (Grouping on Burst Clusters, Retaining `_1.._7` Only Inside Training)
- **Design:** Group all 4,525 images by `burst_cluster_id` (`2,017` clusters; or `2,016` if `111826/111833` is merged after visual check). Partition **clusters** into Train / Val / Test (or $K$-fold CV).
- **Critical Safeguard:** Even when grouped, retaining `_1.._7` offline variants inside `val` or `test` would weight each original leaf `8×` in 5 classes vs `1×` in 3 classes during evaluation, distorting accuracy and macro precision/recall! Therefore, under Approach A, **`val` and `test` should evaluate ONLY the un-augmented `orig` images** (1 image per leaf, or 1 representative per burst cluster), while training may optionally use offline `_1.._7` variants (though online PyTorch transforms in `dataset.py` already perform flips/rotations/crops/color jitter dynamically, making `_1.._7` redundant and skewing class priors `8×`).

### Approach B: Strict Independent-Image Split (Base Originals Only + Burst-Cluster Deduplication)
- **Design:** Exclude all `2,422` synthetic `_1.._7` offline-augmented files (`0` information added beyond online training augmentations, eliminates `8×` artificial class inflation on 5 classes), retain the `2,103` original camera images, and group/deduplicate by `burst_cluster_id` (`2,017` clusters → 1 representative per physical leaf, or burst-grouped folds).
- **Comparison Matrix:**

| Criterion | Approach A (Source-Group Split, keeping `_1.._7` in Train) | Approach B (Strict Independent Originals, Grouped by Burst Cluster) |
|---|---|---|
| **Class representation** | Distorted `8×` in 5 classes vs `1×` in 3 classes during training unless weighted | True empirical leaf counts (`8` to `992` leaves); true `124:1` imbalance exposed cleanly |
| **3-way 70/15/15 proportions** | `Potassium Deficiency`: ~5 train / 1–2 val / 1–2 test leaves | `Potassium Deficiency`: ~5 train / 1–2 val / 1–2 test leaves |
| **Independent test sample counts** | Identical to B if `val`/`test` use originals only | `Early_blight`: 58, `Late_blight`: 102, `Mg`: 108, `N`: 44, `K`: **8**, `Healthy`: 201, `Leaf Miner`: 992, `SWV`: 504 |
| **Group leakage** | `0%` across splits | `0%` across splits |
| **Statistical suitability** | Suffers same `n=8` ceiling in `Potassium Deficiency` on a single 3-way split | Identical `n=8` ceiling on single 3-way split; **much cleaner under 5-Fold StratifiedGroupKFold** |
| **Reproducibility** | Requires manifest + special handling of `_1.._7` exclusions in val/test | Cleanest, simplest, deterministic manifest on original EXIF-verified photographs |

---

## 10. Recommended Leakage-Free Split

**Recommendation:** **Approach B (Strict Independent-Image Grouping on `2,017` Burst Clusters) evaluated via 5-Fold `StratifiedGroupKFold` (or Nested / Train-Val-Test Fold Rotation) + 3 Random Seeds**, combined with explicit handling of the `Potassium Deficiency` bottleneck (`n = 8` clusters).

- **Why:**
  1. Eliminating the `2,422` redundant `_1.._7` files removes artificial `8×` sample inflation in 5 classes while [`dataset.py`](file://<REPO_ROOT>/dataset.py) already applies stronger online augmentations (`RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation`, `ColorJitter`, `RandomErasing`).
  2. Evaluating a **single** fixed 70/15/15 3-way split leaves only **1–2 test leaves** in `Potassium Deficiency` and **~6–7 test leaves** in `Nitrogen Deficiency`, making single-split test accuracy statistically meaningless. Using **5-fold `StratifiedGroupKFold`** across the `2,017` burst clusters allows every independent leaf in the dataset to be evaluated cleanly once out-of-fold, while keeping an inner validation split (or fold rotation) for early stopping.
  3. Crucially, because `Potassium Deficiency` has only **8** independent burst clusters (`7–8` unique leaves visually), **the study must explicitly choose one of two scientifically defensible scopes**:
     - **Option 1 (7-Class Study, Primary Benchmark):** Exclude `Potassium Deficiency` (`n=8` leaves is below minimum statistical viability for train/val/test deep learning) and evaluate **7 classes** (where the smallest class is `Nitrogen Deficiency` with `44` independent leaves / `45` base stems, allowing `~8–9` test leaves per fold in 5-fold CV, or `30/7/7` in a 3-way split).
     - **Option 2 (8-Class Study with Explicit Few-Shot Caveat / Supplemented Data):** Keep 8 classes ONLY if using **5-fold `StratifiedGroupKFold`** (noting clearly in the paper that `Potassium Deficiency` has `n=8` independent leaves, making it a low-sample stress test rather than a high-power estimate) OR supplement `Potassium Deficiency` with verified independent external samples.

---

## 11. Dataset Feasibility Assessment (Step 6)

- **Eight-class classification?** Only **marginally** feasible as a descriptive benchmark because `Potassium Deficiency` has only **8 independent burst clusters (`7–8` unique leaves)**. Deep CNN classification with `n=5–6` training leaves cannot learn generalizable potassium deficiency features reliably.
- **Three-way train/validation/test partitioning?** **Not statistically viable** for an 8-class single split (`Potassium Deficiency` gets `~1` test leaf; `Nitrogen Deficiency` gets `~6–7` test leaves; `Early_blight` gets `~8–9` test leaves). **Viable only** via **5-Fold `StratifiedGroupKFold`** (on 7 classes, or 8 classes with explicit low-support caveat).
- **Three independent training seeds?** **Supported** operationally once grouped splits are fixed, though variance on `n=8` (`Potassium`) and `n=44` (`Nitrogen`) will legitimately be much wider than previously reported.
- **Reliable per-class evaluation & statistical uncertainty estimation?** Feasible for `Leaf Miner` (`992`), `Spotted Wilt Virus` (`504`), `Healthy` (`201`), `Magnesium Deficiency` (`108`), `Late_blight` (`102`), `Early_blight` (`58`), and marginally for `Nitrogen Deficiency` (`44`) via out-of-fold pooling across 5 folds + Wilson/bootstrap confidence intervals. **Not reliable** for `Potassium Deficiency` (`n=8`) without additional independent data.

---

## 12. Remaining Uncertainties & Scientific Implications for the Manuscript

### Remaining Uncertainties
1. **Plant-Level Independence:** Multiple leaves photographed minutes apart on `2022-03-23..25` could come from the same tomato plant or field plot; timestamps >15s cannot prove distinct plants.
2. **40 Borderline Pairs (`Cat_C`) & `Potassium 111826/111833`:** Visually, `111826` and `111833` appear to be the same leaf re-framed 7s apart despite `hash > 10`; all `40` `Cat_C` pairs (plus `Potassium` `111826/111833`) should be visually audited or merged conservatively under a `dt <= 15s` same-class rule before finalizing the clean split manifest.

### Scientific Implications for *Journal of Plant Diseases and Protection*
1. **Invalidation of Current Table I Results:** The reported 90.67%–93.06% scores cannot be published as generalization metrics because **100% of test images in 5 out of 8 classes were leaked offline augmentations of training leaves**.
2. **Reframing "Real-World" Claims:** Because every multiclass image in Tomato-Village is a **detached leaf on white paper**, the manuscript must frame the benchmark accurately as **controlled-backdrop field-collected detached-leaf imagery** rather than complex in-field canopy segmentation/classification, and include true external field testing if real-world claims are retained.

---

## Final Recommendation Summary

1. **Can we construct a scientifically defensible leakage-free dataset?**  
   **Yes** for **7 classes** (`2,009` independent burst clusters across `Early_blight`, `Healthy`, `Late_blight`, `Leaf Miner`, `Magnesium Deficiency`, `Nitrogen Deficiency`, `Spotted Wilt Virus`), and **only with explicit low-sample caveats** if retaining `Potassium Deficiency` (`n = 8` independent leaves).
2. **How many independent source images are available?**  
   - **`2,103`** EXIF-verified original camera photographs (`IMG*.jpg`).
   - **`2,017`** conservative independent leaf clusters after merging `87` same-leaf burst re-captures (`Cat_B`, `dt <= 15s` & `min_hash <= 10`).
3. **What split strategy should be used?**  
   **Approach B (Strict Independent Originals Only, grouped by `burst_cluster_id`)** with **5-Fold `StratifiedGroupKFold`** (using one fold for validation/early stopping, one fold for out-of-fold testing, and 3 folds for training — rotated across all 5 folds) and online PyTorch augmentations during training only.
4. **Is the dataset sufficient for the proposed eight-class study?**  
   **No, not on a single 3-way split without modification**, because `Potassium Deficiency` has only **8** independent leaves (`1–2` test leaves in a 70/15/15 split). Either exclude `Potassium Deficiency` (reporting a rigorous **7-class** study), collect/add verified external independent samples, or evaluate under 5-fold `StratifiedGroupKFold` while explicitly reporting `n = 8` as a few-shot limitation.
5. **What changes will be necessary in the experimental methodology?**  
   1. Replace `ImageFolder(train/val/test)` directory loading with a deterministic, group-stratified manifest built from [`dataset_audit/source_image_groups.csv`](file://<REPO_ROOT>/dataset_audit/source_image_groups.csv) (excluding the `2,422` `_1.._7` offline variants from `val`/`test` and fixing `desktop.ini`).
   2. Switch from a single split (`seed=42`) to **5-fold `StratifiedGroupKFold` × 3 seeds** with class-weighted loss / balanced sampling ablation.
   3. Re-train all 4 models completely for 15 epochs (fixing DenseNet121's aborted epoch-9 checkpoint), fix MPS latency synchronization (`torch.mps.synchronize()` at `batch_size=1`), and report per-class metrics with `mean ± SD` and statistical significance tests.

---

### Generated Forensic Artifacts ([`dataset_audit/`](file://<REPO_ROOT>/dataset_audit/))
- [`suspected_duplicate_pairs.csv`](file://<REPO_ROOT>/dataset_audit/suspected_duplicate_pairs.csv) (`5,981` pair records with paths, splits, hashes, $\Delta t$, confidence, and verification status)
- [`source_image_groups.csv`](file://<REPO_ROOT>/dataset_audit/source_image_groups.csv) (`2,103` stem groups mapped to `2,017` burst clusters and evidence tiers `A/B/D`)
- [`class_distribution_audit.csv`](file://<REPO_ROOT>/dataset_audit/class_distribution_audit.csv) (per-class raw, stem, burst-cluster, and test-leakage counts)
- [`visual_augmented_variants.png`](file://<REPO_ROOT>/dataset_audit/visual_augmented_variants.png), [`visual_base_original_pairs.png`](file://<REPO_ROOT>/dataset_audit/visual_base_original_pairs.png), [`visual_burst_threshold_check.png`](file://<REPO_ROOT>/dataset_audit/visual_burst_threshold_check.png), [`visual_burst_A_vs_C.png`](file://<REPO_ROOT>/dataset_audit/visual_burst_A_vs_C.png), [`visual_other_classes_backdrop.png`](file://<REPO_ROOT>/dataset_audit/visual_other_classes_backdrop.png), [`visual_potassium_burst_check.png`](file://<REPO_ROOT>/dataset_audit/visual_potassium_burst_check.png)
