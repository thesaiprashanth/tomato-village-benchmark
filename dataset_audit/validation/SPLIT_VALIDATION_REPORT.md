# Leakage-Free Split Validation Report

- **Generated (UTC):** `2026-12-23T12:08:17.865297+00:00`
- **Script:** `experiment_v2/splits/generate_leakage_free_splits.py` (v1.0.0)
- **Validation Status:** **ALL CHECKS PASSED**
- **Protocol:** Alternative C — 7-Class Leakage-Free Primary Benchmark + Separate Exploratory `Pottassium Deficiency` Manifest
- **Grouping Policy:** Conservative `Cat A + Cat B + Cat C` (`40` `Cat_C` borderline pairs merged across `burst_cluster_id`)
- **Cross-Validation:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`

## 1. Dataset Accounting Summary

| Category | Count | Notes |
|---|---:|---|
| Total image files on disk | 4,525 | Read-only scan of `<REPO_ROOT>/dataset/{train,val,test}` (1 non-image file ignored: `desktop.ini`) |
| Excluded offline augmented variants (`_1.._7`) | 2,422 | Excluded from both primary and exploratory manifests |
| Total original EXIF-verified photographs | 2,103 | Exact 1-to-1 match with `unique_base_stems` in forensic audit |
| **Primary 7-class images** | **2,094** | Stored in `primary_dataset_manifest.csv` |
| **Primary conservative groups (`Cat A+B+C`)** | **1,970** | Merged from 2,009 `Cat A+B` burst clusters across 40 `Cat_C` pairs |
| **Exploratory `Pottassium Deficiency` images** | **9** | Preserved separately in `potassium_exploratory_manifest.csv` (8 conservative groups) |

## 2. Programmatic Validation Checks

| Check | Status | Verification Detail |
|---|---|---|
| All primary & exploratory manifest files exist on disk | **PASS** | missing_primary=0, missing_exploratory=0 |
| No offline augmented variants (_1.._7) in primary or exploratory manifest | **PASS** | bad_primary=0, bad_exploratory=0 |
| No Pottassium Deficiency image appears in primary manifest, folds, or CV splits | **PASS** | primary=0, folds=0, cv=0 |
| Every original image accounted for exactly once; all offline augmentations excluded | **PASS** | primary=2094, exploratory=9, total_originals=2103 (audit=2103), excluded_variants=2422, disk_images=4525 |
| Every conservative group belongs to exactly one fold | **PASS** | unique_primary_groups=1970, multi_fold_violations=0 |
| All 5 rotations assign every primary image to exactly 1 partition with 0 group leakage | **PASS** | leakage_total=0, partition_errors=0 |
| Image and group counts match forensic audit expectations | **PASS** | primary_imgs=2094 (exp 2094), primary_groups=1970 (exp 1970), exploratory_imgs=9 (exp 9), exploratory_groups=8 (exp 8), excluded_variants=2422 (exp 2422) |

## 3. Primary 7-Class Distribution & Fold Assignments (`Groups / Images`)

| Disease Class (`disease_class`) | Normalized Label | Total `(G / Img)` | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---:|---:|---:|---:|---:|---:|
| `Early_blight` | Early Blight | 58 / 62 | 11 / 12 | 12 / 13 | 12 / 13 | 12 / 12 | 11 / 12 |
| `Healthy` | Healthy | 198 / 216 | 41 / 44 | 39 / 43 | 39 / 43 | 40 / 43 | 39 / 43 |
| `Late_blight` | Late Blight | 99 / 113 | 20 / 23 | 19 / 22 | 20 / 23 | 19 / 22 | 21 / 23 |
| `Leaf Miner` | Leaf Miner | 969 / 1024 | 195 / 205 | 194 / 205 | 193 / 204 | 193 / 205 | 194 / 205 |
| `Magnesium Deficiency` | Magnesium Deficiency | 108 / 117 | 21 / 23 | 22 / 24 | 23 / 24 | 21 / 23 | 21 / 23 |
| `Nitrogen Deficiency` | Nitrogen Deficiency | 44 / 45 | 9 / 9 | 9 / 9 | 9 / 9 | 8 / 9 | 9 / 9 |
| `Spotted Wilt Virus` | Spotted Wilt Virus | 494 / 517 | 98 / 103 | 99 / 103 | 99 / 104 | 99 / 104 | 99 / 103 |
| **Total** | **7 Primary Classes** | **1,970 / 2,094** | **395 / 419** | **394 / 419** | **395 / 420** | **392 / 418** | **394 / 418** |

## 4. Outer-Fold Rotation Summary (`3 Train / 1 Val / 1 Test`)

| Outer Fold | Train Folds | Val Fold | Test Fold | Train `(G / Img)` | Val `(G / Img)` | Test `(G / Img)` | Group Overlap |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | {3,4,5} | 2 | 1 | 1,181 / 1,256 | 394 / 419 | 395 / 419 | **0** |
| 2 | {1,4,5} | 3 | 2 | 1,181 / 1,255 | 395 / 420 | 394 / 419 | **0** |
| 3 | {1,2,5} | 4 | 3 | 1,183 / 1,256 | 392 / 418 | 395 / 420 | **0** |
| 4 | {1,2,3} | 5 | 4 | 1,184 / 1,258 | 394 / 418 | 392 / 418 | **0** |
| 5 | {2,3,4} | 1 | 5 | 1,181 / 1,257 | 395 / 419 | 394 / 418 | **0** |

## 5. Notes & Label Compatibility Warnings

- **Source folder spelling preserved:** The dataset directory and raw label `Pottassium Deficiency` (double `t`) are preserved verbatim in `disease_class` across manifests for trace consistency; `normalized_class` provides the corrected display name `Potassium Deficiency`.
- **Exploratory isolation:** All 9 original `Pottassium Deficiency` photographs (8 burst clusters) are excluded from `primary_dataset_manifest.csv`, `five_fold_assignments.csv`, and `cross_validation_splits.csv` and preserved exclusively in `potassium_exploratory_manifest.csv`.
- **Training seeds:** Fixed folds (`random_state=42`) must remain identical across future training seeds `[42, 123, 2026]`.
