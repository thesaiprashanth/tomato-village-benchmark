# Dataset Audit & Split Reproduction Notes

## 1. Upstream Tomato-Village Accounting
- **Upstream repository:** `https://github.com/mamta-joshi-gehlot/Tomato-Village` (Gehlot et al., *Multimedia Systems*, 2023).
- **Upstream dataset distribution:** `4,525` JPEG/image files across `train` (`3,162`), `val` (`902`), and `test` (`461`), plus `1` OS metadata file (`desktop.ini`).
- **Two structural sources of data leakage found:**
  1. **Offline augmentation leakage (`_1`..`_7` variants):** Five of the eight classes (`Early_blight`, `Late_blight`, `Magnesium Deficiency`, `Nitrogen Deficiency`, `Pottassium Deficiency`) contain offline-generated augmented variants (`2,422` files across `_1`..`_7` suffixes) scattered independently across `train`, `val`, and `test`. Every single `test` image in those five classes (`282 / 282`) shares a base filename stem with `train` or `val`.
  2. **Same-session camera burst clusters:** Even after discarding all `2,422` offline variants, retaining `2,103` original camera captures reveals near-identical sequential burst captures taken seconds apart (Category A/B EXIF + perceptual hash clusters, plus `40` Category C borderline pairs).

## 2. Why Visual Contact Sheets Are Excluded Here
During the original local audit, contact-sheet inspection figures (`visual_*.png`) were generated to inspect duplicate pairs visually. Because upstream `Tomato-Village` does not carry an open redistribution license, **raw Tomato-Village images and pixel-crop contact sheets are omitted from this repository**.

All non-pixel forensic records—hashes, EXIF capture timestamps, pairwise distances, burst cluster membership, original-to-variant mappings, and exclusion justifications—are published in full under `dataset_audit/` and `manifests/`.

## 3. Regenerating Manifests & Splits Locally
Once you obtain `Tomato-Village` locally under `dataset/{train,val,test}/<Class>/`, you can verify and regenerate all manifests with:
```bash
python manifests/verify_leakage.py --check_disk
python manifests/generate_leakage_free_splits.py
```
Note that `manifests/cleaned_dataset.csv`, `manifests/potassium_exploratory_manifest.csv`, `manifests/original_images.csv`, `manifests/burst_clusters.csv`, `manifests/excluded_images.csv`, and `manifests/fold_splits/*` are already pre-generated and verifiable offline (without raw images) via:
```bash
python manifests/verify_leakage.py
```
