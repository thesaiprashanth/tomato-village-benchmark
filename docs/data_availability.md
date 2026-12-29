# Data Availability & Licensing Statement

## 1. Upstream Tomato-Village Dataset
The raw images analyzed in this study originate from the third-party **Tomato-Village** dataset:
- **Repository:** `https://github.com/mamta-joshi-gehlot/Tomato-Village`
- **Publication:** Gehlot, M., Saxena, R. K., & Gandhi, G. C. (2023). *Tomato-Village: A dataset for end-to-end tomato disease detection in a real-world environment*. Multimedia Systems, 29, 3305–3328. `https://doi.org/10.1007/s00530-023-01158-y`

At inspection time (`2026-12-29`), the upstream GitHub repository declared **`license: None`**. Because explicit permission for third-party image redistribution has not been granted under a standard open data license:
- **Raw images are NOT redistributed** in this repository (`dataset/` is `.gitignore`-excluded).
- **Pixel-crop visualizations (`visual_*.png` contact sheets and `fig6_gradcam_audit.*`) are also excluded** from public redistribution.

## 2. Publicly Available Derived Audit & Split Artifacts (CC BY 4.0)
All non-image derived artifacts created during our forensic audit are openly published under CC BY 4.0 (`LICENSE`):
- `dataset_audit/duplicate_detection/suspected_duplicate_pairs.csv`: pairwise hash & EXIF timing distances.
- `dataset_audit/burst_clustering/source_image_groups.csv`: stem & burst cluster groupings.
- `dataset_audit/validation/class_distribution_audit.csv`: class-wise leakage accounting.
- `manifests/original_images.csv` (`2,103` rows), `manifests/cleaned_dataset.csv` (`2,094` primary rows), `manifests/potassium_exploratory_manifest.csv` (`9` rows), `manifests/burst_clusters.csv` (`1,978` clusters), `manifests/excluded_images.csv` (`2,422` offline variants + `9` Potassium rows), and `manifests/fold_splits/`.

## 3. Obtaining & Linking the Dataset Locally
```bash
git clone https://github.com/mamta-joshi-gehlot/Tomato-Village.git /tmp/Tomato-Village
# Copy or symlink the dataset/{train,val,test} tree into <REPO_ROOT>/dataset/
# Verify exact manifest coverage (expected: 2,103 original images found on disk):
python manifests/verify_leakage.py --check_disk
```
*(Wait: upstream Tomato-Village organizes variant folders; verify `dataset/{train,val,test}/<Class>/<Filename>` resolves every `relative_path` in `manifests/original_images.csv` via `python manifests/verify_leakage.py --check_disk`.)*
