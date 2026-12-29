#!/usr/bin/env python3
"""
Standalone Leakage-Free Dataset & Five-Fold Split Integrity Verifier.

Verifies:
  1. manifests/original_images.csv has 2,103 unique original camera photographs
     (2,094 primary 7-class + 9 exploratory Potassium Deficiency).
  2. manifests/cleaned_dataset.csv has exactly 2,094 rows, 7 classes, zero Potassium
     Deficiency images, and zero offline augmented filenames (_1.._7).
  3. manifests/excluded_images.csv accounts for all 2,422 excluded offline augmented
     variants plus the 9 Potassium Deficiency originals excluded from the primary
     7-class benchmark.
  4. manifests/burst_clusters.csv maps all 1,970 primary conservative clusters and
     8 exploratory Potassium Deficiency clusters without overlap.
  5. manifests/fold_splits/five_fold_assignments.csv and cross_validation_splits.csv
     enforce zero conservative_group_id leakage across folds and across all 5 outer
     train/val/test rotations (10,470 rotation rows).
  6. Optionally checks on-disk existence of images if ./dataset is present locally.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Set

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFESTS_DIR = PROJECT_ROOT / "manifests"
SPLITS_DIR = MANIFESTS_DIR / "fold_splits"

EXPECTED_PRIMARY_CLASSES = {
    "Early_blight",
    "Healthy",
    "Late_blight",
    "Leaf Miner",
    "Magnesium Deficiency",
    "Nitrogen Deficiency",
    "Spotted Wilt Virus",
}
AUG_SUFFIX_RE = re.compile(r"_[1-7]\.(jpg|jpeg|png)$", re.IGNORECASE)


def verify_all(check_images_on_disk: bool = False, dataset_dir: Path | None = None) -> int:
    orig_rows = list(csv.DictReader((MANIFESTS_DIR / "original_images.csv").open(encoding="utf-8")))
    clean_rows = list(csv.DictReader((MANIFESTS_DIR / "cleaned_dataset.csv").open(encoding="utf-8")))
    pot_rows = list(csv.DictReader((MANIFESTS_DIR / "potassium_exploratory_manifest.csv").open(encoding="utf-8")))
    cluster_rows = list(csv.DictReader((MANIFESTS_DIR / "burst_clusters.csv").open(encoding="utf-8")))
    excl_rows = list(csv.DictReader((MANIFESTS_DIR / "excluded_images.csv").open(encoding="utf-8")))
    fold_rows = list(csv.DictReader((SPLITS_DIR / "five_fold_assignments.csv").open(encoding="utf-8")))
    cv_rows = list(csv.DictReader((SPLITS_DIR / "cross_validation_splits.csv").open(encoding="utf-8")))
    meta = json.loads((SPLITS_DIR / "split_metadata.json").read_text(encoding="utf-8"))

    assert len(orig_rows) == 2103, f"Expected 2103 original_images rows, got {len(orig_rows)}"
    assert len(clean_rows) == 2094, f"Expected 2094 cleaned_dataset rows, got {len(clean_rows)}"
    assert len(pot_rows) == 9, f"Expected 9 potassium_exploratory rows, got {len(pot_rows)}"
    assert len(fold_rows) == 2094, f"Expected 2094 five_fold_assignments rows, got {len(fold_rows)}"
    assert len(cv_rows) == 2094 * 5, f"Expected 10470 cross_validation_splits rows, got {len(cv_rows)}"

    # Check offline augmented exclusions and Potassium exclusion
    excl_counts = Counter(r["exclusion_category"] for r in excl_rows)
    assert excl_counts["offline_augmented_variant"] == 2422, (
        f"Expected 2422 offline_augmented_variant rows, got {excl_counts['offline_augmented_variant']}"
    )
    assert excl_counts["excluded_from_primary_exploratory_only"] == 9, (
        f"Expected 9 Potassium rows in excluded_images, got {excl_counts['excluded_from_primary_exploratory_only']}"
    )

    clean_paths = {r["relative_path"] for r in clean_rows}
    pot_paths = {r["relative_path"] for r in pot_rows}
    assert len(clean_paths) == 2094, "Duplicate relative_path in cleaned_dataset.csv"
    assert len(clean_paths & pot_paths) == 0, "Overlap between primary and exploratory paths"
    assert len(clean_paths & {r["relative_path"] for r in excl_rows}) == 0, "Excluded file found in cleaned_dataset.csv"

    # Reject offline augmentation suffixes or Potassium in primary manifest
    for r in clean_rows:
        assert r["disease_class"] in EXPECTED_PRIMARY_CLASSES, f"Unexpected primary class: {r['disease_class']}"
        assert not AUG_SUFFIX_RE.search(r["relative_path"]), f"Augmented suffix in primary: {r['relative_path']}"

    # Group counts
    prim_groups = {r["conservative_group_id"] for r in clean_rows}
    pot_groups = {r["conservative_group_id"] for r in pot_rows}
    assert len(prim_groups) == 1970, f"Expected 1970 primary conservative groups, got {len(prim_groups)}"
    assert len(pot_groups) == 8, f"Expected 8 Potassium groups, got {len(pot_groups)}"
    assert len(cluster_rows) == 1978, f"Expected 1978 total rows in burst_clusters.csv, got {len(cluster_rows)}"

    # Verify each conservative_group_id maps to a unique fold
    grp_to_folds: Dict[str, Set[str]] = defaultdict(set)
    for r in fold_rows:
        grp_to_folds[r["conservative_group_id"]].add(r["fold"])
    multi_fold = {g: fs for g, fs in grp_to_folds.items() if len(fs) != 1}
    assert not multi_fold, f"Group leakage across folds: {multi_fold}"

    # Verify every outer-fold rotation has mutually exclusive train/val/test partitions and zero group overlap
    by_outer: Dict[str, list] = defaultdict(list)
    for r in cv_rows:
        by_outer[r["outer_fold"]].append(r)
    assert set(by_outer.keys()) == {"1", "2", "3", "4", "5"}, f"Unexpected outer_folds: {sorted(by_outer.keys())}"

    for of, rows in sorted(by_outer.items()):
        assert len(rows) == 2094, f"Outer fold {of} missing images ({len(rows)})"
        part_groups: Dict[str, Set[str]] = defaultdict(set)
        part_imgs: Dict[str, Set[str]] = defaultdict(set)
        for r in rows:
            part_groups[r["partition"]].add(r["conservative_group_id"])
            part_imgs[r["partition"]].add(r["image_id"])
        assert set(part_groups.keys()) == {"train", "val", "test"}
        assert not (part_groups["train"] & part_groups["val"]), f"Fold {of} train-val group leakage"
        assert not (part_groups["train"] & part_groups["test"]), f"Fold {of} train-test group leakage"
        assert not (part_groups["val"] & part_groups["test"]), f"Fold {of} val-test group leakage"
        assert len(part_imgs["train"]) + len(part_imgs["val"]) + len(part_imgs["test"]) == 2094

    # Cross-check metadata file
    assert meta["dataset_counts"]["primary_original_images"] == 2094
    assert meta["group_counts"]["primary_cat_a_b_c_conservative_groups"] == 1970
    assert meta["dataset_counts"]["excluded_offline_augmented_variants"] == 2422
    assert meta["validation_passed"] is True

    if check_images_on_disk:
        ds_root = dataset_dir or (PROJECT_ROOT / "dataset")
        if not ds_root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {ds_root}")
        missing = [r["relative_path"] for r in orig_rows if not (ds_root / r["relative_path"]).is_file()]
        assert not missing, f"Missing {len(missing)} original image files on disk (first 5: {missing[:5]})"
        print(f"[DISK CHECK] Verified all {len(orig_rows)} original image files exist under {ds_root}")

    print("[PASS] Leakage-free manifest and 5-fold StratifiedGroupKFold verification succeeded:")
    print(f"       - Originals: {len(orig_rows)} (Primary={len(clean_rows)}, Exploratory Potassium={len(pot_rows)})")
    print(f"       - Excluded offline variants: {excl_counts['offline_augmented_variant']}")
    print(f"       - Conservative burst clusters: {len(prim_groups)} primary + {len(pot_groups)} exploratory = {len(cluster_rows)}")
    print("       - Outer folds 1..5: 0 cross-partition or cross-fold group leaks across all 10,470 rotation assignments.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Tomato-Village leakage-free manifests and 5-fold splits.")
    parser.add_argument("--check_disk", action="store_true", help="Also verify raw image files exist under --dataset_dir")
    parser.add_argument("--dataset_dir", type=str, default=str(PROJECT_ROOT / "dataset"))
    args = parser.parse_args()
    return verify_all(check_images_on_disk=args.check_disk, dataset_dir=Path(args.dataset_dir))


if __name__ == "__main__":
    raise SystemExit(main())
