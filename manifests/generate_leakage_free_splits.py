#!/usr/bin/env python3
"""
Reproducible, Leakage-Free Dataset Manifest and 5-Fold Grouped CV Split Generator.

Implements Alternative C from EXPERIMENTAL_PROTOCOL_DESIGN.md:
  - Primary 7-class benchmark: 2,094 original EXIF-verified camera photographs
    grouped conservatively under Cat A + Cat B + Cat C (1,970 conservative groups).
  - Exploratory manifest: 9 original 'Pottassium Deficiency' photographs (8 groups),
    kept isolated from the primary 7-class fold assignments.
  - Excludes all 2,422 offline augmented variants (_1.._7).
  - Generates fixed 5-fold StratifiedGroupKFold (n_splits=5, shuffle=True, random_state=42)
    and 5 outer-fold cyclic rotations (3 train / 1 val / 1 test).

Strictly read-only with respect to <REPO_ROOT>/dataset and <REPO_ROOT>/dataset_audit.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

SCRIPT_VERSION = "1.0.0"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
AUDIT_DIR = PROJECT_ROOT / "dataset_audit"
OUTPUT_DIR = PROJECT_ROOT / "manifests" / "fold_splits"

SOURCE_GROUPS_CSV = AUDIT_DIR / "burst_clustering" / "source_image_groups.csv"
CLASS_AUDIT_CSV = AUDIT_DIR / "class_distribution_audit.csv"
SUSPECTED_PAIRS_CSV = AUDIT_DIR / "duplicate_detection" / "suspected_duplicate_pairs.csv"

EXCLUDED_CLASS_RAW = "Pottassium Deficiency"
EXPLORATORY_EXCLUSION_REASON = (
    "Insufficient independent source clusters (n=8 burst clusters, 9 original photos) "
    "for statistically powered 5-fold grouped validation/early stopping; isolated into "
    "potassium_exploratory_manifest.csv per Alternative C."
)

CLASS_DISPLAY_MAP: Dict[str, str] = {
    "Early_blight": "Early Blight",
    "Healthy": "Healthy",
    "Late_blight": "Late Blight",
    "Leaf Miner": "Leaf Miner",
    "Magnesium Deficiency": "Magnesium Deficiency",
    "Nitrogen Deficiency": "Nitrogen Deficiency",
    "Pottassium Deficiency": "Potassium Deficiency",
    "Spotted Wilt Virus": "Spotted Wilt Virus",
}

OFFLINE_AUG_PATTERN = re.compile(r"^(.+)_(\d+)$")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
PLANNED_TRAINING_SEEDS = [42, 123, 2026]
FOLD_RANDOM_STATE = 42
N_SPLITS = 5


class UnionFind:
    """Deterministic disjoint-set structure using lexicographically smallest root."""

    def __init__(self, elements: List[str]) -> None:
        self.parent: Dict[str, str] = {e: e for e in elements}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def scan_dataset_inventory(dataset_dir: Path) -> Tuple[Set[str], int, int]:
    """Read-only scan of <REPO_ROOT>/dataset for existence and file accounting."""
    all_image_relpaths: Set[str] = set()
    non_image_files = 0
    for split_name in ("train", "val", "test"):
        split_dir = dataset_dir / split_name
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Expected split directory missing: {split_dir}")
        for p in split_dir.rglob("*"):
            if p.is_file():
                if p.suffix.lower() in IMAGE_EXTENSIONS:
                    all_image_relpaths.add(p.relative_to(dataset_dir).as_posix())
                else:
                    non_image_files += 1
    return all_image_relpaths, len(all_image_relpaths), non_image_files


def extract_original_relpath(row: Dict[str, str]) -> Tuple[str, List[str]]:
    """
    Identify the single original camera photograph (<base_stem>.jpg) and any offline
    variants from member_files in source_image_groups.csv.
    """
    base_stem = row["base_stem"]
    members = [m.strip() for m in row["member_files"].split("|") if m.strip()]
    originals: List[str] = []
    variants: List[str] = []
    for rel in members:
        stem = Path(rel).stem
        if stem == base_stem:
            if OFFLINE_AUG_PATTERN.match(stem):
                raise ValueError(
                    f"Base stem {base_stem} matches offline augmentation pattern: {rel}"
                )
            originals.append(rel)
        else:
            m = OFFLINE_AUG_PATTERN.match(stem)
            if not m or m.group(1) != base_stem:
                raise ValueError(
                    f"Unexpected member filename '{rel}' for base_stem '{base_stem}'"
                )
            variants.append(rel)
    if len(originals) != 1:
        raise ValueError(
            f"Expected exactly 1 original image for stem_group_id={row['stem_group_id']}, "
            f"found {len(originals)}: {originals}"
        )
    if len(members) != int(row["variant_count"]):
        raise ValueError(
            f"variant_count mismatch for {row['stem_group_id']}: "
            f"len(members)={len(members)} vs variant_count={row['variant_count']}"
        )
    return originals[0], variants


def main() -> int:
    for req in (SOURCE_GROUPS_CSV, CLASS_AUDIT_CSV, SUSPECTED_PAIRS_CSV):
        if not req.is_file():
            raise FileNotFoundError(f"Required forensic audit file missing: {req}")

    disk_images, total_disk_images, non_image_files = scan_dataset_inventory(DATASET_DIR)
    source_rows = load_csv(SOURCE_GROUPS_CSV)
    class_audit_rows = load_csv(CLASS_AUDIT_CSV)
    pair_rows = load_csv(SUSPECTED_PAIRS_CSV)

    # Map every original image and track all offline variants accounted for
    records: List[Dict[str, object]] = []
    all_offline_variants: Set[str] = set()
    stem_to_burst: Dict[Tuple[str, str], str] = {}
    all_burst_ids: Set[str] = set()
    burst_to_class: Dict[str, str] = {}

    for row in source_rows:
        orig_rel, variants = extract_original_relpath(row)
        orig_split = Path(orig_rel).parts[0]
        disease_class = row["disease_class"]
        base_stem = row["base_stem"]
        burst_id = row["burst_cluster_id"]

        all_burst_ids.add(burst_id)
        if burst_id in burst_to_class and burst_to_class[burst_id] != disease_class:
            raise ValueError(f"Burst cluster {burst_id} spans multiple classes!")
        burst_to_class[burst_id] = disease_class

        key = (disease_class, base_stem)
        if key in stem_to_burst:
            raise ValueError(f"Duplicate (disease_class, base_stem) key: {key}")
        stem_to_burst[key] = burst_id

        all_offline_variants.update(variants)
        records.append(
            {
                "relative_path": orig_rel,
                "disease_class": disease_class,
                "normalized_class": CLASS_DISPLAY_MAP[disease_class],
                "original_split": orig_split,
                "base_stem": base_stem,
                "stem_group_id": row["stem_group_id"],
                "original_burst_cluster_id": burst_id,
                "burst_cluster_stem_count": int(row["burst_cluster_stem_count"]),
                "group_tier": row["group_tier"],
                "variant_count": int(row["variant_count"]),
                "splits_present": row["splits_present"],
                "is_cross_split_leaked": row["is_cross_split_leaked"],
                "capture_datetime": row["capture_datetime"],
            }
        )

    # Apply conservative Cat A + Cat B + Cat C union across Cat_C borderline pairs
    sorted_bursts = sorted(all_burst_ids)
    uf = UnionFind(sorted_bursts)

    cat_c_pairs = [
        p for p in pair_rows if p["verification_status"] == "Unverified_Borderline (Cat_C)"
    ]
    cat_c_bursts_involved: Set[str] = set()
    cat_c_cross_class = 0
    cat_c_by_class: Counter = Counter()

    for pair in cat_c_pairs:
        cls = pair["disease_class"]
        stem_a = Path(pair["image_a_path"]).stem
        stem_b = Path(pair["image_b_path"]).stem
        cls_a = Path(pair["image_a_path"]).parts[1]
        cls_b = Path(pair["image_b_path"]).parts[1]
        if cls_a != cls or cls_b != cls:
            cat_c_cross_class += 1
            raise ValueError(f"Cat_C pair crosses disease classes: {pair}")
        ba = stem_to_burst[(cls, stem_a)]
        bb = stem_to_burst[(cls, stem_b)]
        uf.union(ba, bb)
        cat_c_bursts_involved.add(ba)
        cat_c_bursts_involved.add(bb)
        cat_c_by_class[cls] += 1

    # Assign deterministic conservative_group_id sorted by lexicographical component root
    comp_members: Dict[str, List[str]] = defaultdict(list)
    for b in sorted_bursts:
        comp_members[uf.find(b)].append(b)

    primary_roots = sorted(
        r for r in comp_members if burst_to_class[r] != EXCLUDED_CLASS_RAW
    )
    exploratory_roots = sorted(
        r for r in comp_members if burst_to_class[r] == EXCLUDED_CLASS_RAW
    )

    root_to_cons_id: Dict[str, str] = {}
    for idx, root in enumerate(primary_roots, start=1):
        root_to_cons_id[root] = f"CONS_GRP_{idx:04d}"
    for idx, root in enumerate(exploratory_roots, start=1):
        root_to_cons_id[root] = f"POT_GRP_{idx:04d}"

    cons_image_counts: Counter = Counter()
    for rec in records:
        root = uf.find(str(rec["original_burst_cluster_id"]))
        cons_id = root_to_cons_id[root]
        rec["conservative_group_id"] = cons_id
        rec["merged_via_cat_c"] = str(len(comp_members[root]) > 1)
        cons_image_counts[cons_id] += 1

    for rec in records:
        rec["conservative_group_image_count"] = cons_image_counts[
            str(rec["conservative_group_id"])
        ]

    # Sort records deterministically by disease_class, relative_path
    records.sort(key=lambda r: (str(r["disease_class"]), str(r["relative_path"])))

    primary_records = [r for r in records if r["disease_class"] != EXCLUDED_CLASS_RAW]
    exploratory_records = [
        r for r in records if r["disease_class"] == EXCLUDED_CLASS_RAW
    ]

    # Generate 5-fold StratifiedGroupKFold on primary_records
    X_dummy = np.zeros(len(primary_records), dtype=np.int8)
    y_primary = np.array([str(r["disease_class"]) for r in primary_records])
    groups_primary = np.array([str(r["conservative_group_id"]) for r in primary_records])

    sgkf = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=FOLD_RANDOM_STATE
    )
    fold_assignments = np.zeros(len(primary_records), dtype=np.int32)
    for fold_idx, (_, test_idx) in enumerate(
        sgkf.split(X_dummy, y_primary, groups_primary), start=1
    ):
        fold_assignments[test_idx] = fold_idx

    if np.any(fold_assignments == 0):
        raise RuntimeError("Some primary records were not assigned a fold!")

    for rec, f_num in zip(primary_records, fold_assignments):
        rec["assigned_fold"] = int(f_num)

    # Create output directory only after building splits
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. primary_dataset_manifest.csv
    primary_manifest_path = OUTPUT_DIR / "primary_dataset_manifest.csv"
    primary_fields = [
        "image_id",
        "relative_path",
        "disease_class",
        "normalized_class",
        "original_split",
        "base_stem",
        "stem_group_id",
        "original_burst_cluster_id",
        "conservative_group_id",
        "burst_cluster_stem_count",
        "conservative_group_image_count",
        "merged_via_cat_c",
        "group_tier",
        "variant_count",
        "splits_present",
        "is_cross_split_leaked",
        "capture_datetime",
    ]
    with primary_manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=primary_fields)
        writer.writeheader()
        for idx, rec in enumerate(primary_records, start=1):
            out = {k: rec[k] for k in primary_fields if k != "image_id"}
            out["image_id"] = f"PRIM_{idx:04d}"
            writer.writerow(out)

    # 2. potassium_exploratory_manifest.csv
    exploratory_manifest_path = OUTPUT_DIR / "potassium_exploratory_manifest.csv"
    exploratory_fields = [
        "image_id",
        "relative_path",
        "disease_class",
        "normalized_class",
        "original_split",
        "base_stem",
        "stem_group_id",
        "original_burst_cluster_id",
        "conservative_group_id",
        "burst_cluster_stem_count",
        "conservative_group_image_count",
        "group_tier",
        "variant_count",
        "splits_present",
        "is_cross_split_leaked",
        "capture_datetime",
        "is_exploratory",
        "excluded_from_primary",
        "exclusion_reason",
    ]
    with exploratory_manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=exploratory_fields)
        writer.writeheader()
        for idx, rec in enumerate(exploratory_records, start=1):
            out = {
                k: rec[k]
                for k in exploratory_fields
                if k
                not in {
                    "image_id",
                    "is_exploratory",
                    "excluded_from_primary",
                    "exclusion_reason",
                }
            }
            out["image_id"] = f"EXPL_{idx:04d}"
            out["is_exploratory"] = "True"
            out["excluded_from_primary"] = "True"
            out["exclusion_reason"] = EXPLORATORY_EXCLUSION_REASON
            writer.writerow(out)

    # 3. five_fold_assignments.csv
    five_fold_path = OUTPUT_DIR / "five_fold_assignments.csv"
    five_fold_fields = [
        "image_id",
        "relative_path",
        "disease_class",
        "normalized_class",
        "original_split",
        "base_stem",
        "original_burst_cluster_id",
        "conservative_group_id",
        "fold",
    ]
    with five_fold_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=five_fold_fields)
        writer.writeheader()
        for idx, rec in enumerate(primary_records, start=1):
            writer.writerow(
                {
                    "image_id": f"PRIM_{idx:04d}",
                    "relative_path": rec["relative_path"],
                    "disease_class": rec["disease_class"],
                    "normalized_class": rec["normalized_class"],
                    "original_split": rec["original_split"],
                    "base_stem": rec["base_stem"],
                    "original_burst_cluster_id": rec["original_burst_cluster_id"],
                    "conservative_group_id": rec["conservative_group_id"],
                    "fold": rec["assigned_fold"],
                }
            )

    # 4. cross_validation_splits.csv (5 cyclic rotations: test=k, val=(k%5)+1, train=rest)
    cv_splits_path = OUTPUT_DIR / "cross_validation_splits.csv"
    cv_fields = [
        "outer_fold",
        "image_id",
        "relative_path",
        "disease_class",
        "normalized_class",
        "conservative_group_id",
        "assigned_fold",
        "partition",
    ]
    with cv_splits_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cv_fields)
        writer.writeheader()
        for outer_k in range(1, N_SPLITS + 1):
            val_fold = (outer_k % N_SPLITS) + 1
            for idx, rec in enumerate(primary_records, start=1):
                af = int(rec["assigned_fold"])
                if af == outer_k:
                    part = "test"
                elif af == val_fold:
                    part = "val"
                else:
                    part = "train"
                writer.writerow(
                    {
                        "outer_fold": outer_k,
                        "image_id": f"PRIM_{idx:04d}",
                        "relative_path": rec["relative_path"],
                        "disease_class": rec["disease_class"],
                        "normalized_class": rec["normalized_class"],
                        "conservative_group_id": rec["conservative_group_id"],
                        "assigned_fold": af,
                        "partition": part,
                    }
                )

    # =========================================================================
    # STEP 5: PROGRAMMATIC MANDATORY VALIDATION CHECKS ON ACTUAL WRITTEN FILES
    # =========================================================================
    checks: List[Tuple[str, bool, str]] = []

    prim_loaded = load_csv(primary_manifest_path)
    expl_loaded = load_csv(exploratory_manifest_path)
    fold_loaded = load_csv(five_fold_path)
    cv_loaded = load_csv(cv_splits_path)

    prim_paths = [r["relative_path"] for r in prim_loaded]
    expl_paths = [r["relative_path"] for r in expl_loaded]
    all_manifest_paths = prim_paths + expl_paths

    # Check 1: Every primary manifest image exists on disk
    missing_primary = [p for p in prim_paths if not (DATASET_DIR / p).is_file()]
    missing_expl = [p for p in expl_paths if not (DATASET_DIR / p).is_file()]
    checks.append(
        (
            "All primary & exploratory manifest files exist on disk",
            len(missing_primary) == 0 and len(missing_expl) == 0,
            f"missing_primary={len(missing_primary)}, missing_exploratory={len(missing_expl)}",
        )
    )

    # Check 2: Every manifest image is an original photograph (not _1.._7 variant)
    bad_prim_suffix = [
        p for p in prim_paths if OFFLINE_AUG_PATTERN.match(Path(p).stem) is not None
    ]
    bad_expl_suffix = [
        p for p in expl_paths if OFFLINE_AUG_PATTERN.match(Path(p).stem) is not None
    ]
    checks.append(
        (
            "No offline augmented variants (_1.._7) in primary or exploratory manifest",
            len(bad_prim_suffix) == 0 and len(bad_expl_suffix) == 0,
            f"bad_primary={len(bad_prim_suffix)}, bad_exploratory={len(bad_expl_suffix)}",
        )
    )

    # Check 3: Zero Potassium Deficiency in primary manifest
    pot_in_primary = [
        r for r in prim_loaded if r["disease_class"] == EXCLUDED_CLASS_RAW
    ]
    pot_in_folds = [r for r in fold_loaded if r["disease_class"] == EXCLUDED_CLASS_RAW]
    pot_in_cv = [r for r in cv_loaded if r["disease_class"] == EXCLUDED_CLASS_RAW]
    checks.append(
        (
            "No Pottassium Deficiency image appears in primary manifest, folds, or CV splits",
            len(pot_in_primary) == 0 and len(pot_in_folds) == 0 and len(pot_in_cv) == 0,
            f"primary={len(pot_in_primary)}, folds={len(pot_in_folds)}, cv={len(pot_in_cv)}",
        )
    )

    # Check 4: Exact 1-to-1 accounting of all disk images (originals vs offline augmentations)
    manifest_set = set(all_manifest_paths)
    expected_orig_audit_total = sum(int(r["unique_base_stems"]) for r in class_audit_rows)
    exact_disjoint = (
        len(manifest_set) == len(all_manifest_paths) == expected_orig_audit_total
        and len(manifest_set & all_offline_variants) == 0
        and (manifest_set | all_offline_variants) == disk_images
        and len(all_offline_variants) == total_disk_images - expected_orig_audit_total
    )
    checks.append(
        (
            "Every original image accounted for exactly once; all offline augmentations excluded",
            exact_disjoint,
            f"primary={len(prim_loaded)}, exploratory={len(expl_loaded)}, "
            f"total_originals={len(manifest_set)} (audit={expected_orig_audit_total}), "
            f"excluded_variants={len(all_offline_variants)}, disk_images={total_disk_images}",
        )
    )

    # Check 5: Every conservative group belongs to exactly one fold (0 cross-fold group overlap)
    group_to_folds: Dict[str, Set[int]] = defaultdict(set)
    for r in fold_loaded:
        group_to_folds[r["conservative_group_id"]].add(int(r["fold"]))
    multi_fold_groups = {g: fs for g, fs in group_to_folds.items() if len(fs) != 1}
    checks.append(
        (
            "Every conservative group belongs to exactly one fold",
            len(multi_fold_groups) == 0 and len(group_to_folds) == len(primary_roots),
            f"unique_primary_groups={len(group_to_folds)}, multi_fold_violations={len(multi_fold_groups)}",
        )
    )

    # Check 6: All 5 outer-fold rotations have zero group leakage & exact partition completeness
    rotation_stats: Dict[int, Dict[str, object]] = {}
    all_rotations_valid = True
    leakage_total = 0
    partition_errors = 0

    prim_path_set = set(prim_paths)
    for outer_k in range(1, N_SPLITS + 1):
        rot_rows = [r for r in cv_loaded if int(r["outer_fold"]) == outer_k]
        part_by_img: Dict[str, List[str]] = defaultdict(list)
        groups_by_part: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
        imgs_by_part: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
        for r in rot_rows:
            p_name = r["partition"]
            if p_name not in groups_by_part:
                partition_errors += 1
                all_rotations_valid = False
                continue
            part_by_img[r["relative_path"]].append(p_name)
            groups_by_part[p_name].add(r["conservative_group_id"])
            imgs_by_part[p_name] += 1

        # Verify every primary image assigned exactly once
        bad_imgs = [
            p for p in prim_path_set if len(part_by_img.get(p, [])) != 1
        ]
        if bad_imgs or len(rot_rows) != len(prim_loaded):
            partition_errors += 1
            all_rotations_valid = False

        # Verify zero group overlap between train/val/test
        tv = groups_by_part["train"] & groups_by_part["val"]
        tt = groups_by_part["train"] & groups_by_part["test"]
        vt = groups_by_part["val"] & groups_by_part["test"]
        overlap_count = len(tv) + len(tt) + len(vt)
        leakage_total += overlap_count
        if overlap_count > 0:
            all_rotations_valid = False

        val_fold = (outer_k % N_SPLITS) + 1
        train_folds = [f for f in range(1, N_SPLITS + 1) if f not in (outer_k, val_fold)]
        rotation_stats[outer_k] = {
            "test_fold": outer_k,
            "val_fold": val_fold,
            "train_folds": train_folds,
            "train_images": imgs_by_part["train"],
            "val_images": imgs_by_part["val"],
            "test_images": imgs_by_part["test"],
            "train_groups": len(groups_by_part["train"]),
            "val_groups": len(groups_by_part["val"]),
            "test_groups": len(groups_by_part["test"]),
            "group_overlap": overlap_count,
        }

    checks.append(
        (
            "All 5 rotations assign every primary image to exactly 1 partition with 0 group leakage",
            all_rotations_valid and leakage_total == 0 and partition_errors == 0,
            f"leakage_total={leakage_total}, partition_errors={partition_errors}",
        )
    )

    # Check 7: Match expected forensic audit numbers (2,094 primary images, 9 exploratory, 2,422 variants, 1,970 primary groups)
    counts_match_audit = (
        len(prim_loaded) == 2094
        and len(expl_loaded) == 9
        and len(all_offline_variants) == 2422
        and len(group_to_folds) == 1970
        and len(exploratory_roots) == 8
    )
    checks.append(
        (
            "Image and group counts match forensic audit expectations",
            counts_match_audit,
            f"primary_imgs={len(prim_loaded)} (exp 2094), primary_groups={len(group_to_folds)} (exp 1970), "
            f"exploratory_imgs={len(expl_loaded)} (exp 9), exploratory_groups={len(exploratory_roots)} (exp 8), "
            f"excluded_variants={len(all_offline_variants)} (exp 2422)",
        )
    )

    all_passed = all(ok for _, ok, _ in checks)

    # Summarize fold x class distributions from the actual written files
    fold_class_imgs: Dict[int, Counter] = {f: Counter() for f in range(1, N_SPLITS + 1)}
    fold_class_groups: Dict[int, Dict[str, Set[str]]] = {
        f: defaultdict(set) for f in range(1, N_SPLITS + 1)
    }
    primary_class_imgs: Counter = Counter()
    primary_class_groups: Dict[str, Set[str]] = defaultdict(set)
    primary_class_bursts: Dict[str, Set[str]] = defaultdict(set)

    for r in fold_loaded:
        f_num = int(r["fold"])
        cls = r["disease_class"]
        gid = r["conservative_group_id"]
        bid = r["original_burst_cluster_id"]
        fold_class_imgs[f_num][cls] += 1
        fold_class_groups[f_num][cls].add(gid)
        primary_class_imgs[cls] += 1
        primary_class_groups[cls].add(gid)
        primary_class_bursts[cls].add(bid)

    primary_classes_sorted = sorted(primary_class_imgs.keys())

    # 5. split_metadata.json
    metadata = {
        "script_version": SCRIPT_VERSION,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "approved_design": "Alternative C (7-class leakage-free primary benchmark + separate exploratory Potassium Deficiency manifest)",
        "source_audit_inputs": {
            "source_image_groups.csv": {
                "path": str(SOURCE_GROUPS_CSV),
                "sha256": sha256_file(SOURCE_GROUPS_CSV),
            },
            "class_distribution_audit.csv": {
                "path": str(CLASS_AUDIT_CSV),
                "sha256": sha256_file(CLASS_AUDIT_CSV),
            },
            "suspected_duplicate_pairs.csv": {
                "path": str(SUSPECTED_PAIRS_CSV),
                "sha256": sha256_file(SUSPECTED_PAIRS_CSV),
            },
        },
        "dataset_counts": {
            "disk_total_image_files": total_disk_images,
            "disk_non_image_files": non_image_files,
            "total_original_photographs": len(all_manifest_paths),
            "excluded_offline_augmented_variants": len(all_offline_variants),
            "primary_original_images": len(prim_loaded),
            "exploratory_original_images": len(expl_loaded),
        },
        "group_counts": {
            "total_cat_a_b_burst_clusters": len(all_burst_ids),
            "primary_cat_a_b_burst_clusters": sum(
                len(v) for v in primary_class_bursts.values()
            ),
            "primary_cat_a_b_c_conservative_groups": len(group_to_folds),
            "exploratory_cat_a_b_c_conservative_groups": len(exploratory_roots),
            "cat_c_borderline_pairs_merged": len(cat_c_pairs),
            "cat_c_pairs_by_class": dict(sorted(cat_c_by_class.items())),
        },
        "cat_c_grouping_policy": (
            "Conservative Cat A+B+C union: all Cat A+B burst clusters connected by "
            "Unverified_Borderline (Cat_C) pairs (40 pairs total) are merged into single "
            "conservative_group_id connected components so zero borderline burst re-captures "
            "can cross fold boundaries."
        ),
        "excluded_classes": {
            EXCLUDED_CLASS_RAW: {
                "normalized_label": CLASS_DISPLAY_MAP[EXCLUDED_CLASS_RAW],
                "original_images": len(expl_loaded),
                "conservative_groups": len(exploratory_roots),
                "reason": EXPLORATORY_EXCLUSION_REASON,
                "exploratory_manifest": str(exploratory_manifest_path),
            }
        },
        "label_normalization": CLASS_DISPLAY_MAP,
        "cv_configuration": {
            "splitter": "sklearn.model_selection.StratifiedGroupKFold",
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": FOLD_RANDOM_STATE,
            "group_column": "conservative_group_id",
            "target_column": "disease_class",
            "rotation_rule": "outer_fold k: test = fold k, val = cyclic (k % 5) + 1, train = remaining 3 folds",
            "planned_training_seeds": PLANNED_TRAINING_SEEDS,
            "note_on_seeds": "Same fixed 5-fold assignments are used across all architectures and all training seeds.",
        },
        "primary_class_distribution": {
            cls: {
                "normalized_class": CLASS_DISPLAY_MAP[cls],
                "images": primary_class_imgs[cls],
                "cat_a_b_burst_clusters": len(primary_class_bursts[cls]),
                "conservative_groups": len(primary_class_groups[cls]),
            }
            for cls in primary_classes_sorted
        },
        "fold_summary": {
            str(f): {
                "images": sum(fold_class_imgs[f].values()),
                "conservative_groups": sum(
                    len(fold_class_groups[f][c]) for c in primary_classes_sorted
                ),
                "per_class_images": {
                    c: fold_class_imgs[f][c] for c in primary_classes_sorted
                },
                "per_class_groups": {
                    c: len(fold_class_groups[f][c]) for c in primary_classes_sorted
                },
            }
            for f in range(1, N_SPLITS + 1)
        },
        "outer_rotation_summary": {
            str(k): v for k, v in rotation_stats.items()
        },
        "validation_passed": all_passed,
        "validation_checks": [
            {"check": name, "passed": ok, "detail": detail}
            for name, ok, detail in checks
        ],
    }

    metadata_path = OUTPUT_DIR / "split_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # 6. SPLIT_VALIDATION_REPORT.md
    report_path = OUTPUT_DIR / "SPLIT_VALIDATION_REPORT.md"
    lines: List[str] = [
        "# Leakage-Free Split Validation Report",
        "",
        f"- **Generated (UTC):** `{metadata['generated_utc']}`",
        f"- **Script:** `experiment_v2/splits/generate_leakage_free_splits.py` (v{SCRIPT_VERSION})",
        f"- **Validation Status:** **{'ALL CHECKS PASSED' if all_passed else 'FAILED'}**",
        "- **Protocol:** Alternative C — 7-Class Leakage-Free Primary Benchmark + Separate Exploratory `Pottassium Deficiency` Manifest",
        "- **Grouping Policy:** Conservative `Cat A + Cat B + Cat C` (`40` `Cat_C` borderline pairs merged across `burst_cluster_id`)",
        f"- **Cross-Validation:** `StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, random_state={FOLD_RANDOM_STATE})`",
        "",
        "## 1. Dataset Accounting Summary",
        "",
        "| Category | Count | Notes |",
        "|---|---:|---|",
        f"| Total image files on disk | {total_disk_images:,} | Read-only scan of `<REPO_ROOT>/dataset/{{train,val,test}}` ({non_image_files} non-image file ignored: `desktop.ini`) |",
        f"| Excluded offline augmented variants (`_1.._7`) | {len(all_offline_variants):,} | Excluded from both primary and exploratory manifests |",
        f"| Total original EXIF-verified photographs | {len(all_manifest_paths):,} | Exact 1-to-1 match with `unique_base_stems` in forensic audit |",
        f"| **Primary 7-class images** | **{len(prim_loaded):,}** | Stored in `primary_dataset_manifest.csv` |",
        f"| **Primary conservative groups (`Cat A+B+C`)** | **{len(group_to_folds):,}** | Merged from {sum(len(v) for v in primary_class_bursts.values()):,} `Cat A+B` burst clusters across {len(cat_c_pairs)} `Cat_C` pairs |",
        f"| **Exploratory `Pottassium Deficiency` images** | **{len(expl_loaded)}** | Preserved separately in `potassium_exploratory_manifest.csv` ({len(exploratory_roots)} conservative groups) |",
        "",
        "## 2. Programmatic Validation Checks",
        "",
        "| Check | Status | Verification Detail |",
        "|---|---|---|",
    ]
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        lines.append(f"| {name} | **{status}** | {detail} |")

    lines.extend(
        [
            "",
            "## 3. Primary 7-Class Distribution & Fold Assignments (`Groups / Images`)",
            "",
            "| Disease Class (`disease_class`) | Normalized Label | Total `(G / Img)` | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cls in primary_classes_sorted:
        tot_g = len(primary_class_groups[cls])
        tot_i = primary_class_imgs[cls]
        f_cells = [
            f"{len(fold_class_groups[f][cls])} / {fold_class_imgs[f][cls]}"
            for f in range(1, N_SPLITS + 1)
        ]
        lines.append(
            f"| `{cls}` | {CLASS_DISPLAY_MAP[cls]} | {tot_g} / {tot_i} | "
            + " | ".join(f_cells)
            + " |"
        )
    tot_cells = [
        f"**{sum(len(fold_class_groups[f][c]) for c in primary_classes_sorted)} / {sum(fold_class_imgs[f].values())}**"
        for f in range(1, N_SPLITS + 1)
    ]
    lines.append(
        f"| **Total** | **7 Primary Classes** | **{len(group_to_folds):,} / {len(prim_loaded):,}** | "
        + " | ".join(tot_cells)
        + " |"
    )

    lines.extend(
        [
            "",
            "## 4. Outer-Fold Rotation Summary (`3 Train / 1 Val / 1 Test`)",
            "",
            "| Outer Fold | Train Folds | Val Fold | Test Fold | Train `(G / Img)` | Val `(G / Img)` | Test `(G / Img)` | Group Overlap |",
            "|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for outer_k in range(1, N_SPLITS + 1):
        rs = rotation_stats[outer_k]
        t_folds = ",".join(str(x) for x in rs["train_folds"])  # type: ignore[index]
        lines.append(
            f"| {outer_k} | {{{t_folds}}} | {rs['val_fold']} | {rs['test_fold']} | "
            f"{rs['train_groups']:,} / {rs['train_images']:,} | "
            f"{rs['val_groups']:,} / {rs['val_images']:,} | "
            f"{rs['test_groups']:,} / {rs['test_images']:,} | "
            f"**{rs['group_overlap']}** |"
        )

    lines.extend(
        [
            "",
            "## 5. Notes & Label Compatibility Warnings",
            "",
            f"- **Source folder spelling preserved:** The dataset directory and raw label `Pottassium Deficiency` (double `t`) are preserved verbatim in `disease_class` across manifests for trace consistency; `normalized_class` provides the corrected display name `Potassium Deficiency`.",
            f"- **Exploratory isolation:** All {len(expl_loaded)} original `Pottassium Deficiency` photographs ({len(exploratory_roots)} burst clusters) are excluded from `primary_dataset_manifest.csv`, `five_fold_assignments.csv`, and `cross_validation_splits.csv` and preserved exclusively in `potassium_exploratory_manifest.csv`.",
            f"- **Training seeds:** Fixed folds (`random_state={FOLD_RANDOM_STATE}`) must remain identical across future training seeds `{PLANNED_TRAINING_SEEDS}`.",
        ]
    )

    with report_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Generated split artifacts in: {OUTPUT_DIR}")
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name} -> {detail}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
