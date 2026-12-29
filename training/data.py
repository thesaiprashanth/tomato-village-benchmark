"""
Leakage-free Dataset and DataLoader pipeline for Experiment V2.

Reads exclusively from:
  - experiment_v2/splits/primary_dataset_manifest.csv
  - experiment_v2/splits/cross_validation_splits.csv

Enforces strict dataset-level checks:
  - Safe path resolution strictly within dataset_dir
  - File existence on disk
  - Rejection of offline augmented filenames (_1.._7)
  - Rejection of unknown classes (including Potassium Deficiency)
  - Zero conservative_group_id overlap across train/val/test within the outer fold
  - Augmentation strictly restricted to training partition; val/test deterministic
"""

from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from configs.config import ExperimentConfig

IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]

# Alphabetically sorted canonical 7 primary class labels (matching source_image_groups.csv)
PRIMARY_CLASSES: List[str] = [
    "Early_blight",
    "Healthy",
    "Late_blight",
    "Leaf Miner",
    "Magnesium Deficiency",
    "Nitrogen Deficiency",
    "Spotted Wilt Virus",
]

CLASS_TO_IDX: Dict[str, int] = {cls_name: idx for idx, cls_name in enumerate(PRIMARY_CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {idx: cls_name for idx, cls_name in enumerate(PRIMARY_CLASSES)}

PRIMARY_CLASS_DISPLAY: Dict[str, str] = {
    "Early_blight": "Early Blight",
    "Healthy": "Healthy",
    "Late_blight": "Late Blight",
    "Leaf Miner": "Leaf Miner",
    "Magnesium Deficiency": "Magnesium Deficiency",
    "Nitrogen Deficiency": "Nitrogen Deficiency",
    "Spotted Wilt Virus": "Spotted Wilt Virus",
}

OFFLINE_AUG_PATTERN = re.compile(r"^(.+)_(\d+)$")


def build_transforms(cfg: ExperimentConfig) -> Tuple[transforms.Compose, transforms.Compose]:
    """Construct training (augmented if enabled) and deterministic val/test transforms."""
    if cfg.use_train_augmentation:
        train_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    cfg.img_size, scale=(cfg.crop_scale_min, cfg.crop_scale_max)
                ),
                transforms.RandomHorizontalFlip(p=cfg.horizontal_flip_p),
                transforms.RandomRotation(degrees=cfg.rotation_degrees),
                transforms.ColorJitter(
                    brightness=cfg.color_jitter_brightness,
                    contrast=cfg.color_jitter_contrast,
                    saturation=cfg.color_jitter_saturation,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                transforms.RandomErasing(
                    p=cfg.random_erasing_p, scale=(0.02, 0.2), value="random"
                ),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.Resize(cfg.eval_resize_size),
                transforms.CenterCrop(cfg.img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    eval_transform = transforms.Compose(
        [
            transforms.Resize(cfg.eval_resize_size),
            transforms.CenterCrop(cfg.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def _resolve_safe_image_path(dataset_root: Path, relative_path: str) -> Path:
    rel = Path(relative_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe relative image path rejected: '{relative_path}'")

    stem = rel.stem
    if OFFLINE_AUG_PATTERN.match(stem):
        raise ValueError(
            f"Offline augmented variant path refused in Experiment V2: '{relative_path}'"
        )

    root_resolved = dataset_root.resolve()
    candidate = (root_resolved / rel).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(
            f"Image path escapes dataset root '{root_resolved}': '{relative_path}'"
        ) from exc

    if not candidate.is_file():
        raise FileNotFoundError(f"Image file referenced by manifest is missing: '{candidate}'")

    return candidate


def load_and_verify_outer_fold_records(
    dataset_dir: str,
    primary_manifest_csv: str,
    cv_splits_csv: str,
    outer_fold: int,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Load and cross-validate primary_dataset_manifest.csv and cross_validation_splits.csv
    for a specific outer_fold (1..5). Fails loudly on any leakage, missing file, or unknown class.
    """
    if not 1 <= outer_fold <= 5:
        raise ValueError(f"outer_fold must be in 1..5, got {outer_fold}")

    dataset_root = Path(dataset_dir)
    manifest_path = Path(primary_manifest_csv)
    splits_path = Path(cv_splits_csv)

    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: '{dataset_root}'")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Primary manifest CSV not found: '{manifest_path}'")
    if not splits_path.is_file():
        raise FileNotFoundError(f"CV splits CSV not found: '{splits_path}'")

    manifest_by_id: Dict[str, Dict[str, str]] = {}
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img_id = row["image_id"]
            cls_name = row["disease_class"]
            if cls_name not in CLASS_TO_IDX:
                raise ValueError(
                    f"Unknown or disallowed class '{cls_name}' in manifest for '{img_id}'"
                )
            _ = _resolve_safe_image_path(dataset_root, row["relative_path"])
            if img_id in manifest_by_id:
                raise ValueError(f"Duplicate image_id '{img_id}' in manifest")
            manifest_by_id[img_id] = row

    partitions: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen_ids_in_fold: Set[str] = set()
    groups_by_partition: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}

    with splits_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["outer_fold"]) != outer_fold:
                continue
            img_id = row["image_id"]
            part = row["partition"]
            if part not in partitions:
                raise ValueError(f"Unknown partition '{part}' in CV splits for '{img_id}'")
            if img_id in seen_ids_in_fold:
                raise RuntimeError(
                    f"Duplicate image_id '{img_id}' within outer_fold={outer_fold}"
                )
            if img_id not in manifest_by_id:
                raise ValueError(
                    f"CV split references image_id '{img_id}' absent from primary manifest"
                )
            m_row = manifest_by_id[img_id]
            if (
                m_row["relative_path"] != row["relative_path"]
                or m_row["disease_class"] != row["disease_class"]
                or m_row["conservative_group_id"] != row["conservative_group_id"]
            ):
                raise RuntimeError(
                    f"Manifest/CV split metadata mismatch for '{img_id}' in outer_fold={outer_fold}"
                )

            abs_path = _resolve_safe_image_path(dataset_root, row["relative_path"])
            cls_name = row["disease_class"]
            gid = row["conservative_group_id"]

            seen_ids_in_fold.add(img_id)
            groups_by_partition[part].add(gid)
            partitions[part].append(
                {
                    "image_id": img_id,
                    "relative_path": row["relative_path"],
                    "abs_path": str(abs_path),
                    "disease_class": cls_name,
                    "normalized_class": PRIMARY_CLASS_DISPLAY[cls_name],
                    "label": CLASS_TO_IDX[cls_name],
                    "conservative_group_id": gid,
                    "assigned_fold": int(row["assigned_fold"]),
                    "outer_fold": outer_fold,
                    "partition": part,
                }
            )

    if seen_ids_in_fold != set(manifest_by_id.keys()):
        raise RuntimeError(
            f"Incomplete outer_fold={outer_fold}: got {len(seen_ids_in_fold)} images vs "
            f"{len(manifest_by_id)} in primary manifest"
        )

    tv_overlap = groups_by_partition["train"] & groups_by_partition["val"]
    tt_overlap = groups_by_partition["train"] & groups_by_partition["test"]
    vt_overlap = groups_by_partition["val"] & groups_by_partition["test"]
    if tv_overlap or tt_overlap or vt_overlap:
        raise RuntimeError(
            f"Group leakage detected in outer_fold={outer_fold}: "
            f"train∩val={len(tv_overlap)}, train∩test={len(tt_overlap)}, val∩test={len(vt_overlap)}"
        )

    for part_name in partitions:
        partitions[part_name].sort(key=lambda r: r["relative_path"])

    return partitions


class TomatoManifestDataset(Dataset):
    """PyTorch Dataset backed strictly by validated Experiment V2 manifest records."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
    ) -> None:
        self.records = records
        self.transform = transform
        self.classes = list(PRIMARY_CLASSES)
        self.class_to_idx = dict(CLASS_TO_IDX)
        self.samples = [(r["abs_path"], int(r["label"])) for r in records]
        self.targets = [int(r["label"]) for r in records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        rec = self.records[index]
        img = Image.open(rec["abs_path"]).convert("RGB")
        if self.transform is not None:
            tensor = self.transform(img)
        else:
            tensor = transforms.ToTensor()(img)
        return tensor, int(rec["label"])


def compute_train_class_weights(
    train_records: List[Dict[str, Any]],
    strategy: str,
    effective_beta: float = 0.999,
) -> Optional[torch.Tensor]:
    """
    Compute class weights strictly from the training partition's class counts.
    Returns None for baseline unweighted 'ce', or normalized float32 tensor of shape (7,)
    for controlled ablation 'effective_ce'.
    """
    if strategy == "ce":
        return None
    if strategy != "effective_ce":
        raise ValueError(
            f"Unsupported or locked-out imbalance strategy '{strategy}'; "
            f"approved strategies are ['ce', 'effective_ce']."
        )

    counts_by_idx = Counter(int(r["label"]) for r in train_records)
    counts = np.array([counts_by_idx[i] for i in range(len(PRIMARY_CLASSES))], dtype=np.float64)
    if np.any(counts <= 0):
        raise ValueError(f"Missing class in training fold: counts={counts.tolist()}")

    effective_num = 1.0 - np.power(effective_beta, counts)
    raw = (1.0 - effective_beta) / effective_num
    normalized = raw / np.mean(raw)
    return torch.tensor(normalized, dtype=torch.float32)


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_fold_dataloaders(
    cfg: ExperimentConfig,
    device: torch.device,
) -> Tuple[Dict[str, DataLoader], Dict[str, TomatoManifestDataset], Optional[torch.Tensor], Dict[str, Any]]:
    """
    Build deterministic train/val/test DataLoaders for the requested outer_fold.
    Never modifies splits across seeds or architectures.
    """
    partitions = load_and_verify_outer_fold_records(
        dataset_dir=cfg.dataset_dir,
        primary_manifest_csv=cfg.primary_manifest_csv,
        cv_splits_csv=cfg.cv_splits_csv,
        outer_fold=cfg.outer_fold,
    )

    train_transform, eval_transform = build_transforms(cfg)
    datasets_map: Dict[str, TomatoManifestDataset] = {
        "train": TomatoManifestDataset(partitions["train"], transform=train_transform),
        "val": TomatoManifestDataset(partitions["val"], transform=eval_transform),
        "test": TomatoManifestDataset(partitions["test"], transform=eval_transform),
    }

    class_weights = compute_train_class_weights(
        partitions["train"],
        strategy=cfg.imbalance_strategy,
        effective_beta=cfg.effective_beta,
    )

    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    pin_mem = device.type == "cuda"

    train_loader = DataLoader(
        datasets_map["train"],
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        worker_init_fn=_seed_worker if cfg.num_workers > 0 else None,
        generator=gen,
        pin_memory=pin_mem,
    )

    val_loader = DataLoader(
        datasets_map["val"],
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        datasets_map["test"],
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_mem,
    )

    partition_summary: Dict[str, Any] = {}
    for p_name, recs in partitions.items():
        cls_counts = Counter(r["disease_class"] for r in recs)
        grp_counts: Dict[str, Set[str]] = defaultdict(set)
        for r in recs:
            grp_counts[r["disease_class"]].add(r["conservative_group_id"])
        partition_summary[p_name] = {
            "num_images": len(recs),
            "num_groups": len({r["conservative_group_id"] for r in recs}),
            "class_image_counts": {c: cls_counts[c] for c in PRIMARY_CLASSES},
            "class_group_counts": {c: len(grp_counts[c]) for c in PRIMARY_CLASSES},
        }

    loaders = {"train": train_loader, "val": val_loader, "test": test_loader}
    return loaders, datasets_map, class_weights, partition_summary
