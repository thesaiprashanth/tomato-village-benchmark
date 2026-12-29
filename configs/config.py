"""
Configuration schema, defaults, and logging/seeding utilities for Experiment V2.

Explicitly documents which defaults come directly from EXPERIMENTAL_PROTOCOL_DESIGN.md
and the original study vs. newly exposed parameters whose proposed defaults require
confirmation prior to launching the full 60-run benchmark.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torchvision

CONFIGS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CONFIGS_DIR.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
MANIFESTS_DIR = PROJECT_ROOT / "manifests"
SPLITS_DIR = MANIFESTS_DIR / "fold_splits"
PRIMARY_MANIFEST_CSV = MANIFESTS_DIR / "cleaned_dataset.csv"
CV_SPLITS_CSV = SPLITS_DIR / "cross_validation_splits.csv"
POTASSIUM_EXPLORATORY_CSV = MANIFESTS_DIR / "potassium_exploratory_manifest.csv"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "results" / "metrics"

PLANNED_TRAINING_SEEDS: List[int] = [42, 123, 2026]
PRIMARY_IMBALANCE_STRATEGY: str = "ce"
ABLATION_IMBALANCE_STRATEGIES: List[str] = ["effective_ce"]
SUPPORTED_IMBALANCE_STRATEGIES: List[str] = [
    PRIMARY_IMBALANCE_STRATEGY,
    *ABLATION_IMBALANCE_STRATEGIES,
]
SUPPORTED_OPTIMIZERS: List[str] = ["adam", "adamw"]
SUPPORTED_SCHEDULERS: List[str] = ["cosine", "none"]


# Record provenance distinguishing manuscript/original settings vs. Prompt 7 approved decisions
LOCKED_PARAMETER_NOTES: Dict[str, str] = {
    "manuscript_and_protocol_settings": (
        "Epochs=15, frozen_epochs=5, phase2=10, batch_size=16, Adam(lr1=1e-3, lr2=1e-4), "
        "CosineAnnealingLR(eta_min1=1e-6, eta_min2=1e-7), dropout_p=0.3 (preserving MobileNetV3-Large "
        "canonical 960->1280 projection head), img_size=224, eval_resize=256, seeds=[42, 123, 2026]."
    ),
    "weight_decay": (
        "APPROVED (Prompt 7): Locked to 0.0 (matching implicit PyTorch Adam default in original train.py)."
    ),
    "early_stopping_patience": (
        "APPROVED (Prompt 7): Locked to 10 (updated from original patience=5 per Protocol Section 5.2)."
    ),
    "early_stopping_start_epoch": (
        "APPROVED (Prompt 7): Locked to 6 (Phase 2 start), ensuring full 15-epoch evaluation across models."
    ),
    "batchnorm_phase1_behavior": (
        "APPROVED (Prompt 7): Backbone BatchNorm layers remain in eval() mode throughout Phase 1 "
        "(epochs 1..5) so running_mean/running_var do not drift; restored to train() in Phase 2."
    ),
    "imbalance_strategy": (
        "APPROVED (Prompt 7): Primary benchmark uses 'ce' (ordinary CrossEntropyLoss). "
        "'effective_ce' (beta=0.999) is retained strictly as a separate controlled ablation; "
        "weighted_ce and weighted_sampler are excluded."
    ),
    "test_set_isolation": (
        "APPROVED (Prompt 7): Training does not automatically evaluate test partitions (--skip_test_eval default); "
        "evaluation runs only via evaluate.py after the checkpoint is frozen."
    ),
    "num_workers": (
        "APPROVED (Prompt 7): Locked to 0 for single-process determinism."
    ),
    "precision": (
        "LOCKED FP32 DEFAULT: FP32 training by default across CUDA, MPS, and CPU. "
        "CUDA AMP (use_amp_cuda) defaults to False and is active only if explicitly enabled."
    ),
}


@dataclass
class ExperimentConfig:
    """Complete, unified configuration applied identically across all four CNN architectures."""

    # Model & Data Identification
    model_name: str = "efficientnet_b0"
    outer_fold: int = 1
    seed: int = 42
    pretrained: bool = True

    # Paths
    dataset_dir: str = str(DATASET_DIR)
    primary_manifest_csv: str = str(PRIMARY_MANIFEST_CSV)
    cv_splits_csv: str = str(CV_SPLITS_CSV)
    runs_dir: str = str(DEFAULT_RUNS_DIR)

    # Architecture & Preprocessing
    num_classes: int = 7
    img_size: int = 224
    eval_resize_size: int = 256
    dropout_p: float = 0.3

    # Training Schedule (2-Phase Transfer Learning)
    epochs: int = 15
    frozen_epochs: int = 5
    batch_size: int = 16

    # Optimization & Regularization
    optimizer: str = "adam"
    lr: float = 1e-3
    fine_tune_lr: float = 1e-4
    weight_decay: float = 0.0
    scheduler: str = "cosine"
    eta_min_phase1: float = 1e-6
    eta_min_phase2: float = 1e-7
    use_amp_cuda: bool = False

    # Augmentation (training fold only)
    use_train_augmentation: bool = True
    crop_scale_min: float = 0.8
    crop_scale_max: float = 1.0
    horizontal_flip_p: float = 0.5
    rotation_degrees: float = 15.0
    color_jitter_brightness: float = 0.2
    color_jitter_contrast: float = 0.2
    color_jitter_saturation: float = 0.2
    random_erasing_p: float = 0.2

    # Phase-1 BatchNorm safeguard
    freeze_backbone_bn_in_phase1: bool = True

    # Class Imbalance Strategy ('ce' primary baseline; 'effective_ce' controlled ablation)
    imbalance_strategy: str = "ce"
    effective_beta: float = 0.999

    # Early Stopping & Checkpoint Selection
    early_stopping_patience: int = 10
    early_stopping_delta: float = 1e-4
    early_stopping_monitor: str = "val_f1_macro"
    early_stopping_start_epoch: int = 6

    # Execution & Reproducibility
    num_workers: int = 0
    deterministic: bool = True
    device_preference: str = "auto"  # "auto", "mps", "cuda", "cpu"
    max_train_batches: Optional[int] = None  # For smoke testing only
    max_eval_batches: Optional[int] = None   # For smoke testing only
    notes: Dict[str, str] = field(default_factory=lambda: dict(LOCKED_PARAMETER_NOTES))

    def validate(self) -> None:
        if not 1 <= self.outer_fold <= 5:
            raise ValueError(f"outer_fold must be in 1..5, got {self.outer_fold}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if not 0 <= self.frozen_epochs <= self.epochs:
            raise ValueError(
                f"frozen_epochs ({self.frozen_epochs}) must be in [0, epochs ({self.epochs})]"
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.optimizer not in SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"Unsupported optimizer '{self.optimizer}'; choose from {SUPPORTED_OPTIMIZERS}"
            )
        if self.scheduler not in SUPPORTED_SCHEDULERS:
            raise ValueError(
                f"Unsupported scheduler '{self.scheduler}'; choose from {SUPPORTED_SCHEDULERS}"
            )
        if self.imbalance_strategy not in SUPPORTED_IMBALANCE_STRATEGIES:
            raise ValueError(
                f"Unsupported imbalance_strategy '{self.imbalance_strategy}'; "
                f"choose from {SUPPORTED_IMBALANCE_STRATEGIES}"
            )
        if not 0.0 < self.effective_beta < 1.0:
            raise ValueError(f"effective_beta must be in (0, 1), got {self.effective_beta}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0.0, got {self.weight_decay}")
        if not 0.0 <= self.dropout_p < 1.0:
            raise ValueError(f"dropout_p must be in [0, 1), got {self.dropout_p}")
        if self.early_stopping_monitor != "val_f1_macro":
            raise ValueError(
                "Experimental protocol mandates checkpoint selection by 'val_f1_macro'."
            )

    def run_dir(self) -> Path:
        return (
            Path(self.runs_dir)
            / self.imbalance_strategy
            / self.model_name
            / f"fold_{self.outer_fold}"
            / f"seed_{self.seed}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_json(cls, path: Path) -> "ExperimentConfig":
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        valid_fields = {k for k in cls.__dataclass_fields__.keys()}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        cfg = cls(**filtered)
        cfg.validate()
        return cfg


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy, PyTorch CPU/CUDA/MPS RNGs for reproducible execution."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    if hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    if deterministic:
        # warn_only=True avoids crashing if an MPS/CUDA backward kernel lacks deterministic impl
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_device(preference: str = "auto") -> torch.device:
    """Select compute device cleanly (CUDA -> MPS -> CPU) without silent invalid fallbacks."""
    pref = preference.lower().strip()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if pref == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False.")
        return torch.device("mps")
    if pref == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unknown device preference: {preference}")


def setup_root_logger(log_file: Optional[Path] = None) -> logging.Logger:
    """
    Configure the root logger so all module-level logging calls write consistently to
    console and log_file (fixing the 0-byte log issue from original utils.py).
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    root_logger.addHandler(ch)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        root_logger.addHandler(fh)

    return root_logger


def collect_environment_info(device: torch.device) -> Dict[str, Any]:
    """Capture software and hardware environment provenance for reproducibility."""
    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": hasattr(torch.backends, "mps") and torch.backends.mps.is_available(),
        "selected_device": str(device),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_name": None,
        "gpu_total_vram_gb": None,
    }
    if torch.cuda.is_available() and info["gpu_count"] > 0:
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_total_vram_gb"] = round(props.total_memory / (1024.0 ** 3), 3)
    return info
