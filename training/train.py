"""
Two-phase transfer learning training pipeline for Experiment V2 (7-class Tomato-Village
leakage-free grouped cross-validation).

Important: Designed to run across fixed 5-fold splits (experiment_v2/splits/) and
multiple training seeds (42, 123, 2026) with identical settings across all four CNNs.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import gc
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    CV_SPLITS_CSV,
    DATASET_DIR,
    DEFAULT_RUNS_DIR,
    ExperimentConfig,
    PLANNED_TRAINING_SEEDS,
    PRIMARY_MANIFEST_CSV,
    SUPPORTED_IMBALANCE_STRATEGIES,
    SUPPORTED_OPTIMIZERS,
    SUPPORTED_SCHEDULERS,
    collect_environment_info,
    get_device,
    seed_everything,
    setup_root_logger,
)
from training.data import PRIMARY_CLASSES, build_fold_dataloaders
from evaluation.evaluate import _sha256_file, evaluate_checkpoint, predict_loader
from evaluation.metrics import compute_classification_metrics
from training.models import (
    SUPPORTED_MODELS,
    build_model,
    set_backbone_batchnorm_mode,
    unfreeze_backbone,
    verify_phase_state,
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass  # Virtual filesystems (e.g., Google Drive FUSE on Colab) may reject fsync
    os.replace(tmp_path, path)


def _atomic_write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp_path, path)


def _is_cuda_oom(exc: BaseException) -> bool:
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    base_oom = getattr(torch, "OutOfMemoryError", None)
    if base_oom is not None and isinstance(exc, base_oom):
        return True
    msg = str(exc).lower()
    return "cuda out of memory" in msg or "cublas_status_alloc_failed" in msg


def release_torch_resources(device: Optional[torch.device] = None) -> None:
    """Explicitly run Python GC and empty CUDA / Apple MPS allocator caches."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        if hasattr(torch.cuda, "ipc_collect"):
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
    if hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        try:
            torch.mps.synchronize()
            torch.mps.empty_cache()
        except Exception:
            pass


def verify_saved_checkpoint(checkpoint_path: Path, cfg: ExperimentConfig) -> Dict[str, Any]:
    """
    Load best_model.pth on CPU, verify metadata matches (model, fold, seed, imbalance),
    and confirm state_dict loads cleanly into the reconstructed 7-class architecture.
    """
    if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
        raise RuntimeError(f"Checkpoint file missing or empty: '{checkpoint_path}'")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise RuntimeError(f"Invalid checkpoint structure in '{checkpoint_path}'")

    meta = ckpt.get("metadata", {})
    checks = {
        "model_name": cfg.model_name,
        "outer_fold": cfg.outer_fold,
        "seed": cfg.seed,
        "imbalance_strategy": cfg.imbalance_strategy,
        "num_classes": cfg.num_classes,
    }
    for k, expected in checks.items():
        if meta.get(k) != expected:
            raise RuntimeError(
                f"Checkpoint metadata mismatch for '{k}': expected={expected!r}, got={meta.get(k)!r}"
            )
    if meta.get("classes") != PRIMARY_CLASSES:
        raise RuntimeError("Checkpoint class ordering mismatch against PRIMARY_CLASSES.")

    verify_model, _ = build_model(
        model_name=cfg.model_name,
        num_classes=cfg.num_classes,
        pretrained=False,
        freeze_backbone_flag=False,
        dropout_p=cfg.dropout_p,
        img_size=cfg.img_size,
    )
    verify_model.load_state_dict(ckpt["state_dict"], strict=True)
    del verify_model
    gc.collect()

    return {
        "verified": True,
        "epoch": int(ckpt.get("epoch", 0)),
        "best_val_f1_macro": float(ckpt.get("best_val_f1", 0.0)),
        "sha256": _sha256_file(checkpoint_path),
    }


def inspect_run_state(cfg: ExperimentConfig, verify_checkpoint_weights: bool = False) -> Dict[str, Any]:
    """
    Classify a run directory strictly into one of:
      'not_started', 'completed', 'interrupted', 'failed', or 'corrupted'.
    An interrupted run with partial files or missing/invalid completion marker can never
    be reported as 'completed'.
    """
    run_dir = cfg.run_dir()
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return {"state": "not_started", "run_dir": str(run_dir), "reason": "directory empty or absent"}

    status_path = run_dir / "run_status.json"
    complete_path = run_dir / "training_complete.json"
    ckpt_path = run_dir / "best_model.pth"
    history_path = run_dir / "training_history.csv"
    config_path = run_dir / "config.json"

    status_data: Dict[str, Any] = {}
    if status_path.is_file():
        try:
            status_data = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"state": "corrupted", "run_dir": str(run_dir), "reason": f"unreadable run_status.json: {exc}"}

    if not complete_path.is_file():
        raw_state = status_data.get("state", "interrupted")
        if raw_state == "failed":
            return {"state": "failed", "run_dir": str(run_dir), "reason": status_data.get("error", "failed prior to completion")}
        return {"state": "interrupted", "run_dir": str(run_dir), "reason": f"missing training_complete.json (status={raw_state})"}

    if status_data and status_data.get("state") != "completed":
        return {"state": "interrupted", "run_dir": str(run_dir), "reason": f"run_status.json state is '{status_data.get('state')}', not 'completed'"}

    try:
        marker = json.loads(complete_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"state": "corrupted", "run_dir": str(run_dir), "reason": f"unreadable training_complete.json: {exc}"}

    if not marker.get("training_completed") or not marker.get("verification_passed"):
        return {"state": "corrupted", "run_dir": str(run_dir), "reason": "completion flags false or missing"}

    for key, expected in (
        ("model_name", cfg.model_name),
        ("outer_fold", cfg.outer_fold),
        ("seed", cfg.seed),
        ("imbalance_strategy", cfg.imbalance_strategy),
    ):
        if marker.get(key) != expected:
            return {"state": "corrupted", "run_dir": str(run_dir), "reason": f"marker mismatch on {key}: {marker.get(key)} != {expected}"}

    if not config_path.is_file() or not history_path.is_file() or not ckpt_path.is_file():
        return {"state": "corrupted", "run_dir": str(run_dir), "reason": "missing config.json, training_history.csv, or best_model.pth"}

    try:
        saved_cfg = json.loads(config_path.read_text(encoding="utf-8")).get("config", {})
        for param in (
            "model_name", "outer_fold", "seed", "imbalance_strategy", "epochs",
            "frozen_epochs", "batch_size", "lr", "fine_tune_lr", "weight_decay",
            "scheduler", "dropout_p", "early_stopping_patience",
            "early_stopping_start_epoch", "freeze_backbone_bn_in_phase1",
        ):
            if saved_cfg.get(param) != getattr(cfg, param):
                return {"state": "corrupted", "run_dir": str(run_dir), "reason": f"config mismatch on {param}"}
    except Exception as exc:
        return {"state": "corrupted", "run_dir": str(run_dir), "reason": f"unreadable config.json: {exc}"}

    with history_path.open("r", newline="", encoding="utf-8") as f:
        hist_rows = list(csv.DictReader(f))
    if len(hist_rows) == 0 or len(hist_rows) != int(marker.get("total_epochs_completed", -1)):
        return {"state": "corrupted", "run_dir": str(run_dir), "reason": "training_history.csv row count mismatch"}

    actual_sha = _sha256_file(ckpt_path)
    if actual_sha != marker.get("best_checkpoint_sha256"):
        return {"state": "corrupted", "run_dir": str(run_dir), "reason": "best_model.pth SHA-256 mismatch"}

    if verify_checkpoint_weights:
        try:
            verify_saved_checkpoint(ckpt_path, cfg)
        except Exception as exc:
            return {"state": "corrupted", "run_dir": str(run_dir), "reason": f"checkpoint weight verification failed: {exc}"}

    return {
        "state": "completed",
        "run_dir": str(run_dir),
        "best_epoch": marker.get("best_epoch"),
        "best_val_f1_macro": marker.get("best_val_f1_macro"),
        "total_epochs_completed": marker.get("total_epochs_completed"),
        "best_checkpoint_sha256": actual_sha,
    }


class ValidationF1EarlyStopping:
    """Checkpoint best model strictly by validation Macro F1-score."""

    def __init__(
        self,
        checkpoint_path: Path,
        patience: int = 10,
        delta: float = 1e-4,
        start_epoch: int = 6,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.patience = patience
        self.delta = delta
        self.start_epoch = start_epoch
        self.counter = 0
        self.best_score: Optional[float] = None
        self.best_epoch: int = 0
        self.early_stop = False

    def step(
        self,
        val_f1: float,
        model: nn.Module,
        epoch: int,
        metadata: Dict[str, Any],
    ) -> bool:
        improved = (
            self.best_score is None or val_f1 >= self.best_score + self.delta
        )
        if improved:
            self.best_score = val_f1
            self.best_epoch = epoch
            self.counter = 0
            self.save_checkpoint(model, epoch, val_f1, metadata)
            return True

        if epoch >= self.start_epoch:
            self.counter += 1
            logging.info(
                f"Validation Macro F1 did not improve by >= {self.delta:.1e}; "
                f"early stopping counter {self.counter}/{self.patience}"
            )
            if self.patience > 0 and self.counter >= self.patience:
                self.early_stop = True
        return False

    def save_checkpoint(
        self,
        model: nn.Module,
        epoch: int,
        best_val_f1: float,
        metadata: Dict[str, Any],
    ) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": epoch,
            "best_val_f1": float(best_val_f1),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        }
        torch.save(payload, self.checkpoint_path)
        logging.info(
            f"Saved new best checkpoint (epoch={epoch}, val_f1_macro={best_val_f1:.4f}) -> {self.checkpoint_path}"
        )


def _create_optimizer(
    params: Any,
    optimizer_name: str,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    if optimizer_name == "adam":
        return Adam(params, lr=lr, weight_decay=weight_decay)
    if optimizer_name == "adamw":
        return AdamW(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{optimizer_name}'")


def _create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    t_max: int,
    eta_min: float,
) -> Optional[CosineAnnealingLR]:
    if scheduler_name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(1, t_max), eta_min=eta_min)
    if scheduler_name == "none":
        return None
    raise ValueError(f"Unsupported scheduler '{scheduler_name}'")


def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device,
    use_amp: bool = False,
    max_batches: Optional[int] = None,
    freeze_backbone_bn: bool = False,
    model_name: Optional[str] = None,
) -> Tuple[float, float]:
    model.train()
    if freeze_backbone_bn:
        if model_name is None:
            raise ValueError("model_name is required when freeze_backbone_bn=True")
        set_backbone_batchnorm_mode(model, model_name, eval_mode=True)

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(
        tqdm(dataloader, desc="Training", leave=False)
    ):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        if use_amp and scaler is not None:
            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        preds = torch.argmax(logits, dim=1)
        running_loss += float(loss.item()) * images.size(0)
        correct += int(torch.sum(preds == labels).item())
        total += images.size(0)

    if total == 0:
        raise RuntimeError("Zero samples were processed in train_one_epoch.")
    return running_loss / total, correct / total


def run_dry_check(cfg: ExperimentConfig) -> Dict[str, Any]:
    """Verify environment, splits, model head dimensions, BatchNorm state, and 1 batch in memory."""
    cfg.validate()
    seed_everything(cfg.seed, deterministic=cfg.deterministic)
    device = get_device(cfg.device_preference)
    loaders, _, class_weights, partition_summary = build_fold_dataloaders(cfg, device)
    frozen_phase1 = cfg.frozen_epochs > 0
    model, model_summary = build_model(
        model_name=cfg.model_name,
        num_classes=cfg.num_classes,
        pretrained=cfg.pretrained,
        freeze_backbone_flag=frozen_phase1,
        dropout_p=cfg.dropout_p,
        img_size=cfg.img_size,
    )
    model.to(device)

    weight_dev = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weight_dev)
    optimizer = _create_optimizer(
        filter(lambda p: p.requires_grad, model.parameters()),
        cfg.optimizer,
        cfg.lr if frozen_phase1 else cfg.fine_tune_lr,
        cfg.weight_decay,
    )
    images, labels = next(iter(loaders["train"]))
    images, labels = images.to(device), labels.to(device)
    model.train()
    if frozen_phase1 and cfg.freeze_backbone_bn_in_phase1:
        set_backbone_batchnorm_mode(model, cfg.model_name, eval_mode=True)
    phase_state = verify_phase_state(
        model=model,
        model_name=cfg.model_name,
        frozen_phase=frozen_phase1,
        freeze_backbone_bn_in_phase1=cfg.freeze_backbone_bn_in_phase1,
        optimizer=optimizer,
    )
    optimizer.zero_grad(set_to_none=True)
    out = model(images)
    loss = criterion(out, labels)
    loss.backward()
    optimizer.step()

    return {
        "dry_run": True,
        "device": str(device),
        "model_summary": model_summary.to_dict(),
        "phase_state": phase_state,
        "partition_summary": partition_summary,
        "class_weights": class_weights.tolist() if class_weights is not None else None,
        "single_batch_loss": float(loss.item()),
    }


def train_and_evaluate_run(
    cfg: ExperimentConfig,
    evaluate_test: bool = False,
    benchmark_latency: bool = False,
    skip_completed: bool = False,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """
    Execute one complete (model, fold, seed, imbalance_strategy) training run.

    Guarantees:
      - Enforces one active training worker process at a time via non-blocking flock.
      - Never silently overwrites an already verified completed run unless force_rerun=True.
      - Writes run_status.json ('running' -> 'completed'/'interrupted'/'failed') and
        removes stale completion markers so interrupted runs cannot masquerade as complete.
      - Verifies saved best_model.pth loadability & metadata BEFORE writing training_complete.json.
      - Explicitly releases model, optimizer, scheduler, dataloaders, and MPS cache in finally.
      - Held-out test evaluation remains disabled by default (evaluate_test=False).
    """
    cfg.validate()
    run_dir = cfg.run_dir()

    pre_status = inspect_run_state(cfg, verify_checkpoint_weights=False)
    if pre_status["state"] == "completed":
        if skip_completed:
            return {
                "skipped": True,
                "reason": "already_completed_and_verified",
                "run_dir": str(run_dir),
                "best_checkpoint": str(run_dir / "best_model.pth"),
                "training_complete_marker": str(run_dir / "training_complete.json"),
                "best_epoch": pre_status.get("best_epoch"),
                "best_val_f1_macro": pre_status.get("best_val_f1_macro"),
            }
        if not force_rerun:
            raise FileExistsError(
                f"Run directory '{run_dir}' already contains a verified completed run. "
                f"Pass --skip_completed to resume or --force_rerun to overwrite."
            )

    lock_dir = Path(cfg.runs_dir) / cfg.imbalance_strategy
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / ".active_worker.lock"
    lock_fh = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        lock_fh.close()
        raise RuntimeError(
            f"Another training process is already active (lock held on '{lock_path}'). "
            f"Hardware policy permits strictly one training process at a time."
        ) from exc

    device: Optional[torch.device] = None
    loaders: Any = None
    model: Any = None
    optimizer: Any = None
    scheduler: Any = None
    scaler: Any = None
    train_criterion: Any = None
    val_criterion: Any = None
    stopper: Any = None

    run_dir.mkdir(parents=True, exist_ok=True)
    completion_path = run_dir / "training_complete.json"
    status_path = run_dir / "run_status.json"
    if completion_path.exists():
        completion_path.unlink()

    _atomic_write_json(
        status_path,
        {
            "state": "running",
            "pid": os.getpid(),
            "started_utc": _utc_now(),
            "model_name": cfg.model_name,
            "outer_fold": cfg.outer_fold,
            "seed": cfg.seed,
            "imbalance_strategy": cfg.imbalance_strategy,
            "completed_epochs": 0,
            "total_epochs_target": cfg.epochs,
        },
    )

    try:
        seed_everything(cfg.seed, deterministic=cfg.deterministic)
        device = get_device(cfg.device_preference)
        setup_root_logger(run_dir / "training.log")

        env_info = collect_environment_info(device)
        logging.info(f"Environment: {json.dumps(env_info)}")

        loaders, _, class_weights, partition_summary = build_fold_dataloaders(cfg, device)

        freeze_initially = cfg.frozen_epochs > 0
        model, model_summary = build_model(
            model_name=cfg.model_name,
            num_classes=cfg.num_classes,
            pretrained=cfg.pretrained,
            freeze_backbone_flag=freeze_initially,
            dropout_p=cfg.dropout_p,
            img_size=cfg.img_size,
        )
        model.to(device)

        weight_dev = class_weights.to(device) if class_weights is not None else None
        train_criterion = nn.CrossEntropyLoss(weight=weight_dev)
        val_criterion = nn.CrossEntropyLoss()

        use_amp = bool(cfg.use_amp_cuda and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda") if use_amp else None

        if freeze_initially:
            if cfg.freeze_backbone_bn_in_phase1:
                set_backbone_batchnorm_mode(model, cfg.model_name, eval_mode=True)
            optimizer = _create_optimizer(
                filter(lambda p: p.requires_grad, model.parameters()),
                cfg.optimizer,
                cfg.lr,
                cfg.weight_decay,
            )
            scheduler = _create_scheduler(
                optimizer, cfg.scheduler, cfg.frozen_epochs, cfg.eta_min_phase1
            )
        else:
            optimizer = _create_optimizer(
                model.parameters(),
                cfg.optimizer,
                cfg.fine_tune_lr,
                cfg.weight_decay,
            )
            scheduler = _create_scheduler(
                optimizer, cfg.scheduler, cfg.epochs, cfg.eta_min_phase2
            )

        best_ckpt_path = run_dir / "best_model.pth"
        stopper = ValidationF1EarlyStopping(
            checkpoint_path=best_ckpt_path,
            patience=cfg.early_stopping_patience,
            delta=cfg.early_stopping_delta,
            start_epoch=cfg.early_stopping_start_epoch,
        )

        run_config_payload = {
            "config": cfg.to_dict(),
            "environment": env_info,
            "model_summary": model_summary.to_dict(),
            "partition_summary": partition_summary,
            "train_class_weights": {
                cls: float(w) for cls, w in zip(PRIMARY_CLASSES, class_weights.tolist())
            }
            if class_weights is not None
            else None,
        }
        _atomic_write_json(run_dir / "config.json", run_config_payload)

        history_rows: List[Dict[str, Any]] = []
        history_csv_path = run_dir / "training_history.csv"
        history_fields = [
            "epoch",
            "phase",
            "lr",
            "train_loss",
            "train_acc",
            "val_loss",
            "val_acc",
            "val_balanced_acc",
            "val_precision_macro",
            "val_recall_macro",
            "val_f1_macro",
            "val_f1_weighted",
            "is_best",
        ]
        t_start = time.time()

        for epoch in range(1, cfg.epochs + 1):
            if freeze_initially and epoch == cfg.frozen_epochs + 1:
                logging.info(
                    f"Epoch {epoch}: transitioning to Phase 2 (unfreezing full backbone & BatchNorms, lr={cfg.fine_tune_lr})"
                )
                unfreeze_backbone(model, model_name=cfg.model_name)
                optimizer = _create_optimizer(
                    model.parameters(),
                    cfg.optimizer,
                    cfg.fine_tune_lr,
                    cfg.weight_decay,
                )
                remaining = max(1, cfg.epochs - cfg.frozen_epochs)
                scheduler = _create_scheduler(
                    optimizer, cfg.scheduler, remaining, cfg.eta_min_phase2
                )

            in_frozen_phase = bool(freeze_initially and epoch <= cfg.frozen_epochs)
            phase = "phase1_frozen" if in_frozen_phase else "phase2_finetune"
            current_lr = float(optimizer.param_groups[0]["lr"])

            model.train()
            if in_frozen_phase and cfg.freeze_backbone_bn_in_phase1:
                set_backbone_batchnorm_mode(model, cfg.model_name, eval_mode=True)
            verify_phase_state(
                model=model,
                model_name=cfg.model_name,
                frozen_phase=in_frozen_phase,
                freeze_backbone_bn_in_phase1=cfg.freeze_backbone_bn_in_phase1,
                optimizer=optimizer,
            )

            tr_loss, tr_acc = train_one_epoch(
                model=model,
                dataloader=loaders["train"],
                criterion=train_criterion,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                use_amp=use_amp,
                max_batches=cfg.max_train_batches,
                freeze_backbone_bn=bool(in_frozen_phase and cfg.freeze_backbone_bn_in_phase1),
                model_name=cfg.model_name,
            )

            val_loss, y_true_val, y_pred_val, y_prob_val = predict_loader(
                model=model,
                dataloader=loaders["val"],
                criterion=val_criterion,
                device=device,
                max_batches=cfg.max_eval_batches,
            )
            val_metrics = compute_classification_metrics(
                y_true=y_true_val,
                y_pred=y_pred_val,
                y_prob=y_prob_val,
                class_names=PRIMARY_CLASSES,
            )

            if scheduler is not None:
                scheduler.step()

            ckpt_meta = {
                "model_name": cfg.model_name,
                "display_name": model_summary.display_name,
                "num_classes": cfg.num_classes,
                "classes": PRIMARY_CLASSES,
                "outer_fold": cfg.outer_fold,
                "seed": cfg.seed,
                "imbalance_strategy": cfg.imbalance_strategy,
                "epoch": epoch,
                "phase": phase,
                "val_f1_macro": val_metrics["f1_macro"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "val_accuracy": val_metrics["accuracy"],
            }
            is_best = stopper.step(
                val_f1=val_metrics["f1_macro"],
                model=model,
                epoch=epoch,
                metadata=ckpt_meta,
            )

            logging.info(
                f"[{model_summary.display_name} | fold={cfg.outer_fold} | seed={cfg.seed} | "
                f"ep {epoch:02d}/{cfg.epochs:02d} ({phase})] "
                f"lr={current_lr:.2e} | tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:.2f}% | "
                f"val_loss={val_loss:.4f} val_acc={val_metrics['accuracy']*100:.2f}% "
                f"val_macroF1={val_metrics['f1_macro']:.4f}{' *' if is_best else ''}"
            )

            history_rows.append(
                {
                    "epoch": epoch,
                    "phase": phase,
                    "lr": f"{current_lr:.8f}",
                    "train_loss": f"{tr_loss:.6f}",
                    "train_acc": f"{tr_acc:.6f}",
                    "val_loss": f"{val_loss:.6f}",
                    "val_acc": f"{val_metrics['accuracy']:.6f}",
                    "val_balanced_acc": f"{val_metrics['balanced_accuracy']:.6f}",
                    "val_precision_macro": f"{val_metrics['precision_macro']:.6f}",
                    "val_recall_macro": f"{val_metrics['recall_macro']:.6f}",
                    "val_f1_macro": f"{val_metrics['f1_macro']:.6f}",
                    "val_f1_weighted": f"{val_metrics['f1_weighted']:.6f}",
                    "is_best": int(is_best),
                }
            )
            _atomic_write_csv(history_csv_path, history_fields, history_rows)
            _atomic_write_json(
                status_path,
                {
                    "state": "running",
                    "pid": os.getpid(),
                    "model_name": cfg.model_name,
                    "outer_fold": cfg.outer_fold,
                    "seed": cfg.seed,
                    "imbalance_strategy": cfg.imbalance_strategy,
                    "completed_epochs": epoch,
                    "total_epochs_target": cfg.epochs,
                    "best_epoch_so_far": stopper.best_epoch,
                    "best_val_f1_so_far": stopper.best_score,
                    "updated_utc": _utc_now(),
                },
            )
            for h in logging.getLogger().handlers:
                h.flush()

            if stopper.early_stop:
                logging.info(f"Early stopping triggered at epoch {epoch}.")
                break

        if len(history_rows) == 0 or stopper.best_epoch < 1:
            raise RuntimeError("No training epochs completed or no best checkpoint saved.")

        # Release model/optimizer before CPU checkpoint verification to save RAM on 8GB Mac
        best_epoch_saved = stopper.best_epoch
        best_val_f1_saved = stopper.best_score
        del model, optimizer, scheduler, scaler, loaders, train_criterion, val_criterion, stopper
        model = optimizer = scheduler = scaler = loaders = train_criterion = val_criterion = stopper = None
        release_torch_resources(device)

        ckpt_verification = verify_saved_checkpoint(best_ckpt_path, cfg)
        elapsed_min = (time.time() - t_start) / 60.0

        completion_marker = {
            "training_completed": True,
            "verification_passed": True,
            "model_name": cfg.model_name,
            "outer_fold": cfg.outer_fold,
            "seed": cfg.seed,
            "imbalance_strategy": cfg.imbalance_strategy,
            "total_epochs_completed": len(history_rows),
            "best_epoch": best_epoch_saved,
            "best_val_f1_macro": best_val_f1_saved,
            "best_checkpoint": str(best_ckpt_path),
            "best_checkpoint_sha256": ckpt_verification["sha256"],
            "training_time_minutes": elapsed_min,
            "completed_utc": _utc_now(),
        }
        _atomic_write_json(completion_path, completion_marker)
        _atomic_write_json(
            status_path,
            {
                "state": "completed",
                "pid": os.getpid(),
                "model_name": cfg.model_name,
                "outer_fold": cfg.outer_fold,
                "seed": cfg.seed,
                "imbalance_strategy": cfg.imbalance_strategy,
                "completed_epochs": len(history_rows),
                "total_epochs_target": cfg.epochs,
                "best_epoch": best_epoch_saved,
                "best_val_f1_macro": best_val_f1_saved,
                "completed_utc": completion_marker["completed_utc"],
            },
        )

        logging.info(
            f"Training finished, verified, & checkpoint frozen ({best_ckpt_path}). "
            f"Test partition was NOT evaluated during training (--skip_test_eval default). "
            f"Run explicit evaluation separately: "
            f"python experiment_v2/evaluate.py --model {cfg.model_name} --fold {cfg.outer_fold} "
            f"--seed {cfg.seed} --imbalance_strategy {cfg.imbalance_strategy}"
        )

        result: Dict[str, Any] = {
            "skipped": False,
            "run_dir": str(run_dir),
            "best_checkpoint": str(best_ckpt_path),
            "training_complete_marker": str(completion_path),
            "best_epoch": best_epoch_saved,
            "best_val_f1_macro": best_val_f1_saved,
            "training_time_minutes": elapsed_min,
            "history_csv": str(history_csv_path),
        }

        if evaluate_test:
            test_payload = evaluate_checkpoint(
                cfg=cfg,
                checkpoint_path=best_ckpt_path,
                partition="test",
                output_dir=run_dir,
                benchmark_latency=benchmark_latency,
            )
            result["test_evaluation"] = test_payload

        return result

    except BaseException as exc:
        if completion_path.exists():
            completion_path.unlink()
        fail_state = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        is_oom = _is_cuda_oom(exc)
        failure_type = "cuda_oom" if is_oom else ("keyboard_interrupt" if isinstance(exc, KeyboardInterrupt) else type(exc).__name__)
        _atomic_write_json(
            status_path,
            {
                "state": fail_state,
                "failure_type": failure_type,
                "pid": os.getpid(),
                "model_name": cfg.model_name,
                "outer_fold": cfg.outer_fold,
                "seed": cfg.seed,
                "imbalance_strategy": cfg.imbalance_strategy,
                "error": f"{type(exc).__name__}: {exc}",
                "ended_utc": _utc_now(),
            },
        )
        if is_oom:
            logging.error(
                f"CUDA out-of-memory detected ({failure_type}); releasing GPU memory cleanly and aborting without marking complete: {exc}"
            )
        else:
            logging.error(f"Training {fail_state} cleanly recorded in {status_path}: {exc}")
        raise
    finally:
        del model, optimizer, scheduler, scaler, loaders, train_criterion, val_criterion, stopper
        release_torch_resources(device)
        for h in logging.getLogger().handlers:
            try:
                h.flush()
            except Exception:
                pass
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment V2 Training Pipeline (Leakage-Free 7-Class Tomato-Village)"
    )
    parser.add_argument("--config_json", type=str, default=None, help="Optional JSON config file overriding defaults")
    parser.add_argument("--model", type=str, default=None, choices=SUPPORTED_MODELS)
    parser.add_argument("--all_models", action="store_true")
    parser.add_argument("--fold", type=int, default=None, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--all_folds", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--all_seeds", action="store_true", help=f"Run all planned seeds {PLANNED_TRAINING_SEEDS}")
    parser.add_argument("--imbalance_strategy", type=str, default=None, choices=SUPPORTED_IMBALANCE_STRATEGIES)
    parser.add_argument("--effective_beta", type=float, default=None)

    parser.add_argument("--epochs", type=int, default=None, help="Default: 15")
    parser.add_argument("--frozen_epochs", type=int, default=None, help="Default: 5")
    parser.add_argument("--batch_size", type=int, default=None, help="Default: 16")
    parser.add_argument("--optimizer", type=str, default=None, choices=SUPPORTED_OPTIMIZERS, help="Default: adam")
    parser.add_argument("--lr", type=float, default=None, help="Default: 1e-3")
    parser.add_argument("--fine_tune_lr", type=float, default=None, help="Default: 1e-4")
    parser.add_argument("--weight_decay", type=float, default=None, help="Default: 0.0")
    parser.add_argument("--scheduler", type=str, default=None, choices=SUPPORTED_SCHEDULERS, help="Default: cosine")
    parser.add_argument("--img_size", type=int, default=None, help="Default: 224")
    parser.add_argument("--dropout_p", type=float, default=None, help="Default: 0.3")
    parser.add_argument("--early_stopping_patience", type=int, default=None, help="Default: 10")
    parser.add_argument("--early_stopping_start_epoch", type=int, default=None, help="Default: 6")
    parser.add_argument("--num_workers", type=int, default=None, help="Default: 0")
    parser.add_argument("--no_augmentation", action="store_true")
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument(
        "--enable_cuda_amp",
        action="store_true",
        help="Explicitly enable CUDA mixed precision (AMP). Default is FP32 across all devices.",
    )
    parser.add_argument("--device", type=str, default=None, choices=["auto", "mps", "cuda", "cpu"], help="Default: auto")
    parser.add_argument("--runs_dir", type=str, default=None)
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--primary_manifest_csv", type=str, default=None)
    parser.add_argument("--cv_splits_csv", type=str, default=None)
    parser.add_argument(
        "--skip_test_eval",
        action="store_true",
        default=True,
        help="Default: test evaluation is skipped during training; run evaluate.py separately after checkpoint freezing.",
    )
    parser.add_argument("--skip_completed", action="store_true", help="Skip runs already verified complete")
    parser.add_argument("--force_rerun", action="store_true", help="Allow overwriting an already completed run")
    parser.add_argument("--in_subprocess_worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dry_run", action="store_true", help="Verify models, data integrity, BatchNorm state, and 1 batch without training")
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    return parser.parse_args()


def _build_subprocess_cmd(cfg: ExperimentConfig, args: argparse.Namespace) -> List[str]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--model", cfg.model_name,
        "--fold", str(cfg.outer_fold),
        "--seed", str(cfg.seed),
        "--imbalance_strategy", cfg.imbalance_strategy,
        "--effective_beta", str(cfg.effective_beta),
        "--epochs", str(cfg.epochs),
        "--frozen_epochs", str(cfg.frozen_epochs),
        "--batch_size", str(cfg.batch_size),
        "--optimizer", cfg.optimizer,
        "--lr", str(cfg.lr),
        "--fine_tune_lr", str(cfg.fine_tune_lr),
        "--weight_decay", str(cfg.weight_decay),
        "--scheduler", cfg.scheduler,
        "--img_size", str(cfg.img_size),
        "--dropout_p", str(cfg.dropout_p),
        "--early_stopping_patience", str(cfg.early_stopping_patience),
        "--early_stopping_start_epoch", str(cfg.early_stopping_start_epoch),
        "--num_workers", str(cfg.num_workers),
        "--device", cfg.device_preference,
        "--runs_dir", cfg.runs_dir,
        "--dataset_dir", cfg.dataset_dir,
        "--primary_manifest_csv", cfg.primary_manifest_csv,
        "--cv_splits_csv", cfg.cv_splits_csv,
        "--in_subprocess_worker",
    ]
    if cfg.use_amp_cuda:
        cmd.append("--enable_cuda_amp")
    if not cfg.pretrained:
        cmd.append("--no_pretrained")
    if not cfg.use_train_augmentation:
        cmd.append("--no_augmentation")
    if args.skip_completed:
        cmd.append("--skip_completed")
    if args.force_rerun:
        cmd.append("--force_rerun")
    if cfg.max_train_batches is not None:
        cmd.extend(["--max_train_batches", str(cfg.max_train_batches)])
    if cfg.max_eval_batches is not None:
        cmd.extend(["--max_eval_batches", str(cfg.max_eval_batches)])
    return cmd


def main() -> int:
    args = parse_args()
    base_cfg = (
        ExperimentConfig.from_json(Path(args.config_json))
        if args.config_json
        else ExperimentConfig()
    )

    models_to_run = SUPPORTED_MODELS if args.all_models else [args.model or base_cfg.model_name]
    folds_to_run = [1, 2, 3, 4, 5] if args.all_folds else [args.fold if args.fold is not None else base_cfg.outer_fold]
    seeds_to_run = list(PLANNED_TRAINING_SEEDS) if args.all_seeds else [args.seed if args.seed is not None else base_cfg.seed]

    cli_overrides = {
        "imbalance_strategy": args.imbalance_strategy,
        "effective_beta": args.effective_beta,
        "epochs": args.epochs,
        "frozen_epochs": args.frozen_epochs,
        "batch_size": args.batch_size,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "fine_tune_lr": args.fine_tune_lr,
        "weight_decay": args.weight_decay,
        "scheduler": args.scheduler,
        "img_size": args.img_size,
        "dropout_p": args.dropout_p,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_start_epoch": args.early_stopping_start_epoch,
        "num_workers": args.num_workers,
        "device_preference": args.device,
        "runs_dir": args.runs_dir,
        "dataset_dir": args.dataset_dir,
        "primary_manifest_csv": args.primary_manifest_csv,
        "cv_splits_csv": args.cv_splits_csv,
        "max_train_batches": args.max_train_batches,
        "max_eval_batches": args.max_eval_batches,
    }

    run_configs: List[ExperimentConfig] = []
    for m_name in models_to_run:
        for f_num in folds_to_run:
            for seed_val in seeds_to_run:
                cfg = ExperimentConfig(**base_cfg.to_dict())
                cfg.model_name = m_name
                cfg.outer_fold = f_num
                cfg.seed = seed_val
                for field_name, val in cli_overrides.items():
                    if val is not None:
                        setattr(cfg, field_name, val)
                if args.enable_cuda_amp:
                    cfg.use_amp_cuda = True
                if args.no_pretrained:
                    cfg.pretrained = False
                if args.no_augmentation:
                    cfg.use_train_augmentation = False
                cfg.validate()
                run_configs.append(cfg)

    if args.dry_run:
        setup_root_logger(None)
        for cfg in run_configs:
            info = run_dry_check(cfg)
            print(json.dumps(info, indent=2))
            release_torch_resources(None)
        return 0

    # Enforce isolated subprocess execution whenever running multiple runs OR DenseNet121 directly
    if not args.in_subprocess_worker and (len(run_configs) > 1 or any(c.model_name == "densenet121" for c in run_configs)):
        for cfg in run_configs:
            if args.skip_completed and inspect_run_state(cfg)["state"] == "completed":
                print(f"[SKIP] Verified complete: {cfg.run_dir()}", flush=True)
                continue
            cmd = _build_subprocess_cmd(cfg, args)
            proc = subprocess.run(cmd, check=False)
            release_torch_resources(None)
            if proc.returncode != 0:
                return proc.returncode
        return 0

    for cfg in run_configs:
        train_and_evaluate_run(
            cfg=cfg,
            evaluate_test=False,
            skip_completed=args.skip_completed,
            force_rerun=args.force_rerun,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
