"""
Evaluation pipeline for Experiment V2 (7-class Tomato-Village leakage-free benchmark).

Evaluates a saved best checkpoint on the assigned outer-fold test (or val) partition,
computes comprehensive classification metrics, and exports per-image predictions and
probabilities for downstream statistical tests (cluster bootstrap & McNemar tests).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    CV_SPLITS_CSV,
    DATASET_DIR,
    DEFAULT_RUNS_DIR,
    ExperimentConfig,
    PRIMARY_MANIFEST_CSV,
    SUPPORTED_IMBALANCE_STRATEGIES,
    collect_environment_info,
    get_device,
    seed_everything,
    setup_root_logger,
)
from training.data import (
    PRIMARY_CLASSES,
    TomatoManifestDataset,
    build_transforms,
    load_and_verify_outer_fold_records,
)
from evaluation.metrics import (
    compute_classification_metrics,
    measure_synchronized_latency,
    save_confusion_matrix_csv,
    save_metrics_json,
    save_per_class_metrics_csv,
    save_predictions_csv,
)
from training.models import SUPPORTED_MODELS, build_model


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: Optional[nn.Module],
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Tuple[Optional[float], np.ndarray, np.ndarray, np.ndarray]:
    """Run deterministic inference over a DataLoader and return (loss, y_true, y_pred, y_prob)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_true: List[int] = []
    all_pred: List[int] = []
    all_prob: List[np.ndarray] = []

    for batch_idx, (images, labels) in enumerate(
        tqdm(dataloader, desc="Evaluating", leave=False)
    ):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device)
        labels_dev = labels.to(device)

        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        if criterion is not None:
            loss = criterion(logits, labels_dev)
            total_loss += float(loss.item()) * images.size(0)
        total_samples += images.size(0)

        all_true.extend(labels.cpu().numpy().tolist())
        all_pred.extend(preds.cpu().numpy().tolist())
        all_prob.append(probs.cpu().numpy())

    if total_samples == 0:
        raise RuntimeError("Zero samples were evaluated in predict_loader.")

    avg_loss = (total_loss / total_samples) if criterion is not None else None
    return (
        avg_loss,
        np.array(all_true, dtype=np.int64),
        np.array(all_pred, dtype=np.int64),
        np.concatenate(all_prob, axis=0),
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_frozen_checkpoint(checkpoint_path: Path) -> None:
    """Verify training completed and frozen checkpoint checksum matches training_complete.json."""
    marker_path = checkpoint_path.parent / "training_complete.json"
    if not marker_path.is_file():
        raise RuntimeError(
            f"Refusing held-out test evaluation before checkpoint is frozen: missing '{marker_path}'. "
            f"Complete training first before running test evaluation."
        )
    with marker_path.open("r", encoding="utf-8") as f:
        marker = json.load(f)
    if not marker.get("training_completed"):
        raise RuntimeError(
            f"Checkpoint '{checkpoint_path}' is not marked completed/frozen in '{marker_path}'."
        )
    expected_sha = marker.get("best_checkpoint_sha256")
    actual_sha = _sha256_file(checkpoint_path)
    if expected_sha != actual_sha:
        raise RuntimeError(
            f"Frozen checkpoint SHA-256 mismatch for '{checkpoint_path}': "
            f"expected={expected_sha} vs actual={actual_sha}"
        )


def evaluate_checkpoint(
    cfg: ExperimentConfig,
    checkpoint_path: Path,
    partition: str = "test",
    output_dir: Optional[Path] = None,
    benchmark_latency: bool = False,
    allow_unfrozen: bool = False,
) -> Dict[str, Any]:
    """Evaluate a frozen checkpoint strictly on the specified partition ('test' or 'val')."""
    if partition not in ("test", "val"):
        raise ValueError(f"Evaluation partition must be 'test' or 'val', got '{partition}'")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: '{checkpoint_path}'")
    if partition == "test" and not allow_unfrozen:
        _verify_frozen_checkpoint(checkpoint_path)

    device = get_device(cfg.device_preference)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    ckpt_meta = checkpoint.get("metadata", {})
    if ckpt_meta:
        ckpt_model = ckpt_meta.get("model_name")
        if ckpt_model and ckpt_model != cfg.model_name:
            raise ValueError(
                f"Checkpoint model mismatch: checkpoint='{ckpt_model}' vs config='{cfg.model_name}'"
            )
        ckpt_classes = ckpt_meta.get("classes")
        if ckpt_classes and list(ckpt_classes) != PRIMARY_CLASSES:
            raise ValueError(
                f"Checkpoint class mapping mismatch: {ckpt_classes} vs {PRIMARY_CLASSES}"
            )

    partitions = load_and_verify_outer_fold_records(
        dataset_dir=cfg.dataset_dir,
        primary_manifest_csv=cfg.primary_manifest_csv,
        cv_splits_csv=cfg.cv_splits_csv,
        outer_fold=cfg.outer_fold,
    )
    eval_records = partitions[partition]
    _, eval_transform = build_transforms(cfg)
    eval_dataset = TomatoManifestDataset(eval_records, transform=eval_transform)
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model, model_summary = build_model(
        model_name=cfg.model_name,
        num_classes=cfg.num_classes,
        pretrained=False,
        freeze_backbone_flag=False,
        dropout_p=cfg.dropout_p,
        img_size=cfg.img_size,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss()
    eval_loss, y_true, y_pred, y_prob = predict_loader(
        model=model,
        dataloader=eval_loader,
        criterion=criterion,
        device=device,
        max_batches=cfg.max_eval_batches,
    )

    evaluated_records = eval_records[: len(y_true)]
    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        class_names=PRIMARY_CLASSES,
    )

    latency_stats: Optional[Dict[str, float]] = None
    if benchmark_latency:
        latency_stats = measure_synchronized_latency(
            model=model,
            device=device,
            img_size=cfg.img_size,
            batch_size=1,
            num_warmup=25,
            num_runs=100,
        )

    out_dir = output_dir if output_dir is not None else checkpoint_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions_csv = out_dir / f"{partition}_predictions.csv"
    save_predictions_csv(
        path=predictions_csv,
        records=evaluated_records,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        class_names=PRIMARY_CLASSES,
        model_name=cfg.model_name,
        fold=cfg.outer_fold,
        seed=cfg.seed,
        imbalance_strategy=cfg.imbalance_strategy,
    )

    per_class_csv = out_dir / f"{partition}_per_class_metrics.csv"
    save_per_class_metrics_csv(per_class_csv, metrics["per_class"])

    cm_csv = out_dir / f"{partition}_confusion_matrix.csv"
    save_confusion_matrix_csv(cm_csv, metrics["confusion_matrix"], PRIMARY_CLASSES)

    payload: Dict[str, Any] = {
        "model_name": cfg.model_name,
        "display_name": model_summary.display_name,
        "outer_fold": cfg.outer_fold,
        "seed": cfg.seed,
        "imbalance_strategy": cfg.imbalance_strategy,
        "partition": partition,
        "num_evaluated_samples": len(evaluated_records),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_best_val_f1_macro": checkpoint.get("best_val_f1"),
        "eval_loss": eval_loss,
        "metrics": metrics,
        "model_summary": model_summary.to_dict(),
        "latency_benchmark": latency_stats,
        "environment": collect_environment_info(device),
        "artifacts": {
            "predictions_csv": str(predictions_csv),
            "per_class_metrics_csv": str(per_class_csv),
            "confusion_matrix_csv": str(cm_csv),
        },
    }

    metrics_json = out_dir / f"{partition}_metrics.json"
    save_metrics_json(metrics_json, payload)

    logging.info(
        f"[{model_summary.display_name} | fold={cfg.outer_fold} | seed={cfg.seed} | {partition}] "
        f"Acc={metrics['accuracy']*100:.2f}% | BalAcc={metrics['balanced_accuracy']*100:.2f}% | "
        f"MacroF1={metrics['f1_macro']:.4f} | WeightedF1={metrics['f1_weighted']:.4f} | "
        f"ROC-AUC={metrics['roc_auc_macro_ovr']}"
    )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Experiment V2 Checkpoint")
    parser.add_argument("--model", type=str, required=True, choices=SUPPORTED_MODELS)
    parser.add_argument("--fold", type=int, required=True, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--imbalance_strategy",
        type=str,
        default="ce",
        choices=SUPPORTED_IMBALANCE_STRATEGIES,
    )
    parser.add_argument("--partition", type=str, default="test", choices=["test", "val"])
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--runs_dir", type=str, default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--dataset_dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--primary_manifest_csv", type=str, default=str(PRIMARY_MANIFEST_CSV))
    parser.add_argument("--cv_splits_csv", type=str, default=str(CV_SPLITS_CSV))
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--dropout_p", type=float, default=0.3)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--benchmark_latency", action="store_true")
    parser.add_argument("--allow_unfrozen", action="store_true", help="Override frozen training_complete.json check")
    parser.add_argument("--max_eval_batches", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = ExperimentConfig(
        model_name=args.model,
        outer_fold=args.fold,
        seed=args.seed,
        imbalance_strategy=args.imbalance_strategy,
        runs_dir=args.runs_dir,
        dataset_dir=args.dataset_dir,
        primary_manifest_csv=args.primary_manifest_csv,
        cv_splits_csv=args.cv_splits_csv,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        dropout_p=args.dropout_p,
        device_preference=args.device,
        max_eval_batches=args.max_eval_batches,
    )
    cfg.validate()
    seed_everything(cfg.seed, deterministic=cfg.deterministic)

    ckpt_path = (
        Path(args.checkpoint_path)
        if args.checkpoint_path
        else cfg.run_dir() / "best_model.pth"
    )
    setup_root_logger(ckpt_path.parent / f"evaluation_{args.partition}.log")
    evaluate_checkpoint(
        cfg=cfg,
        checkpoint_path=ckpt_path,
        partition=args.partition,
        output_dir=ckpt_path.parent,
        benchmark_latency=args.benchmark_latency,
        allow_unfrozen=args.allow_unfrozen,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
