"""
Evaluate all 60 frozen Experiment V2 checkpoints (from M5 output archives) on their
assigned held-out outer-fold test partitions, releasing device memory between runs.
"""

from __future__ import annotations

import csv
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    CV_SPLITS_CSV,
    DATASET_DIR,
    ExperimentConfig,
    PLANNED_TRAINING_SEEDS,
    PRIMARY_MANIFEST_CSV,
    setup_root_logger,
)
from evaluation.evaluate import evaluate_checkpoint
from training.models import SUPPORTED_MODELS

RUNS_ROOT = PROJECT_ROOT / "results" / "metrics"
ANALYSIS_DIR = PROJECT_ROOT / "evaluation"


def cleanup_memory() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> int:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    setup_root_logger(ANALYSIS_DIR / "evaluate_all_60.log")

    summary_rows: List[Dict[str, Any]] = []
    idx = 0
    total = len(SUPPORTED_MODELS) * 5 * len(PLANNED_TRAINING_SEEDS)

    for model_name in SUPPORTED_MODELS:
        for fold in [1, 2, 3, 4, 5]:
            for seed in PLANNED_TRAINING_SEEDS:
                idx += 1
                cfg = ExperimentConfig(
                    model_name=model_name,
                    outer_fold=fold,
                    seed=seed,
                    imbalance_strategy="ce",
                    runs_dir=str(RUNS_ROOT),
                    dataset_dir=str(DATASET_DIR),
                    primary_manifest_csv=str(PRIMARY_MANIFEST_CSV),
                    cv_splits_csv=str(CV_SPLITS_CSV),
                    batch_size=16,
                    num_workers=0,
                    dropout_p=0.3,
                    device_preference="mps" if torch.backends.mps.is_available() else "cpu",
                )
                cfg.validate()
                rdir = cfg.run_dir()
                ckpt_path = rdir / "best_model.pth"
                metrics_path = rdir / "test_metrics.json"

                if metrics_path.is_file():
                    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
                else:
                    payload = evaluate_checkpoint(
                        cfg=cfg,
                        checkpoint_path=ckpt_path,
                        partition="test",
                        output_dir=rdir,
                        benchmark_latency=False,
                        allow_unfrozen=False,
                    )
                m = payload["metrics"]
                summary_rows.append(
                    {
                        "idx": idx,
                        "model_name": model_name,
                        "display_name": payload["display_name"],
                        "fold": fold,
                        "seed": seed,
                        "best_epoch": payload["checkpoint_epoch"],
                        "best_val_f1_macro": payload["checkpoint_best_val_f1_macro"],
                        "num_test_samples": payload["num_evaluated_samples"],
                        "test_loss": payload["eval_loss"],
                        "test_accuracy": m["accuracy"],
                        "test_balanced_accuracy": m["balanced_accuracy"],
                        "test_precision_macro": m["precision_macro"],
                        "test_recall_macro": m["recall_macro"],
                        "test_f1_macro": m["f1_macro"],
                        "test_f1_weighted": m["f1_weighted"],
                        "test_roc_auc_macro_ovr": m["roc_auc_macro_ovr"],
                    }
                )
                print(
                    f"[{idx:02d}/{total}] {model_name:18s} fold={fold} seed={seed:4d} "
                    f"val_f1={payload['checkpoint_best_val_f1_macro']:.4f} -> "
                    f"test_f1={m['f1_macro']:.4f} test_acc={m['accuracy']*100:.2f}% "
                    f"test_bacc={m['balanced_accuracy']*100:.2f}% auc={m['roc_auc_macro_ovr']:.4f}"
                )
                cleanup_memory()

    out_csv = ANALYSIS_DIR / "metrics" / "test_60_runs_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved consolidated test summary -> {out_csv} ({len(summary_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
