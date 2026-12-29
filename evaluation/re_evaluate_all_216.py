"""
Re-evaluate all 60 baseline 'ce' checkpoints (test + val) and all 15 ResNet18 'effective_ce'
checkpoints (test) cleanly under the current PyTorch environment (2.16.0), followed by
Grad-CAM, latency/complexity, statistical analysis, extra rigor checks, and figures.
Zero training is performed.
"""

from __future__ import annotations

import csv
import gc
import sys
import time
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
)
from evaluation.evaluate import evaluate_checkpoint
from training.models import SUPPORTED_MODELS

RUNS_M5 = PROJECT_ROOT / "results" / "metrics"
RUNS_ABL = PROJECT_ROOT / "imbalance_mitigation"
ANALYSIS_DIR = RUNS_M5 / "analysis"


def cleanup() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()


def main() -> int:
    print(f"Re-evaluating under PyTorch {torch.__version__}, MPS={torch.backends.mps.is_available()}", flush=True)
    t0 = time.time()
    dev_pref = "mps" if torch.backends.mps.is_available() else "cpu"

    summary_rows: List[Dict[str, Any]] = []
    idx = 0
    for m in SUPPORTED_MODELS:
        for f in [1, 2, 3, 4, 5]:
            for s in PLANNED_TRAINING_SEEDS:
                idx += 1
                cfg = ExperimentConfig(
                    model_name=m,
                    outer_fold=f,
                    seed=s,
                    imbalance_strategy="ce",
                    runs_dir=str(RUNS_M5),
                    dataset_dir=str(DATASET_DIR),
                    primary_manifest_csv=str(PRIMARY_MANIFEST_CSV),
                    cv_splits_csv=str(CV_SPLITS_CSV),
                    device_preference=dev_pref,
                )
                rdir = cfg.run_dir()
                ckpt = rdir / "best_model.pth"
                payload_te = evaluate_checkpoint(cfg, ckpt, partition="test", output_dir=rdir, allow_unfrozen=False)
                _ = evaluate_checkpoint(cfg, ckpt, partition="val", output_dir=rdir, allow_unfrozen=True)
                met = payload_te["metrics"]
                summary_rows.append({
                    "idx": idx,
                    "model_name": m,
                    "display_name": payload_te["display_name"],
                    "fold": f,
                    "seed": s,
                    "best_epoch": payload_te["checkpoint_epoch"],
                    "best_val_f1_macro": payload_te["checkpoint_best_val_f1_macro"],
                    "num_test_samples": payload_te["num_evaluated_samples"],
                    "test_loss": payload_te["eval_loss"],
                    "test_accuracy": met["accuracy"],
                    "test_balanced_accuracy": met["balanced_accuracy"],
                    "test_precision_macro": met["precision_macro"],
                    "test_recall_macro": met["recall_macro"],
                    "test_f1_macro": met["f1_macro"],
                    "test_f1_weighted": met["f1_weighted"],
                    "test_roc_auc_macro_ovr": met["roc_auc_macro_ovr"],
                })
                if idx % 15 == 0:
                    print(f"  [CE {idx}/60] finished {m} ({time.time()-t0:.1f}s)", flush=True)
                    cleanup()

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    with (ANALYSIS_DIR / "metrics" / "test_60_runs_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    for f in [1, 2, 3, 4, 5]:
        for s in PLANNED_TRAINING_SEEDS:
            cfg = ExperimentConfig(
                model_name="resnet18",
                outer_fold=f,
                seed=s,
                imbalance_strategy="effective_ce",
                runs_dir=str(RUNS_ABL),
                dataset_dir=str(DATASET_DIR),
                primary_manifest_csv=str(PRIMARY_MANIFEST_CSV),
                cv_splits_csv=str(CV_SPLITS_CSV),
                device_preference=dev_pref,
            )
            rdir = cfg.run_dir()
            _ = evaluate_checkpoint(cfg, rdir / "best_model.pth", partition="test", output_dir=rdir, allow_unfrozen=False)
            cleanup()

    print(f"All 60 CE (test+val) + 15 ResNet18 effective_ce (test) evaluated in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
