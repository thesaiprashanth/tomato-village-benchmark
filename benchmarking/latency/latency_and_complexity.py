"""
Reproducible hardware latency & model complexity benchmark for Experiment V2
(Apple M2 Air MPS + CPU, batch_size=1 single-image, end-to-end JPEG pipeline,
batch_size=32 throughput, MACs/FLOPs, parameter counts, and .pth disk sizes).
"""

from __future__ import annotations

import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    CV_SPLITS_CSV,
    DATASET_DIR,
    ExperimentConfig,
    PRIMARY_MANIFEST_CSV,
    collect_environment_info,
)
from training.data import build_transforms, load_and_verify_outer_fold_records
from training.models import MODEL_SPECS, SUPPORTED_MODELS, build_model

RUNS_ROOT = PROJECT_ROOT / "results" / "metrics"
CE_DIR = RUNS_ROOT / "ce"
ANALYSIS_DIR = PROJECT_ROOT / "benchmarking" / "latency"
COMP_DIR = PROJECT_ROOT / "benchmarking" / "computational_complexity"


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _stats(arr_ms: List[float]) -> Dict[str, float]:
    a = np.asarray(arr_ms, dtype=np.float64)
    return {
        "median_ms": float(np.median(a)),
        "iqr_ms": float(np.percentile(a, 75) - np.percentile(a, 25)),
        "mean_ms": float(np.mean(a)),
        "std_ms": float(np.std(a, ddof=1)),
        "p95_ms": float(np.percentile(a, 95)),
    }


@torch.no_grad()
def benchmark_forward(
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    num_warmup: int,
    num_runs: int,
) -> Dict[str, float]:
    model.eval().to(device)
    x = torch.randn(batch_size, 3, 224, 224, device=device)
    for _ in range(num_warmup):
        _ = model(x)
    _sync(device)

    ms: List[float] = []
    for _ in range(num_runs):
        _sync(device)
        t0 = time.perf_counter()
        _ = model(x)
        _sync(device)
        t1 = time.perf_counter()
        ms.append((t1 - t0) * 1000.0)
    st = _stats(ms)
    if batch_size > 1:
        st["throughput_img_per_sec"] = float(batch_size / (st["median_ms"] / 1000.0))
        st["per_image_amortized_ms"] = float(st["median_ms"] / batch_size)
    return st


@torch.no_grad()
def benchmark_end_to_end(
    model: torch.nn.Module,
    device: torch.device,
    image_paths: List[Path],
    eval_transform,
    num_warmup: int = 25,
    num_runs: int = 100,
) -> Dict[str, float]:
    model.eval().to(device)
    for i in range(num_warmup):
        with Image.open(image_paths[i % len(image_paths)]) as im:
            img = im.convert("RGB")
        t = eval_transform(img).unsqueeze(0).to(device)
        _ = torch.softmax(model(t), dim=1)
    _sync(device)

    ms: List[float] = []
    for i in range(num_runs):
        p = image_paths[i % len(image_paths)]
        _sync(device)
        t0 = time.perf_counter()
        with Image.open(p) as im:
            img = im.convert("RGB")
        t = eval_transform(img).unsqueeze(0).to(device)
        logits = model(t)
        _ = torch.softmax(logits, dim=1)
        _sync(device)
        t1 = time.perf_counter()
        ms.append((t1 - t0) * 1000.0)
    return _stats(ms)


def count_flops_cpu(model: torch.nn.Module) -> int:
    model_cpu = model.eval().cpu()
    x = torch.randn(1, 3, 224, 224)
    with FlopCounterMode(display=False) as fc:
        _ = model_cpu(x)
    return int(fc.get_total_flops())


def main() -> int:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = ExperimentConfig(
        model_name="mobilenet_v3_large",
        outer_fold=1,
        seed=42,
        dataset_dir=str(DATASET_DIR),
        primary_manifest_csv=str(PRIMARY_MANIFEST_CSV),
        cv_splits_csv=str(CV_SPLITS_CSV),
    )
    _, eval_transform = build_transforms(cfg)
    partitions = load_and_verify_outer_fold_records(
        DATASET_DIR, PRIMARY_MANIFEST_CSV, CV_SPLITS_CSV, outer_fold=1
    )
    test_paths = [Path(r["abs_path"]) for r in partitions["test"]]

    has_mps = torch.backends.mps.is_available()
    mps_dev = torch.device("mps") if has_mps else None
    cpu_dev = torch.device("cpu")

    # Warm up PIL JPEG decoding & MPS runtime before timing the first model
    for p in test_paths[:10]:
        with Image.open(p) as im:
            _ = eval_transform(im.convert("RGB"))
    if mps_dev is not None:
        _w = torch.randn(1, 3, 224, 224, device=mps_dev)
        _ = (_w * 1.0).sum().item()
        torch.mps.synchronize()
        del _w

    results: List[Dict[str, Any]] = []
    for m in SUPPORTED_MODELS:
        ckpt_path = CE_DIR / m / "fold_1" / "seed_42" / "best_model.pth"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model, msum = build_model(
            model_name=m, num_classes=7, pretrained=False, freeze_backbone_flag=False, dropout_p=0.3
        )
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()

        total_flops = count_flops_cpu(model)
        gflops = total_flops / 1e9
        gmacs = gflops / 2.0
        disk_mib = ckpt_path.stat().st_size / (1024.0 * 1024.0)

        cpu_b1 = benchmark_forward(model, cpu_dev, batch_size=1, num_warmup=15, num_runs=100)
        cpu_e2e = benchmark_end_to_end(model, cpu_dev, test_paths, eval_transform, num_warmup=15, num_runs=100)
        if mps_dev is not None:
            mps_b1 = benchmark_forward(model, mps_dev, batch_size=1, num_warmup=25, num_runs=200)
            mps_e2e = benchmark_end_to_end(model, mps_dev, test_paths, eval_transform, num_warmup=25, num_runs=100)
            mps_b32 = benchmark_forward(model, mps_dev, batch_size=32, num_warmup=15, num_runs=60)
        else:
            mps_b1, mps_e2e, mps_b32 = {}, {}, {}

        row = {
            "model_name": m,
            "display_name": MODEL_SPECS[m]["display_name"],
            "total_params": msum.total_params,
            "trainable_params_phase1": msum.trainable_params_phase1,
            "fp32_weight_mb": round(msum.model_size_fp32_mb, 2),
            "checkpoint_disk_mib": round(disk_mib, 2),
            "gmacs_224": round(gmacs, 4),
            "gflops_224": round(gflops, 4),
            "mps_b1_median_ms": round(mps_b1.get("median_ms", 0.0), 3),
            "mps_b1_iqr_ms": round(mps_b1.get("iqr_ms", 0.0), 3),
            "mps_b1_mean_ms": round(mps_b1.get("mean_ms", 0.0), 3),
            "mps_b1_p95_ms": round(mps_b1.get("p95_ms", 0.0), 3),
            "mps_e2e_median_ms": round(mps_e2e.get("median_ms", 0.0), 3),
            "mps_e2e_iqr_ms": round(mps_e2e.get("iqr_ms", 0.0), 3),
            "mps_e2e_p95_ms": round(mps_e2e.get("p95_ms", 0.0), 3),
            "mps_b32_img_per_sec": round(mps_b32.get("throughput_img_per_sec", 0.0), 1),
            "cpu_b1_median_ms": round(cpu_b1["median_ms"], 3),
            "cpu_b1_iqr_ms": round(cpu_b1["iqr_ms"], 3),
            "cpu_b1_p95_ms": round(cpu_b1["p95_ms"], 3),
            "cpu_e2e_median_ms": round(cpu_e2e["median_ms"], 3),
            "cpu_e2e_iqr_ms": round(cpu_e2e["iqr_ms"], 3),
            "cpu_e2e_p95_ms": round(cpu_e2e["p95_ms"], 3),
        }
        results.append(row)
        print(
            f"{row['display_name']:18s} | Params={row['total_params']/1e6:.2f}M | "
            f"GFLOPs={row['gflops_224']:.3f} | MPS_b1_med={row['mps_b1_median_ms']:.2f}ms (p95={row['mps_b1_p95_ms']:.2f}) | "
            f"MPS_E2E_med={row['mps_e2e_median_ms']:.2f}ms | CPU_Fwd={row['cpu_b1_median_ms']:.2f}ms | "
            f"CPU_E2E={row['cpu_e2e_median_ms']:.2f}ms | b32_tput={row['mps_b32_img_per_sec']:.1f} img/s"
        )

        del model, ckpt
        gc.collect()
        if has_mps:
            torch.mps.synchronize()
            torch.mps.empty_cache()

    COMP_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = COMP_DIR / "latency_and_complexity.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    out_json = ANALYSIS_DIR / "latency_and_complexity.json"
    out_json.write_text(
        json.dumps(
            {
                "benchmark_environment": collect_environment_info(mps_dev or cpu_dev),
                "models": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved -> {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
