#!/usr/bin/env python3
"""
Google Colab Free (NVIDIA CUDA GPU) Environment Setup & Verification Script
for Tomato Disease Classification (experiment_v2).

Features:
  - Optional Google Drive mounting (when running inside Google Colab).
  - Non-destructive dependency verification & installation from requirements.txt
    (preserves Colab's CUDA-compiled torch/torchvision when versions satisfy >=2.0 / >=0.15).
  - Prints PyTorch, torchvision, CUDA/cuDNN versions, GPU model, and VRAM.
  - One-time dataset archive extraction to fast local Colab storage (avoids repeated downloads/Drive I/O).
  - Verifies all 2,094 primary manifest files and 5-fold CV splits without accessing held-out test evaluation.
  - Prepares persistent runs_dir on Google Drive and reports 60-run resume progress.

No credentials, tokens, or hardcoded user paths are stored.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_MODULES: List[Tuple[str, str]] = [
    ("torch", "torch>=2.0.0"),
    ("torchvision", "torchvision>=0.15.0"),
    ("numpy", "numpy>=1.23.0"),
    ("sklearn", "scikit-learn>=1.2.0"),
    ("PIL", "Pillow>=9.0.0"),
    ("tqdm", "tqdm>=4.64.0"),
    ("matplotlib", "matplotlib>=3.6.0"),
]


def is_colab_runtime() -> bool:
    if "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ:
        return True
    try:
        import google.colab  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


def mount_google_drive(mount_point: str = "/content/drive") -> bool:
    if not is_colab_runtime():
        print("[INFO] Not running inside Google Colab; skipping drive.mount().")
        return False
    mp = Path(mount_point)
    if (mp / "MyDrive").exists():
        print(f"[OK] Google Drive already mounted at {mount_point}")
        return True
    from google.colab import drive  # type: ignore

    drive.mount(mount_point)
    return (mp / "MyDrive").exists()


def _parse_major_minor(ver_str: str) -> Tuple[int, int]:
    parts = ver_str.split("+")[0].split(".")
    try:
        return int(parts[0]), int(parts[1])
    except Exception:
        return (0, 0)


def check_and_install_dependencies(install_missing: bool = False) -> Dict[str, str]:
    versions: Dict[str, str] = {}
    to_install: List[str] = []

    for mod_name, pip_spec in REQUIRED_MODULES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "installed")
            versions[mod_name] = str(ver)
            if mod_name == "torch" and _parse_major_minor(str(ver)) < (2, 0):
                to_install.append(pip_spec)
            elif mod_name == "torchvision" and _parse_major_minor(str(ver)) < (0, 15):
                to_install.append(pip_spec)
        except ImportError:
            versions[mod_name] = "MISSING"
            to_install.append(pip_spec)

    if to_install and install_missing:
        print(f"[INFO] Installing missing/incompatible packages: {to_install}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *to_install])
        for mod_name, _ in REQUIRED_MODULES:
            mod = importlib.import_module(mod_name)
            versions[mod_name] = str(getattr(mod, "__version__", "installed"))
    elif to_install:
        raise RuntimeError(
            f"Missing or incompatible packages: {to_install}. Re-run with --install_deps."
        )

    return versions


def inspect_cuda_and_device() -> Dict[str, Any]:
    import torch
    from configs.config import collect_environment_info, get_device

    device = get_device("auto")
    env = collect_environment_info(device)
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        free_b, total_b = torch.cuda.mem_get_info(0)
        props = torch.cuda.get_device_properties(0)
        env["gpu_compute_capability"] = f"{props.major}.{props.minor}"
        env["gpu_free_vram_gb"] = round(free_b / (1024.0 ** 3), 3)
        env["gpu_total_vram_gb"] = round(total_b / (1024.0 ** 3), 3)
    return env


def maybe_extract_dataset_once(dataset_dir: Path, archive_path: Optional[Path]) -> None:
    if archive_path is None:
        return
    marker_train = dataset_dir / "train"
    if marker_train.is_dir() and any(marker_train.iterdir()):
        print(f"[OK] Dataset already present at {dataset_dir}; skipping archive extraction.")
        return
    if not archive_path.is_file():
        raise FileNotFoundError(f"Dataset archive not found: '{archive_path}'")
    print(f"[INFO] Extracting dataset archive '{archive_path}' -> '{dataset_dir.parent}' (one-time copy to local SSD)...")
    dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "r") as zf:
        zf.extractall(dataset_dir.parent)
    if not marker_train.is_dir():
        raise RuntimeError(
            f"Extracted '{archive_path}', but '{marker_train}' was not found. "
            f"Ensure archive root extracts to 'dataset/{{train,val,test}}'."
        )


def verify_dataset_and_manifests(
    dataset_dir: Path,
    primary_manifest_csv: Path,
    cv_splits_csv: Path,
) -> Dict[str, Any]:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory missing: '{dataset_dir}'")
    if not primary_manifest_csv.is_file():
        raise FileNotFoundError(f"Primary manifest missing: '{primary_manifest_csv}'")
    if not cv_splits_csv.is_file():
        raise FileNotFoundError(f"CV splits CSV missing: '{cv_splits_csv}'")

    with primary_manifest_csv.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    missing = [r["relative_path"] for r in rows if not (dataset_dir / r["relative_path"]).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} primary manifest images missing under '{dataset_dir}' (first: {missing[0]})"
        )

    with cv_splits_csv.open("r", newline="", encoding="utf-8") as f:
        split_rows = sum(1 for _ in csv.DictReader(f))

    return {
        "dataset_dir": str(dataset_dir),
        "primary_manifest_rows": len(rows),
        "cv_split_rows": split_rows,
        "missing_primary_images": 0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Colab GPU & Drive Setup Verification for experiment_v2")
    parser.add_argument("--install_deps", action="store_true", help="Install missing packages cleanly without breaking CUDA torch")
    parser.add_argument("--mount_drive", action="store_true", help="Mount Google Drive at /content/drive inside Colab")
    parser.add_argument("--drive_mount_point", type=str, default="/content/drive")
    parser.add_argument("--dataset_dir", type=str, default=str(PROJECT_ROOT / "dataset"))
    parser.add_argument("--dataset_archive", type=str, default=None, help="Optional Drive zip path to extract once to local SSD")
    parser.add_argument("--runs_dir", type=str, default=None, help="Persistent checkpoint directory (e.g., on Google Drive)")
    parser.add_argument("--require_cuda", action="store_true", help="Exit non-zero if CUDA GPU is unavailable")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    in_colab = is_colab_runtime()
    print(f"[INFO] Colab runtime detected: {in_colab} | Project root: {PROJECT_ROOT}")

    if args.mount_drive:
        mount_google_drive(args.drive_mount_point)

    versions = check_and_install_dependencies(install_missing=args.install_deps)
    print(f"[OK] Verified package versions: {json.dumps(versions)}")

    env_info = inspect_cuda_and_device()
    print(f"[OK] Hardware & PyTorch environment: {json.dumps(env_info, indent=2)}")

    if args.require_cuda and not env_info.get("cuda_available"):
        print("[ERROR] --require_cuda passed, but torch.cuda.is_available() is False.")
        return 1

    dataset_dir = Path(args.dataset_dir)
    if args.dataset_archive:
        maybe_extract_dataset_once(dataset_dir, Path(args.dataset_archive))

    splits_dir = PROJECT_ROOT / "manifests" / "fold_splits"
    ds_check = verify_dataset_and_manifests(
        dataset_dir=dataset_dir,
        primary_manifest_csv=splits_dir / "primary_dataset_manifest.csv",
        cv_splits_csv=splits_dir / "cross_validation_splits.csv",
    )
    print(f"[OK] Dataset & manifest verification: {json.dumps(ds_check)}")

    from configs.config import DEFAULT_RUNS_DIR
    from training.run_primary_experiment import verify_full_60_run_grid

    runs_dir = Path(args.runs_dir) if args.runs_dir else DEFAULT_RUNS_DIR
    runs_dir.mkdir(parents=True, exist_ok=True)
    grid = verify_full_60_run_grid(
        runs_dir=str(runs_dir),
        dataset_dir=str(dataset_dir),
        primary_manifest_csv=str(splits_dir / "primary_dataset_manifest.csv"),
        cv_splits_csv=str(splits_dir / "cross_validation_splits.csv"),
        verify_checkpoint_weights=False,
    )
    print(
        f"[OK] Persistent runs_dir ready: {runs_dir} | 60-run resume status: {json.dumps(grid['counts'])}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
