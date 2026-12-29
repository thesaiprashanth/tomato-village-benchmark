# Google Colab Free (NVIDIA CUDA GPU) Setup Guide

Step-by-step setup for running the locked seven-class `experiment_v2` pipeline on a Google Colab Free NVIDIA CUDA GPU runtime (e.g., Tesla T4, 15–16 GB VRAM) with persistent Google Drive checkpointing.

---

## 1. Prepare Repository & Dataset Archive in Google Drive

Before opening Colab, place your project code and dataset archive in Google Drive (no credentials or API tokens required):

1. Compress **only** the `dataset/` folder (`train/`, `val/`, `test/`) once into `tomato_dataset.zip` and upload it to Google Drive (e.g., `MyDrive/Tomato_Project/tomato_dataset.zip`).
2. Host or upload the `Tomato/` repository (including `experiment_v2/`, `colab_setup.py`, `requirements.txt`, and optionally your existing M2 Run 1 directory inside `experiment_v2/runs/ce/mobilenet_v3_large/fold_1/seed_42/` if migrating it to Drive).

---

## 2. Select GPU Runtime in Google Colab

In Colab: **Runtime -> Change runtime type -> Hardware accelerator: `T4 GPU` (or available NVIDIA CUDA GPU)**.

Verify GPU assignment in Cell 1:
```python
!nvidia-smi
```

---

## 3. Mount Google Drive & Clone / Copy Repository to Local Colab SSD

Keep source code and `dataset/` on Colab's fast local SSD (`/content/`), while saving **all `runs/` checkpoints, histories, logs, and status markers directly to Google Drive** (`/content/drive/MyDrive/...`). Reading thousands of JPEGs over Google Drive FUSE is slow and causes I/O bottlenecks; writing checkpoints to Drive ensures zero data loss if Colab disconnects.

```python
from google.colab import drive
drive.mount("/content/drive")
```

Copy or clone the repository onto local `/content/Tomato` (replace `<YOUR_DRIVE_PROJECT_DIR>` or Git repository URL):
```bash
# Option A: From Google Drive folder
cp -r "/content/drive/MyDrive/<YOUR_DRIVE_PROJECT_DIR>" /content/Tomato

# Option B: From your Git repository (then extract dataset.zip once from Drive)
# git clone <YOUR_REPO_URL> /content/Tomato
```

*(Optional, if continuing from Apple M2 Run 1)*: Copy your existing `runs/ce/mobilenet_v3_large/fold_1/seed_42/` folder into `/content/drive/MyDrive/<PERSISTENT_RUNS_DIR>/ce/mobilenet_v3_large/fold_1/seed_42/` so `run_primary_experiment.py` automatically verifies its SHA-256 and skips Run 1 (`completed: 1`).

---

## 4. Run `colab_setup.py` (Dependencies, CUDA Check, One-Time Dataset Extraction & Manifest Verification)

Run from `/content/Tomato`:
```bash
cd /content/Tomato && python colab_setup.py \
  --install_deps \
  --require_cuda \
  --dataset_dir /content/Tomato/dataset \
  --dataset_archive "/content/drive/MyDrive/<YOUR_DRIVE_PROJECT_DIR>/tomato_dataset.zip" \
  --runs_dir "/content/drive/MyDrive/<PERSISTENT_RUNS_DIR>"
```

What `colab_setup.py` verifies automatically:
1. Checks `torch >= 2.0.0`, `torchvision >= 0.15.0`, `numpy`, `scikit-learn`, `Pillow`, `tqdm`, and `matplotlib` — installing only missing packages without overwriting Colab's preinstalled CUDA-enabled PyTorch wheel.
2. Prints PyTorch version, torchvision version, CUDA/cuDNN versions, GPU model name, compute capability, and total/free VRAM (`--require_cuda` aborts if no GPU runtime is attached).
3. Extracts `tomato_dataset.zip` **once** to `/content/Tomato/dataset` (automatically skipped if `dataset/train/` already exists on local SSD).
4. Verifies all `2,094` primary images referenced in `experiment_v2/splits/primary_dataset_manifest.csv` and all `10,470` CV rows exist cleanly, without touching held-out test evaluations.
5. Creates your persistent Google Drive `runs_dir` and prints the current `60`-run resume counts.

---

## 5. Run Software & Single-Batch CUDA Preflight Checks (Before Training)

```bash
cd /content/Tomato
python -m unittest experiment_v2/tests/test_pipeline.py -v
python experiment_v2/train.py \
  --model densenet121 --fold 1 --seed 42 \
  --dataset_dir /content/Tomato/dataset \
  --runs_dir "/content/drive/MyDrive/<PERSISTENT_RUNS_DIR>" \
  --dry_run
```

Confirm `--dry_run` outputs `"device": "cuda"` cleanly before launching real training runs.
