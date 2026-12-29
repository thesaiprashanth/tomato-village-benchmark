# Google Colab CUDA Migration & Compatibility Report (`experiment_v2`)

**Date:** 2026-12-25  
**Scope:** Migration and compatibility preparation of `experiment_v2` for Google Colab Free NVIDIA CUDA GPUs. Zero training epochs were started, zero held-out test partitions were accessed, and existing Apple M2 Run 1 artifacts (`mobilenet_v3_large/fold_1/seed_42`) were preserved intact.

---

## Final Determination

> ## **`READY FOR COLAB GPU PREFLIGHT`**
>
> All codebase portability blockers (hardcoded macOS paths, default-on CUDA AMP behavior, Google Drive FUSE `fsync` errors, and CUDA OOM reporting) have been resolved and verified in software (`14 / 14` tests in `experiment_v2/tests/test_pipeline.py` passed; `colab_setup.py` and `run_primary_experiment.py --status` verified `completed: 1` M2 Run 1 intact and `59` remaining). **Actual NVIDIA CUDA GPU execution remains unverified on this local Apple M2 host** (`cuda_available: false`) and must be confirmed via the 1-batch `--dry_run` preflight on Colab before launching training.

---

## 1. Files Modified and Created

### Modified Core Pipeline Files
1. [experiment_v2/config.py](file://<REPO_ROOT>/experiment_v2/config.py)
   - Replaced hardcoded `PROJECT_ROOT = Path("<REPO_ROOT>")` with dynamic resolution (`Path(__file__).resolve().parent.parent`) so Colab `/content/Tomato` and local `<REPO_ROOT>` both work automatically.
   - Changed `use_amp_cuda` default from `True` to **`False`** so training defaults strictly to **FP32 across CUDA, MPS, and CPU** (preventing silent mixed-precision activation on Colab CUDA GPUs).
   - Added `CUBLAS_WORKSPACE_CONFIG=:4096:8` inside [`seed_everything`](file://<REPO_ROOT>/experiment_v2/config.py#L216-L236) for CUDA determinism alongside `cudnn.deterministic=True` and `cudnn.benchmark=False`.
   - Extended [`collect_environment_info`](file://<REPO_ROOT>/experiment_v2/config.py#L295-L315) to record `cuda_version`, `cudnn_version`, `gpu_count`, `gpu_name`, and `gpu_total_vram_gb`.
2. [experiment_v2/train.py](file://<REPO_ROOT>/experiment_v2/train.py)
   - Wrapped `os.fsync` in `try ... except OSError` inside [`_atomic_write_json`](file://<REPO_ROOT>/experiment_v2/train.py#L68-L78) and [`_atomic_write_csv`](file://<REPO_ROOT>/experiment_v2/train.py#L81-L91) so virtual Google Drive FUSE mounts on Colab do not fail with `EINVAL`.
   - Added [`_is_cuda_oom`](file://<REPO_ROOT>/experiment_v2/train.py#L94-L102) and explicit `failure_type: "cuda_oom"` logging + cache cleanup on CUDA OOM.
   - Updated [`release_torch_resources`](file://<REPO_ROOT>/experiment_v2/train.py#L105-L127) to call `gc.collect()`, `torch.cuda.synchronize()`, `torch.cuda.empty_cache()`, and `torch.cuda.ipc_collect()` when CUDA is available (plus MPS cleanup when on Apple Silicon).
   - Added explicit opt-in `--enable_cuda_amp` CLI flag (default `False`, preserving FP32 unless explicitly enabled).
3. [experiment_v2/run_primary_experiment.py](file://<REPO_ROOT>/experiment_v2/run_primary_experiment.py)
   - Added `SIGTERM` signal handling (`_install_sigterm_handler`) and clean `KeyboardInterrupt` status persistence (`interrupted: true` in `orchestrator_status.json`, withholding `experiment_complete.json`) for Colab session disconnects.
   - Enhanced `--status` to print per-model progress (`mobilenet_v3_large`, `efficientnet_b0`, `resnet18`, `densenet121`).
4. [experiment_v2/tests/test_pipeline.py](file://<REPO_ROOT>/experiment_v2/tests/test_pipeline.py)
   - Added `test_13_cuda_precedence_fp32_default_and_oom_handling` and `test_14_colab_setup_manifest_and_fuse_compatibility`.

### Created Colab Setup & Documentation Files
5. [colab_setup.py](file://<REPO_ROOT>/colab_setup.py) — Environment/dependency checker, GPU & VRAM inspector, Google Drive mounter, one-time dataset zip extractor to local SSD, 2,094-image manifest verifier, and persistent `runs_dir` resume checker.
6. [COLAB_SETUP.md](file://<REPO_ROOT>/COLAB_SETUP.md) — Step-by-step Colab Free GPU & Google Drive setup instructions.
7. [COLAB_TRAINING_GUIDE.md](file://<REPO_ROOT>/COLAB_TRAINING_GUIDE.md) — Single-run, block-wise, and resumable 60-run execution guide.
8. [COLAB_MIGRATION_REPORT.md](file://<REPO_ROOT>/COLAB_MIGRATION_REPORT.md) — This migration report.

---

## 2. Dependency Compatibility

- Checked via `requirements.txt` and `colab_setup.py`:
  - Minimum versions enforced: `torch >= 2.0.0`, `torchvision >= 0.15.0`, `numpy >= 1.23.0`, `scikit-learn >= 1.2.0`, `Pillow >= 9.0.0`, `tqdm >= 4.64.0`, `matplotlib >= 3.6.0`.
  - Locally verified on Python `3.12.6`, `torch 2.13.0`, `torchvision 0.28.0`, `numpy 2.5.2`, `scikit-learn 1.9.1`, `Pillow 12.3.0`, `tqdm 4.70.0`, `matplotlib 3.11.1`.
  - `colab_setup.py --install_deps` inspects existing modules first and only installs missing/outdated packages so Colab's preinstalled CUDA PyTorch wheel is preserved cleanly.

---

## 3. CUDA Verification Status

- **Verified locally (software logic only, no CUDA hardware present):**
  - `get_device("auto")` precedence (`CUDA -> MPS -> CPU`) verified via `unittest.mock.patch` (`test_13`).
  - FP32 default (`use_amp_cuda == False`) and opt-in `--enable_cuda_amp` flag verified (`test_13`).
  - Simulated CUDA OOM handling verified (`failure_type: "cuda_oom"` in `run_status.json`, `training_complete.json` withheld) (`test_13`).
  - CUDA synchronization (`torch.cuda.synchronize()`) verified present in `metrics.py` (`_synchronize_device`) and `train.py` (`release_torch_resources`).
  - `collect_environment_info` verified on host (`cuda_available: false`, `mps_available: true`, `selected_device: "mps"`).
- **NOT verified yet (requires Colab GPU runtime):**
  - Real `torch.cuda.is_available() == True` execution, CUDA VRAM peak footprint of all 4 CNNs at `batch_size = 16` FP32 on a Colab T4 GPU, and Colab Google Drive FUSE throughput.

---

## 4. Checkpoint Persistence Strategy

- **Split storage design:** Keep code and extracted `dataset/` on Colab's fast local SSD (`/content/Tomato/dataset`) while passing `--runs_dir /content/drive/MyDrive/<PERSISTENT_RUNS_DIR>` so every run writes directly into Google Drive:
  - Per-run unique directory: `<runs_dir>/ce/<model>/fold_<k>/seed_<seed>/`
  - Written on initialization: `config.json`, `run_status.json` (`"state": "running"`), `training.log`
  - Updated after every epoch: `training_history.csv` and `run_status.json` (atomic temp-file + `os.replace`, FUSE-safe `fsync`) and `best_model.pth` on Validation Macro F1 improvement
  - Written only after training completion and CPU `state_dict` load verification: `training_complete.json` (with `best_checkpoint_sha256` and `verification_passed: true`)

---

## 5. Resume and Interruption Handling

- Running `run_primary_experiment.py` against the persistent Google Drive `runs_dir` automatically:
  1. Audits all `60` runs via `inspect_run_state(cfg, verify_checkpoint_weights=True)`.
  2. Skips runs whose `config.json`, `training_history.csv`, `run_status.json`, `training_complete.json`, and `best_model.pth` SHA-256 + `state_dict` load all verify `"completed"`.
  3. Re-runs any `"not_started"`, `"interrupted"`, `"failed"`, or `"corrupted"` run in an isolated child subprocess (including `DenseNet121`), releasing GPU memory after every job.
  4. Handles `SIGINT` / `SIGTERM` on Colab session disconnect by withholding `experiment_complete.json` and logging `"interrupted": true` in `orchestrator_status.json`.
  5. Preserves existing M2 Run 1 (`mobilenet_v3_large/fold_1/seed_42`): locally verified `completed: 1, not_started: 59` with zero alteration.

---

## 6. Software Test Results

- **`<WORKSTATION_USER>/Space/venv/bin/python -m unittest experiment_v2/tests/test_pipeline.py -v`:** **`Ran 14 tests in 42.423s` — `OK` (`exit code 0`)**.
- **`<WORKSTATION_USER>/Space/venv/bin/python colab_setup.py`:** Exited `0`; verified `2,094` primary images (`missing_primary_images: 0`), `10,470` CV rows, package versions, and `completed: 1, not_started: 59`.
- **`<WORKSTATION_USER>/Space/venv/bin/python experiment_v2/run_primary_experiment.py --status`:** Exited `0`; confirmed `mobilenet_v3_large: 1/15 completed`, remaining `59` runs `not_started`, `all_60_completed: false`.

---

## 7. Remaining Blockers Before Full Colab Training

1. **Colab GPU Runtime Preflight Required:** Run `python colab_setup.py --install_deps --require_cuda ...` and `python experiment_v2/train.py --model densenet121 --fold 1 --seed 42 --dry_run` on an actual Colab CUDA T4 runtime before launching sequential training.
2. **Cross-Hardware Provenance Note (M2 vs. CUDA):** If M2 Run 1 (`mobilenet_v3_large/fold_1/seed_42`) is retained alongside 59 Colab CUDA runs, note the hardware difference (`mps` vs `cuda` FP32) in manuscript provenance—or optionally re-run `mobilenet_v3_large/fold_1/seed_42` on Colab CUDA (`--force_rerun`) if strict single-GPU hardware homogeneity across all 60 runs is desired.
