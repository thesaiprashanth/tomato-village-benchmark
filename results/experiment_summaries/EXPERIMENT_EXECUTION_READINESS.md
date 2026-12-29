# Experiment V2 Execution Readiness Report (60-Run Primary `ce` Benchmark)

**Prepared:** 2026-12-25  
**Target Hardware:** Apple M2 MacBook Air (8 GB unified memory, Apple Silicon MPS, FP32)  
**Scope:** Preparation & software verification of the 60-run primary `ce` orchestrator and worker pipeline. Zero full epochs were trained and zero held-out `test` partitions were accessed.

---

## Final Determination

> ## **`READY`**
>
> All 10 pipeline orchestration, isolation, resume, checkpoint verification, and hyperparameter-lock checks passed (`12 / 12` automated software tests in `experiment_v2/tests/test_pipeline.py` passed; `run_primary_experiment.py --status` and `--plan_only` verified `60 / 60` unique runs ready with zero partial runs). Primary training remains unstarted pending your explicit launch command, subject to the 8 GB RAM operational precautions in Section 3.

---

## 1. Ten-Point Verification Results

| # | Verification Requirement | Implementation Evidence | Software Test Result |
|---:|---|---|---|
| 1 | **All 60 run combinations uniquely identified by `(model, fold, seed)`** | [`build_locked_primary_configs`](file://<REPO_ROOT>/experiment_v2/run_primary_experiment.py#L44-L82) constructs `4 models × 5 folds × 3 seeds` and asserts unique `(model_name, outer_fold, seed, imbalance_strategy)` keys. | **PASS** (`test_09`, `--plan_only`: `target_run_count=60`) |
| 2 | **Separate non-overwriting output directories per run** | [`ExperimentConfig.run_dir()`](file://<REPO_ROOT>/experiment_v2/config.py#L186-L193) maps each run to `runs/ce/<model>/fold_<k>/seed_<seed>/`; [`train_and_evaluate_run`](file://<REPO_ROOT>/experiment_v2/train.py#L462-L478) raises `FileExistsError` rather than silently overwriting a verified completed run unless `--skip_completed` or `--force_rerun` is passed. | **PASS** (`test_09`: `60` unique dirs; `test_10`: `FileExistsError` verified) |
| 3 | **Completed runs safely skipped on resume** | [`inspect_run_state`](file://<REPO_ROOT>/experiment_v2/train.py#L143-L234) verifies `run_status.json`, `training_complete.json`, `config.json` parameter parity, `training_history.csv` row count, `best_model.pth` SHA-256, and loadable `state_dict` weights before returning `"completed"`. [`execute_sequential_plan`](file://<REPO_ROOT>/experiment_v2/run_primary_experiment.py#L194-L280) skips `"completed"` runs without altering artifacts. | **PASS** (`test_10`, `test_11`: `skipped=2` upon resume) |
| 4 | **Interrupted / failed runs clearly distinguishable & never mistaken for completed** | `train_and_evaluate_run` removes any stale `training_complete.json` before Epoch 1 and maintains atomic `run_status.json` (`"running"` -> `"completed"` / `"interrupted"` / `"failed"`). Partial files without valid matching `training_complete.json` + `"state": "completed"` classify strictly as `"interrupted"`, `"failed"`, or `"corrupted"` and are automatically re-run on resume. | **PASS** (`test_10`, `test_11`: interrupted/failed detected & re-executed) |
| 5 | **Checkpoints, configs, and logs saved reliably** | Atomic write helpers [`_atomic_write_json`](file://<REPO_ROOT>/experiment_v2/train.py#L62-L69) and [`_atomic_write_csv`](file://<REPO_ROOT>/experiment_v2/train.py#L72-L81) write via temp-file + `fsync` + `os.replace`; `training_history.csv` and `run_status.json` persist after each epoch and log handlers flush per epoch. | **PASS** (`test_08`, `test_10`, `test_11`, `test_12`) |
| 6 | **Failed runs cannot silently mark the experiment complete** | `execute_sequential_plan` removes stale `experiment_complete.json` at startup, halts on non-zero subprocess exit or incomplete `post_state` (unless `--continue_on_error`), returns exit code `1`, and writes `experiment_complete.json` **only** when `len(failed_runs) == 0` AND all `60 / 60` runs verify `"completed"`. | **PASS** (`test_11`: refused `experiment_complete.json` after failure and on `3/60` subset) |
| 7 | **Completion marker written only after successful training & checkpoint verification** | [`verify_saved_checkpoint`](file://<REPO_ROOT>/experiment_v2/train.py#L95-L140) reloads `best_model.pth` on CPU, checks metadata matches `(model, fold, seed, imbalance, num_classes=7)`, loads `state_dict(..., strict=True)`, and computes SHA-256 **before** atomically writing `training_complete.json` (`verification_passed=True`). | **PASS** (`test_10`, `test_11`, `test_12`) |
| 8 | **Test evaluation remains disabled during training** | `train.py` enforces `--skip_test_eval` default `True` and `evaluate_test=False`; `run_primary_experiment.py` passes `--skip_test_eval` explicitly; `evaluate.py` blocks held-out test evaluation until `training_complete.json` checksum verification passes. | **PASS** (`test_08`, `test_12`: zero `test_*` artifacts created) |
| 9 | **Sequential isolated-subprocess orchestrator with resume & memory cleanup** | [`run_primary_experiment.py`](file://<REPO_ROOT>/experiment_v2/run_primary_experiment.py) holds an exclusive kernel lock (`.orchestrator.lock`) alongside worker `.active_worker.lock` (`fcntl.flock`), runs each `(model, fold, seed)` sequentially in its own child subprocess (including `DenseNet121`), releases tensors/dataloaders and calls `gc.collect()` + `torch.mps.empty_cache()` in both worker `finally` blocks and after every subprocess. | **PASS** (`test_10`, `test_11`, `test_12`: isolated `densenet121` subprocess exited `0`) |
| 10 | **No hyperparameters or locked configuration values modified** | `ExperimentConfig` defaults remain unchanged: `epochs=15`, `frozen_epochs=5`, `batch_size=16`, `Adam(lr=1e-3, fine_tune_lr=1e-4, weight_decay=0.0)`, `CosineAnnealingLR(eta_min=1e-6/1e-7)`, `dropout_p=0.3`, `early_stopping_patience=10`, `early_stopping_start_epoch=6`, `num_workers=0`, `freeze_backbone_bn_in_phase1=True`, `imbalance_strategy="ce"`, `FP32` on `MPS`. | **PASS** (`test_01`, `test_09`, `--plan_only`) |

---

## 2. Software Verification Runs Observed

1. **`<WORKSTATION_USER>/Space/venv/bin/python -m unittest experiment_v2/tests/test_pipeline.py -v`:**
   - **Result:** `Ran 12 tests in 112.284s` — **`OK`** (`exit code 0`).
   - Covered locked config defaults, pretrained weight IDs & 7-class heads (`test_02`), Phase-1 BatchNorm `eval()` lock & Phase-2 restoration across all 4 CNNs (`test_03`), 5-fold split & seed invariance (`test_04`), transform determinism vs training-only augmentation (`test_05`), loud failure guards (`test_06`), imbalance strategy guards (`test_07`), test-isolation & frozen SHA-256 guard (`test_08`), 60-run grid parity (`test_09`), overwrite/skip/interrupted/failed/flock checks (`test_10`), orchestrator failure refusal & resume (`test_11`), and real `densenet121` isolated subprocess execution (`test_12`).
2. **`<WORKSTATION_USER>/Space/venv/bin/python experiment_v2/run_primary_experiment.py --status` and `--plan_only`:**
   - **Result:** `exit code 0`; `completed=0, not_started=60, interrupted=0, failed=0, corrupted=0`; `target_run_count=60, unique_run_dirs=60`.

---

## 3. Identified Execution Risks & Mitigations (Apple M2 Air, 8 GB RAM)

1. **Unified Memory Saturation on `DenseNet121` (`batch_size = 16`):**
   - *Risk:* As measured in [HARDWARE_FEASIBILITY_REPORT.md](file://<REPO_ROOT>/HARDWARE_FEASIBILITY_REPORT.md), `DenseNet121` Phase 2 allocates `~3.21 GiB` of MPS driver memory at `batch_size = 16`. Under heavy concurrent desktop apps (Chrome/IDE), macOS swap approached saturation (`7.68 / 8.19 GiB`).
   - *Mitigation built-in + operational:* Running every job in an isolated child subprocess ensures Metal/MPS driver buffers start clean (`< 1 MiB`) and terminate cleanly after each 23-minute run. **Before launching**, quit Chrome, Antigravity/VS Code renderers, and idle background servers (`Uzhavu`) to free `2.5–3.5 GiB` of unified RAM.
2. **Fanless Thermal Throttling & Long Wall-Clock Window (~16–19 Hours):**
   - *Risk:* Sequential execution of all 60 runs on a fanless M2 Air spans `~14–19` hours and can trigger macOS thermal throttling or sleep interruptions.
   - *Mitigation built-in + operational:* Run plugged into AC power on a hard, ventilated surface using `caffeinate -i`. Because `run_primary_experiment.py` supports `--models` / `--folds` filtering and automatic skip/resume, the 60 runs can safely be launched in architecture chunks (or stopped with `Ctrl-C` and resumed cleanly later).
3. **Resuming After Hard Process Kill (`SIGKILL` / Power Loss):**
   - *Behavior verified:* Any partially written run lacks `training_complete.json` and leaves `run_status.json` as `"running"`, so the next orchestrator invocation classifies it as `"interrupted"` and automatically restarts that run from Epoch 1 cleanly.
4. **Disk Space Check:**
   - Checkpoints across 60 runs require `~15–43 MB × 60 ≈ 1.5–2.0 GB` (plus `best_model.pth` + logs/history), well within normal free disk space, though ensuring `>= 5 GB` free SSD space is recommended (both for checkpoints and macOS dynamic swap headroom).

---

## 4. Launch Commands (Do Not Run Until Approved)

```bash
# Check current status of all 60 runs
<WORKSTATION_USER>/Space/venv/bin/python experiment_v2/run_primary_experiment.py --status

# Launch full 60-run primary CE experiment sequentially (with sleep prevention)
caffeinate -i <WORKSTATION_USER>/Space/venv/bin/python experiment_v2/run_primary_experiment.py

# Or launch architecture-by-architecture sequentially (resumable at any point)
caffeinate -i <WORKSTATION_USER>/Space/venv/bin/python experiment_v2/run_primary_experiment.py --models resnet18 mobilenet_v3_large
caffeinate -i <WORKSTATION_USER>/Space/venv/bin/python experiment_v2/run_primary_experiment.py --models efficientnet_b0
caffeinate -i <WORKSTATION_USER>/Space/venv/bin/python experiment_v2/run_primary_experiment.py --models densenet121
```
