# Google Colab Free Training & Resume Guide (`experiment_v2`)

Operational playbook for executing the **60-run locked primary `ce` benchmark** on Google Colab Free CUDA GPUs while staying compliant with [LOCKED_EXPERIMENT_CONFIG.md](file://<REPO_ROOT>/experiment_v2/LOCKED_EXPERIMENT_CONFIG.md).

---

## 1. Preserved Locked Protocol (Do Not Alter)

- **Models:** `mobilenet_v3_large`, `efficientnet_b0`, `resnet18`, `densenet121` (`7` classes)
- **Splits:** Fixed 5-fold `StratifiedGroupKFold` (`experiment_v2/splits/`), identical across all seeds `[42, 123, 2026]`
- **Schedule:** `15` epochs (`5` frozen Phase 1 at `lr=1e-3`, `10` fine-tune Phase 2 at `fine_tune_lr=1e-4`), `batch_size=16`, `224×224`, `Adam(weight_decay=0.0)`, `CosineAnnealingLR`
- **Precision:** **FP32 by default** (`use_amp_cuda = False`). Do **not** pass `--enable_cuda_amp` in the primary benchmark so numerical behavior matches the locked protocol and Apple M2 Run 1.
- **Test Isolation:** Held-out `test` evaluation stays completely disabled (`--skip_test_eval`) throughout training.

---

## 2. Check Current Progress Before Every Session

Always inspect your persistent Google Drive `runs_dir` first:
```bash
cd /content/Tomato
python experiment_v2/run_primary_experiment.py \
  --status \
  --dataset_dir /content/Tomato/dataset \
  --runs_dir "/content/drive/MyDrive/<PERSISTENT_RUNS_DIR>"
```
You will see exact counts (`completed`, `not_started`, `interrupted`, `failed`, `corrupted`) and per-model progress (`x / 15`).

---

## 3. Recommended Colab Free Execution Strategy

Colab Free sessions enforce idle disconnects (~90 min if browser tab sleeps) and maximum session lifetimes (typically ~4–12 hours depending on quota). Rather than expecting all 60 runs in one unbroken session, execute sequentially in architecture or fold blocks — `run_primary_experiment.py` automatically skips verified completed runs and cleanly restarts any run interrupted mid-epoch.

### Option A: Run a Single Specific `(model, fold, seed)`
```bash
cd /content/Tomato
python experiment_v2/run_primary_experiment.py \
  --models mobilenet_v3_large \
  --folds 1 \
  --seeds 123 \
  --device cuda \
  --dataset_dir /content/Tomato/dataset \
  --runs_dir "/content/drive/MyDrive/<PERSISTENT_RUNS_DIR>"
```

### Option B: Run One Architecture Block at a Time (15 Runs per Block)
```bash
cd /content/Tomato
python experiment_v2/run_primary_experiment.py \
  --models mobilenet_v3_large \
  --device cuda \
  --dataset_dir /content/Tomato/dataset \
  --runs_dir "/content/drive/MyDrive/<PERSISTENT_RUNS_DIR>"
```
Then run `--models resnet18`, `--models efficientnet_b0`, and `--models densenet121` sequentially in subsequent commands or sessions.

### Option C: Full Sequential Resume of All Remaining Runs
```bash
cd /content/Tomato
python experiment_v2/run_primary_experiment.py \
  --device cuda \
  --dataset_dir /content/Tomato/dataset \
  --runs_dir "/content/drive/MyDrive/<PERSISTENT_RUNS_DIR>"
```

---

## 4. What Happens on Colab Disconnect, Interruption, or CUDA OOM

1. **Drive Persistence After Every Epoch:** `config.json`, `training_history.csv`, `run_status.json`, `training.log`, and `best_model.pth` (whenever Validation Macro F1 improves) are written directly to `--runs_dir` on Google Drive.
2. **Interrupted Run Protection:** While training is active, `run_status.json` holds `"state": "running"` and `training_complete.json` does **not** exist. If Colab kills the VM mid-epoch, the interrupted run is flagged `"interrupted"` and automatically restarted from Epoch 1 on the next orchestrator launch.
3. **Completed Run Verification & Skip:** Once a run finishes cleanly, `train.py` releases GPU memory, verifies `best_model.pth` loads cleanly on CPU with matching metadata, and writes `training_complete.json` with its SHA-256 checksum. Future sessions skip it only if every verification check passes.
4. **CUDA OOM Safeguard:** If CUDA runs out of memory, `train.py` logs `failure_type: "cuda_oom"` in `run_status.json`, runs `torch.cuda.empty_cache()`, withholds `training_complete.json`, and aborts cleanly so no partial experiment can be marked complete.
5. **Strict 60/60 Completion Gate:** `experiment_complete.json` is written **only** when zero runs fail and all `60 / 60` `(model, fold, seed)` runs pass full verification.

---

## 5. Validation & Held-Out Test Evaluation (Only After All 60 Runs Complete)

- During training, you may run validation-only inspection at any time:
  ```bash
  python experiment_v2/evaluate.py --model efficientnet_b0 --fold 1 --seed 42 --partition val --dataset_dir /content/Tomato/dataset --runs_dir "/content/drive/MyDrive/<PERSISTENT_RUNS_DIR>"
  ```
- **Only after `experiment_complete.json` exists (`all_60_completed: true`)**, run held-out test evaluation explicitly per `(model, fold, seed)`:
  ```bash
  python experiment_v2/evaluate.py --model efficientnet_b0 --fold 1 --seed 42 --partition test --benchmark_latency --dataset_dir /content/Tomato/dataset --runs_dir "/content/drive/MyDrive/<PERSISTENT_RUNS_DIR>"
  ```
