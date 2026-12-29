# Pre-Training Pipeline Audit (`experiment_v2`)

**Audit Date:** 2026-12-23  
**Mode:** Strictly read-only inspection of `experiment_v2/` source code, configurations, split manifests, `paper/main.tex`, and `EXPERIMENTAL_PROTOCOL_DESIGN.md`. Zero code changes, config edits, model training, or held-out test evaluations were executed during this audit.

---

## Final Determination

> ## **`READY AFTER EXPLICIT HYPERPARAMETER APPROVAL`**
>
> No critical data-leakage, seed-contamination, or metric-calculation blockers were found. The pipeline is structurally sound and safe to run **once the user explicitly confirms** the proposed hyperparameter defaults (notably `weight_decay = 0.0`, `early_stopping_patience = 10` starting at `epoch = 6`, `num_workers = 0`), the controlled imbalance ablation design (`ce` vs `effective_ce`), and the operational rule to keep `--skip_test_eval` enabled during any tuning/validation-only runs.

---

## 1. Test-Set Isolation Audit

### Execution Trace (Training Start → Checkpoint Selection → Evaluation)
1. **Data Construction ([`data.py`](file://<REPO_ROOT>/experiment_v2/data.py#L118-L240), [`data.py`](file://<REPO_ROOT>/experiment_v2/data.py#L306-L397)):**
   - `load_and_verify_outer_fold_records` loads `primary_dataset_manifest.csv` and `cross_validation_splits.csv`, verifies disk existence, rejects unknown classes and `_1.._7` variants, asserts zero `conservative_group_id` overlap across `train`, `val`, and `test`, and returns path-metadata dictionaries for all three partitions.
   - `build_fold_dataloaders` builds `loaders["train"]`, `loaders["val"]`, and `loaders["test"]` and computes training class weights strictly from `partitions["train"]`.
2. **Training & Validation Selection Loop ([`train.py`](file://<REPO_ROOT>/experiment_v2/train.py#L317-L415)):**
   - Each epoch calls `train_one_epoch(..., dataloader=loaders["train"], ...)` and `predict_loader(..., dataloader=loaders["val"], ...)`.
   - `scheduler.step()` steps `CosineAnnealingLR` per epoch with no test-metric feedback.
   - `ValidationF1EarlyStopping.step(val_f1=val_metrics["f1_macro"], ...)` checkpoints `best_model.pth` exclusively from `loaders["val"]` Macro F1.
   - **Test data never enters optimization, LR scheduling, early stopping, or checkpoint selection.**
3. **Post-Training / Independent Test Evaluation ([`train.py`](file://<REPO_ROOT>/experiment_v2/train.py#L432-L440), [`evaluate.py`](file://<REPO_ROOT>/experiment_v2/evaluate.py#L105-L246)):**
   - Once the training loop exits (line 415), `train_and_evaluate_run` calls `evaluate_checkpoint(cfg, best_ckpt_path, partition="test")` **if `evaluate_test=True`** (currently the CLI default unless `--skip_test_eval` is passed).
   - `evaluate_checkpoint` can also be executed completely standalone via `experiment_v2/evaluate.py` against any frozen `best_model.pth`.

### Functions Accessing the Test Partition
| Function | File | Purpose | Can Influence Training / Selection? |
|---|---|---|---|
| [`load_and_verify_outer_fold_records`](file://<REPO_ROOT>/experiment_v2/data.py#L118-L240) | `data.py` | Path resolution & cross-partition group-leakage check | **No** (metadata validation only) |
| [`build_fold_dataloaders`](file://<REPO_ROOT>/experiment_v2/data.py#L306-L397) | `data.py` | Wraps `partitions["test"]` in `loaders["test"]` | **No** (`class_weights` computed only from `partitions["train"]`) |
| [`train_and_evaluate_run`](file://<REPO_ROOT>/experiment_v2/train.py#L432-L440) | `train.py` | Calls `evaluate_checkpoint(..., partition="test")` after training ends (unless `--skip_test_eval`) | **No** operationally, **but Risk of human peeking** if ablations run without `--skip_test_eval` |
| [`evaluate_checkpoint`](file://<REPO_ROOT>/experiment_v2/evaluate.py#L105-L246) | `evaluate.py` | Standalone evaluation of frozen checkpoint on `test` (or `val`) | **No** (read-only inference) |

### Smoke-Test Data-Access Finding
- **Finding:** [`test_06_smoke_two_phase_train_and_eval_roundtrip`](file://<REPO_ROOT>/experiment_v2/tests/test_pipeline.py#L228-L300) ran `train_and_evaluate_run(..., evaluate_test=True, max_train_batches=2, max_eval_batches=2)` on `resnet18`, Fold 1, Seed 42 inside `tempfile.TemporaryDirectory()`.
- **Actual test images accessed:** Yes — `max_eval_batches=2` with `batch_size=8` evaluated **16 images** from Fold 1 `test` solely as a disposable software-integrity roundtrip check (printing `Acc=37.50% | BalAcc=13.64% | MacroF1=0.0902` on a 2-batch smoke model and deleting the temp directory on exit).
- **Experimental impact:** **Zero** — these throwaway smoke-test outputs were not saved permanently and were not used for any hyperparameter, architecture, or modeling decision. *(Recommendation: future software smoke tests can set `evaluate_test=False` and call `evaluate_checkpoint(..., partition="val")` to avoid touching `test` images during unit testing.)*

### Procedural Risk (Medium — Guard Before Ablations)
- Because `train.py` defaults to running test evaluation automatically (`evaluate_test=True`), running imbalance or hyperparameter ablations with default flags will print and save `test_metrics.json`. Always pass `--skip_test_eval` during any validation-only ablation selection, and only run `evaluate.py` on `test` after all hyperparameters and imbalance choices are locked.

---

## 2. Fold and Seed Independence Audit

- **Model Parity on Splits:** Verified in [`data.py`](file://<REPO_ROOT>/experiment_v2/data.py#L156-L238) and [`test_pipeline.py`](file://<REPO_ROOT>/experiment_v2/tests/test_pipeline.py#L105-L133). All four architectures read the exact same immutable `primary_dataset_manifest.csv` and `cross_validation_splits.csv` (sorted deterministically by `relative_path`).
- **Seed Isolation (`42, 123, 2026`):** `cfg.seed` controls `seed_everything` (`random`, `PYTHONHASHSEED`, `numpy`, `torch`, `torch.cuda`, `torch.mps`), classifier head initialization, `DataLoader(generator=...)` batch shuffling, and stochastic training augmentations. Verified in `test_02` that `image_id` lists for `train`, `val`, and `test` are identical across all three seeds.
- **Rotation & Leakage Guards:** Each outer fold $k \in \{1..5\}$ maps Fold $k \to \text{test}$, Fold $(k \bmod 5) + 1 \to \text{val}$, and the remaining 3 folds $\to \text{train}$. Runtime assertions fail loudly (`RuntimeError`) if any `conservative_group_id` appears in more than one partition.
- **Validation-Only Model Selection:** Confirmed at [`train.py`](file://<REPO_ROOT>/experiment_v2/train.py#L348-L384). Ties do not trigger checkpoint replacement because improvement requires `val_f1 >= self.best_score + 1e-4` (with `best_score` initialized to `None`).

### Required Aggregation Methodology Across the 5 Overlapping Folds
Although the **5 test folds are strictly disjoint** (`1,970` conservative groups / `2,094` images), any two outer folds share **2 of 3 training folds** (e.g., Fold 1 trains on `{3,4,5}` and Fold 2 trains on `{1,4,5}`), and the 3 training seeds per fold share identical data. Therefore:
1. **Average across the 3 seeds first within each fold** ($n = 5$ fold-level scores) before computing across-fold `mean ± SD`; never treat 15 `fold × seed` runs as 15 independent observations. Report inter-seed SD separately to quantify optimization variance.
2. **Do not use naive paired $t$-tests across the 5 CV folds** without accounting for training-set overlap (which inflates Type I error; Nadeau & Bengio 2003).
3. **Use pooled out-of-fold test predictions per seed** (`n = 2,094` disjoint images across all `1,970` conservative clusters), computing **cluster-bootstrap 95% confidence intervals** (resampling by `conservative_group_id`, not individual images) and **McNemar's test with Holm-Bonferroni correction** ($\alpha = 0.05$) for pairwise architecture comparisons.

---

## 3. Training Protocol Consistency Audit

### Verified Uniform Settings Across All Four Models
- **Schedule:** 5 epochs frozen backbone (`lr = 1e-3`, `CosineAnnealingLR(T_max=5, eta_min=1e-6)`), followed by 10 epochs full-model fine-tuning (`fine_tune_lr = 1e-4`, fresh `Adam` optimizer instantiated at Epoch 6, `CosineAnnealingLR(T_max=10, eta_min=1e-7)`), maximum 15 epochs.
- **Resolution & Batch Size:** `224 × 224` input (`Resize(256) -> CenterCrop(224)` for val/test), `batch_size = 16`.
- **Training-Only Augmentation:** Applied exclusively to `datasets_map["train"]`; `val` and `test` always receive deterministic transforms (`test_03` verified exact tensor equality on repeated validation reads).

### Architecture-Specific Differences & Fairness Observations
1. **Phase-1 Classifier Head & Trainable Parameter Asymmetry ([`models.py`](file://<REPO_ROOT>/experiment_v2/models.py#L98-L118), [`models.py`](file://<REPO_ROOT>/experiment_v2/models.py#L222-L228)):**
   - `EfficientNet-B0` (`8,967` params), `ResNet18` (`3,591` params), and `DenseNet121` (`7,175` params) have a single `Dropout(0.3) -> Linear(in_features, 7)` classifier head trained in Phase 1.
   - `MobileNetV3-Large` retains torchvision's `classifier[0..2]` (`Linear(960->1280) + Hardswish + Dropout(0.2)`) and appends `Dropout(0.3) + Linear(1280, 7)` at `classifier[3]`. Because `freeze_backbone` unfreezes all of `model.classifier.parameters()`, MobileNetV3-Large trains **1,239,047 parameters in Phase 1** (**138×–345× more** than the other three models) and passes features through **two sequential Dropout layers (`0.2` then `0.3`)** during training. This matches the original `models.py` verbatim and preserves MobileNetV3's canonical projection layer, **but must be explicitly noted in the manuscript** so Phase-1 convergence differences are not misattributed. *(Alternative if stricter Phase-1 parity is desired: freeze `classifier[0]` in Phase 1 and unfreeze only `classifier[3]`, though keeping parity with original `models.py` is defensible if documented.)*
2. **Pretrained Weight Recipe Versions ([`models.py`](file://<REPO_ROOT>/experiment_v2/models.py#L31-L58)):**
   - `MobileNetV3-Large` uses torchvision's `IMAGENET1K_V2` recipe weights, whereas `EfficientNet-B0`, `ResNet18`, and `DenseNet121` use `IMAGENET1K_V1` weights (resolved identically by `*_Weights.DEFAULT` in `torchvision 0.28.0` and original `models.py`). Valid comparison of standard torchvision default checkpoints, provided exact weight identifiers (`V2` vs `V1`) are cited in the paper.
3. **Frozen-Phase BatchNorm Running Statistics ([`train.py`](file://<REPO_ROOT>/experiment_v2/train.py#L154)):**
   - During Phase 1 (`Epochs 1–5`), `model.train()` leaves frozen backbone `BatchNorm2d` layers updating running mean/variance toward the white-backdrop Tomato-Village distribution while affine weights stay frozen. Applies uniformly across all 4 models.

---

## 4. Unresolved Hyperparameters Audit

| Parameter | Current Default (`config.py`) | Classification | Provenance & Notes |
|---|---|---|---|
| `epochs`, `frozen_epochs`, `batch_size` | `15`, `5`, `16` | **1 & 2** (Original + Protocol) | Matches `outputs/config_*.json`, `paper/main.tex` L125–132, and `EXPERIMENTAL_PROTOCOL_DESIGN.md` §5.2 |
| `optimizer`, `lr`, `fine_tune_lr`, `scheduler`, `eta_min` | `"adam"`, `1e-3`, `1e-4`, `"cosine"`, `1e-6` / `1e-7` | **1 & 2** (Original + Protocol) | Exact match with original `train.py` and Protocol §5.2 |
| Training augmentations & val/test preprocessing | `RRC(0.8–1.0)`, `HFlip(0.5)`, `Rot(15)`, `Jitter(0.2)`, `Erase(0.2)` / `Resize(256)->Crop(224)` | **1 & 2** (Original + Protocol) | Exact match with original `dataset.py`, `paper/main.tex` L97–107, and Protocol §5.3 |
| `dropout_p` | `0.3` | **1 & 2** (Original + Protocol) | Hardcoded in original `models.py` and specified in `paper/main.tex` L110 & Protocol §5.2 |
| `use_amp_cuda` | `True` (active **only** on CUDA; FP32 on MPS/CPU) | **1** (Supported by original experiment) | Exact match with original `train.py` L191 |
| `weight_decay` | `0.0` | **1 (code implicit) / 3 (Needs Approval)** | Original `train.py` passed no `weight_decay` (`0.0` PyTorch Adam default); manuscript & protocol omit it. Confirm keeping `0.0` vs regularization such as `1e-4` (with `adam` or `adamw`). |
| `early_stopping_patience` | `10` | **2 (Supported by Protocol, changed from original `5`)** | Original manuscript/code used `5` (causing DenseNet121 early truncation at epoch 9). Protocol §5.2 recommends disabling early stop or `patience = 10` in Phase 2. Confirm `10`. |
| `early_stopping_start_epoch` | `6` | **3 (New Proposed Default — Needs Approval)** | Not in original `train.py` (counted from epoch 1). Starting patience counting at Epoch 6 (`frozen_epochs + 1`) with `patience = 10` over `epochs = 15` guarantees **zero runs terminate early** across epochs 1–15, matching Protocol §5.2's *"Train every architecture for 15 epochs"*. Confirm `6` (and `10`). |
| `effective_beta` | `0.999` | **2 (Supported by Protocol)** | Explicitly cited in `EXPERIMENTAL_PROTOCOL_DESIGN.md` §5.5 for the optional `effective_ce` ablation; unused in baseline `ce`. |
| `num_workers` | `0` | **1 (Original CLI default) / 3 (Confirm)** | Matches original `train.py` L329 for Apple MPS determinism; unmentioned in manuscript. Setting `0` guarantees single-process determinism at minor data-loading overhead. |

---

## 5. Imbalance Handling Audit

- **Baseline Default Confirmed:** `imbalance_strategy = "ce"` (ordinary unweighted `CrossEntropyLoss()`) is the default in both [`ExperimentConfig`](file://<REPO_ROOT>/experiment_v2/config.py#L130) and [`train.py`](file://<REPO_ROOT>/experiment_v2/train.py#L456).
- **Controlled Ablation Isolation:** `weighted_ce`, `effective_ce`, and `weighted_sampler` write to separate subdirectories (`experiment_v2/runs/<imbalance_strategy>/...`) while loading the identical `experiment_v2/splits/` partitions.
- **Training-Only Weight Computation:** [`compute_train_class_weights`](file://<REPO_ROOT>/experiment_v2/data.py#L271-L297) and [`WeightedRandomSampler`](file://<REPO_ROOT>/experiment_v2/data.py#L338-L350) compute class frequencies exclusively from `partitions["train"]` / `datasets_map["train"].targets`. Validation and test distributions are never read.

### Recommended Minimal Imbalance Experiment
Do **not** run all four strategies across `4 models × 5 folds × 3 seeds` (`240` runs — computationally wasteful and redundant between `weighted_ce` and `weighted_sampler`). Instead, run a **2-condition comparison (120 runs total, or 60 primary + targeted ablation)**:
1. **Primary Benchmark (`60` runs):** `imbalance_strategy = "ce"` across `4 models × 5 folds × 3 seeds`.
2. **Controlled Ablation (`ce` vs `effective_ce`, `beta = 0.999`):** Under the `22.0 : 1` conservative cluster imbalance (`969` `Leaf Miner` vs `44` `Nitrogen Deficiency`), raw inverse-frequency `weighted_ce` amplifies `Nitrogen Deficiency` gradients by `~22.7×`, often hurting precision, whereas Effective-Number weighting ($\beta = 0.999$, explicitly motivated in `EXPERIMENTAL_PROTOCOL_DESIGN.md` §5.5) provides damped reweighting (`~1.0 : 14.3` or smoother depending on fold `n`). Run `effective_ce` across all 4 models × 5 folds × 3 seeds (60 runs) — or first on all 5 folds × Seed 42 if Apple M2 Air compute time is constrained — and compare strictly via **Validation Macro F1 / out-of-fold minority recall (`Nitrogen Deficiency`, `Early_blight`)**, never selecting hyperparameters on test scores. Skip `weighted_sampler` and `weighted_ce` in the primary paper unless `effective_ce` reveals anomalous behavior.

---

## 6. Evaluation and Statistical Outputs Audit

### Verified Computations ([`metrics.py`](file://<REPO_ROOT>/experiment_v2/metrics.py), [`evaluate.py`](file://<REPO_ROOT>/experiment_v2/evaluate.py))
- **Metrics:** Correctly computes Accuracy, Balanced Accuracy (`balanced_accuracy_score`), Macro Precision, Macro Recall, Macro F1, Weighted F1, per-class Precision/Recall/F1/Support (fixed `labels=list(range(7)), zero_division=0`), and `7 × 7` Confusion Matrix.
- **ROC-AUC Handling:** Computes `roc_auc_score(..., multi_class="ovr", average="macro")` **only when** all 7 classes are present in `y_true` (`len(unique_present) == 7`), probabilities match shape `(N, 7)`, and all values are finite; otherwise returns `None` with an explicit diagnostic `roc_auc_note` (verified cleanly when `max_eval_batches=2` returned `ROC-AUC=None` in smoke test).
- **Per-Image Prediction Provenance:** `test_predictions.csv` preserves `image_id`, `image_path` (`relative_path`), `conservative_group_id`, `true_class`, `predicted_class`, `correct`, `confidence`, `true_class_prob`, `model`, `fold`, `seed`, `imbalance_strategy`, and all 7 class softmax probabilities (`prob__*`). Aligns strictly with `eval_loader` (`shuffle=False`).

### Statistical Caveats & Misleading Metrics to Avoid
1. **Small Per-Fold Minority Support (`Nitrogen Deficiency` & `Early_blight`):** Each outer test fold contains only **9** `Nitrogen Deficiency` images (`8–9` groups) and **12–13** `Early_blight` images (`11–12` groups). A single image change alters per-fold class recall by **8.3%–11.1%**, and per-fold OvR ROC-AUC for `Nitrogen Deficiency` takes coarse `1/9` steps. Always pool out-of-fold predictions (`n = 45` and `n = 62`, total `n = 2,094`) before interpreting per-class F1, confusion matrices, or OvR ROC curves.
2. **Weighted F1 Masking Imbalance:** Because `Leaf Miner` (`1,024` images) represents **48.9%** of the 7-class benchmark, `f1_weighted` rewards majority performance and will obscure collapse on `Nitrogen Deficiency` (`2.1%`). Report **Macro F1** and **Balanced Accuracy** as primary benchmarks, with Accuracy and Weighted F1 strictly secondary.
3. **Cluster Correlation & Overlapping Training Sets:** Do not report image-level normal-approximation CIs across `2,094` images (`124` images share burst clusters) or naive CV $t$-tests; use **cluster bootstrap over `conservative_group_id`** (`B = 2,000`) and **pooled McNemar's test with Holm-Bonferroni correction**.

---

## 7. Action Checklist Before Starting Full Training

1. **Approve Hyperparameters:** Confirm `weight_decay = 0.0`, `early_stopping_patience = 10` with `early_stopping_start_epoch = 6`, `dropout_p = 0.3`, `num_workers = 0`, and whether to keep `MobileNetV3-Large`'s Phase-1 `classifier` behavior as implemented.
2. **Confirm Ablation Scope:** Approve running `ce` (60 runs) + `effective_ce` (`beta=0.999`, 60 runs, or Seed 42 pilot first).
3. **Enforce Operational Discipline:** Always run `train.py` with `--skip_test_eval` if conducting any preliminary check/tuning, and only run held-out `evaluate.py --partition test --benchmark_latency` once training configurations are finalized.
