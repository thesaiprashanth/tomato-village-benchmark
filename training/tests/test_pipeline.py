"""
Automated verification & software-only test suite for Experiment V2.

Verifies:
  1. All 4 pretrained CNNs & 7-class classifier heads (including MobileNetV3-Large projection head).
  2. BatchNorm behavior in Phase 1 (eval mode, unchanged running_mean/var/num_batches_tracked)
     and Phase 2 (train mode, updated running stats, full optimizer coverage) across all 4 models.
  3. All 5 CV folds and seed invariance across [42, 123, 2026].
  4. Deterministic val/test preprocessing vs stochastic training-only augmentation.
  5. Loud dataset failure guards (missing file, unknown class, _1 suffix, group leakage).
  6. Locked imbalance config ('ce' primary default, 'effective_ce' beta=0.999 ablation, others rejected).
  7. Strict test-set isolation: train.py skips test evaluation by default, writes frozen
     training_complete.json with SHA-256, evaluate.py rejects unfrozen checkpoints, and val
     evaluation + logging + checkpoint saving work cleanly without touching held-out test sets.
"""

from __future__ import annotations

import csv
import fcntl
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    CV_SPLITS_CSV,
    DATASET_DIR,
    ExperimentConfig,
    PLANNED_TRAINING_SEEDS,
    PRIMARY_IMBALANCE_STRATEGY,
    PRIMARY_MANIFEST_CSV,
    SUPPORTED_IMBALANCE_STRATEGIES,
    get_device,
    seed_everything,
)
from training.data import (
    PRIMARY_CLASSES,
    TomatoManifestDataset,
    build_fold_dataloaders,
    build_transforms,
    compute_train_class_weights,
    load_and_verify_outer_fold_records,
)
from evaluation.evaluate import evaluate_checkpoint
from evaluation.metrics import compute_classification_metrics, measure_synchronized_latency
from training.models import (
    MODEL_SPECS,
    SUPPORTED_MODELS,
    build_model,
    count_parameters,
    get_classifier_module,
    set_backbone_batchnorm_mode,
    unfreeze_backbone,
    verify_phase_state,
)
from training.run_primary_experiment import (
    build_locked_primary_configs,
    execute_sequential_plan,
)
from training.train import (
    _atomic_write_json,
    inspect_run_state,
    parse_args as parse_train_args,
    train_and_evaluate_run,
)




def _require_dataset(test_case: unittest.TestCase) -> None:
    if not DATASET_DIR.is_dir():
        test_case.skipTest(
            f"Raw Tomato-Village images not present at {DATASET_DIR}; "
            "see docs/data_availability.md for download instructions."
        )


class TestExperimentV2Pipeline(unittest.TestCase):
    def test_01_locked_config_and_imbalance_defaults(self) -> None:
        cfg = ExperimentConfig()
        cfg.validate()
        self.assertEqual(cfg.num_classes, 7)
        self.assertEqual(cfg.epochs, 15)
        self.assertEqual(cfg.frozen_epochs, 5)
        self.assertEqual(cfg.batch_size, 16)
        self.assertEqual(cfg.optimizer, "adam")
        self.assertEqual(cfg.lr, 1e-3)
        self.assertEqual(cfg.fine_tune_lr, 1e-4)
        self.assertEqual(cfg.weight_decay, 0.0)
        self.assertEqual(cfg.scheduler, "cosine")
        self.assertEqual(cfg.dropout_p, 0.3)
        self.assertEqual(cfg.early_stopping_patience, 10)
        self.assertEqual(cfg.early_stopping_start_epoch, 6)
        self.assertEqual(cfg.num_workers, 0)
        self.assertTrue(cfg.freeze_backbone_bn_in_phase1)
        self.assertEqual(cfg.imbalance_strategy, "ce")
        self.assertEqual(PRIMARY_IMBALANCE_STRATEGY, "ce")
        self.assertEqual(SUPPORTED_IMBALANCE_STRATEGIES, ["ce", "effective_ce"])
        self.assertEqual(cfg.effective_beta, 0.999)
        self.assertEqual(PLANNED_TRAINING_SEEDS, [42, 123, 2026])

        # Verify retired strategies raise ValueError
        for retired in ("weighted_ce", "weighted_sampler"):
            bad = ExperimentConfig(imbalance_strategy=retired)
            with self.assertRaises(ValueError):
                bad.validate()

    def test_02_all_four_pretrained_models_and_heads(self) -> None:
        print("\n[Test 2] Verifying all 4 pretrained architectures & 7-class heads:")
        for m_name in SUPPORTED_MODELS:
            model, summary = build_model(
                model_name=m_name,
                num_classes=7,
                pretrained=True,
                freeze_backbone_flag=True,
                dropout_p=0.3,
                img_size=224,
            )
            self.assertEqual(summary.num_classes, 7)
            self.assertEqual(summary.head_out_features, 7)
            self.assertEqual(
                summary.head_in_features,
                MODEL_SPECS[m_name]["expected_head_in_features"],
            )
            self.assertEqual(
                summary.weights_identifier,
                MODEL_SPECS[m_name]["weights_identifier"],
            )
            tr_frozen, tot = count_parameters(model)
            self.assertGreater(tr_frozen, 0)
            self.assertLess(tr_frozen, tot)

            # Confirm MobileNetV3-Large keeps its canonical 960->1280 projection head
            if m_name == "mobilenet_v3_large":
                self.assertEqual(tr_frozen, 1_239_047)

            print(
                f"  - {summary.display_name:<18} | weights={summary.weights_identifier:<38} | "
                f"head={summary.head_in_features}->7 | phase1_trainable={tr_frozen:,} | "
                f"total={tot:,} ({summary.model_size_fp32_mb:.2f} MB)"
            )

    def test_03_batchnorm_isolation_phase1_vs_phase2_all_models(self) -> None:
        print("\n[Test 3] Verifying Phase-1 BatchNorm eval lock & Phase-2 restoration across all 4 models:")
        torch.manual_seed(42)
        x = torch.randn(4, 3, 224, 224) * 5.0 + 3.0  # Shifted input to strongly trigger BN updates if in train()
        y = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        criterion = nn.CrossEntropyLoss()

        for m_name in SUPPORTED_MODELS:
            model, _ = build_model(
                model_name=m_name,
                num_classes=7,
                pretrained=False,
                freeze_backbone_flag=True,
                dropout_p=0.3,
                img_size=224,
            )
            head = get_classifier_module(model, m_name)
            head_sub_ids = {id(m) for m in head.modules()}
            backbone_bns = [
                (name, m)
                for name, m in model.named_modules()
                if isinstance(m, nn.modules.batchnorm._BatchNorm) and id(m) not in head_sub_ids
            ]
            self.assertGreater(len(backbone_bns), 0)

            # Snapshot initial BN running stats and weights
            snap_means = {n: m.running_mean.clone() for n, m in backbone_bns}
            snap_vars = {n: m.running_var.clone() for n, m in backbone_bns}
            snap_batches = {n: m.num_batches_tracked.clone() for n, m in backbone_bns}
            head_weight_before = [p.clone() for p in head.parameters() if p.requires_grad]

            opt_p1 = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

            # Simulate train_one_epoch calling model.train() followed by set_backbone_batchnorm_mode(..., eval_mode=True)
            model.train()
            set_backbone_batchnorm_mode(model, m_name, eval_mode=True)
            p1_state = verify_phase_state(
                model, m_name, frozen_phase=True, freeze_backbone_bn_in_phase1=True, optimizer=opt_p1
            )
            self.assertEqual(p1_state["backbone_bn_train"], 0)

            opt_p1.zero_grad()
            loss1 = criterion(model(x), y)
            loss1.backward()
            opt_p1.step()

            # Verify Phase-1: running stats strictly unchanged, classifier weights updated
            for n, m in backbone_bns:
                self.assertFalse(m.training)
                self.assertTrue(torch.equal(m.running_mean, snap_means[n]))
                self.assertTrue(torch.equal(m.running_var, snap_vars[n]))
                self.assertTrue(torch.equal(m.num_batches_tracked, snap_batches[n]))
            head_weight_after = [p.detach().clone() for p in head.parameters() if p.requires_grad]
            self.assertTrue(
                any(not torch.equal(b, a) for b, a in zip(head_weight_before, head_weight_after))
            )

            # Transition to Phase 2: unfreeze full network + restore BN training mode
            unfreeze_backbone(model, model_name=m_name)
            opt_p2 = torch.optim.Adam(model.parameters(), lr=1e-4)
            model.train()
            p2_state = verify_phase_state(
                model, m_name, frozen_phase=False, freeze_backbone_bn_in_phase1=True, optimizer=opt_p2
            )
            self.assertEqual(p2_state["backbone_bn_eval"], 0)
            self.assertEqual(p2_state["backbone_bn_train"], len(backbone_bns))

            opt_p2.zero_grad()
            loss2 = criterion(model(x), y)
            loss2.backward()
            opt_p2.step()

            # Verify Phase-2: BN running stats & num_batches_tracked updated
            self.assertTrue(any(not torch.equal(m.running_mean, snap_means[n]) for n, m in backbone_bns))
            self.assertTrue(any(not torch.equal(m.running_var, snap_vars[n]) for n, m in backbone_bns))
            self.assertTrue(any(int(m.num_batches_tracked.item()) > int(snap_batches[n].item()) for n, m in backbone_bns))
            print(f"  - {m_name:<18}: {len(backbone_bns):>3} backbone BNs locked in Phase 1, updated in Phase 2")

    def test_04_all_five_folds_integrity_and_seed_invariance(self) -> None:
        _require_dataset(self)
        print("\n[Test 4] Verifying 5-fold partitions, zero leakage, and seed invariance:")
        fold_signatures = {}
        for fold_k in range(1, 6):
            parts = load_and_verify_outer_fold_records(
                dataset_dir=str(DATASET_DIR),
                primary_manifest_csv=str(PRIMARY_MANIFEST_CSV),
                cv_splits_csv=str(CV_SPLITS_CSV),
                outer_fold=fold_k,
            )
            self.assertEqual(sum(len(parts[p]) for p in ("train", "val", "test")), 2094)
            fold_signatures[fold_k] = {
                p: [r["image_id"] for r in parts[p]] for p in ("train", "val", "test")
            }

        device = get_device("cpu")
        for seed_val in PLANNED_TRAINING_SEEDS:
            cfg = ExperimentConfig(outer_fold=1, seed=seed_val, device_preference="cpu")
            _, ds_map, _, _ = build_fold_dataloaders(cfg, device)
            for p_name in ("train", "val", "test"):
                self.assertEqual(
                    [r["image_id"] for r in ds_map[p_name].records],
                    fold_signatures[1][p_name],
                )

    def test_05_deterministic_val_test_and_augmented_train_only(self) -> None:
        _require_dataset(self)
        cfg = ExperimentConfig(outer_fold=1, seed=42, device_preference="cpu")
        train_tf, eval_tf = build_transforms(cfg)
        parts = load_and_verify_outer_fold_records(
            dataset_dir=str(DATASET_DIR),
            primary_manifest_csv=str(PRIMARY_MANIFEST_CSV),
            cv_splits_csv=str(CV_SPLITS_CSV),
            outer_fold=1,
        )
        ds_val = TomatoManifestDataset(parts["val"][:4], transform=eval_tf)
        x1, _ = ds_val[0]
        x2, _ = ds_val[0]
        self.assertTrue(torch.equal(x1, x2))

        ds_train = TomatoManifestDataset(parts["train"][:4], transform=train_tf)
        seed_everything(42)
        t1, _ = ds_train[0]
        seed_everything(999)
        t2, _ = ds_train[0]
        self.assertFalse(torch.equal(t1, t2))

    def test_06_loud_failure_guards(self) -> None:
        _require_dataset(self)
        with PRIMARY_MANIFEST_CSV.open("r", newline="", encoding="utf-8") as f:
            base_manifest = list(csv.DictReader(f))[:3]
        with CV_SPLITS_CSV.open("r", newline="", encoding="utf-8") as f:
            keep_ids = {r["image_id"] for r in base_manifest}
            base_splits = [
                r for r in csv.DictReader(f)
                if int(r["outer_fold"]) == 1 and r["image_id"] in keep_ids
            ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            def write_pair(m_rows, s_rows):
                mp, sp = tmp_dir / "m.csv", tmp_dir / "s.csv"
                with mp.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(m_rows[0].keys()))
                    w.writeheader()
                    w.writerows(m_rows)
                with sp.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(s_rows[0].keys()))
                    w.writeheader()
                    w.writerows(s_rows)
                return str(mp), str(sp)

            m_bad = [dict(r) for r in base_manifest]
            m_bad[0]["relative_path"] = "train/Early_blight/NON_EXISTENT_FILE.jpg"
            with self.assertRaises(FileNotFoundError):
                load_and_verify_outer_fold_records(str(DATASET_DIR), *write_pair(m_bad, base_splits), 1)

            m_bad = [dict(r) for r in base_manifest]
            m_bad[0]["disease_class"] = "Pottassium Deficiency"
            with self.assertRaises(ValueError):
                load_and_verify_outer_fold_records(str(DATASET_DIR), *write_pair(m_bad, base_splits), 1)

            m_bad = [dict(r) for r in base_manifest]
            m_bad[0]["relative_path"] = "train/Early_blight/IMG20220323100125_1.jpg"
            with self.assertRaises(ValueError):
                load_and_verify_outer_fold_records(str(DATASET_DIR), *write_pair(m_bad, base_splits), 1)

            m_bad = [dict(r) for r in base_manifest]
            s_bad = [dict(r) for r in base_splits]
            m_bad[0]["conservative_group_id"] = "LEAK_GRP"
            m_bad[1]["conservative_group_id"] = "LEAK_GRP"
            s_bad[0]["conservative_group_id"] = "LEAK_GRP"
            s_bad[1]["conservative_group_id"] = "LEAK_GRP"
            s_bad[0]["partition"] = "train"
            s_bad[1]["partition"] = "val"
            with self.assertRaises(RuntimeError):
                load_and_verify_outer_fold_records(str(DATASET_DIR), *write_pair(m_bad, s_bad), 1)

    def test_07_imbalance_strategies_primary_and_ablation(self) -> None:
        _require_dataset(self)
        parts = load_and_verify_outer_fold_records(
            dataset_dir=str(DATASET_DIR),
            primary_manifest_csv=str(PRIMARY_MANIFEST_CSV),
            cv_splits_csv=str(CV_SPLITS_CSV),
            outer_fold=1,
        )
        self.assertIsNone(compute_train_class_weights(parts["train"], "ce"))

        w_eff = compute_train_class_weights(parts["train"], "effective_ce", effective_beta=0.999)
        assert w_eff is not None
        self.assertEqual(tuple(w_eff.shape), (7,))
        self.assertAlmostEqual(float(w_eff.mean()), 1.0, places=5)
        self.assertGreater(float(w_eff[5]), float(w_eff[3]))

        with self.assertRaises(ValueError):
            compute_train_class_weights(parts["train"], "weighted_ce")

    def test_08_test_isolation_default_and_val_smoke_roundtrip(self) -> None:
        print("\n[Test 8] Verifying test-eval skip default, frozen checkpoint guard, and val-only smoke roundtrip:")
        # Verify CLI --skip_test_eval defaults to True
        old_argv = sys.argv
        try:
            sys.argv = ["train.py"]
            cli_args = parse_train_args()
            self.assertTrue(cli_args.skip_test_eval)
        finally:
            sys.argv = old_argv

        _require_dataset(self)
        with tempfile.TemporaryDirectory() as tmp:
            # Minimal 2-batch smoke check on val ONLY (never evaluates held-out test set)
            cfg = ExperimentConfig(
                model_name="resnet18",
                outer_fold=1,
                seed=42,
                pretrained=False,
                epochs=2,
                frozen_epochs=1,
                batch_size=8,
                imbalance_strategy="effective_ce",
                early_stopping_patience=10,
                early_stopping_start_epoch=2,
                runs_dir=tmp,
                max_train_batches=1,
                max_eval_batches=2,
            )
            res = train_and_evaluate_run(cfg=cfg, evaluate_test=False)
            run_dir = Path(res["run_dir"])

            # Training must NOT produce test artifacts
            self.assertFalse((run_dir / "test_predictions.csv").exists())
            self.assertFalse((run_dir / "test_metrics.json").exists())

            # Training MUST produce log, config, history, best checkpoint, and frozen marker
            for expected in (
                "training.log",
                "config.json",
                "training_history.csv",
                "best_model.pth",
                "training_complete.json",
            ):
                p = run_dir / expected
                self.assertTrue(p.is_file(), f"Missing artifact: {p}")
                self.assertGreater(p.stat().st_size, 0, f"Empty artifact: {p}")

            # Explicit evaluation works cleanly on val partition
            val_payload = evaluate_checkpoint(
                cfg=cfg,
                checkpoint_path=run_dir / "best_model.pth",
                partition="val",
                output_dir=run_dir,
            )
            self.assertEqual(val_payload["partition"], "val")
            self.assertTrue((run_dir / "val_predictions.csv").is_file())
            self.assertTrue((run_dir / "val_metrics.json").is_file())

            # Verify frozen-checkpoint guard blocks test evaluation if marker is removed or checksum mismatches
            marker_path = run_dir / "training_complete.json"
            marker_data = json.loads(marker_path.read_text(encoding="utf-8"))
            marker_data["best_checkpoint_sha256"] = "0" * 64
            marker_path.write_text(json.dumps(marker_data), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                evaluate_checkpoint(
                    cfg=cfg,
                    checkpoint_path=run_dir / "best_model.pth",
                    partition="test",
                    output_dir=run_dir,
                )

            marker_path.unlink()
            with self.assertRaises(RuntimeError):
                evaluate_checkpoint(
                    cfg=cfg,
                    checkpoint_path=run_dir / "best_model.pth",
                    partition="test",
                    output_dir=run_dir,
                )

            # Verify synchronized latency helper on detected device without touching test images
            device = get_device("auto")
            mdl, _ = build_model("resnet18", num_classes=7, pretrained=False, freeze_backbone_flag=False)
            lat = measure_synchronized_latency(mdl, device, img_size=224, batch_size=1, num_warmup=2, num_runs=5)
            self.assertGreater(lat["median_ms_per_sample"], 0.0)
            print(f"  - Isolation & val-smoke OK on device={device}; sync latency={lat['median_ms_per_sample']:.2f} ms")

    def test_09_60_run_grid_uniqueness_and_locked_parity(self) -> None:
        print("\n[Test 9] Verifying 60-run grid uniqueness, directories, and locked hyperparameters:")
        with tempfile.TemporaryDirectory() as tmp:
            configs = build_locked_primary_configs(runs_dir=tmp)
            self.assertEqual(len(configs), 60)
            keys = {(c.model_name, c.outer_fold, c.seed, c.imbalance_strategy) for c in configs}
            dirs = {str(c.run_dir()) for c in configs}
            self.assertEqual(len(keys), 60)
            self.assertEqual(len(dirs), 60)
            for c in configs:
                self.assertEqual(c.imbalance_strategy, "ce")
                self.assertEqual(c.batch_size, 16)
                self.assertEqual(c.epochs, 15)
                self.assertEqual(c.frozen_epochs, 5)
                self.assertEqual(c.optimizer, "adam")
                self.assertEqual(c.lr, 1e-3)
                self.assertEqual(c.fine_tune_lr, 1e-4)
                self.assertEqual(c.weight_decay, 0.0)
                self.assertEqual(c.scheduler, "cosine")
                self.assertEqual(c.dropout_p, 0.3)
                self.assertEqual(c.early_stopping_patience, 10)
                self.assertEqual(c.early_stopping_start_epoch, 6)
                self.assertEqual(c.num_workers, 0)
                self.assertTrue(c.freeze_backbone_bn_in_phase1)
            print("  - All 60 run tuples, run directories, and locked settings verified.")

    def test_10_resume_interrupted_failed_and_overwrite_guards(self) -> None:
        _require_dataset(self)
        print("\n[Test 10] Verifying interrupted/failed detection, skip/overwrite guards, and single-worker lock:")
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ExperimentConfig(
                model_name="resnet18",
                outer_fold=1,
                seed=42,
                pretrained=False,
                epochs=1,
                frozen_epochs=1,
                batch_size=8,
                imbalance_strategy="ce",
                early_stopping_patience=10,
                early_stopping_start_epoch=6,
                runs_dir=tmp,
                max_train_batches=1,
                max_eval_batches=1,
            )
            self.assertEqual(inspect_run_state(cfg)["state"], "not_started")

            res = train_and_evaluate_run(cfg=cfg, evaluate_test=False)
            self.assertFalse(res["skipped"])
            run_dir = Path(res["run_dir"])
            self.assertEqual(inspect_run_state(cfg, verify_checkpoint_weights=True)["state"], "completed")

            # Must refuse silent overwrite by default
            with self.assertRaises(FileExistsError):
                train_and_evaluate_run(cfg=cfg, evaluate_test=False)

            # skip_completed=True skips safely without modifying checkpoint
            res_skip = train_and_evaluate_run(cfg=cfg, evaluate_test=False, skip_completed=True)
            self.assertTrue(res_skip["skipped"])

            # Simulate mid-run interruption: partial files remain, completion marker removed, status='running'
            (run_dir / "training_complete.json").unlink()
            _atomic_write_json(run_dir / "run_status.json", {"state": "running", "completed_epochs": 1})
            self.assertEqual(inspect_run_state(cfg)["state"], "interrupted")

            # Simulate explicit failure
            _atomic_write_json(run_dir / "run_status.json", {"state": "failed", "error": "simulated crash"})
            self.assertEqual(inspect_run_state(cfg)["state"], "failed")

            # Re-verify single active worker lock prevents concurrent worker processes
            lock_dir = Path(tmp) / "ce"
            lock_dir.mkdir(parents=True, exist_ok=True)
            lock_fh = (lock_dir / ".active_worker.lock").open("w", encoding="utf-8")
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(RuntimeError):
                    train_and_evaluate_run(cfg=cfg, evaluate_test=False)
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                lock_fh.close()

    def test_11_orchestrator_sequential_resume_and_failure_handling(self) -> None:
        _require_dataset(self)
        print("\n[Test 11] Verifying orchestrator sequential resume and failure refusal:")
        with tempfile.TemporaryDirectory() as tmp:
            subset = build_locked_primary_configs(
                runs_dir=tmp,
                models=["mobilenet_v3_large"],
                folds=[1],
                seeds=[42, 123, 2026],
                max_train_batches=1,
                max_eval_batches=1,
            )

            # Use a fast in-memory mock subprocess runner writing valid/failed artifacts for 3 runs
            call_log = []

            def fail_on_third(cfg: ExperimentConfig) -> int:
                call_log.append(cfg.seed)
                if cfg.seed == 2026:
                    rdir = cfg.run_dir()
                    rdir.mkdir(parents=True, exist_ok=True)
                    _atomic_write_json(rdir / "run_status.json", {"state": "failed", "error": "OOM"})
                    return 1
                cfg_fast = ExperimentConfig(**cfg.to_dict())
                cfg_fast.pretrained = False
                cfg_fast.epochs = 1
                cfg_fast.frozen_epochs = 1
                train_and_evaluate_run(cfg_fast, evaluate_test=False)
                # Align saved config.json with locked cfg for inspect_run_state check
                cfg_payload = json.loads((cfg.run_dir() / "config.json").read_text(encoding="utf-8"))
                cfg_payload["config"]["epochs"] = 15
                cfg_payload["config"]["frozen_epochs"] = 5
                cfg_payload["config"]["pretrained"] = True
                _atomic_write_json(cfg.run_dir() / "config.json", cfg_payload)
                return 0

            res1 = execute_sequential_plan(
                target_configs=subset,
                runs_dir=tmp,
                runner_fn=fail_on_third,
            )
            self.assertEqual(call_log, [42, 123, 2026])
            self.assertEqual(res1["executed"], 2)
            self.assertEqual(len(res1["failed_runs"]), 1)
            self.assertFalse(res1["experiment_complete_written"])
            self.assertFalse((Path(tmp) / "ce" / "experiment_complete.json").exists())

            # Resume: first 2 must be skipped, only seed 2026 re-run
            resumed_calls = []

            def succeed_all(cfg: ExperimentConfig) -> int:
                resumed_calls.append(cfg.seed)
                cfg_fast = ExperimentConfig(**cfg.to_dict())
                cfg_fast.pretrained = False
                cfg_fast.epochs = 1
                cfg_fast.frozen_epochs = 1
                train_and_evaluate_run(cfg_fast, evaluate_test=False)
                cfg_payload = json.loads((cfg.run_dir() / "config.json").read_text(encoding="utf-8"))
                cfg_payload["config"]["epochs"] = 15
                cfg_payload["config"]["frozen_epochs"] = 5
                cfg_payload["config"]["pretrained"] = True
                _atomic_write_json(cfg.run_dir() / "config.json", cfg_payload)
                return 0

            res2 = execute_sequential_plan(
                target_configs=subset,
                runs_dir=tmp,
                runner_fn=succeed_all,
            )
            self.assertEqual(resumed_calls, [2026])
            self.assertEqual(res2["skipped"], 2)
            self.assertEqual(res2["executed"], 1)
            self.assertEqual(res2["failed_runs"], [])
            # Must STILL refuse experiment_complete.json because only 3/60 runs exist
            self.assertFalse(res2["experiment_complete_written"])

    def test_12_real_subprocess_worker_isolation_densenet121(self) -> None:
        _require_dataset(self)
        print("\n[Test 12] Verifying real isolated subprocess execution for DenseNet121 (1-batch software check):")
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [
                sys.executable,
                str(PROJECT_ROOT / "training" / "train.py"),
                "--model", "densenet121",
                "--fold", "1",
                "--seed", "42",
                "--imbalance_strategy", "ce",
                "--epochs", "1",
                "--frozen_epochs", "1",
                "--batch_size", "16",
                "--no_pretrained",
                "--max_train_batches", "1",
                "--max_eval_batches", "1",
                "--runs_dir", tmp,
            ]
            proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}")
            rdir = Path(tmp) / "ce" / "densenet121" / "fold_1" / "seed_42"
            self.assertTrue((rdir / "training_complete.json").is_file())
            self.assertTrue((rdir / "best_model.pth").is_file())
            self.assertTrue((rdir / "training.log").is_file())
            self.assertFalse((rdir / "test_predictions.csv").exists())
            self.assertFalse((rdir / "test_metrics.json").exists())
            print("  - Isolated DenseNet121 subprocess exited 0 cleanly with verified frozen checkpoint.")

    def test_13_cuda_precedence_fp32_default_and_oom_handling(self) -> None:
        print("\n[Test 13] Verifying CUDA->MPS->CPU device precedence, FP32 default, and CUDA OOM guard:")
        from unittest.mock import patch
        from training.train import _is_cuda_oom

        # Device precedence (mocked for CUDA absence on Mac host)
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(get_device("auto").type, "cuda")
        with patch("torch.cuda.is_available", return_value=False), patch("torch.backends.mps.is_available", return_value=True):
            self.assertEqual(get_device("auto").type, "mps")
        with patch("torch.cuda.is_available", return_value=False), patch("torch.backends.mps.is_available", return_value=False):
            self.assertEqual(get_device("auto").type, "cpu")
            with self.assertRaises(RuntimeError):
                get_device("cuda")

        # FP32 default & explicit AMP opt-in
        self.assertFalse(ExperimentConfig().use_amp_cuda)
        old_argv = sys.argv
        try:
            sys.argv = ["train.py"]
            self.assertFalse(parse_train_args().enable_cuda_amp)
            sys.argv = ["train.py", "--enable_cuda_amp"]
            self.assertTrue(parse_train_args().enable_cuda_amp)
        finally:
            sys.argv = old_argv

        # CUDA OOM detection and run_status failure_type='cuda_oom'
        self.assertTrue(_is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 128.00 MiB")))
        _require_dataset(self)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ExperimentConfig(
                model_name="resnet18",
                outer_fold=1,
                seed=42,
                pretrained=False,
                epochs=1,
                frozen_epochs=1,
                runs_dir=tmp,
            )
            with patch(
                "training.train.train_one_epoch",
                side_effect=RuntimeError("CUDA out of memory. Tried to allocate 256.00 MiB"),
            ):
                with self.assertRaises(RuntimeError):
                    train_and_evaluate_run(cfg=cfg, evaluate_test=False)

            rdir = cfg.run_dir()
            self.assertFalse((rdir / "training_complete.json").exists())
            st = json.loads((rdir / "run_status.json").read_text(encoding="utf-8"))
            self.assertEqual(st["state"], "failed")
            self.assertEqual(st["failure_type"], "cuda_oom")
            self.assertEqual(inspect_run_state(cfg)["state"], "failed")

    def test_14_colab_setup_manifest_and_fuse_compatibility(self) -> None:
        print("\n[Test 14] Verifying colab_setup manifest checks, dynamic PROJECT_ROOT, and Google Drive FUSE tolerance:")
        from unittest.mock import patch
        from training import colab_setup
        from configs.config import PROJECT_ROOT as CFG_ROOT

        self.assertEqual(CFG_ROOT.resolve(), PROJECT_ROOT.resolve())
        if DATASET_DIR.is_dir():
            ds_info = colab_setup.verify_dataset_and_manifests(
                dataset_dir=DATASET_DIR,
                primary_manifest_csv=PRIMARY_MANIFEST_CSV,
                cv_splits_csv=CV_SPLITS_CSV,
            )
            self.assertEqual(ds_info["primary_manifest_rows"], 2094)
            self.assertEqual(ds_info["cv_split_rows"], 10470)
            self.assertEqual(ds_info["missing_primary_images"], 0)

        # Simulate Google Drive FUSE fsync EINVAL tolerance
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "fuse_test.json"
            with patch("os.fsync", side_effect=OSError(22, "Invalid argument")):
                _atomic_write_json(target, {"ok": True})
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"ok": True})


if __name__ == "__main__":
    unittest.main(verbosity=2)
