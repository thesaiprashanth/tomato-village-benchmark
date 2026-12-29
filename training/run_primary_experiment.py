#!/usr/bin/env python3
"""
Sequential, Resumable Subprocess Orchestrator for the 60-Run Primary CE Experiment.

Hardware & Protocol Guarantees (Apple M2 Air, 8 GB Unified Memory):
  - Strictly one training process at a time (orchestrator flock + worker flock).
  - Runs every (model, fold, seed) job sequentially in an isolated child Python subprocess
    (including DenseNet121) so OS memory & Metal/MPS driver buffers reset cleanly per run.
  - Calls gc.collect() + torch.mps.empty_cache() after each subprocess.
  - Preserves all locked hyperparameters from LOCKED_EXPERIMENT_CONFIG.md (batch_size=16, FP32, MPS).
  - Keeps test evaluation disabled (--skip_test_eval) throughout training.
  - Supports safe resume: skips verified complete runs and re-runs interrupted/failed/corrupted runs.
  - Writes experiment_complete.json ONLY when all 60/60 unique runs pass checkpoint verification.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import (
    CV_SPLITS_CSV,
    DATASET_DIR,
    DEFAULT_RUNS_DIR,
    ExperimentConfig,
    PLANNED_TRAINING_SEEDS,
    PRIMARY_IMBALANCE_STRATEGY,
    PRIMARY_MANIFEST_CSV,
    setup_root_logger,
)
from training.models import SUPPORTED_MODELS
from training.train import (
    _atomic_write_json,
    inspect_run_state,
    release_torch_resources,
)

ALL_FOLDS: List[int] = [1, 2, 3, 4, 5]


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def build_locked_primary_configs(
    runs_dir: str = str(DEFAULT_RUNS_DIR),
    dataset_dir: str = str(DATASET_DIR),
    primary_manifest_csv: str = str(PRIMARY_MANIFEST_CSV),
    cv_splits_csv: str = str(CV_SPLITS_CSV),
    models: Sequence[str] = tuple(SUPPORTED_MODELS),
    folds: Sequence[int] = tuple(ALL_FOLDS),
    seeds: Sequence[int] = tuple(PLANNED_TRAINING_SEEDS),
    device_preference: str = "auto",
    max_train_batches: Optional[int] = None,
    max_eval_batches: Optional[int] = None,
) -> List[ExperimentConfig]:
    """
    Construct the locked ExperimentConfig objects for the primary 'ce' benchmark
    without altering any hyperparameter defaults.
    """
    configs: List[ExperimentConfig] = []
    seen_keys = set()
    seen_dirs = set()

    for model_name in models:
        for fold_num in folds:
            for seed_val in seeds:
                cfg = ExperimentConfig(
                    model_name=model_name,
                    outer_fold=fold_num,
                    seed=seed_val,
                    imbalance_strategy=PRIMARY_IMBALANCE_STRATEGY,
                    runs_dir=runs_dir,
                    dataset_dir=dataset_dir,
                    primary_manifest_csv=primary_manifest_csv,
                    cv_splits_csv=cv_splits_csv,
                    device_preference=device_preference,
                    max_train_batches=max_train_batches,
                    max_eval_batches=max_eval_batches,
                )
                cfg.validate()
                key = (cfg.model_name, cfg.outer_fold, cfg.seed, cfg.imbalance_strategy)
                if key in seen_keys:
                    raise RuntimeError(f"Duplicate run combination detected: {key}")
                rdir = str(cfg.run_dir().resolve())
                if rdir in seen_dirs:
                    raise RuntimeError(f"Output directory collision detected: {rdir}")
                seen_keys.add(key)
                seen_dirs.add(rdir)
                configs.append(cfg)

    return configs


def verify_full_60_run_grid(
    runs_dir: str = str(DEFAULT_RUNS_DIR),
    dataset_dir: str = str(DATASET_DIR),
    primary_manifest_csv: str = str(PRIMARY_MANIFEST_CSV),
    cv_splits_csv: str = str(CV_SPLITS_CSV),
    verify_checkpoint_weights: bool = False,
) -> Dict[str, Any]:
    """Audit all 60 expected primary 'ce' runs and return exact per-run status counts."""
    full_configs = build_locked_primary_configs(
        runs_dir=runs_dir,
        dataset_dir=dataset_dir,
        primary_manifest_csv=primary_manifest_csv,
        cv_splits_csv=cv_splits_csv,
    )
    if len(full_configs) != 60:
        raise AssertionError(f"Expected 60 primary runs, got {len(full_configs)}")

    counts: Dict[str, int] = {
        "completed": 0,
        "not_started": 0,
        "interrupted": 0,
        "failed": 0,
        "corrupted": 0,
    }
    entries: List[Dict[str, Any]] = []
    for cfg in full_configs:
        st = inspect_run_state(cfg, verify_checkpoint_weights=verify_checkpoint_weights)
        state = st["state"]
        counts[state] = counts.get(state, 0) + 1
        entries.append(
            {
                "run_id": f"{cfg.model_name}/fold_{cfg.outer_fold}/seed_{cfg.seed}",
                "model_name": cfg.model_name,
                "outer_fold": cfg.outer_fold,
                "seed": cfg.seed,
                "run_dir": str(cfg.run_dir()),
                "state": state,
                "detail": st.get("reason", f"best_epoch={st.get('best_epoch')}, val_f1={st.get('best_val_f1_macro')}"),
            }
        )

    return {
        "total_expected_runs": len(full_configs),
        "all_60_completed": counts["completed"] == 60,
        "counts": counts,
        "runs": entries,
    }


def _subprocess_worker_command(cfg: ExperimentConfig) -> List[str]:
    train_script = Path(__file__).resolve().parent / "train.py"
    cmd = [
        sys.executable,
        str(train_script),
        "--model", cfg.model_name,
        "--fold", str(cfg.outer_fold),
        "--seed", str(cfg.seed),
        "--imbalance_strategy", cfg.imbalance_strategy,
        "--epochs", str(cfg.epochs),
        "--frozen_epochs", str(cfg.frozen_epochs),
        "--batch_size", str(cfg.batch_size),
        "--optimizer", cfg.optimizer,
        "--lr", str(cfg.lr),
        "--fine_tune_lr", str(cfg.fine_tune_lr),
        "--weight_decay", str(cfg.weight_decay),
        "--scheduler", cfg.scheduler,
        "--img_size", str(cfg.img_size),
        "--dropout_p", str(cfg.dropout_p),
        "--early_stopping_patience", str(cfg.early_stopping_patience),
        "--early_stopping_start_epoch", str(cfg.early_stopping_start_epoch),
        "--num_workers", str(cfg.num_workers),
        "--device", cfg.device_preference,
        "--runs_dir", cfg.runs_dir,
        "--dataset_dir", cfg.dataset_dir,
        "--primary_manifest_csv", cfg.primary_manifest_csv,
        "--cv_splits_csv", cfg.cv_splits_csv,
        "--skip_test_eval",
        "--in_subprocess_worker",
    ]
    if cfg.max_train_batches is not None:
        cmd.extend(["--max_train_batches", str(cfg.max_train_batches)])
    if cfg.max_eval_batches is not None:
        cmd.extend(["--max_eval_batches", str(cfg.max_eval_batches)])
    return cmd


def _default_subprocess_runner(cfg: ExperimentConfig) -> int:
    cmd = _subprocess_worker_command(cfg)
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


def execute_sequential_plan(
    target_configs: List[ExperimentConfig],
    runs_dir: str = str(DEFAULT_RUNS_DIR),
    dataset_dir: str = str(DATASET_DIR),
    primary_manifest_csv: str = str(PRIMARY_MANIFEST_CSV),
    cv_splits_csv: str = str(CV_SPLITS_CSV),
    continue_on_error: bool = False,
    runner_fn: Optional[Callable[[ExperimentConfig], int]] = None,
) -> Dict[str, Any]:
    """
    Execute target_configs strictly one subprocess at a time with resume safety,
    explicit post-subprocess GC + MPS cache cleanup, and strict 60/60 completion check.
    """
    base_dir = Path(runs_dir) / PRIMARY_IMBALANCE_STRATEGY
    base_dir.mkdir(parents=True, exist_ok=True)
    setup_root_logger(base_dir / "orchestrator.log")

    lock_path = base_dir / ".orchestrator.lock"
    lock_fh = lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        lock_fh.close()
        raise RuntimeError(
            f"Another orchestrator instance is already active on '{lock_path}'."
        ) from exc

    exp_complete_path = base_dir / "experiment_complete.json"
    orch_status_path = base_dir / "orchestrator_status.json"
    exec_fn = runner_fn or _default_subprocess_runner

    try:
        # Remove stale completion marker until 60/60 runs are verified
        if exp_complete_path.exists():
            exp_complete_path.unlink()

        skipped = 0
        executed = 0
        failed_runs: List[Dict[str, Any]] = []
        total_targets = len(target_configs)

        for idx, cfg in enumerate(target_configs, start=1):
            run_id = f"{cfg.model_name}/fold_{cfg.outer_fold}/seed_{cfg.seed}"
            pre = inspect_run_state(cfg, verify_checkpoint_weights=True)

            if pre["state"] == "completed":
                skipped += 1
                logging.info(
                    f"[{idx:02d}/{total_targets:02d}] SKIP verified complete: {run_id} "
                    f"(best_epoch={pre.get('best_epoch')}, val_f1={pre.get('best_val_f1_macro'):.4f})"
                )
                continue

            if pre["state"] != "not_started":
                logging.warning(
                    f"[{idx:02d}/{total_targets:02d}] RE-RUNNING {pre['state']} run {run_id}: {pre['reason']}"
                )
            else:
                logging.info(f"[{idx:02d}/{total_targets:02d}] STARTING isolated subprocess: {run_id}")

            t0 = time.time()
            rc = exec_fn(cfg)
            release_torch_resources(None)
            elapsed_s = time.time() - t0

            post = inspect_run_state(cfg, verify_checkpoint_weights=True)
            if rc != 0 or post["state"] != "completed":
                err_info = {
                    "run_id": run_id,
                    "returncode": rc,
                    "post_state": post["state"],
                    "reason": post.get("reason", f"subprocess exited with code {rc}"),
                }
                failed_runs.append(err_info)
                logging.error(
                    f"[{idx:02d}/{total_targets:02d}] FAILED {run_id} "
                    f"(rc={rc}, state={post['state']}, reason={err_info['reason']})"
                )
                if not continue_on_error:
                    break
            else:
                executed += 1
                logging.info(
                    f"[{idx:02d}/{total_targets:02d}] COMPLETED {run_id} in {elapsed_s/60.0:.2f} min "
                    f"(best_epoch={post.get('best_epoch')}, val_f1={post.get('best_val_f1_macro'):.4f})"
                )

            grid_snapshot = verify_full_60_run_grid(
                runs_dir=runs_dir,
                dataset_dir=dataset_dir,
                primary_manifest_csv=primary_manifest_csv,
                cv_splits_csv=cv_splits_csv,
                verify_checkpoint_weights=False,
            )
            _atomic_write_json(
                orch_status_path,
                {
                    "updated_utc": _utc_now(),
                    "last_run_id": run_id,
                    "skipped_in_session": skipped,
                    "executed_in_session": executed,
                    "failed_in_session": failed_runs,
                    "grid_counts": grid_snapshot["counts"],
                    "all_60_completed": grid_snapshot["all_60_completed"],
                },
            )

        final_grid = verify_full_60_run_grid(
            runs_dir=runs_dir,
            dataset_dir=dataset_dir,
            primary_manifest_csv=primary_manifest_csv,
            cv_splits_csv=cv_splits_csv,
            verify_checkpoint_weights=True,
        )
        _atomic_write_json(
            orch_status_path,
            {
                "updated_utc": _utc_now(),
                "skipped_in_session": skipped,
                "executed_in_session": executed,
                "failed_in_session": failed_runs,
                "grid_counts": final_grid["counts"],
                "all_60_completed": final_grid["all_60_completed"],
            },
        )

        # Mark experiment complete ONLY when ZERO failures occurred AND 60/60 runs verified complete
        if len(failed_runs) == 0 and final_grid["all_60_completed"]:
            _atomic_write_json(
                exp_complete_path,
                {
                    "experiment_completed": True,
                    "imbalance_strategy": PRIMARY_IMBALANCE_STRATEGY,
                    "total_runs_verified": 60,
                    "completed_utc": _utc_now(),
                    "test_evaluation_performed": False,
                    "next_step": "Run experiment_v2/evaluate.py explicitly for held-out test evaluation.",
                },
            )
            logging.info("ALL 60/60 PRIMARY RUNS VERIFIED COMPLETE. Written experiment_complete.json.")
        else:
            if exp_complete_path.exists():
                exp_complete_path.unlink()
            logging.warning(
                f"Experiment NOT marked complete: counts={final_grid['counts']}, "
                f"failed_in_session={len(failed_runs)}"
            )

        return {
            "skipped": skipped,
            "executed": executed,
            "failed_runs": failed_runs,
            "final_grid": final_grid,
            "experiment_complete_written": exp_complete_path.is_file(),
        }
    except KeyboardInterrupt:
        if exp_complete_path.exists():
            exp_complete_path.unlink()
        snap = verify_full_60_run_grid(
            runs_dir=runs_dir,
            dataset_dir=dataset_dir,
            primary_manifest_csv=primary_manifest_csv,
            cv_splits_csv=cv_splits_csv,
            verify_checkpoint_weights=False,
        )
        _atomic_write_json(
            orch_status_path,
            {
                "updated_utc": _utc_now(),
                "interrupted": True,
                "grid_counts": snap["counts"],
                "all_60_completed": snap["all_60_completed"],
            },
        )
        logging.warning("Orchestrator interrupted cleanly; progress preserved and experiment_complete.json withheld.")
        raise
    finally:
        release_torch_resources(None)
        for h in logging.getLogger().handlers:
            try:
                h.flush()
            except Exception:
                pass
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sequential Isolated-Subprocess Orchestrator for 60-Run Primary CE Experiment"
    )
    parser.add_argument("--models", nargs="+", default=list(SUPPORTED_MODELS), choices=SUPPORTED_MODELS)
    parser.add_argument("--folds", nargs="+", type=int, default=list(ALL_FOLDS), choices=ALL_FOLDS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(PLANNED_TRAINING_SEEDS))
    parser.add_argument("--runs_dir", type=str, default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--dataset_dir", type=str, default=str(DATASET_DIR))
    parser.add_argument("--primary_manifest_csv", type=str, default=str(PRIMARY_MANIFEST_CSV))
    parser.add_argument("--cv_splits_csv", type=str, default=str(CV_SPLITS_CSV))
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--status", action="store_true", help="Inspect and print status of all 60 runs without executing")
    parser.add_argument("--plan_only", "--dry_run", dest="plan_only", action="store_true", help="Verify 60-run plan uniqueness and locked configs without launching training")
    parser.add_argument("--continue_on_error", action="store_true", help="Continue remaining runs if a subprocess fails (still exits non-zero)")
    return parser.parse_args()


def _install_sigterm_handler() -> None:
    def _handle_sigterm(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt(f"Received signal {signum} (session interrupted)")

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sigterm)


def main() -> int:
    _install_sigterm_handler()
    args = parse_args()

    if args.status:
        grid = verify_full_60_run_grid(
            runs_dir=args.runs_dir,
            dataset_dir=args.dataset_dir,
            primary_manifest_csv=args.primary_manifest_csv,
            cv_splits_csv=args.cv_splits_csv,
            verify_checkpoint_weights=False,
        )
        per_model: Dict[str, Dict[str, int]] = {
            m: {"completed": 0, "not_started": 0, "interrupted": 0, "failed": 0, "corrupted": 0}
            for m in SUPPORTED_MODELS
        }
        for entry in grid["runs"]:
            st = entry["state"]
            per_model[entry["model_name"]][st] = per_model[entry["model_name"]].get(st, 0) + 1
        print(json.dumps({"counts": grid["counts"], "per_model": per_model, "all_60_completed": grid["all_60_completed"]}, indent=2))
        return 0

    target_configs = build_locked_primary_configs(
        runs_dir=args.runs_dir,
        dataset_dir=args.dataset_dir,
        primary_manifest_csv=args.primary_manifest_csv,
        cv_splits_csv=args.cv_splits_csv,
        models=args.models,
        folds=args.folds,
        seeds=args.seeds,
        device_preference=args.device,
    )

    if args.plan_only:
        summary = {
            "plan_only": True,
            "target_run_count": len(target_configs),
            "unique_run_dirs": len({str(c.run_dir()) for c in target_configs}),
            "locked_sample_config": target_configs[0].to_dict() if target_configs else None,
            "runs": [
                {
                    "index": i + 1,
                    "run_id": f"{c.model_name}/fold_{c.outer_fold}/seed_{c.seed}",
                    "run_dir": str(c.run_dir()),
                    "state": inspect_run_state(c)["state"],
                }
                for i, c in enumerate(target_configs)
            ],
        }
        print(json.dumps(summary, indent=2))
        return 0

    res = execute_sequential_plan(
        target_configs=target_configs,
        runs_dir=args.runs_dir,
        dataset_dir=args.dataset_dir,
        primary_manifest_csv=args.primary_manifest_csv,
        cv_splits_csv=args.cv_splits_csv,
        continue_on_error=args.continue_on_error,
    )
    if res["failed_runs"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
