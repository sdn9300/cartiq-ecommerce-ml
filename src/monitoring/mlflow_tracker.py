"""MLflow experiment tracking bridge for CartIQ Phase 4-8 benchmark & holdout artifacts.

Logs only non-restricted aggregate metrics, model parameters, metadata tags, and
report/model-card artifacts into a local `mlruns/` directory (never raw Coveo data).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

# mlflow-skinny omits SQLAlchemy; allow local filesystem mlruns/ tracking cleanly.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_MLRUNS_DIR = PROJECT_ROOT / "mlruns"


def _flatten_numeric_metrics(data: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Extract numeric scalar metrics recursively with safe MLflow metric names."""
    metrics: dict[str, float] = {}
    for key, val in data.items():
        name = f"{prefix}_{key}" if prefix else str(key)
        # Keep MLflow metric names clean (alphanumeric, _, -, ., /)
        safe_name = name.replace(" ", "_")
        if isinstance(val, bool):
            metrics[safe_name] = float(int(val))
        elif isinstance(val, (int, float)):
            metrics[safe_name] = float(val)
        elif isinstance(val, dict):
            metrics.update(_flatten_numeric_metrics(val, prefix=safe_name))
    return metrics


def _get_or_create_experiment(client: MlflowClient, name: str) -> str:
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    return client.create_experiment(name)


def _existing_run_keys(client: MlflowClient, experiment_id: str) -> set[str]:
    runs = client.search_runs(experiment_ids=[experiment_id], max_results=500)
    keys: set[str] = set()
    for run in runs:
        key = run.data.tags.get("cartiq_run_key")
        if key:
            keys.add(key)
    return keys


def _log_single_run(
    client: MlflowClient,
    experiment_id: str,
    existing_keys: set[str],
    run_key: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str],
    artifacts: list[Path] | None = None,
    force: bool = False,
) -> str | None:
    if not force and run_key in existing_keys:
        return None

    with mlflow.start_run(experiment_id=experiment_id, run_name=run_name) as active:
        mlflow.set_tags({"cartiq_run_key": run_key, **tags})
        clean_params = {
            str(k): str(v)[:500]
            for k, v in params.items()
            if v is not None
        }
        if clean_params:
            mlflow.log_params(clean_params)
        if metrics:
            mlflow.log_metrics(metrics)
        for path in artifacts or []:
            if path.exists():
                mlflow.log_artifact(str(path))
        return active.info.run_id


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def log_all_experiments(
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
    force: bool = False,
) -> dict[str, Any]:
    """Log Phase 4-8 benchmark and holdout results into local MLflow tracking."""
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = mlruns_dir.resolve().as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    pi_exp_id = _get_or_create_experiment(client, "cartiq_purchase_intent")
    rec_exp_id = _get_or_create_experiment(client, "cartiq_recommender")
    pi_existing = _existing_run_keys(client, pi_exp_id)
    rec_existing = _existing_run_keys(client, rec_exp_id)

    logged_runs: list[dict[str, str]] = []
    skipped = 0

    def _record(exp_name: str, run_id: str | None, run_name: str) -> None:
        nonlocal skipped
        if run_id is None:
            skipped += 1
        else:
            logged_runs.append({"experiment": exp_name, "run_id": run_id, "run_name": run_name})

    model_card_path = reports_dir / "model_card.md"
    eval_report_path = reports_dir / "evaluation_report.json"

    # Phase 4 Purchase Intent Baselines (val)
    p4_path = reports_dir / "phase4_baseline_report.json"
    p4 = _load_json(p4_path)
    if p4:
        for entry in p4.get("models", []):
            name = entry["model_name"]
            vm = entry.get("validation_metrics", {})
            metrics = {
                "val_roc_auc": float(vm.get("roc_auc", 0.0)),
                "val_pr_auc": float(vm.get("pr_auc", 0.0)),
                "val_log_loss": float(vm.get("log_loss", 0.0)),
                "val_brier_score": float(vm.get("brier_score", 0.0)),
                "val_f1_at_0_50": float(vm.get("at_0_50", {}).get("f1", 0.0)),
                "val_coveo_w_micro_f1_0_50": float(
                    vm.get("at_0_50", {}).get("coveo_weighted_micro_f1", 0.0)
                ),
                "val_operational_f1": float(vm.get("best_by_f1", {}).get("f1", 0.0)),
                "train_seconds": float(entry.get("train_seconds", 0.0)),
            }
            rid = _log_single_run(
                client,
                pi_exp_id,
                pi_existing,
                run_key=f"phase4_{name}_val",
                run_name=f"phase4_{name}",
                params={
                    "phase": "phase4_baseline",
                    "split": "val",
                    "model_name": name,
                    "feature_count": p4.get("feature_count_raw", 37),
                    "train_rows": p4.get("train_rows"),
                },
                metrics=metrics,
                tags={"stage": "baseline", "problem": "purchase_intent", "split": "val"},
                artifacts=[p4_path],
                force=force,
            )
            _record("cartiq_purchase_intent", rid, f"phase4_{name}")

    # Phase 5 Advanced LightGBM & Calibrated Models (val)
    p5_path = reports_dir / "phase5_advanced_model_report.json"
    p5 = _load_json(p5_path)
    if p5:
        for entry in p5.get("candidates", []):
            name = entry["model_name"]
            vm = entry.get("validation_metrics", {})
            params = dict(entry.get("params", {}))
            params.update(
                {
                    "phase": "phase5_candidate",
                    "split": "val",
                    "model_name": name,
                    "best_iteration": entry.get("best_iteration"),
                }
            )
            metrics = {
                "val_roc_auc": float(vm.get("roc_auc", 0.0)),
                "val_pr_auc": float(vm.get("pr_auc", 0.0)),
                "val_log_loss": float(vm.get("log_loss", 0.0)),
                "val_brier_score": float(vm.get("brier_score", 0.0)),
                "val_coveo_w_micro_f1_0_50": float(
                    vm.get("at_0_50", {}).get("coveo_weighted_micro_f1", 0.0)
                ),
                "val_operational_f1": float(vm.get("best_by_f1", {}).get("f1", 0.0)),
                "train_seconds": float(entry.get("train_seconds", 0.0)),
            }
            rid = _log_single_run(
                client,
                pi_exp_id,
                pi_existing,
                run_key=f"phase5_{name}_val",
                run_name=f"phase5_{name}",
                params=params,
                metrics=metrics,
                tags={"stage": "candidate", "problem": "purchase_intent", "split": "val"},
                force=force,
            )
            _record("cartiq_purchase_intent", rid, f"phase5_{name}")

        selected = p5.get("selected_model", {})
        if selected:
            svm = selected.get("validation_metrics", {})
            rid = _log_single_run(
                client,
                pi_exp_id,
                pi_existing,
                run_key=f"phase5_selected_{selected.get('name')}_val",
                run_name=f"phase5_selected_{selected.get('name')}",
                params={
                    "phase": "phase5_selected",
                    "split": "val",
                    "model_name": selected.get("name"),
                    "model_version": selected.get("model_version"),
                    "coveo_benchmark_threshold": selected.get("coveo_benchmark_threshold"),
                    "operational_f1_threshold": selected.get("operational_f1_threshold"),
                },
                metrics={
                    "val_roc_auc": float(svm.get("roc_auc", 0.0)),
                    "val_pr_auc": float(svm.get("pr_auc", 0.0)),
                    "val_log_loss": float(svm.get("log_loss", 0.0)),
                    "val_brier_score": float(svm.get("brier_score", 0.0)),
                    "val_coveo_w_micro_f1_0_50": float(
                        svm.get("at_0_50", {}).get("coveo_weighted_micro_f1", 0.0)
                    ),
                    "val_operational_f1": float(svm.get("best_by_f1", {}).get("f1", 0.0)),
                },
                tags={"stage": "selected_val", "problem": "purchase_intent", "split": "val"},
                artifacts=[p5_path],
                force=force,
            )
            _record("cartiq_purchase_intent", rid, f"phase5_selected_{selected.get('name')}")

    # Phase 6 Recommender Baselines (val)
    p6_path = reports_dir / "phase6_recommender_baseline_report.json"
    p6 = _load_json(p6_path)
    if p6:
        for entry in p6.get("models", []):
            name = entry["model_name"]
            m = entry.get("metrics", {})
            rid = _log_single_run(
                client,
                rec_exp_id,
                rec_existing,
                run_key=f"phase6_{name}_val",
                run_name=f"phase6_{name}",
                params={
                    "phase": "phase6_baseline",
                    "split": "val",
                    "model_name": name,
                    "catalog_size": p6.get("catalog_size"),
                },
                metrics={
                    "val_mrr_at_20": float(m.get("mrr_at_20", 0.0)),
                    "val_f1_at_20": float(m.get("f1_at_20", 0.0)),
                    "val_ndcg_at_20": float(m.get("ndcg_at_20", 0.0)),
                    "val_recall_at_5": float(m.get("recall_at_5", 0.0)),
                    "val_recall_at_20": float(m.get("recall_at_20", 0.0)),
                    "val_coverage_at_20": float(m.get("coverage_at_20", 0.0)),
                    "val_warm_mrr_at_20": float(entry.get("warm_mrr_at_20", 0.0)),
                },
                tags={"stage": "baseline", "problem": "recommender", "split": "val"},
                artifacts=[p6_path],
                force=force,
            )
            _record("cartiq_recommender", rid, f"phase6_{name}")

    # Phase 7 Hybrid Recommender Variants (val)
    p7_path = reports_dir / "phase7_advanced_recommender_report.json"
    p7 = _load_json(p7_path)
    if p7:
        for entry in p7.get("models", []):
            name = entry["model_name"]
            m = entry.get("metrics", {})
            w = entry.get("weights", {})
            rid = _log_single_run(
                client,
                rec_exp_id,
                rec_existing,
                run_key=f"phase7_{name}_val",
                run_name=f"phase7_{name}",
                params={
                    "phase": "phase7_advanced",
                    "split": "val",
                    "model_name": name,
                    **{f"weight_{k}": v for k, v in w.items()},
                },
                metrics={
                    "val_mrr_at_20": float(m.get("mrr_at_20", 0.0)),
                    "val_f1_at_20": float(m.get("f1_at_20", 0.0)),
                    "val_ndcg_at_20": float(m.get("ndcg_at_20", 0.0)),
                    "val_recall_at_20": float(m.get("recall_at_20", 0.0)),
                    "val_coverage_at_20": float(m.get("coverage_at_20", 0.0)),
                    "val_warm_mrr_at_20": float(entry.get("warm_mrr_at_20", 0.0)),
                    "val_cold_search_mrr_at_20": float(
                        entry.get("cold_start_with_search_mrr_at_20", 0.0)
                    ),
                },
                tags={"stage": "candidate", "problem": "recommender", "split": "val"},
                artifacts=[p7_path] if name == "hybrid_full_tuned" else None,
                force=force,
            )
            _record("cartiq_recommender", rid, f"phase7_{name}")

    # Phase 8 Final Holdout Evaluation (test)
    ev = _load_json(eval_report_path)
    if ev:
        adv = ev.get("adversarial_validation", {})
        pi_holdout = ev.get("purchase_intent_holdout", {})
        for entry in pi_holdout.get("models", []):
            name = entry["model_name"]
            metrics = {
                "test_roc_auc": float(entry.get("roc_auc", 0.0)),
                "test_pr_auc": float(entry.get("pr_auc", 0.0)),
                "test_log_loss": float(entry.get("log_loss", 0.0)),
                "test_brier_score": float(entry.get("brier_score", 0.0)),
                "test_ece": float(entry.get("ece", 0.0)),
                "test_coveo_w_micro_f1": float(
                    entry.get("at_benchmark_threshold", {}).get("coveo_weighted_micro_f1", 0.0)
                ),
                "test_operational_f1": float(
                    entry.get("at_operational_threshold", {}).get("f1", 0.0)
                ),
                "adversarial_val_auc": float(adv.get("cv_roc_auc_mean", 0.0)),
            }
            if name == "lgbm_selected_calibrated":
                bench = pi_holdout.get("inference_benchmark", {})
                if bench:
                    metrics["single_row_median_ms"] = float(bench.get("single_row_median_ms", 0.0))
                    metrics["batch_throughput_rows_per_sec"] = float(
                        bench.get("batch_throughput_rows_per_sec", 0.0)
                    )
            rid = _log_single_run(
                client,
                pi_exp_id,
                pi_existing,
                run_key=f"phase8_{name}_test",
                run_name=f"phase8_holdout_{name}",
                params={
                    "phase": "phase8_holdout",
                    "split": "test",
                    "model_name": name,
                    "benchmark_threshold": pi_holdout.get("benchmark_threshold"),
                    "operational_threshold": pi_holdout.get("operational_threshold"),
                },
                metrics=metrics,
                tags={"stage": "holdout", "problem": "purchase_intent", "split": "test"},
                artifacts=(
                    [eval_report_path, model_card_path]
                    if name == "lgbm_selected_calibrated"
                    else None
                ),
                force=force,
            )
            _record("cartiq_purchase_intent", rid, f"phase8_holdout_{name}")

        rec_holdout = ev.get("recommender_holdout", {})
        for entry in rec_holdout.get("models", []):
            name = entry["model_name"]
            m = entry.get("metrics", {})
            metrics = {
                "test_mrr_at_20": float(m.get("mrr_at_20", 0.0)),
                "test_f1_at_20": float(m.get("f1_at_20", 0.0)),
                "test_ndcg_at_20": float(m.get("ndcg_at_20", 0.0)),
                "test_recall_at_5": float(m.get("recall_at_5", 0.0)),
                "test_recall_at_10": float(m.get("recall_at_10", 0.0)),
                "test_recall_at_20": float(m.get("recall_at_20", 0.0)),
                "test_coverage_at_20": float(m.get("coverage_at_20", 0.0)),
                "test_warm_mrr_at_20": float(entry.get("warm_mrr_at_20", 0.0)),
                "test_cold_search_mrr_at_20": float(
                    entry.get("cold_start_with_search_mrr_at_20", 0.0)
                ),
            }
            if name == "hybrid_full_tuned":
                bench = rec_holdout.get("inference_benchmark", {})
                if bench:
                    metrics["single_session_median_ms"] = float(
                        bench.get("single_session_median_ms", 0.0)
                    )
                    metrics["batch_throughput_sessions_per_sec"] = float(
                        bench.get("batch_throughput_sessions_per_sec", 0.0)
                    )
            rid = _log_single_run(
                client,
                rec_exp_id,
                rec_existing,
                run_key=f"phase8_rec_{name}_test",
                run_name=f"phase8_holdout_{name}",
                params={
                    "phase": "phase8_holdout",
                    "split": "test",
                    "model_name": name,
                    "artifact_size_mb": entry.get("artifact_size_mb"),
                },
                metrics=metrics,
                tags={"stage": "holdout", "problem": "recommender", "split": "test"},
                artifacts=(
                    [eval_report_path, model_card_path] if name == "hybrid_full_tuned" else None
                ),
                force=force,
            )
            _record("cartiq_recommender", rid, f"phase8_holdout_{name}")

    return {
        "tracking_uri": tracking_uri,
        "experiments": ["cartiq_purchase_intent", "cartiq_recommender"],
        "logged_count": len(logged_runs),
        "skipped_existing_count": skipped,
        "logged_runs": logged_runs,
    }


def load_mlflow_summary(mlruns_dir: Path = DEFAULT_MLRUNS_DIR) -> list[dict[str, Any]]:
    """Read logged MLflow runs across CartIQ experiments for UI & verification."""
    if not mlruns_dir.exists():
        return []
    tracking_uri = mlruns_dir.resolve().as_uri()
    client = MlflowClient(tracking_uri=tracking_uri)
    rows: list[dict[str, Any]] = []
    for exp_name in ("cartiq_purchase_intent", "cartiq_recommender"):
        exp = client.get_experiment_by_name(exp_name)
        if exp is None:
            continue
        runs = client.search_runs(experiment_ids=[exp.experiment_id], max_results=200)
        for run in runs:
            rows.append(
                {
                    "experiment": exp_name,
                    "run_id": run.info.run_id,
                    "run_name": run.data.tags.get("mlflow.runName", run.info.run_id[:8]),
                    "stage": run.data.tags.get("stage", ""),
                    "split": run.data.tags.get("split", ""),
                    "params": dict(run.data.params),
                    "metrics": dict(run.data.metrics),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Log CartIQ Phase 4-8 experiments to MLflow.")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--mlruns-dir", type=Path, default=DEFAULT_MLRUNS_DIR)
    parser.add_argument("--force", action="store_true", help="Re-log even if run keys exist.")
    args = parser.parse_args()
    summary = log_all_experiments(
        reports_dir=args.reports_dir,
        mlruns_dir=args.mlruns_dir,
        force=args.force,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
