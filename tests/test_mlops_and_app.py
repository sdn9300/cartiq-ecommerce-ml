"""Tests for Phase 10 MLOps, MLflow tracking, PSI drift, Plotly charts, and Streamlit frontend."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.api_client import CartIQAPIClient
from app.charts import (
    PALETTE,
    make_ablation_progression_chart,
    make_calibration_curve_chart,
    make_model_ranking_chart,
    make_probability_distribution_chart,
    make_psi_drift_chart,
    make_recommendation_scores_chart,
    make_recommender_tradeoff_chart,
    make_shap_deviation_chart,
)
from src.monitoring.drift import compute_feature_drift_report, compute_psi
from src.monitoring.mlflow_tracker import load_mlflow_summary, log_all_experiments

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_mlflow_tracker_logs_and_is_idempotent(tmp_path: Path) -> None:
    reports_dir = PROJECT_ROOT / "reports"
    mlruns_dir = tmp_path / "mlruns"

    first = log_all_experiments(reports_dir=reports_dir, mlruns_dir=mlruns_dir)
    assert first["logged_count"] > 0
    assert "cartiq_purchase_intent" in first["experiments"]
    assert "cartiq_recommender" in first["experiments"]

    second = log_all_experiments(reports_dir=reports_dir, mlruns_dir=mlruns_dir)
    assert second["logged_count"] == 0
    assert second["skipped_existing_count"] == first["logged_count"]

    summary = load_mlflow_summary(mlruns_dir)
    assert len(summary) == first["logged_count"]
    run_names = {r["run_name"] for r in summary}
    assert "phase8_holdout_lgbm_selected_calibrated" in run_names
    assert "phase8_holdout_hybrid_full_tuned" in run_names


def test_psi_drift_detection_stable_and_shifted() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=10.0, scale=2.0, size=2000)
    cur_same = rng.normal(loc=10.0, scale=2.0, size=2000)
    cur_shifted = rng.normal(loc=14.0, scale=2.0, size=2000)

    stable_res = compute_psi(ref, cur_same)
    assert stable_res["psi"] < 0.10
    assert stable_res["status"] == "stable"

    drift_res = compute_psi(ref, cur_shifted)
    assert drift_res["psi"] >= 0.25
    assert drift_res["status"] == "significant_drift"
    assert drift_res["mean_shift_z"] > 1.0

    # Constant edge case should not fail
    const_res = compute_psi(np.ones(50), np.ones(30))
    assert const_res["psi"] == 0.0

    ref_df = pd.DataFrame({"event_count": ref, "price_bucket": rng.integers(1, 10, size=2000)})
    cur_df = pd.DataFrame({"event_count": cur_shifted, "price_bucket": rng.integers(1, 10, size=2000)})
    report = compute_feature_drift_report(ref_df, cur_df)
    assert report["n_features_checked"] == 2
    assert report["overall_status"] == "significant_drift"
    assert report["features"][0]["feature"] == "event_count"


def test_ft_plotly_chart_builders() -> None:
    shap_fig = make_shap_deviation_chart(
        [
            {"feature": "target_product_price_bucket", "shap_value": -0.18},
            {"feature": "target_product_interest_ratio", "shap_value": 0.34},
        ],
        predicted_probability=0.41,
    )
    assert isinstance(shap_fig, go.Figure)
    assert shap_fig.layout.paper_bgcolor == PALETTE["surface"]
    assert len(shap_fig.data) == 1

    rank_fig = make_model_ranking_chart(
        [{"model_name": "baseline", "roc_auc": 0.65}, {"model_name": "lgbm_selected_calibrated", "roc_auc": 0.7045}],
        metric_key="roc_auc",
        metric_label="ROC-AUC",
        title="Model Ranking",
        subtitle="Holdout test",
    )
    assert isinstance(rank_fig, go.Figure)

    cal_fig = make_calibration_curve_chart(
        [{"mean_predicted_prob": 0.15, "observed_positive_rate": 0.14, "count": 1000}],
        ece=0.0057,
    )
    assert len(cal_fig.data) == 2

    ablation_fig = make_ablation_progression_chart(
        [{"ablation_name": "session_only", "num_raw_features": 11, "roc_auc": 0.658, "pr_auc": 0.343}]
    )
    assert len(ablation_fig.data) == 2

    trade_fig = make_recommender_tradeoff_chart(
        [{"model_name": "hybrid_full_tuned", "metrics": {"coverage_at_20": 0.7167, "mrr_at_20": 0.1653}}]
    )
    assert len(trade_fig.data) == 1

    rec_fig = make_recommendation_scores_chart(
        [{"rank": 1, "product_sku_hash": "abc123def456", "score": 0.91}],
        method="hybrid",
    )
    assert len(rec_fig.data) == 1

    psi_fig = make_psi_drift_chart([{"feature": "event_count", "psi": 0.31}])
    assert len(psi_fig.data) == 1

    prob_fig = make_probability_distribution_chart([0.1, 0.25, 0.6], threshold=0.25)
    assert len(prob_fig.data) == 1


def test_api_client_handles_unreachable_backend() -> None:
    client = CartIQAPIClient(base_url="http://127.0.0.1:59999", timeout=0.5)
    res = client.health()
    assert res.ok is False
    assert res.status_code is None
    assert "Cannot reach FastAPI backend" in (res.error or "")


def test_streamlit_pages_and_deployment_files_compile_and_exist() -> None:
    app_files = [
        PROJECT_ROOT / "app" / "Home.py",
        PROJECT_ROOT / "app" / "api_client.py",
        PROJECT_ROOT / "app" / "charts.py",
        PROJECT_ROOT / "app" / "ui_helpers.py",
        PROJECT_ROOT / "app" / "pages" / "1_purchase_prediction.py",
        PROJECT_ROOT / "app" / "pages" / "2_recommendations.py",
        PROJECT_ROOT / "app" / "pages" / "3_model_performance.py",
        PROJECT_ROOT / "app" / "pages" / "4_monitoring.py",
    ]
    for path in app_files:
        assert path.exists(), f"Missing {path}"
        py_compile.compile(str(path), doraise=True)

    for deploy_file in (
        PROJECT_ROOT / "Dockerfile",
        PROJECT_ROOT / ".dockerignore",
        PROJECT_ROOT / "docker-compose.yml",
        PROJECT_ROOT / ".github" / "workflows" / "ci.yml",
        PROJECT_ROOT / ".streamlit" / "config.toml",
    ):
        assert deploy_file.exists(), f"Missing deployment file {deploy_file}"

    dockerfile_text = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "libgomp1" in dockerfile_text
    assert "uvicorn" in dockerfile_text and "api.main:app" in dockerfile_text
