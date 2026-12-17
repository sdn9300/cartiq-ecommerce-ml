"""Automated API integration tests for CartIQ FastAPI inference service."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_EXIST = (PROJECT_ROOT / "models" / "purchase_intent" / "selected_model.joblib").exists() and (
    PROJECT_ROOT / "models" / "recommender" / "hybrid_recommender.joblib"
).exists()


def test_health_returns_503_when_artifacts_missing(tmp_path: Path) -> None:
    app = create_app(
        models_root=tmp_path / "missing_models",
        catalog_parquet=tmp_path / "missing_dim.parquet",
        monitor_log_path=tmp_path / "logs" / "events.jsonl",
    )
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 503
        assert resp.json()["detail"]["models_loaded"] is False


def test_strict_startup_aborts_on_missing_artifacts(tmp_path: Path) -> None:
    app = create_app(
        models_root=tmp_path / "missing_models",
        fail_on_missing_artifacts=True,
    )
    with pytest.raises(RuntimeError, match="CartIQ startup aborted"):
        with TestClient(app):
            pass


@pytest.mark.skipif(not MODELS_EXIST, reason="Trained model artifacts not found")
def test_live_api_endpoints_end_to_end(tmp_path: Path) -> None:
    app = create_app(monitor_log_path=tmp_path / "logs" / "inference_events.jsonl")
    with TestClient(app) as client:
        # 1. Health & Model Info
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["models_loaded"] is True

        info = client.get("/model/info")
        assert info.status_code == 200
        info_data = info.json()
        assert info_data["purchase_intent"]["model_version"] == "purchase_intent_v1.0.0"
        assert info_data["recommender"]["vocab_size"] > 0

        # 2. Purchase prediction from raw session events (T0 and T2)
        sku = "d5157f8bc52965390fa21ad5842a8502bc3eb8b0930f3f8eafbc503f4012f69c"
        events = [
            {
                "session_id_hash": "api_s1",
                "event_type": "event_product",
                "product_action": "detail",
                "product_sku_hash": sku,
                "server_timestamp_epoch_ms": 1_550_885_210_000,
            },
            {
                "session_id_hash": "api_s1",
                "event_type": "event_product",
                "product_action": "add",
                "product_sku_hash": sku,
                "server_timestamp_epoch_ms": 1_550_885_215_000,
            },
            {
                "session_id_hash": "api_s1",
                "event_type": "pageview",
                "product_action": "",
                "server_timestamp_epoch_ms": 1_550_885_220_000,
            },
            {
                "session_id_hash": "api_s1",
                "event_type": "pageview",
                "product_action": "",
                "server_timestamp_epoch_ms": 1_550_885_225_000,
            },
        ]
        pred_resp = client.post(
            "/predict/purchase",
            json={"events": events, "checkpoint": 2, "threshold_mode": "operational"},
        )
        assert pred_resp.status_code == 200
        pred_data = pred_resp.json()
        assert 0.0 <= pred_data["predicted_probability"] <= 1.0
        assert pred_data["checkpoint"] == 2
        assert pred_data["explanation"] is not None
        assert len(pred_data["explanation"]["top_contributions"]) == 8

        # Unsupported checkpoint -> 422
        bad_cp = client.post(
            "/predict/purchase",
            json={"events": events, "checkpoint": 3},
        )
        assert bad_cp.status_code == 422

        # 3. Direct features prediction + Batch JSON + Batch CSV
        feat_payload = {"event_count": 5, "unique_products_viewed": 2, "target_product_price_bucket": 6}
        feat_resp = client.post(
            "/predict/purchase",
            json={"features": feat_payload, "checkpoint": 0, "include_explanation": False},
        )
        assert feat_resp.status_code == 200
        assert feat_resp.json()["explanation"] is None

        batch_resp = client.post(
            "/predict/batch",
            json={"rows": [feat_payload, {"event_count": 12, "remove_count": 1}]},
        )
        assert batch_resp.status_code == 200
        assert batch_resp.json()["count"] == 2

        csv_content = "event_count,unique_products_viewed,target_product_price_bucket\n5,2,6\n10,4,3\n"
        csv_resp = client.post(
            "/predict/batch/csv",
            files={"file": ("batch.csv", csv_content.encode("utf-8"), "text/csv")},
        )
        assert csv_resp.status_code == 200
        assert csv_resp.json()["count"] == 2

        bad_csv = client.post(
            "/predict/batch/csv",
            files={"file": ("bad.csv", b"unknown_col1,unknown_col2\n1,2\n", "text/csv")},
        )
        assert bad_csv.status_code == 422

        # 4. Recommendation endpoints (hybrid, cf, popularity, cold-start+search)
        hyb_resp = client.post(
            "/recommend/session",
            json={
                "prefix_skus": [sku],
                "prefix_actions": ["detail"],
                "query_vector": [0.1] * 50,
                "top_k": 10,
                "method": "hybrid",
            },
        )
        assert hyb_resp.status_code == 200
        hyb_data = hyb_resp.json()
        assert len(hyb_data["top_5_skus"]) == 5
        assert len(hyb_data["top_10_skus"]) == 10
        assert len(hyb_data["recommendations"]) == 10

        bad_vec = client.post(
            "/recommend/session",
            json={"prefix_skus": [], "query_vector": [0.1, 0.2], "top_k": 5},
        )
        assert bad_vec.status_code == 422

        # 5. Monitoring summary reflects logged API requests
        mon = client.get("/monitoring/summary")
        assert mon.status_code == 200
        mon_data = mon.json()
        assert mon_data["purchase_predictions"] >= 2
        assert mon_data["batch_requests"] >= 2
        assert mon_data["recommendation_requests"] >= 1
