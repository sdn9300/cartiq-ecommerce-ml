"""Health, model-info, and monitoring endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from api.schemas.responses import HealthResponse, ModelInfoResponse
from src.models.purchase_intent.features import ALL_FEATURE_COLUMNS

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    service = request.app.state.model_service
    if not service.is_ready:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "unavailable",
                "models_loaded": False,
                "errors": service.load_errors,
            },
        )
    return HealthResponse(
        status="healthy",
        models_loaded=True,
        loaded_at_utc=service.loaded_at_utc,
        errors=[],
    )


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info(request: Request) -> ModelInfoResponse:
    service = request.app.state.model_service
    if not service.is_ready:
        raise HTTPException(status_code=503, detail="Model artifacts unavailable")

    hyb = service.hybrid_recommender
    return ModelInfoResponse(
        purchase_intent={
            "model_version": service.purchase_metadata.get("model_version"),
            "selected_model_name": service.purchase_metadata.get("selected_model_name"),
            "recommended_thresholds": service.purchase_metadata.get("recommended_thresholds"),
            "validation_performance": service.purchase_metadata.get("validation_performance"),
        },
        recommender={
            "model_version": "recommender_hybrid_v1.0.0",
            "vocab_size": len(hyb.idx_to_sku) if hyb else 0,
            "weights": {
                "alpha_behaviour": hyb.alpha_behaviour if hyb else None,
                "beta_content": hyb.beta_content if hyb else None,
                "gamma_search": hyb.gamma_search if hyb else None,
            },
        },
        feature_columns=list(ALL_FEATURE_COLUMNS),
        allowed_checkpoints=[0, 2, 4, 6, 8, 10],
        catalog_skus_loaded=len(service.catalog_display),
    )


@router.get("/monitoring/summary")
def monitoring_summary(request: Request) -> dict[str, Any]:
    service = request.app.state.model_service
    return service.monitor.summarize()
