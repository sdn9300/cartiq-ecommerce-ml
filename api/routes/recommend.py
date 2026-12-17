"""Session-based product recommendation endpoint."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from api.schemas.requests import SessionRecommendRequest
from api.schemas.responses import SessionRecommendResponse

router = APIRouter(prefix="/recommend", tags=["recommender"])


@router.post("/session", response_model=SessionRecommendResponse)
def recommend_session(payload: SessionRecommendRequest, request: Request) -> SessionRecommendResponse:
    service = request.app.state.model_service
    if not service.is_ready:
        raise HTTPException(status_code=503, detail="Recommender model unavailable")

    try:
        result = service.recommend_for_session(
            prefix_skus=payload.prefix_skus,
            prefix_actions=payload.prefix_actions,
            query_vector=payload.query_vector,
            top_k=payload.top_k,
            method=payload.method,
        )
        return SessionRecommendResponse(**result)
    except ValueError as exc:
        service.monitor.log_event("error", {"endpoint": "/recommend/session", "detail": str(exc)})
        raise HTTPException(status_code=422, detail=str(exc)) from exc
