"""Purchase-intent single and batch prediction endpoints."""

from __future__ import annotations

import csv
import io

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from api.schemas.requests import BatchPurchaseRequest, PurchasePredictRequest
from api.schemas.responses import BatchPurchaseResponse, PurchasePredictResponse
from src.models.purchase_intent.features import ALL_FEATURE_COLUMNS

router = APIRouter(prefix="/predict", tags=["purchase_intent"])

MAX_CSV_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_BATCH_ROWS = 5000


@router.post("/purchase", response_model=PurchasePredictResponse)
def predict_purchase(payload: PurchasePredictRequest, request: Request) -> PurchasePredictResponse:
    service = request.app.state.model_service
    if not service.is_ready:
        raise HTTPException(status_code=503, detail="Purchase intent model unavailable")

    thresh = service.resolve_threshold(payload.threshold_mode, payload.threshold)
    try:
        if payload.events is not None:
            result = service.predict_purchase_from_events(
                events=[ev.model_dump() for ev in payload.events],
                checkpoint=payload.checkpoint,
                threshold=thresh,
                include_explanation=payload.include_explanation,
            )
        else:
            assert payload.features is not None
            cp = payload.checkpoint if payload.checkpoint is not None else int(payload.features.get("events_after_first_add", 0))
            if cp not in (0, 2, 4, 6, 8, 10):
                raise ValueError(f"Unsupported checkpoint: {cp}")
            result = service.predict_purchase_from_features(
                features=payload.features,
                checkpoint=cp,
                threshold=thresh,
                include_explanation=payload.include_explanation,
            )
        return PurchasePredictResponse(**result)
    except ValueError as exc:
        service.monitor.log_event("error", {"endpoint": "/predict/purchase", "detail": str(exc)})
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/batch", response_model=BatchPurchaseResponse)
def predict_batch_json(payload: BatchPurchaseRequest, request: Request) -> BatchPurchaseResponse:
    service = request.app.state.model_service
    if not service.is_ready:
        raise HTTPException(status_code=503, detail="Purchase intent model unavailable")

    thresh = service.resolve_threshold(payload.threshold_mode, payload.threshold)
    result = service.predict_purchase_batch(payload.rows, threshold=thresh)
    return BatchPurchaseResponse(**result)


@router.post("/batch/csv", response_model=BatchPurchaseResponse)
async def predict_batch_csv(
    request: Request,
    file: UploadFile = File(...),
    threshold_mode: str = Query(default="operational", pattern="^(operational|benchmark)$"),
    threshold: float | None = Query(default=None, ge=0.01, le=0.99),
) -> BatchPurchaseResponse:
    service = request.app.state.model_service
    if not service.is_ready:
        raise HTTPException(status_code=503, detail="Purchase intent model unavailable")

    raw_bytes = await file.read(MAX_CSV_BYTES + 1)
    if len(raw_bytes) > MAX_CSV_BYTES:
        raise HTTPException(status_code=413, detail=f"CSV upload exceeds {MAX_CSV_BYTES} byte limit")
    if not raw_bytes.strip():
        raise HTTPException(status_code=422, detail="Uploaded CSV file is empty")

    text = raw_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise HTTPException(status_code=422, detail="Uploaded CSV is missing a header row")

    known_cols = set(ALL_FEATURE_COLUMNS)
    present_known = known_cols.intersection(reader.fieldnames)
    if not present_known:
        raise HTTPException(
            status_code=422,
            detail="CSV header contains none of the expected CartIQ feature columns",
        )

    rows: list[dict] = []
    for r in reader:
        if len(rows) >= MAX_BATCH_ROWS:
            raise HTTPException(status_code=413, detail=f"Batch row count exceeds {MAX_BATCH_ROWS} row limit")
        cleaned = {k: (None if v == "" else v) for k, v in r.items()}
        rows.append(cleaned)

    if not rows:
        raise HTTPException(status_code=422, detail="Uploaded CSV contains header only (0 data rows)")

    thresh = service.resolve_threshold(threshold_mode, threshold)
    result = service.predict_purchase_batch(rows, threshold=thresh)
    return BatchPurchaseResponse(**result)
