"""Pydantic v2 request validation contracts for CartIQ inference endpoints."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ALLOWED_CHECKPOINTS = frozenset({0, 2, 4, 6, 8, 10})


class SessionEventInput(BaseModel):
    """Single timeline event for raw-session purchase intent prediction."""

    session_id_hash: str = Field(default="api_session", min_length=1)
    event_type: Literal["pageview", "event_product", "event", "search"] = "pageview"
    product_action: Literal["", "detail", "add", "purchase", "remove"] = ""
    product_sku_hash: str = ""
    server_timestamp_epoch_ms: int = Field(..., gt=0)
    hashed_url: str = ""
    is_search: bool = False
    is_paired_pdp_pageview: bool = False
    returned_products: list[str] = Field(default_factory=list)
    clicked_products: list[str] = Field(default_factory=list)
    query_vector: list[float] | None = None

    @field_validator("query_vector")
    @classmethod
    def _validate_event_qvec(cls, v: list[float] | None) -> list[float] | None:
        if v is None:
            return None
        if len(v) != 50 or any(not math.isfinite(x) for x in v):
            raise ValueError("query_vector must contain 50 finite float values")
        return v


class PurchasePredictRequest(BaseModel):
    """Request body for POST /predict/purchase (accepts either raw events or precomputed features)."""

    events: list[SessionEventInput] | None = None
    features: dict[str, Any] | None = None
    checkpoint: int | None = None
    threshold_mode: Literal["operational", "benchmark"] = "operational"
    threshold: float | None = Field(default=None, ge=0.01, le=0.99)
    include_explanation: bool = True

    @field_validator("checkpoint")
    @classmethod
    def _validate_checkpoint(cls, v: int | None) -> int | None:
        if v is not None and v not in ALLOWED_CHECKPOINTS:
            raise ValueError(f"Unsupported checkpoint {v}; allowed: {sorted(ALLOWED_CHECKPOINTS)}")
        return v

    @model_validator(mode="after")
    def _check_payload_mode(self) -> "PurchasePredictRequest":
        if (self.events is None and self.features is None) or (
            self.events is not None and self.features is not None
        ):
            raise ValueError("Provide exactly one of 'events' or 'features'")
        if self.events is not None and len(self.events) == 0:
            raise ValueError("'events' must contain at least one event")
        return self


class BatchPurchaseRequest(BaseModel):
    """JSON batch request for POST /predict/batch."""

    rows: list[dict[str, Any]] = Field(..., min_length=1, max_length=5000)
    threshold_mode: Literal["operational", "benchmark"] = "operational"
    threshold: float | None = Field(default=None, ge=0.01, le=0.99)


class SessionRecommendRequest(BaseModel):
    """Request body for POST /recommend/session."""

    prefix_skus: list[str] = Field(default_factory=list, max_length=200)
    prefix_actions: list[Literal["detail", "add", "purchase", "remove", ""]] | None = None
    query_vector: list[float] | None = None
    top_k: int = Field(default=10, ge=1, le=20)
    method: Literal["hybrid", "cf", "popularity"] = "hybrid"

    @field_validator("query_vector")
    @classmethod
    def _validate_query_vector(cls, v: list[float] | None) -> list[float] | None:
        if v is None:
            return None
        if len(v) != 50 or any(not math.isfinite(x) for x in v):
            raise ValueError("query_vector must contain exactly 50 finite floats")
        return v

    @model_validator(mode="after")
    def _validate_actions_len(self) -> "SessionRecommendRequest":
        if self.prefix_actions is not None and len(self.prefix_actions) != len(self.prefix_skus):
            raise ValueError("prefix_actions length must match prefix_skus length when provided")
        return self
