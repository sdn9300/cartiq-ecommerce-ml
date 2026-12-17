"""Pydantic v2 response schemas for CartIQ inference endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ShapContribution(BaseModel):
    feature: str
    transformed_value: float
    shap_value: float
    direction: str


class LocalExplanation(BaseModel):
    predicted_probability: float
    base_log_odds: float
    top_contributions: list[ShapContribution]


class PurchasePredictResponse(BaseModel):
    predicted_probability: float
    binary_prediction: int
    threshold_used: float
    checkpoint: int
    model_version: str
    model_name: str
    inference_timestamp_utc: str
    behavioral_features: dict[str, Any]
    explanation: LocalExplanation | None = None


class BatchPurchaseItem(BaseModel):
    row_index: int
    predicted_probability: float
    binary_prediction: int


class BatchPurchaseResponse(BaseModel):
    count: int
    threshold_used: float
    model_version: str
    inference_timestamp_utc: str
    predictions: list[BatchPurchaseItem]


class RecommendedItem(BaseModel):
    rank: int
    product_sku_hash: str
    score: float
    category_hash: str | None = None
    price_bucket: int | None = None
    has_metadata: bool


class SessionRecommendResponse(BaseModel):
    method: str
    model_version: str
    inference_timestamp_utc: str
    top_5_skus: list[str]
    top_10_skus: list[str]
    recommendations: list[RecommendedItem]


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    loaded_at_utc: str | None = None
    errors: list[str] = []


class ModelInfoResponse(BaseModel):
    purchase_intent: dict[str, Any]
    recommender: dict[str, Any]
    feature_columns: list[str]
    allowed_checkpoints: list[int]
    catalog_skus_loaded: int
