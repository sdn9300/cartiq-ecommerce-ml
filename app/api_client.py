"""HTTP client wrapper for the CartIQ FastAPI inference service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx


DEFAULT_API_URL = "http://127.0.0.1:8000"


def get_api_base_url() -> str:
    return os.getenv("CARTIQ_API_URL", DEFAULT_API_URL).rstrip("/")


@dataclass
class APIResult:
    ok: bool
    status_code: int | None
    data: Any
    error: str | None = None


class CartIQAPIClient:
    """Thin resilient client for FastAPI endpoints with explicit unavailability handling."""

    def __init__(self, base_url: str | None = None, timeout: float = 15.0) -> None:
        self.base_url = (base_url or get_api_base_url()).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> APIResult:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.request(method, url, **kwargs)
            if 200 <= resp.status_code < 300:
                return APIResult(ok=True, status_code=resp.status_code, data=resp.json())
            try:
                detail = resp.json()
            except Exception:  # noqa: BLE001
                detail = resp.text
            return APIResult(
                ok=False,
                status_code=resp.status_code,
                data=None,
                error=f"HTTP {resp.status_code}: {detail}",
            )
        except httpx.RequestError as exc:
            return APIResult(
                ok=False,
                status_code=None,
                data=None,
                error=f"Cannot reach FastAPI backend at {self.base_url} ({exc}).",
            )

    def health(self) -> APIResult:
        return self._request("GET", "/health")

    def model_info(self) -> APIResult:
        return self._request("GET", "/model/info")

    def monitoring_summary(self) -> APIResult:
        return self._request("GET", "/monitoring/summary")

    def predict_purchase(self, payload: dict[str, Any]) -> APIResult:
        return self._request("POST", "/predict/purchase", json=payload)

    def predict_batch(self, payload: dict[str, Any]) -> APIResult:
        return self._request("POST", "/predict/batch", json=payload)

    def predict_batch_csv(
        self,
        csv_bytes: bytes,
        filename: str = "batch.csv",
        threshold_mode: str = "operational",
        threshold: float | None = None,
    ) -> APIResult:
        params: dict[str, Any] = {"threshold_mode": threshold_mode}
        if threshold is not None:
            params["threshold"] = threshold
        files = {"file": (filename, csv_bytes, "text/csv")}
        return self._request("POST", "/predict/batch/csv", params=params, files=files)

    def recommend_session(self, payload: dict[str, Any]) -> APIResult:
        return self._request("POST", "/recommend/session", json=payload)
