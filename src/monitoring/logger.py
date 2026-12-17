"""Lightweight JSONL inference & service monitoring logger (no PII or raw session leakage)."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class InferenceMonitorLogger:
    """Thread-safe JSONL logger for prediction distributions, unseen SKUs, and latencies."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self._lock = threading.Lock()

    def log_event(self, event_type: str, payload: dict[str, Any]) -> None:
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            **payload,
        }
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

    def summarize(self, max_recent: int = 2000) -> dict[str, Any]:
        """Return aggregate monitoring statistics from recent JSONL records."""
        if not self.log_path.exists():
            return {
                "total_events": 0,
                "purchase_predictions": 0,
                "batch_requests": 0,
                "recommendation_requests": 0,
                "errors": 0,
                "mean_purchase_probability": None,
                "positive_prediction_rate": None,
                "mean_latency_ms": None,
                "unseen_sku_rate": None,
            }

        with self._lock:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()[-max_recent:]

        records = [json.loads(line) for line in lines if line.strip()]
        latencies = [r["latency_ms"] for r in records if "latency_ms" in r]
        p_events = [r for r in records if r.get("event_type") == "purchase_predict"]
        b_events = [r for r in records if r.get("event_type") == "purchase_batch"]
        r_events = [r for r in records if r.get("event_type") == "recommend_session"]
        err_events = [r for r in records if r.get("event_type") == "error"]

        probs = [r["predicted_probability"] for r in p_events if "predicted_probability" in r]
        preds = [r["binary_prediction"] for r in p_events if "binary_prediction" in r]
        unseen_ratios = [r["unseen_prefix_sku_ratio"] for r in r_events if "unseen_prefix_sku_ratio" in r]

        return {
            "total_events": len(records),
            "purchase_predictions": len(p_events),
            "batch_requests": len(b_events),
            "recommendation_requests": len(r_events),
            "errors": len(err_events),
            "mean_purchase_probability": round(sum(probs) / len(probs), 4) if probs else None,
            "positive_prediction_rate": round(sum(preds) / len(preds), 4) if preds else None,
            "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "unseen_sku_rate": round(sum(unseen_ratios) / len(unseen_ratios), 4) if unseen_ratios else None,
        }
