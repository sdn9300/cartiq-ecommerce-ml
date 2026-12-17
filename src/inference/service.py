"""Unified model loading, feature alignment, inference, and SHAP explanation service."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

from src.features.target_construction import (
    BrowsingEvent,
    ProductMetadata,
    extract_cart_snapshots,
    normalize_unit_vector,
)
from src.models.purchase_intent.explain import explain_local_instance
from src.models.purchase_intent.features import (
    ALL_FEATURE_COLUMNS,
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
)
from src.models.recommender.advanced import (
    HybridRecommender,
    _rowwise_max_normalize,
    _score_search_queries,
    _score_sparse_prefix_queries,
)
from src.models.recommender.baselines import PopularityRecommender, SparseItemItemCFRecommender
from src.monitoring.logger import InferenceMonitorLogger


class CartIQModelService:
    """Manages loaded CartIQ models, catalog metadata, and thread-safe inference."""

    def __init__(
        self,
        models_root: Path,
        catalog_parquet: Path | None = None,
        monitor_log_path: Path | None = None,
    ) -> None:
        self.models_root = models_root
        self.catalog_parquet = catalog_parquet
        self.monitor = InferenceMonitorLogger(
            monitor_log_path or (models_root.parent / "logs" / "inference_events.jsonl")
        )

        self.purchase_model = None
        self.purchase_metadata: dict[str, Any] = {}
        self.hybrid_recommender: HybridRecommender | None = None
        self.cf_recommender: SparseItemItemCFRecommender | None = None
        self.popularity_recommender: PopularityRecommender | None = None

        self.catalog_display: dict[str, dict[str, Any]] = {}
        self.catalog_lookup: dict[str, ProductMetadata] = {}
        self.load_errors: list[str] = []
        self.loaded_at_utc: str | None = None

    @property
    def is_ready(self) -> bool:
        return (
            self.purchase_model is not None
            and self.hybrid_recommender is not None
            and len(self.load_errors) == 0
        )

    def load(self) -> None:
        """Load all model artifacts and catalog lookup; record errors instead of silent fallbacks."""
        self.load_errors.clear()
        pi_path = self.models_root / "purchase_intent" / "selected_model.joblib"
        pi_meta_path = self.models_root / "purchase_intent" / "selected_model_metadata.json"
        hyb_path = self.models_root / "recommender" / "hybrid_recommender.joblib"
        cf_path = self.models_root / "recommender" / "item_item_cf.joblib"
        pop_path = self.models_root / "recommender" / "popularity_baseline.joblib"

        for label, path in (
            ("purchase_intent_model", pi_path),
            ("purchase_intent_metadata", pi_meta_path),
            ("hybrid_recommender", hyb_path),
        ):
            if not path.exists():
                self.load_errors.append(f"Missing required artifact ({label}): {path}")

        if self.load_errors:
            return

        try:
            self.purchase_model = joblib.load(pi_path)
            self.purchase_metadata = json.loads(pi_meta_path.read_text(encoding="utf-8"))
            self.hybrid_recommender = joblib.load(hyb_path)
            self.cf_recommender = joblib.load(cf_path) if cf_path.exists() else None
            self.popularity_recommender = joblib.load(pop_path) if pop_path.exists() else None
        except Exception as exc:  # noqa: BLE001 - surface corrupt artifacts explicitly
            self.purchase_model = None
            self.hybrid_recommender = None
            self.load_errors.append(f"Corrupt or incompatible model artifact: {exc}")
            return

        if self.catalog_parquet is not None and self.catalog_parquet.exists():
            try:
                self._load_catalog(self.catalog_parquet)
            except Exception as exc:  # noqa: BLE001
                self.load_errors.append(f"Failed loading catalog metadata: {exc}")
                return

        self.loaded_at_utc = datetime.now(timezone.utc).isoformat()

    def _load_catalog(self, catalog_pq: Path) -> None:
        table = pq.read_table(
            catalog_pq,
            columns=[
                "product_sku_hash",
                "category_hash",
                "category_level_1",
                "price_bucket",
                "has_any_metadata",
                "has_description_vector",
                "has_image_vector",
                "description_vector",
            ],
        )
        display_map: dict[str, dict[str, Any]] = {}
        meta_map: dict[str, ProductMetadata] = {}
        for row in table.to_pylist():
            sku = row["product_sku_hash"]
            display_map[sku] = {
                "category_hash": row["category_hash"],
                "price_bucket": int(row["price_bucket"]) if row["price_bucket"] is not None else None,
                "has_metadata": bool(row["has_any_metadata"]),
            }
            meta_map[sku] = ProductMetadata(
                category_level_1=row["category_level_1"],
                price_bucket=row["price_bucket"],
                has_any_metadata=bool(row["has_any_metadata"]),
                has_description_vector=bool(row["has_description_vector"]),
                has_image_vector=bool(row["has_image_vector"]),
                description_unit_vector=normalize_unit_vector(row["description_vector"]),
            )
        self.catalog_display = display_map
        self.catalog_lookup = meta_map

    def resolve_threshold(self, threshold_mode: str = "operational", explicit_threshold: float | None = None) -> float:
        if explicit_threshold is not None:
            return float(explicit_threshold)
        recs = self.purchase_metadata.get("recommended_thresholds", {})
        if threshold_mode == "benchmark":
            return float(recs.get("coveo_benchmark_threshold", 0.50))
        return float(recs.get("operational_f1_threshold", 0.25))

    def _prepare_feature_df(self, rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
        normalized: list[dict[str, Any]] = []
        for row in rows:
            item: dict[str, Any] = {}
            for col in ALL_FEATURE_COLUMNS:
                val = row.get(col)
                if col in NUMERIC_FEATURES or col in BOOLEAN_FEATURES:
                    item[col] = np.nan if val is None else float(val)
                else:
                    item[col] = None if val is None else str(val)
            normalized.append(item)
        df = pd.DataFrame(normalized, columns=list(ALL_FEATURE_COLUMNS))
        for col in NUMERIC_FEATURES + BOOLEAN_FEATURES:
            df[col] = df[col].astype("float32")
        for col in CATEGORICAL_FEATURES:
            df[col] = df[col].astype("object")
        return df

    def predict_purchase_from_features(
        self,
        features: Mapping[str, Any],
        checkpoint: int = 0,
        threshold: float = 0.25,
        include_explanation: bool = True,
    ) -> dict[str, Any]:
        if not self.is_ready or self.purchase_model is None:
            raise RuntimeError("Purchase intent model is not loaded")

        t0 = time.perf_counter()
        merged = dict(features)
        merged.setdefault("events_after_first_add", checkpoint)
        df = self._prepare_feature_df([merged])
        prob = float(self.purchase_model.predict_proba(df)[0, 1])
        pred = int(prob >= threshold)
        explanation = (
            explain_local_instance(self.purchase_model, df, top_k=8)
            if include_explanation
            else None
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        self.monitor.log_event(
            "purchase_predict",
            {
                "checkpoint": int(checkpoint),
                "predicted_probability": round(prob, 6),
                "binary_prediction": pred,
                "threshold_used": threshold,
                "latency_ms": latency_ms,
            },
        )
        return {
            "predicted_probability": round(prob, 6),
            "binary_prediction": pred,
            "threshold_used": threshold,
            "checkpoint": int(checkpoint),
            "model_version": self.purchase_metadata.get("model_version", "unknown"),
            "model_name": self.purchase_metadata.get("selected_model_name", "unknown"),
            "inference_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "behavioral_features": {k: merged.get(k) for k in ALL_FEATURE_COLUMNS if k in merged},
            "explanation": explanation,
        }

    def predict_purchase_from_events(
        self,
        events: Sequence[Mapping[str, Any]],
        checkpoint: int | None = None,
        threshold: float = 0.25,
        include_explanation: bool = True,
    ) -> dict[str, Any]:
        if not events:
            raise ValueError("Session events list must be non-empty")

        timeline: list[BrowsingEvent] = []
        for idx, ev in enumerate(events):
            sku = (ev.get("product_sku_hash") or "").strip()
            meta = self.catalog_lookup.get(sku) if sku else None
            is_search = bool(ev.get("is_search", False))
            qvec = normalize_unit_vector(ev.get("query_vector")) if is_search else None
            timeline.append(
                BrowsingEvent(
                    session_id_hash=str(ev.get("session_id_hash") or "api_session"),
                    event_type=str(ev.get("event_type") or ("search" if is_search else "pageview")),
                    product_action=str(ev.get("product_action") or ""),
                    product_sku_hash=sku,
                    server_timestamp_epoch_ms=int(ev["server_timestamp_epoch_ms"]),
                    hashed_url=str(ev.get("hashed_url") or ""),
                    source_record_number=idx,
                    is_search=is_search,
                    is_paired_pdp_pageview=bool(ev.get("is_paired_pdp_pageview", False)),
                    category_level_1=meta.category_level_1 if meta else None,
                    search_returned_products=tuple(ev.get("returned_products") or ()),
                    search_clicked_products=tuple(ev.get("clicked_products") or ()),
                    query_unit_vector=qvec,
                )
            )

        outcome = extract_cart_snapshots(
            timeline,
            checkpoints=(0, 2, 4, 6, 8, 10),
            catalog_lookup=self.catalog_lookup,
        )
        if outcome.exclusion_reason is not None or not outcome.snapshots:
            raise ValueError(
                f"Cannot generate cart prediction from events: {outcome.exclusion_reason or 'no valid pre-purchase checkpoint'}"
            )

        if checkpoint is not None:
            matched = [s for s in outcome.snapshots if s.checkpoint == checkpoint]
            if not matched:
                available = [s.checkpoint for s in outcome.snapshots]
                raise ValueError(
                    f"Requested checkpoint T{checkpoint} is unavailable for this event prefix; available: {available}"
                )
            chosen = matched[0]
        else:
            chosen = outcome.snapshots[-1]

        return self.predict_purchase_from_features(
            features=chosen.features,
            checkpoint=chosen.checkpoint,
            threshold=threshold,
            include_explanation=include_explanation,
        )

    def predict_purchase_batch(
        self,
        rows: Sequence[Mapping[str, Any]],
        threshold: float = 0.25,
    ) -> dict[str, Any]:
        if not self.is_ready or self.purchase_model is None:
            raise RuntimeError("Purchase intent model is not loaded")
        if not rows:
            raise ValueError("Batch payload is empty")

        t0 = time.perf_counter()
        df = self._prepare_feature_df(rows)
        probs = self.purchase_model.predict_proba(df)[:, 1]
        preds = (probs >= threshold).astype(int)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        items = [
            {
                "row_index": i,
                "predicted_probability": round(float(probs[i]), 6),
                "binary_prediction": int(preds[i]),
            }
            for i in range(len(rows))
        ]
        self.monitor.log_event(
            "purchase_batch",
            {
                "row_count": len(rows),
                "mean_probability": round(float(np.mean(probs)), 6),
                "positive_rate": round(float(np.mean(preds)), 6),
                "latency_ms": latency_ms,
            },
        )
        return {
            "count": len(items),
            "threshold_used": threshold,
            "model_version": self.purchase_metadata.get("model_version", "unknown"),
            "inference_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "predictions": items,
        }

    def recommend_for_session(
        self,
        prefix_skus: Sequence[str],
        prefix_actions: Sequence[str] | None = None,
        query_vector: Sequence[float] | None = None,
        top_k: int = 10,
        method: str = "hybrid",
    ) -> dict[str, Any]:
        if not self.is_ready or self.hybrid_recommender is None:
            raise RuntimeError("Recommender model is not loaded")

        t0 = time.perf_counter()
        hyb = self.hybrid_recommender
        unseen_cnt = sum(1 for s in prefix_skus if s not in hyb.sku_to_idx)
        unseen_ratio = unseen_cnt / len(prefix_skus) if prefix_skus else 0.0

        scored_items: list[tuple[str, float]] = []
        if method == "popularity":
            fb = self.popularity_recommender.ranked_skus if self.popularity_recommender else hyb.popularity_fallback
            scored_items = [(sku, round(1.0 / (rank + 1), 6)) for rank, sku in enumerate(fb[:top_k])]
            model_version = "recommender_popularity_v1.0.0"
        elif method in ("hybrid", "cf"):
            n_items = len(hyb.idx_to_sku)
            total_scores = sparse.csr_matrix((1, n_items), dtype=np.float32)
            acts = [prefix_actions] if prefix_actions is not None else None
            if method == "cf":
                s_b = _score_sparse_prefix_queries([prefix_skus], acts, hyb.sku_to_idx, hyb.behav_matrix)
                total_scores = _rowwise_max_normalize(s_b)
                model_version = "recommender_cf_v1.0.0"
            else:
                if hyb.alpha_behaviour > 0:
                    s_b = _score_sparse_prefix_queries([prefix_skus], acts, hyb.sku_to_idx, hyb.behav_matrix)
                    total_scores = total_scores + (hyb.alpha_behaviour * _rowwise_max_normalize(s_b))
                if hyb.beta_content > 0:
                    s_d = _score_sparse_prefix_queries([prefix_skus], acts, hyb.sku_to_idx, hyb.desc_sim_matrix)
                    s_i = _score_sparse_prefix_queries([prefix_skus], acts, hyb.sku_to_idx, hyb.img_sim_matrix)
                    w_i = hyb.image_weight_within_content
                    s_c = ((1.0 - w_i) * s_d) + (w_i * s_i)
                    total_scores = total_scores + (hyb.beta_content * _rowwise_max_normalize(s_c))
                if hyb.gamma_search > 0 and query_vector is not None:
                    s_q = _score_search_queries(
                        [query_vector],
                        hyb.desc_unit_matrix,
                        hyb.desc_valid_mask,
                        search_projection=hyb.search_projection,
                        top_k=40,
                    )
                    total_scores = total_scores + (hyb.gamma_search * _rowwise_max_normalize(s_q))
                model_version = "recommender_hybrid_v1.0.0"

            row_coo = total_scores.tocsr()
            if row_coo.nnz > 0:
                idx = row_coo.indices
                vals = row_coo.data
                order = np.argsort(vals)[::-1][:top_k]
                scored_items = [(hyb.idx_to_sku[int(idx[o])], round(float(vals[o]), 6)) for o in order]

            if len(scored_items) < top_k:
                seen = {s for s, _ in scored_items}
                for fb in hyb.popularity_fallback:
                    if fb not in seen:
                        scored_items.append((fb, 0.0))
                        seen.add(fb)
                        if len(scored_items) >= top_k:
                            break
        else:
            raise ValueError(f"Unsupported recommendation method: {method!r}")

        recommendations = []
        for rank, (sku, score) in enumerate(scored_items[:top_k], start=1):
            cat_info = self.catalog_display.get(sku, {})
            recommendations.append(
                {
                    "rank": rank,
                    "product_sku_hash": sku,
                    "score": score,
                    "category_hash": cat_info.get("category_hash"),
                    "price_bucket": cat_info.get("price_bucket"),
                    "has_metadata": bool(cat_info.get("has_metadata", False)),
                }
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.monitor.log_event(
            "recommend_session",
            {
                "method": method,
                "prefix_len": len(prefix_skus),
                "has_query_vector": query_vector is not None,
                "unseen_prefix_sku_ratio": round(unseen_ratio, 4),
                "latency_ms": latency_ms,
            },
        )
        all_skus = [r["product_sku_hash"] for r in recommendations]
        return {
            "method": method,
            "model_version": model_version,
            "inference_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "top_5_skus": all_skus[:5],
            "top_10_skus": all_skus[:10],
            "recommendations": recommendations,
        }
