"""Grounded analytical, read-only SQL, and FastAPI inference tools for CartIQ Agent."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from app.api_client import CartIQAPIClient, get_api_base_url
from app.charts import (
    make_ablation_progression_chart,
    make_calibration_curve_chart,
    make_model_ranking_chart,
    make_psi_drift_chart,
    make_recommendation_scores_chart,
    make_recommender_tradeoff_chart,
    make_shap_deviation_chart,
)
from src.monitoring.drift import compute_feature_drift_report, load_reference_quantiles

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
GOLD_CART_PARQUET = PROJECT_ROOT / "data" / "gold" / "full" / "fact_cart_prediction.parquet"
GOLD_REC_PARQUET = PROJECT_ROOT / "data" / "gold" / "full" / "fact_recommendation_example.parquet"
SILVER_PRODUCT_PARQUET = PROJECT_ROOT / "data" / "silver" / "full" / "dim_product.parquet"

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|"
    r"COPY|EXPORT|IMPORT|PRAGMA|CALL|LOAD|INSTALL|SET|USE|VACUUM|"
    r"READ_PARQUET|READ_CSV|READ_JSON|GLOB|HTTPFS|PUT|REMOVE)\b",
    flags=re.IGNORECASE,
)

PRESET_FEATURES: dict[str, dict[str, Any]] = {
    "high_intent": {
        "event_count": 28,
        "non_paired_event_count": 19,
        "unique_products_viewed": 4,
        "product_detail_count": 12,
        "pageview_count": 11,
        "search_count": 2,
        "cart_item_count": 1,
        "unique_products_added": 1,
        "remove_count": 0,
        "elapsed_session_time_ms": 420000,
        "events_after_first_add": 6,
        "target_product_views": 4,
        "target_product_additions": 2,
        "target_product_remove_count": 0,
        "target_product_interest_ratio": 0.45,
        "target_product_price_bucket": 4,
        "search_returned_total": 18,
        "search_clicked_total": 3,
        "search_ctr": 0.167,
        "target_appeared_in_search_results": 1,
        "target_clicked_from_search": 1,
        "max_search_target_cosine_sim": 0.62,
        "mean_search_target_cosine_sim": 0.48,
        "time_to_first_add_ms": 140000,
        "time_since_first_add_ms": 280000,
        "time_since_last_product_ms": 4500,
        "time_since_prev_target_interaction_ms": 5000,
        "time_between_cart_events_ms": 30000,
        "target_views_per_session_event": 0.143,
        "has_search_before_first_add": 1,
        "repeated_target_detail_flag": 1,
        "distinct_categories_explored": 2,
        "target_removed_after_add_flag": 0,
        "target_product_has_metadata": 1,
        "target_product_has_desc_vec": 1,
        "target_product_has_img_vec": 1,
        "target_product_category_l1": "missing",
    },
    "low_intent": {
        "event_count": 35,
        "non_paired_event_count": 29,
        "unique_products_viewed": 14,
        "product_detail_count": 18,
        "pageview_count": 14,
        "search_count": 0,
        "cart_item_count": 1,
        "unique_products_added": 2,
        "remove_count": 1,
        "elapsed_session_time_ms": 780000,
        "events_after_first_add": 10,
        "target_product_views": 1,
        "target_product_additions": 1,
        "target_product_remove_count": 1,
        "target_product_interest_ratio": 0.06,
        "target_product_price_bucket": 9,
        "search_returned_total": 0,
        "search_clicked_total": 0,
        "search_ctr": 0.0,
        "target_appeared_in_search_results": 0,
        "target_clicked_from_search": 0,
        "time_to_first_add_ms": 50000,
        "time_since_first_add_ms": 730000,
        "time_since_last_product_ms": 180000,
        "time_since_prev_target_interaction_ms": 540000,
        "time_between_cart_events_ms": 95000,
        "target_views_per_session_event": 0.029,
        "has_search_before_first_add": 0,
        "repeated_target_detail_flag": 0,
        "distinct_categories_explored": 6,
        "target_removed_after_add_flag": 1,
        "target_product_has_metadata": 1,
        "target_product_has_desc_vec": 1,
        "target_product_has_img_vec": 1,
        "target_product_category_l1": "missing",
    },
}


def validate_readonly_sql(sql_query: str) -> str:
    """Validate that SQL is a single read-only SELECT/WITH statement against curated views."""
    cleaned = sql_query.strip()
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")
    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise ValueError("SQL comments (-- or /* */) are disallowed for safety.")
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are disallowed.")
    upper = cleaned.upper()
    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        raise ValueError("Only read-only SELECT or WITH queries are permitted.")
    match = FORBIDDEN_SQL_PATTERN.search(cleaned)
    if match:
        raise ValueError(f"Disallowed SQL keyword or function detected: {match.group(1)}")
    return cleaned


def _load_report(name: str, reports_dir: Path = REPORTS_DIR) -> dict[str, Any] | None:
    path = reports_dir / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def get_model_performance_metrics(
    scope: str = "all",
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Return verified evaluation, calibration, SHAP, ablation, or recommender metrics."""
    ev = _load_report("evaluation_report.json", reports_dir)
    p5 = _load_report("phase5_advanced_model_report.json", reports_dir)
    dq = _load_report("data_quality_report.json", reports_dir)
    if ev is None:
        return {
            "tool_name": "get_model_performance_metrics",
            "ok": False,
            "summary_text": "Evaluation report JSON not found in reports/.",
            "data": {},
            "table_rows": [],
            "charts": [],
        }

    scope_norm = scope.lower().strip()
    charts: list[Any] = []
    table_rows: list[dict[str, Any]] = []
    payload: dict[str, Any] = {"scope": scope_norm, "test_partition_summary": ev.get("test_partition_summary", {})}

    pi_hold = ev.get("purchase_intent_holdout", {})
    rec_hold = ev.get("recommender_holdout", {})

    if scope_norm in ("all", "purchase_intent", "calibration"):
        pi_models = pi_hold.get("models", [])
        sel_pi = next((m for m in pi_models if m.get("model_name") == "lgbm_selected_calibrated"), {})
        payload["purchase_intent_selected"] = {
            "roc_auc": sel_pi.get("roc_auc"),
            "pr_auc": sel_pi.get("pr_auc"),
            "log_loss": sel_pi.get("log_loss"),
            "brier_score": sel_pi.get("brier_score"),
            "ece": sel_pi.get("ece"),
            "capacity_precision": sel_pi.get("capacity_precision"),
            "at_benchmark_0_50": sel_pi.get("at_benchmark_threshold"),
            "at_operational_0_25": sel_pi.get("at_operational_threshold"),
            "bootstrap_95_cis": pi_hold.get("selected_model_bootstrap_95_cis"),
            "inference_benchmark": pi_hold.get("inference_benchmark"),
        }
        for m in pi_models:
            table_rows.append(
                {
                    "task": "purchase_intent",
                    "model_name": m["model_name"],
                    "roc_auc": m.get("roc_auc"),
                    "pr_auc": m.get("pr_auc"),
                    "ece": m.get("ece"),
                    "operational_f1": m.get("at_operational_threshold", {}).get("f1"),
                    "coveo_w_micro_f1": m.get("at_benchmark_threshold", {}).get("coveo_weighted_micro_f1"),
                }
            )
        if scope_norm == "calibration" and sel_pi.get("calibration_bins"):
            charts.append(
                make_calibration_curve_chart(
                    sel_pi["calibration_bins"],
                    ece=float(sel_pi.get("ece", 0.0)),
                    n_samples=int(ev.get("test_partition_summary", {}).get("purchase_intent_test_snapshots", 130531)),
                )
            )
        elif pi_models:
            charts.append(
                make_model_ranking_chart(
                    pi_models,
                    metric_key="pr_auc",
                    metric_label="Holdout PR-AUC",
                    title="Purchase Intent Holdout PR-AUC Comparison",
                    subtitle="Untouched test split (n = 130,531 snapshots)",
                )
            )

    if scope_norm in ("shap", "ablations"):
        if p5:
            top_shap = p5.get("shap_analysis", {}).get("global_top_features", [])[:10]
            payload["global_top_shap_features"] = top_shap
            for item in top_shap:
                table_rows.append(
                    {
                        "feature": item["feature"],
                        "mean_abs_shap": item["mean_abs_shap"],
                        "mean_shap_positive": item["mean_shap_positive_outcome"],
                        "mean_shap_negative": item["mean_shap_negative_outcome"],
                    }
                )
            if top_shap:
                shap_rank = [
                    {"model_name": str(r["feature"])[:34], "mean_abs_shap": float(r["mean_abs_shap"])}
                    for r in top_shap
                ]
                charts.append(
                    make_model_ranking_chart(
                        shap_rank,
                        metric_key="mean_abs_shap",
                        metric_label="Mean |SHAP| (log-odds)",
                        title="Top Global Purchase Intent Drivers (TreeSHAP)",
                        subtitle="Validation sample (n = 8,000)",
                        highlight_names=tuple(r["model_name"] for r in shap_rank[:3]),
                    )
                )
        ablations = ev.get("purchase_intent_ablations_val", [])
        if ablations:
            payload["purchase_intent_ablations_val"] = ablations
            charts.append(make_ablation_progression_chart(ablations))

    if scope_norm in ("all", "recommender"):
        rec_models = rec_hold.get("models", [])
        payload["recommender_holdout"] = [
            {
                "model_name": m["model_name"],
                "mrr_at_20": m["metrics"]["mrr_at_20"],
                "f1_at_20": m["metrics"]["f1_at_20"],
                "ndcg_at_20": m["metrics"]["ndcg_at_20"],
                "recall_at_20": m["metrics"]["recall_at_20"],
                "coverage_at_20": m["metrics"]["coverage_at_20"],
                "warm_mrr_at_20": m.get("warm_mrr_at_20"),
                "cold_start_with_search_mrr_at_20": m.get("cold_start_with_search_mrr_at_20"),
            }
            for m in rec_models
        ]
        payload["recommender_bootstrap_95_cis"] = rec_hold.get("hybrid_bootstrap_95_cis")
        payload["recommender_latency"] = rec_hold.get("inference_benchmark")
        for r in payload["recommender_holdout"]:
            table_rows.append({"task": "recommender", **r})
        if rec_models:
            charts.append(
                make_recommender_tradeoff_chart(
                    rec_models,
                    n_examples=int(ev.get("test_partition_summary", {}).get("recommender_test_examples", 394056)),
                )
            )

    if scope_norm in ("all", "error_slices"):
        payload["error_slices"] = pi_hold.get("selected_model_error_slices", {})

    if dq and scope_norm == "all":
        payload["dataset_scale"] = {
            "browsing_events": dq.get("pipeline_summary", {}).get("browsing", {}).get("retained_rows"),
            "distinct_sessions": dq.get("pipeline_summary", {}).get("browsing", {}).get("distinct_sessions"),
            "catalog_skus": dq.get("pipeline_summary", {}).get("catalog", {}).get("retained_products"),
        }

    return {
        "tool_name": "get_model_performance_metrics",
        "ok": True,
        "summary_text": json.dumps(payload, indent=2),
        "data": payload,
        "table_rows": table_rows,
        "charts": charts,
    }


def query_duckdb_analytics(
    sql_query: str,
    max_rows: int = 25,
    gold_cart_parquet: Path = GOLD_CART_PARQUET,
    gold_rec_parquet: Path = GOLD_REC_PARQUET,
    silver_product_parquet: Path = SILVER_PRODUCT_PARQUET,
) -> dict[str, Any]:
    """Execute a strictly read-only SELECT/WITH SQL query over registered Parquet views."""
    try:
        cleaned = validate_readonly_sql(sql_query)
    except ValueError as exc:
        return {
            "tool_name": "query_duckdb_analytics",
            "ok": False,
            "summary_text": f"SQL rejected by safety policy: {exc}",
            "data": {"error": str(exc)},
            "table_rows": [],
            "charts": [],
        }

    available_views = {
        "gold_cart": gold_cart_parquet,
        "gold_rec": gold_rec_parquet,
        "dim_product": silver_product_parquet,
    }
    missing = [name for name, p in available_views.items() if not p.exists()]
    if len(missing) == len(available_views):
        return {
            "tool_name": "query_duckdb_analytics",
            "ok": False,
            "summary_text": "No Gold/Silver Parquet datasets exist locally for DuckDB querying.",
            "data": {"error": "Parquet files unavailable locally"},
            "table_rows": [],
            "charts": [],
        }

    con = duckdb.connect(database=":memory:")
    try:
        for view_name, path in available_views.items():
            if path.exists():
                if view_name == "dim_product":
                    con.execute(
                        f"CREATE TEMP VIEW {view_name} AS "
                        f"SELECT product_sku_hash, category_hash, category_level_1, category_level_2, "
                        f"category_level_3, price_bucket, has_description_vector, has_image_vector, has_any_metadata "
                        f"FROM read_parquet('{path.as_posix()}')"
                    )
                else:
                    con.execute(
                        f"CREATE TEMP VIEW {view_name} AS "
                        f"SELECT * FROM read_parquet('{path.as_posix()}')"
                    )
        capped_limit = max(1, min(int(max_rows), 50))
        wrapped = f"SELECT * FROM ({cleaned}) AS cartiq_sql_sub LIMIT {capped_limit}"
        df = con.execute(wrapped).df()
    except Exception as exc:  # noqa: BLE001
        return {
            "tool_name": "query_duckdb_analytics",
            "ok": False,
            "summary_text": f"DuckDB query execution failed: {exc}",
            "data": {"error": str(exc), "sql": cleaned},
            "table_rows": [],
            "charts": [],
        }
    finally:
        con.close()

    rows = json.loads(df.to_json(orient="records"))
    return {
        "tool_name": "query_duckdb_analytics",
        "ok": True,
        "summary_text": f"Returned {len(rows)} row(s) (capped at {capped_limit}):\n" + json.dumps(rows, indent=2),
        "data": {"sql": cleaned, "row_count": len(rows), "rows": rows},
        "table_rows": rows,
        "charts": [],
    }


def score_purchase_intent_session(
    preset_name: str = "high_intent",
    checkpoint: int = 6,
    threshold_mode: str = "operational",
    features: dict[str, Any] | None = None,
    api_base_url: str | None = None,
) -> dict[str, Any]:
    """Call FastAPI POST /predict/purchase for a preset or custom feature map + SHAP chart."""
    feat = dict(features or PRESET_FEATURES.get(preset_name, PRESET_FEATURES["high_intent"]))
    if checkpoint not in (0, 2, 4, 6, 8, 10):
        checkpoint = 6
    feat["events_after_first_add"] = checkpoint
    client = CartIQAPIClient(base_url=api_base_url or get_api_base_url())
    res = client.predict_purchase(
        {
            "features": feat,
            "checkpoint": int(checkpoint),
            "threshold_mode": threshold_mode if threshold_mode in ("operational", "benchmark") else "operational",
            "include_explanation": True,
        }
    )
    if not res.ok:
        return {
            "tool_name": "score_purchase_intent_session",
            "ok": False,
            "summary_text": f"FastAPI inference unavailable: {res.error}",
            "data": {"error": res.error},
            "table_rows": [],
            "charts": [],
        }

    out = res.data
    charts: list[Any] = []
    expl = out.get("explanation") or {}
    contribs = expl.get("top_contributions") or []
    if contribs:
        charts.append(make_shap_deviation_chart(contribs, float(out["predicted_probability"])))

    return {
        "tool_name": "score_purchase_intent_session",
        "ok": True,
        "summary_text": json.dumps(
            {
                "predicted_probability": out["predicted_probability"],
                "binary_prediction": out["binary_prediction"],
                "threshold_used": out["threshold_used"],
                "checkpoint": out["checkpoint"],
                "model_version": out["model_version"],
                "top_shap_contributions": contribs[:6],
            },
            indent=2,
        ),
        "data": out,
        "table_rows": contribs,
        "charts": charts,
    }


def recommend_next_items(
    prefix_skus: list[str] | None = None,
    method: str = "hybrid",
    top_k: int = 10,
    api_base_url: str | None = None,
) -> dict[str, Any]:
    """Call FastAPI POST /recommend/session using real catalog SKU hashes (never fabricated)."""
    skus = list(prefix_skus or [])
    if not skus and SILVER_PRODUCT_PARQUET.exists():
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(SILVER_PRODUCT_PARQUET)
        batch = next(pf.iter_batches(batch_size=10, columns=["product_sku_hash", "has_any_metadata"]), None)
        if batch is not None:
            rows = batch.to_pylist()
            skus = [r["product_sku_hash"] for r in rows if r.get("has_any_metadata")][:2] or [
                rows[0]["product_sku_hash"]
            ]

    client = CartIQAPIClient(base_url=api_base_url or get_api_base_url())
    res = client.recommend_session(
        {
            "prefix_skus": skus,
            "top_k": max(1, min(int(top_k), 20)),
            "method": method if method in ("hybrid", "cf", "popularity") else "hybrid",
        }
    )
    if not res.ok:
        return {
            "tool_name": "recommend_next_items",
            "ok": False,
            "summary_text": f"FastAPI recommendation unavailable: {res.error}",
            "data": {"error": res.error},
            "table_rows": [],
            "charts": [],
        }

    data = res.data
    recs = data.get("recommendations", [])
    charts = [make_recommendation_scores_chart(recs, method=str(data.get("method")))] if recs else []
    return {
        "tool_name": "recommend_next_items",
        "ok": True,
        "summary_text": json.dumps(
            {
                "method": data.get("method"),
                "model_version": data.get("model_version"),
                "input_prefix_skus": skus,
                "recommendations": recs[:10],
            },
            indent=2,
        ),
        "data": data,
        "table_rows": recs,
        "charts": charts,
    }


def inspect_service_telemetry_and_drift(
    api_base_url: str | None = None,
    gold_cart_parquet: Path = GOLD_CART_PARQUET,
) -> dict[str, Any]:
    """Inspect live FastAPI telemetry, adversarial validation, and bounded Gold val-vs-test PSI drift."""
    client = CartIQAPIClient(base_url=api_base_url or get_api_base_url())
    mon_res = client.monitoring_summary()
    ev = _load_report("evaluation_report.json") or {}

    payload: dict[str, Any] = {
        "live_api_monitoring": mon_res.data if mon_res.ok else {"status": "api_unavailable", "error": mon_res.error},
        "adversarial_validation": ev.get("adversarial_validation", {}),
    }
    table_rows: list[dict[str, Any]] = []
    charts: list[Any] = []

    if gold_cart_parquet.exists():
        ref_df = load_reference_quantiles(gold_cart_parquet, split_name="val", max_rows=10000)
        cur_df = load_reference_quantiles(gold_cart_parquet, split_name="test", max_rows=10000)
        drift_rep = compute_feature_drift_report(ref_df, cur_df)
        payload["feature_drift_val_vs_test"] = {
            "overall_status": drift_rep["overall_status"],
            "max_psi": drift_rep["max_psi"],
            "n_features_checked": drift_rep["n_features_checked"],
            "moderate_features": drift_rep["moderate_features"],
            "drifted_features": drift_rep["drifted_features"],
            "top_features": drift_rep["features"][:8],
        }
        table_rows = drift_rep["features"][:12]
        if drift_rep["features"]:
            charts.append(make_psi_drift_chart(drift_rep["features"], max_features=10))

    return {
        "tool_name": "inspect_service_telemetry_and_drift",
        "ok": True,
        "summary_text": json.dumps(payload, indent=2),
        "data": payload,
        "table_rows": table_rows,
        "charts": charts,
    }


def list_openai_tool_schemas() -> list[dict[str, Any]]:
    """OpenAI/Groq JSON function-calling schemas for CartIQ analytical tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": "get_model_performance_metrics",
                "description": (
                    "Retrieve verified CartIQ model evaluation metrics from reports/evaluation_report.json "
                    "and phase reports (holdout ROC-AUC, PR-AUC, ECE, CIs, TreeSHAP global top features, "
                    "feature ablations, error slices, and hybrid recommender MRR@20 / Coverage@20)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "scope": {
                            "type": "string",
                            "enum": ["all", "purchase_intent", "calibration", "shap", "ablations", "recommender", "error_slices"],
                            "description": "Which diagnostic slice to retrieve.",
                        }
                    },
                    "required": ["scope"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "query_duckdb_analytics",
                "description": (
                    "Run a strictly read-only SELECT or WITH SQL query over DuckDB views: "
                    "`gold_cart` (split_assignment, checkpoint, sku_purchase_target, session_purchase_target, "
                    "target_product_price_bucket, event_count, search_count, target_product_interest_ratio, etc.), "
                    "`gold_rec` (split_assignment, prefix_length, prefix_has_search, is_cold_start_prefix, is_repeat_next_item), "
                    "`dim_product` (product_sku_hash, category_hash, category_level_1, price_bucket, has_any_metadata)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sql_query": {"type": "string", "description": "Single read-only SELECT/WITH SQL statement."},
                        "max_rows": {"type": "integer", "default": 20, "description": "Row cap (1-50)."},
                    },
                    "required": ["sql_query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "score_purchase_intent_session",
                "description": "Call FastAPI /predict/purchase to score a preset or custom cart session with local TreeSHAP contributions.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "preset_name": {"type": "string", "enum": ["high_intent", "low_intent"]},
                        "checkpoint": {"type": "integer", "enum": [0, 2, 4, 6, 8, 10]},
                        "threshold_mode": {"type": "string", "enum": ["operational", "benchmark"]},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "recommend_next_items",
                "description": "Call FastAPI /recommend/session to retrieve Top-K anonymized catalog SKU recommendations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prefix_skus": {"type": "array", "items": {"type": "string"}},
                        "method": {"type": "string", "enum": ["hybrid", "cf", "popularity"]},
                        "top_k": {"type": "integer", "default": 10},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "inspect_service_telemetry_and_drift",
                "description": "Check live FastAPI monitoring metrics, adversarial validation AUC, and PSI feature drift (val vs test).",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]


def dispatch_tool(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    api_base_url: str | None = None,
) -> dict[str, Any]:
    """Dispatch a named CartIQ analytical tool safely."""
    args = dict(arguments or {})
    if tool_name == "get_model_performance_metrics":
        return get_model_performance_metrics(scope=str(args.get("scope", "all")))
    if tool_name == "query_duckdb_analytics":
        return query_duckdb_analytics(
            sql_query=str(args.get("sql_query", "")),
            max_rows=int(args.get("max_rows", 25)),
        )
    if tool_name == "score_purchase_intent_session":
        return score_purchase_intent_session(
            preset_name=str(args.get("preset_name", "high_intent")),
            checkpoint=int(args.get("checkpoint", 6)),
            threshold_mode=str(args.get("threshold_mode", "operational")),
            features=args.get("features"),
            api_base_url=api_base_url,
        )
    if tool_name == "recommend_next_items":
        return recommend_next_items(
            prefix_skus=args.get("prefix_skus"),
            method=str(args.get("method", "hybrid")),
            top_k=int(args.get("top_k", 10)),
            api_base_url=api_base_url,
        )
    if tool_name == "inspect_service_telemetry_and_drift":
        return inspect_service_telemetry_and_drift(api_base_url=api_base_url)

    return {
        "tool_name": tool_name,
        "ok": False,
        "summary_text": f"Unknown tool requested: {tool_name}",
        "data": {"error": f"Unknown tool: {tool_name}"},
        "table_rows": [],
        "charts": [],
    }
