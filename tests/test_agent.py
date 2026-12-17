"""Tests for Phase 11 Conversational Analytics Agent (SQL safety, LangGraph workflow, tools & UI)."""

from __future__ import annotations

import py_compile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from agent.graph import run_agent_turn
from agent.tools import (
    get_model_performance_metrics,
    list_openai_tool_schemas,
    query_duckdb_analytics,
    validate_readonly_sql,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLD_CART_EXISTS = (PROJECT_ROOT / "data" / "gold" / "full" / "fact_cart_prediction.parquet").exists()


def test_readonly_sql_validator_allows_select_and_blocks_mutations() -> None:
    assert validate_readonly_sql("SELECT checkpoint, COUNT(*) FROM gold_cart GROUP BY 1;") == (
        "SELECT checkpoint, COUNT(*) FROM gold_cart GROUP BY 1"
    )
    assert validate_readonly_sql("WITH s AS (SELECT 1 AS a) SELECT * FROM s").startswith("WITH s")

    for bad_sql in (
        "",
        "DROP TABLE gold_cart",
        "DELETE FROM gold_cart WHERE 1=1",
        "INSERT INTO gold_cart VALUES (1)",
        "SELECT 1; DROP TABLE gold_cart",
        "SELECT * FROM read_parquet('/etc/passwd')",
        "COPY gold_cart TO '/tmp/leak.csv'",
        "SELECT 1 -- comment injection",
    ):
        with pytest.raises(ValueError):
            validate_readonly_sql(bad_sql)


def test_query_duckdb_analytics_on_synthetic_parquet(tmp_path: Path) -> None:
    cart_pq = tmp_path / "gold_cart.parquet"
    rec_pq = tmp_path / "gold_rec.parquet"
    prod_pq = tmp_path / "dim_product.parquet"

    pd.DataFrame(
        {
            "split_assignment": ["val", "val", "test"],
            "checkpoint": [0, 2, 0],
            "sku_purchase_target": [1, 0, 1],
        }
    ).to_parquet(cart_pq, index=False)
    pd.DataFrame({"split_assignment": ["val"], "prefix_length": [3]}).to_parquet(rec_pq, index=False)
    pd.DataFrame(
        {
            "product_sku_hash": ["a" * 64],
            "category_hash": ["b" * 64],
            "category_level_1": ["cat1"],
            "category_level_2": ["cat2"],
            "category_level_3": ["cat3"],
            "price_bucket": [5],
            "has_description_vector": [True],
            "has_image_vector": [False],
            "has_any_metadata": [True],
        }
    ).to_parquet(prod_pq, index=False)

    res = query_duckdb_analytics(
        "SELECT checkpoint, COUNT(*) AS n FROM gold_cart WHERE split_assignment = 'val' GROUP BY checkpoint ORDER BY checkpoint",
        gold_cart_parquet=cart_pq,
        gold_rec_parquet=rec_pq,
        silver_product_parquet=prod_pq,
    )
    assert res["ok"] is True
    assert res["data"]["row_count"] == 2
    assert res["table_rows"][0]["checkpoint"] == 0

    blocked = query_duckdb_analytics(
        "PRAGMA show_tables",
        gold_cart_parquet=cart_pq,
        gold_rec_parquet=rec_pq,
        silver_product_parquet=prod_pq,
    )
    assert blocked["ok"] is False
    assert "safety policy" in blocked["summary_text"]


def test_get_model_performance_metrics_and_schemas() -> None:
    schemas = list_openai_tool_schemas()
    names = {s["function"]["name"] for s in schemas}
    assert {
        "get_model_performance_metrics",
        "query_duckdb_analytics",
        "score_purchase_intent_session",
        "recommend_next_items",
        "inspect_service_telemetry_and_drift",
    } == names

    res = get_model_performance_metrics(scope="all")
    assert res["ok"] is True
    assert len(res["charts"]) >= 2
    assert res["data"]["purchase_intent_selected"]["roc_auc"] > 0.65

    shap_res = get_model_performance_metrics(scope="shap")
    assert shap_res["ok"] is True
    assert len(shap_res["data"]["global_top_shap_features"]) == 10


def test_langgraph_deterministic_routes_and_llm_tool_mock() -> None:
    # 1. Holdout summary route
    out1 = run_agent_turn(
        "Summarize holdout test metrics for Purchase Intent and Hybrid Recommender",
        provider="deterministic",
    )
    assert out1["mode"] == "deterministic_router"
    assert "ROC-AUC" in out1["answer"]
    assert "MRR@20" in out1["answer"]
    assert len(out1["charts"]) >= 2

    # 2. SHAP & Ablation route
    out2 = run_agent_turn("What are the top global SHAP drivers?", provider="deterministic")
    assert out2["tool_trace"][0]["tool_name"] == "get_model_performance_metrics"
    assert "TreeSHAP" in out2["answer"]

    # 3. Direct SQL rejection in agent loop
    out3 = run_agent_turn("DROP TABLE gold_cart", provider="deterministic")
    # Starts with DROP, routed to general summary or SQL safely without mutating anything
    assert out3["answer"]

    out_bad_sql = run_agent_turn("SELECT * FROM read_parquet('foo.parquet')", provider="deterministic")
    assert out_bad_sql["tool_trace"][0]["ok"] is False
    assert "rejected by safety policy" in out_bad_sql["tool_trace"][0]["summary_text"]

    # 4. Mocked LLM multi-turn tool call -> synthesis loop inside LangGraph
    mock_responses = [
        (None, [{"id": "call_1", "name": "get_model_performance_metrics", "arguments": {"scope": "calibration"}}]),
        ("Holdout Expected Calibration Error (ECE) is 0.0057 across 130,531 test snapshots.", []),
    ]
    with patch("agent.graph._call_llm_completion", side_effect=mock_responses):
        out_llm = run_agent_turn(
            "How well calibrated is the purchase intent model?",
            provider="groq",
            api_key="dummy-test-key",
        )
    assert out_llm["mode"] == "llm_groq"
    assert out_llm["tool_trace"][0]["tool_name"] == "get_model_performance_metrics"
    assert "0.0057" in out_llm["answer"]
    assert len(out_llm["charts"]) == 1


@pytest.mark.skipif(not GOLD_CART_EXISTS, reason="Full Gold parquet not present locally")
def test_langgraph_real_gold_sql_query() -> None:
    out = run_agent_turn(
        "Query Gold cart data: conversion rate by checkpoint T0-T10",
        provider="deterministic",
    )
    assert out["tool_trace"][0]["tool_name"] == "query_duckdb_analytics"
    assert out["tool_trace"][0]["ok"] is True
    assert len(out["tables"][0]) == 6


def test_agent_and_page5_compile() -> None:
    for path in (
        PROJECT_ROOT / "agent" / "__init__.py",
        PROJECT_ROOT / "agent" / "tools.py",
        PROJECT_ROOT / "agent" / "graph.py",
        PROJECT_ROOT / "app" / "pages" / "5_ai_analyst.py",
    ):
        assert path.exists()
        py_compile.compile(str(path), doraise=True)
