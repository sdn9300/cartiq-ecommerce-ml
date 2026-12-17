"""Unit tests for Phase 6 Gold recommendation prefix builder, metrics, and CF baselines."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest

from src.data.silver_etl import run_silver_pipeline
from src.evaluation.recommendation_metrics import (
    coverage_at_k,
    evaluate_recommendations,
    ndcg_at_k,
    popularity_bias_at_k,
)
from src.features.gold_rec_pipeline import build_gold_recommendation_dataset
from src.models.recommender.baselines import (
    PopularityRecommender,
    train_and_benchmark_recommender_baselines,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = PROJECT_ROOT / "sql"


def test_recommendation_metrics_ndcg_coverage_and_pop_bias() -> None:
    preds = [["a", "b", "c"], ["d", "e", "f"]]
    next_labels = [["a"], ["e"]]
    sub_labels = [["a", "c"], ["e"]]
    counts = {"a": 100, "b": 50, "c": 10, "d": 5, "e": 5, "f": 1}

    metrics = evaluate_recommendations(preds, next_labels, sub_labels, catalog_size=10, train_item_counts=counts)
    assert metrics["mrr_at_20"] == pytest.approx((1.0 + 0.5) / 2.0)
    assert metrics["recall_at_5"] == pytest.approx(1.0)
    assert ndcg_at_k(preds, sub_labels, k=20) > 0.7
    assert coverage_at_k(preds, catalog_size=10, k=20) == pytest.approx(0.6)
    pb = popularity_bias_at_k(preds, counts, k=20)
    assert pb["unique_items_recommended"] == 6


def test_end_to_end_recommendation_gold_and_baselines(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    silver_dir = tmp_path / "silver"
    gold_dir = tmp_path / "gold"
    model_dir = tmp_path / "models"
    report_dir = tmp_path / "reports"
    raw_dir.mkdir()

    skus = [f"{i}" * 64 for i in range(1, 7)]
    url1 = "9" * 64

    # Build 20 synthetic sessions across train/val/test so every split gets multi-item sequences
    browsing_lines = [
        "session_id_hash,event_type,product_action,product_sku_hash,server_timestamp_epoch_ms,hashed_url"
    ]
    for i in range(25):
        sid = f"{i:064x}"
        # Pattern: sku1 -> sku2 -> sku3 (or sku4 -> sku5 -> sku6)
        group = [skus[0], skus[1], skus[2]] if i % 2 == 0 else [skus[3], skus[4], skus[5]]
        browsing_lines.append(f"{sid},pageview,,,1000,{url1}")
        browsing_lines.append(f"{sid},event_product,detail,{group[0]},2000,{url1}")
        browsing_lines.append(f"{sid},event_product,add,{group[1]},3000,{url1}")
        browsing_lines.append(f"{sid},event_product,purchase,{group[2]},4000,{url1}")

    # Cold-start session (pageview + single product event)
    cold_sid = f"{999:064x}"
    browsing_lines.append(f"{cold_sid},pageview,,,1000,{url1}")
    browsing_lines.append(f"{cold_sid},event_product,detail,{skus[0]},2000,{url1}")

    (raw_dir / "browsing_train.csv").write_text("\n".join(browsing_lines) + "\n", encoding="utf-8")

    vec50 = json.dumps([0.2] * 50)
    (raw_dir / "search_train.csv").write_text(
        "\n".join(
            [
                "session_id_hash,query_vector,clicked_skus_hash,product_skus_hash,server_timestamp_epoch_ms",
                f'{cold_sid},"{vec50}",,"[\'{skus[0]}\']",1500',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (raw_dir / "sku_to_content.csv").write_text(
        "\n".join(
            [
                "product_sku_hash,description_vector,category_hash,image_vector,price_bucket",
                *[f'{s},"{vec50}",cat1/cat2,"{vec50}",5.0' for s in skus],
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    run_silver_pipeline(raw_dir, silver_dir, SQL_DIR, force=True)
    rec_manifest = build_gold_recommendation_dataset(silver_dir, gold_dir, report_dir, seed=42)
    assert rec_manifest["splits"]["val"]["examples"] >= 1

    summary = train_and_benchmark_recommender_baselines(
        silver_dir=silver_dir,
        gold_rec_parquet=gold_dir / "fact_recommendation_example.parquet",
        model_dir=model_dir,
        report_dir=report_dir,
        seed=42,
        save_artifacts=True,
    )
    assert summary["test_split_touched"] is False
    assert len(summary["models"]) == 6
    assert (model_dir / "popularity_baseline.joblib").exists()
    assert (model_dir / "item_item_cf.joblib").exists()
    assert (report_dir / "phase6_recommender_baseline_report.md").exists()

    # Verify saved CF artifact handles cold-start & unseen SKU safely
    cf_model = joblib.load(model_dir / "item_item_cf.joblib")
    cold_recs = cf_model.recommend_batch([[], ["unseen_sku"]], top_k=5)
    assert len(cold_recs[0]) == 5 and len(cold_recs[1]) == 5

    pop_model: PopularityRecommender = joblib.load(model_dir / "popularity_baseline.joblib")
    excl = pop_model.recommend([skus[0]], top_k=5, exclude_prefix=True)
    assert skus[0] not in excl
