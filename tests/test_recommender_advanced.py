"""Unit tests for Phase 7 Content-Based, Search-Query, and Hybrid recommenders."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from src.data.silver_etl import run_silver_pipeline
from src.features.gold_rec_pipeline import build_gold_recommendation_dataset
from src.models.recommender.advanced import (
    HybridRecommender,
    _normalize_rows_dense,
    build_topk_cosine_sparse,
    train_and_benchmark_advanced_recommenders,
)
from src.models.recommender.baselines import train_and_benchmark_recommender_baselines

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = PROJECT_ROOT / "sql"


def test_content_matrix_handles_zero_and_nan_vectors_safely() -> None:
    raw = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 0.0, 0.0],          # missing / zero vector
            [np.nan, 1.0, 0.0],       # corrupted NaN vector
        ],
        dtype=np.float32,
    )
    unit, valid = _normalize_rows_dense(raw)
    assert valid.tolist() == [True, True, False, False]

    sim = build_topk_cosine_sparse(unit, valid, top_k=2)
    assert sim[0, 1] > 0.9
    assert sim[2].nnz == 0
    assert sim[3].nnz == 0


def test_end_to_end_phase7_content_search_and_hybrid(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    silver_dir = tmp_path / "silver"
    gold_dir = tmp_path / "gold"
    model_dir = tmp_path / "models"
    report_dir = tmp_path / "reports"
    raw_dir.mkdir()

    skus = [f"{i}" * 64 for i in range(1, 7)]
    unseen_sku = "7" * 64
    url1 = "9" * 64

    browsing_lines = [
        "session_id_hash,event_type,product_action,product_sku_hash,server_timestamp_epoch_ms,hashed_url"
    ]
    for i in range(30):
        sid = f"{i:064x}"
        group = [skus[0], skus[1], skus[2]] if i % 2 == 0 else [skus[3], skus[4], skus[5]]
        browsing_lines.append(f"{sid},pageview,,,1000,{url1}")
        browsing_lines.append(f"{sid},event_product,detail,{group[0]},2000,{url1}")
        browsing_lines.append(f"{sid},event_product,add,{group[1]},3000,{url1}")
        browsing_lines.append(f"{sid},event_product,purchase,{group[2]},4000,{url1}")

    (raw_dir / "browsing_train.csv").write_text("\n".join(browsing_lines) + "\n", encoding="utf-8")

    # Search vector aligned with group 1 embeddings
    vec_g1 = json.dumps([1.0] + [0.0] * 49)
    vec_g2 = json.dumps([0.0, 1.0] + [0.0] * 48)
    vec_unseen = json.dumps([0.99, 0.05] + [0.0] * 48)

    search_lines = ["session_id_hash,query_vector,clicked_skus_hash,product_skus_hash,server_timestamp_epoch_ms"]
    for i in range(30):
        sid = f"{i:064x}"
        qv = vec_g1 if i % 2 == 0 else vec_g2
        search_lines.append(f'{sid},"{qv}",,"[\'{skus[0]}\']",1500')
    (raw_dir / "search_train.csv").write_text("\n".join(search_lines) + "\n", encoding="utf-8")

    cat_lines = ["product_sku_hash,description_vector,category_hash,image_vector,price_bucket"]
    for idx, s in enumerate(skus):
        v = vec_g1 if idx < 3 else vec_g2
        cat_lines.append(f'{s},"{v}",cat1/cat2,"{v}",5.0')
    # Add unseen SKU present only in catalog (never in browsing_train)
    cat_lines.append(f'{unseen_sku},"{vec_unseen}",cat1/cat2,"{vec_unseen}",5.0')
    (raw_dir / "sku_to_content.csv").write_text("\n".join(cat_lines) + "\n", encoding="utf-8")

    run_silver_pipeline(raw_dir, silver_dir, SQL_DIR, force=True)
    build_gold_recommendation_dataset(silver_dir, gold_dir, report_dir, seed=42)
    rec_pq = gold_dir / "fact_recommendation_example.parquet"

    train_and_benchmark_recommender_baselines(
        silver_dir=silver_dir,
        gold_rec_parquet=rec_pq,
        model_dir=model_dir,
        report_dir=report_dir,
        seed=42,
        save_artifacts=True,
    )

    summary = train_and_benchmark_advanced_recommenders(
        silver_dir=silver_dir,
        gold_rec_parquet=rec_pq,
        model_dir=model_dir,
        report_dir=report_dir,
        save_artifacts=True,
    )

    assert summary["test_split_touched"] is False
    assert summary["unified_vocab_size"] == 7  # 6 train SKUs + 1 unseen catalog SKU
    assert len(summary["models"]) == 8
    assert (model_dir / "hybrid_recommender.joblib").exists()
    assert (report_dir / "phase7_advanced_recommender_report.md").exists()

    hybrid: HybridRecommender = joblib.load(model_dir / "hybrid_recommender.joblib")
    # Unseen SKU cold-start content retrieval + cold-start search-only retrieval + pd.NA safety
    import pandas as pd

    recs = hybrid.recommend_batch(
        prefixes=[[unseen_sku], [], []],
        actions_list=[["detail"], [], []],
        query_vectors=[None, [1.0] + [0.0] * 49, pd.NA],
        top_k=5,
    )
    assert len(recs[0]) == 5 and len(recs[1]) == 5 and len(recs[2]) == 5
    # Cold-start search aligned to vec_g1 must retrieve group 1 SKUs at the top
    assert recs[1][0] in {skus[0], skus[1], skus[2], unseen_sku}
