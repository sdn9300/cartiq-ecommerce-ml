"""Unit tests for Phase 3 Gold cart pipeline, search features, splits, and leakage prevention."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from src.data.silver_etl import run_silver_pipeline
from src.features.gold_cart_pipeline import build_gold_cart_dataset
from src.features.target_construction import (
    BrowsingEvent,
    ProductMetadata,
    assign_session_split,
    extract_cart_snapshots,
    normalize_unit_vector,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = PROJECT_ROOT / "sql"


def test_session_split_is_deterministic_and_balanced() -> None:
    splits = [assign_session_split(f"sess_{i}", seed=42) for i in range(1000)]
    assert assign_session_split("sess_10", seed=42) == splits[10]
    train_frac = splits.count("train") / len(splits)
    val_frac = splits.count("val") / len(splits)
    test_frac = splits.count("test") / len(splits)
    assert 0.65 <= train_frac <= 0.75
    assert 0.11 <= val_frac <= 0.19
    assert 0.11 <= test_frac <= 0.19


def test_search_cosine_similarity_and_metadata_point_in_time_causality() -> None:
    q_vec = normalize_unit_vector([1.0, 0.0, 0.0])
    d_vec = normalize_unit_vector([1.0, 0.0, 0.0])
    catalog = {
        "sku_a": ProductMetadata(
            category_level_1="cat_1",
            price_bucket=5,
            has_any_metadata=True,
            has_description_vector=True,
            has_image_vector=False,
            description_unit_vector=d_vec,
        )
    }

    search_before = BrowsingEvent(
        session_id_hash="s1",
        event_type="search",
        product_action="",
        product_sku_hash="",
        server_timestamp_epoch_ms=1000,
        hashed_url="",
        source_record_number=1,
        is_search=True,
        search_returned_products=("sku_a", "sku_b"),
        search_clicked_products=("sku_a",),
        query_unit_vector=q_vec,
    )
    detail_a = BrowsingEvent(
        session_id_hash="s1",
        event_type="event_product",
        product_action="detail",
        product_sku_hash="sku_a",
        server_timestamp_epoch_ms=2000,
        hashed_url="u1",
        source_record_number=2,
        category_level_1="cat_1",
    )
    add_a = BrowsingEvent(
        session_id_hash="s1",
        event_type="event_product",
        product_action="add",
        product_sku_hash="sku_a",
        server_timestamp_epoch_ms=3000,
        hashed_url="u1",
        source_record_number=3,
        category_level_1="cat_1",
    )
    future_search = BrowsingEvent(
        session_id_hash="s1",
        event_type="search",
        product_action="",
        product_sku_hash="",
        server_timestamp_epoch_ms=9000,
        hashed_url="",
        source_record_number=4,
        is_search=True,
        search_returned_products=("sku_c",),
        search_clicked_products=(),
        query_unit_vector=normalize_unit_vector([0.0, 1.0, 0.0]),
    )

    outcome = extract_cart_snapshots(
        [search_before, detail_a, add_a, future_search],
        checkpoints=(0,),
        catalog_lookup=catalog,
    )
    assert len(outcome.snapshots) == 1
    feats = outcome.snapshots[0].features
    assert feats["search_count"] == 1  # future_search must NOT be counted at T0
    assert feats["has_search_before_first_add"] == 1
    assert feats["target_appeared_in_search_results"] == 1
    assert feats["target_clicked_from_search"] == 1
    assert feats["max_search_target_cosine_sim"] == pytest.approx(1.0)
    assert feats["target_product_price_bucket"] == 5
    assert feats["target_product_category_l1"] == "cat_1"


def test_end_to_end_silver_to_gold_pipeline(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    silver_dir = tmp_path / "silver"
    gold_dir = tmp_path / "gold"
    report_dir = tmp_path / "reports"
    raw_dir.mkdir()

    s1 = "1" + "a" * 63
    s2 = "2" + "b" * 63
    s3 = "3" + "c" * 63  # ambiguous: purchase before add
    sku_a = "d" * 64
    sku_b = "e" * 64
    url1 = "f" * 64
    vec50 = json.dumps([1.0] + [0.0] * 49)

    (raw_dir / "browsing_train.csv").write_text(
        "\n".join(
            [
                "session_id_hash,event_type,product_action,product_sku_hash,server_timestamp_epoch_ms,hashed_url",
                # s1: detail -> add(sku_a) -> pageview -> detail(sku_b) -> purchase(sku_a)
                f"{s1},event_product,detail,{sku_a},1000,{url1}",
                f"{s1},event_product,add,{sku_a},2000,{url1}",
                f"{s1},pageview,,,3000,{url1}",
                f"{s1},event_product,detail,{sku_b},4000,{url1}",
                f"{s1},event_product,purchase,{sku_a},5000,{url1}",
                # s2: add(sku_b) -> remove(sku_b) -> pageview (abandon)
                f"{s2},event_product,add,{sku_b},1000,{url1}",
                f"{s2},event_product,remove,{sku_b},2000,{url1}",
                f"{s2},pageview,,,3000,{url1}",
                # s3: purchase before add (excluded)
                f"{s3},event_product,purchase,{sku_a},1000,{url1}",
                f"{s3},event_product,add,{sku_a},2000,{url1}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (raw_dir / "search_train.csv").write_text(
        "\n".join(
            [
                "session_id_hash,query_vector,clicked_skus_hash,product_skus_hash,server_timestamp_epoch_ms",
                f'{s1},"{vec50}","[\'{sku_a}\']","[\'{sku_a}\', \'{sku_b}\']",1500',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (raw_dir / "sku_to_content.csv").write_text(
        "\n".join(
            [
                "product_sku_hash,description_vector,category_hash,image_vector,price_bucket",
                f'{sku_a},"{vec50}",cat1/cat2,"{vec50}",4.0',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    run_silver_pipeline(raw_dir, silver_dir, SQL_DIR, force=True)
    manifest = build_gold_cart_dataset(silver_dir, gold_dir, report_dir, seed=42)

    assert manifest["total_cart_sessions_seen"] == 3
    assert manifest["eligible_sessions_with_snapshots"] == 2
    assert manifest["exclusions"] == {"purchase_before_first_add": 1}
    assert manifest["session_split_leakage_count"] == 0
    # s1 has checkpoints T0, T2 (T4 hits purchase at idx 5 -> excluded); s2 has T0, T2
    assert manifest["total_checkpoint_snapshots"] == 4
    assert (report_dir / "target_construction_and_leakage_report.md").exists()

    gold_table = pq.read_table(gold_dir / "fact_cart_prediction.parquet")
    assert gold_table.num_rows == 4
