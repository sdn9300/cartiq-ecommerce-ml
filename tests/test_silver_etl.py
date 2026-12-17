"""Unit tests for Phase 2 Silver Parquet ETL, quarantine handling, and data quality reporting."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from src.data.quality_report import generate_data_quality_report
from src.data.silver_etl import run_silver_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "sample"
SAMPLE_DATA_EXISTS = (SAMPLE_RAW_DIR / "browsing_train_sample.csv").exists()
SQL_DIR = PROJECT_ROOT / "sql"


@pytest.mark.skipif(not SAMPLE_DATA_EXISTS, reason="Official Coveo sample CSVs not checked into repo")
def test_silver_pipeline_on_official_sample_and_idempotency(tmp_path: Path) -> None:
    silver_dir = tmp_path / "silver"
    summary = run_silver_pipeline(SAMPLE_RAW_DIR, silver_dir, SQL_DIR, force=True)

    assert summary["status"] == "completed"
    assert summary["browsing"]["raw_rows"] == 34
    assert summary["browsing"]["quarantined_rows"] == 0
    assert summary["browsing"]["retained_rows"] == 34
    assert summary["browsing"]["paired_pdp_pageview_rows"] == 9
    assert summary["search"]["retained_rows"] == 10
    assert summary["catalog"]["retained_products"] == 4
    assert summary["unified_timeline_rows"] == 44
    assert summary["total_quarantined_rows"] == 0

    # Verify idempotent skip when Bronze manifest is unchanged
    second_run = run_silver_pipeline(SAMPLE_RAW_DIR, silver_dir, SQL_DIR, force=False)
    assert second_run["status"] == "skipped_unchanged"

    # Generate and check Data Quality Report
    dq_json = tmp_path / "dq.json"
    dq_md = tmp_path / "dq.md"
    dq = generate_data_quality_report(silver_dir, dq_json, dq_md)
    assert dq["sequence_quality"]["timeline_total_rows"] == 44
    assert dq_md.exists() and "CartIQ Phase 2 Data Quality Report" in dq_md.read_text(encoding="utf-8")


def test_silver_pipeline_quarantine_dedup_and_reordering(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    silver_dir = tmp_path / "silver"

    sid = "a" * 64
    sku1 = "b" * 64
    url1 = "c" * 64

    # Out-of-order timestamps, one exact duplicate, one legitimate repeat detail, one bad row
    (raw_dir / "browsing_train.csv").write_text(
        "\n".join(
            [
                "session_id_hash,event_type,product_action,product_sku_hash,server_timestamp_epoch_ms,hashed_url",
                f"{sid},event_product,detail,{sku1},2000,{url1}",
                f"{sid},event_product,detail,{sku1},1000,{url1}",
                f"{sid},event_product,detail,{sku1},1000,{url1}",  # exact duplicate
                f"{sid},event_product,detail,{sku1},3000,{url1}",  # legitimate repeat at later ts
                f"bad_session,pageview,,,4000,{url1}",             # invalid session -> quarantine
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    vec50 = json.dumps([0.1] * 50)
    (raw_dir / "search_train.csv").write_text(
        "\n".join(
            [
                "session_id_hash,query_vector,clicked_skus_hash,product_skus_hash,server_timestamp_epoch_ms",
                f'{sid},"{vec50}",,"[\'{sku1}\']",1500',
                f'{sid},"[0.1, 0.2]",,,2500',  # invalid vector dim -> quarantine
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (raw_dir / "sku_to_content.csv").write_text(
        "\n".join(
            [
                "product_sku_hash,description_vector,category_hash,image_vector,price_bucket",
                f'{sku1},"{vec50}",cat1/cat2,"{vec50}",5.0',
                f'{sku1},"{vec50}",cat1/cat2,"{vec50}",99.0',  # invalid price_bucket -> quarantine
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    summary = run_silver_pipeline(raw_dir, silver_dir, SQL_DIR, force=True)
    assert summary["browsing"]["exact_duplicates_removed"] == 1
    assert summary["browsing"]["retained_rows"] == 3
    assert summary["browsing"]["reordered_rows"] >= 1
    assert summary["browsing"]["quarantined_rows"] == 1
    assert summary["search"]["retained_rows"] == 1
    assert summary["search"]["quarantined_rows"] == 1
    assert summary["catalog"]["retained_products"] == 1
    assert summary["catalog"]["quarantined_rows"] == 1
    assert summary["total_quarantined_rows"] == 3
    assert summary["unified_timeline_rows"] == 4
    assert summary["referential_integrity"]["browsing_skus_in_catalog"] == 1
    assert summary["referential_integrity"]["browsing_and_search_session_overlap"] == 1

    timeline = pl.read_parquet(silver_dir / "fact_unified_session_timeline.parquet")
    assert timeline["event_timestamp"].to_list() == [1000, 1500, 2000, 3000]
    assert timeline["is_search"].to_list() == [False, True, False, False]


def test_silver_pipeline_rejects_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_silver_pipeline(tmp_path, tmp_path / "silver", SQL_DIR)
