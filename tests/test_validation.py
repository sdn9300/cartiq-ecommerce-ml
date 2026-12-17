"""Unit tests for Coveo CSV schema contracts and field parsers."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.validation.schemas import (
    BROWSING_COLUMNS,
    CATALOG_COLUMNS,
    SEARCH_COLUMNS,
    is_valid_hash64,
    parse_dense_vector,
    parse_epoch_ms,
    parse_price_bucket,
    parse_sku_hash_list,
    validate_columns,
)

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "sample"
SAMPLE_DATA_EXISTS = (SAMPLE_DIR / "browsing_train_sample.csv").exists()


@pytest.mark.skipif(not SAMPLE_DATA_EXISTS, reason="Official Coveo sample CSVs not checked into repo")
def test_sample_csv_headers_match_contracts() -> None:
    expected_map = {
        "browsing_train_sample.csv": BROWSING_COLUMNS,
        "search_train_sample.csv": SEARCH_COLUMNS,
        "sku_to_content_sample.csv": CATALOG_COLUMNS,
    }
    for filename, expected_cols in expected_map.items():
        with (SAMPLE_DIR / filename).open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
        result = validate_columns(header, expected_cols)
        assert result.is_valid, f"{filename} failed schema check: {result}"


@pytest.mark.skipif(not SAMPLE_DATA_EXISTS, reason="Official Coveo sample CSVs not checked into repo")
def test_sample_vectors_and_price_buckets_parse_cleanly() -> None:
    with (SAMPLE_DIR / "search_train_sample.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            assert is_valid_hash64(row["session_id_hash"])
            vec = parse_dense_vector(row["query_vector"])
            assert vec is not None and len(vec) == 50
            assert isinstance(parse_sku_hash_list(row["product_skus_hash"]), list)
            assert isinstance(parse_sku_hash_list(row["clicked_skus_hash"]), list)
            assert parse_epoch_ms(row["server_timestamp_epoch_ms"]) > 0

    with (SAMPLE_DIR / "sku_to_content_sample.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            assert is_valid_hash64(row["product_sku_hash"])
            desc = parse_dense_vector(row["description_vector"])
            img = parse_dense_vector(row["image_vector"])
            bucket = parse_price_bucket(row["price_bucket"])
            if desc is not None:
                assert len(desc) == 50
                assert img is not None and len(img) == 50
                assert bucket in range(1, 11)


def test_reject_invalid_vectors_and_price_buckets() -> None:
    with pytest.raises(ValueError):
        parse_dense_vector("[1.0, 2.0]", expected_dim=50)
    with pytest.raises(ValueError):
        parse_dense_vector(str([0.0] * 49 + ["NaN"]).replace("'", ""))
    with pytest.raises(ValueError):
        parse_price_bucket("11.0")
    with pytest.raises(ValueError):
        parse_price_bucket("0.0")
    with pytest.raises(ValueError):
        parse_epoch_ms("-5")
