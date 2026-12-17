"""Phase 2 Silver-layer ETL pipeline: bounded-memory DuckDB + bucketed out-of-core ingestion."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.manifest import build_bronze_manifest
from src.validation.schemas import (
    BROWSING_COLUMNS,
    CATALOG_COLUMNS,
    EXPECTED_VECTOR_DIM,
    SEARCH_COLUMNS,
    is_valid_hash64,
    parse_dense_vector,
    parse_epoch_ms,
    parse_price_bucket,
    validate_columns,
)

_HEX_BUCKETS = tuple("0123456789abcdef")

_SEARCH_ARROW_SCHEMA = pa.schema(
    [
        ("session_id_hash", pa.string()),
        ("event_timestamp", pa.int64()),
        ("query_vector", pa.list_(pa.float32())),
        ("returned_products", pa.list_(pa.string())),
        ("clicked_products", pa.list_(pa.string())),
        ("returned_count", pa.int32()),
        ("clicked_count", pa.int32()),
        ("source_record_number", pa.int64()),
    ]
)

_CATALOG_ARROW_SCHEMA = pa.schema(
    [
        ("product_sku_hash", pa.string()),
        ("category_hash", pa.string()),
        ("category_level_1", pa.string()),
        ("category_level_2", pa.string()),
        ("category_level_3", pa.string()),
        ("price_bucket", pa.int8()),
        ("description_vector", pa.list_(pa.float32())),
        ("image_vector", pa.list_(pa.float32())),
        ("has_description_vector", pa.bool_()),
        ("has_image_vector", pa.bool_()),
        ("has_any_metadata", pa.bool_()),
    ]
)

_QUARANTINE_ARROW_SCHEMA = pa.schema(
    [
        ("source_table", pa.string()),
        ("source_record_number", pa.int64()),
        ("identifier", pa.string()),
        ("quarantine_reason", pa.string()),
    ]
)


@dataclass(frozen=True)
class SourceFileSet:
    """Resolved paths to the three Coveo source CSV files."""

    browsing_csv: Path
    search_csv: Path
    catalog_csv: Path


def resolve_source_files(raw_dir: Path) -> SourceFileSet:
    """Locate full or sample Coveo CSV files inside ``raw_dir`` or standard archive subdirs."""
    candidate_dirs = [
        raw_dir,
        raw_dir / "train",
        raw_dir / "SIGIR-ecom-data-challenge" / "train",
    ]
    for base in candidate_dirs:
        full = SourceFileSet(
            browsing_csv=base / "browsing_train.csv",
            search_csv=base / "search_train.csv",
            catalog_csv=base / "sku_to_content.csv",
        )
        if full.browsing_csv.exists() and full.search_csv.exists() and full.catalog_csv.exists():
            return full

    for base in candidate_dirs:
        sample = SourceFileSet(
            browsing_csv=base / "browsing_train_sample.csv",
            search_csv=base / "search_train_sample.csv",
            catalog_csv=base / "sku_to_content_sample.csv",
        )
        if sample.browsing_csv.exists() and sample.search_csv.exists() and sample.catalog_csv.exists():
            return sample

    raise FileNotFoundError(
        f"Missing required Coveo CSV files in {raw_dir} (also checked train/ and SIGIR-ecom-data-challenge/train/)."
    )


def _validate_csv_header(csv_path: Path, expected_cols: tuple[str, ...]) -> None:
    if csv_path.stat().st_size == 0:
        raise ValueError(f"Empty CSV file rejected: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"CSV file has no header row: {csv_path}")
        first_data_row = next(reader, None)
        if first_data_row is None:
            raise ValueError(f"CSV file contains header only (no data rows): {csv_path}")
    res = validate_columns(header, expected_cols)
    if not res.is_valid:
        raise ValueError(
            f"Schema validation failed for {csv_path.name}: "
            f"missing={res.missing_columns}, unexpected={res.unexpected_columns}"
        )


def _open_duckdb(temp_dir: Path, memory_limit: str = "2GB", preserve_order: bool = True) -> duckdb.DuckDBPyConnection:
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit = '{memory_limit}';")
    con.execute(f"SET temp_directory = '{temp_dir.as_posix()}';")
    con.execute(f"SET preserve_insertion_order = {'true' if preserve_order else 'false'};")
    return con


def _fast_parse_sku_list(raw: str | None) -> list[str]:
    """Parse Coveo Python-literal SKU hash lists quickly with safe ast fallback."""
    if not raw:
        return []
    text = raw.strip()
    if not text or text == "[]":
        return []
    if text.startswith("['") and text.endswith("']") and '"' not in text and "\\" not in text:
        inner = text[2:-2]
        return inner.split("', '") if inner else []
    parsed = ast.literal_eval(text)
    if not isinstance(parsed, list):
        raise ValueError("SKU list field did not parse to a list")
    return [str(x) for x in parsed]


def _ingest_browsing_bucketed(
    browsing_csv: Path,
    output_parquet: Path,
    quarantine_parquet: Path,
    temp_dir: Path,
    memory_limit: str,
) -> dict[str, Any]:
    """Single-scan CSV validation + 16-bucket session-hash partitioning to avoid multi-GB temp spills."""
    _validate_csv_header(browsing_csv, BROWSING_COLUMNS)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)

    stage_dir = temp_dir / "browsing_stage"
    bucket_raw_dir = stage_dir / "raw_buckets"
    bucket_clean_dir = stage_dir / "clean_buckets"
    stage_dir.mkdir(parents=True, exist_ok=True)
    bucket_clean_dir.mkdir(parents=True, exist_ok=True)

    con = _open_duckdb(temp_dir, memory_limit=memory_limit, preserve_order=True)
    csv_sql = browsing_csv.as_posix()
    staged_all_pq = (stage_dir / "validated_all.parquet").as_posix()

    print("[Phase 2] Step 1/4: Streaming browsing CSV validation...", flush=True)
    # Single pass over raw CSV: assign source_record_number, validate, and write compact ZSTD Parquet
    con.execute(
        f"""
        COPY (
            WITH raw_non_empty AS (
                SELECT
                    session_id_hash,
                    event_type,
                    product_action,
                    product_sku_hash,
                    server_timestamp_epoch_ms,
                    hashed_url,
                    ROW_NUMBER() OVER () AS source_record_number
                FROM read_csv(
                    '{csv_sql}',
                    header = true,
                    all_varchar = true,
                    nullstr = ''
                )
                WHERE NOT (
                    session_id_hash IS NULL
                    AND event_type IS NULL
                    AND product_action IS NULL
                    AND product_sku_hash IS NULL
                    AND server_timestamp_epoch_ms IS NULL
                    AND hashed_url IS NULL
                )
            )
            SELECT
                source_record_number,
                session_id_hash,
                COALESCE(event_type, '') AS event_type_clean,
                COALESCE(product_action, '') AS product_action_clean,
                COALESCE(product_sku_hash, '') AS product_sku_clean,
                COALESCE(hashed_url, '') AS hashed_url_clean,
                TRY_CAST(server_timestamp_epoch_ms AS BIGINT) AS event_timestamp_ms,
                CASE
                    WHEN session_id_hash IS NULL OR NOT regexp_matches(session_id_hash, '^[0-9a-fA-F]{{64}}$')
                        THEN 'invalid_session_id'
                    WHEN TRY_CAST(server_timestamp_epoch_ms AS BIGINT) IS NULL
                         OR TRY_CAST(server_timestamp_epoch_ms AS BIGINT) <= 0
                        THEN 'invalid_timestamp'
                    WHEN COALESCE(event_type, '') NOT IN ('pageview', 'event_product', 'event')
                        THEN 'invalid_event_type'
                    WHEN COALESCE(product_action, '') NOT IN ('', 'detail', 'add', 'purchase', 'remove')
                        THEN 'invalid_product_action'
                    WHEN COALESCE(product_sku_hash, '') != ''
                         AND NOT regexp_matches(product_sku_hash, '^[0-9a-fA-F]{{64}}$')
                        THEN 'invalid_product_sku'
                    ELSE NULL
                END AS quarantine_reason
            FROM raw_non_empty
        ) TO '{staged_all_pq}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )

    raw_rows, valid_before_dedup, quarantined_rows = con.execute(
        f"""
        SELECT
            COUNT(*),
            COUNT(*) FILTER (WHERE quarantine_reason IS NULL),
            COUNT(*) FILTER (WHERE quarantine_reason IS NOT NULL)
        FROM read_parquet('{staged_all_pq}')
        """
    ).fetchone()

    con.execute(
        f"""
        COPY (
            SELECT
                'browsing' AS source_table,
                CAST(source_record_number AS BIGINT) AS source_record_number,
                COALESCE(session_id_hash, '') AS identifier,
                quarantine_reason
            FROM read_parquet('{staged_all_pq}')
            WHERE quarantine_reason IS NOT NULL
        ) TO '{quarantine_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )

    # Partition valid rows into 16 hex buckets by first character of session_id_hash (no global sort!)
    con.execute("SET preserve_insertion_order = false;")
    con.execute(
        f"""
        COPY (
            SELECT
                source_record_number,
                session_id_hash,
                event_type_clean,
                product_action_clean,
                product_sku_clean,
                hashed_url_clean,
                event_timestamp_ms,
                LOWER(SUBSTR(session_id_hash, 1, 1)) AS hex_bucket
            FROM read_parquet('{staged_all_pq}')
            WHERE quarantine_reason IS NULL
        ) TO '{bucket_raw_dir.as_posix()}' (FORMAT PARQUET, PARTITION_BY (hex_bucket), COMPRESSION ZSTD);
        """
    )
    Path(staged_all_pq).unlink(missing_ok=True)

    # Process each 1/16th bucket independently in bounded RAM
    clean_parts: list[Path] = []
    for idx, bucket in enumerate(_HEX_BUCKETS, start=1):
        b_dir = bucket_raw_dir / f"hex_bucket={bucket}"
        if not b_dir.exists():
            continue
        b_files = list(b_dir.glob("*.parquet"))
        if not b_files:
            continue
        out_part = bucket_clean_dir / f"part_{bucket}.parquet"
        con.execute(
            f"""
            COPY (
                WITH deduped AS (
                    SELECT
                        source_record_number,
                        session_id_hash,
                        event_type_clean,
                        product_action_clean,
                        product_sku_clean,
                        hashed_url_clean,
                        event_timestamp_ms
                    FROM read_parquet('{(b_dir / "*.parquet").as_posix()}')
                    QUALIFY ROW_NUMBER() OVER (
                        PARTITION BY
                            session_id_hash,
                            event_type_clean,
                            product_action_clean,
                            product_sku_clean,
                            event_timestamp_ms,
                            hashed_url_clean
                        ORDER BY source_record_number
                    ) = 1
                ),
                ordered AS (
                    SELECT
                        session_id_hash,
                        event_timestamp_ms AS event_timestamp,
                        event_type_clean AS event_type,
                        product_action_clean AS product_action,
                        NULLIF(product_sku_clean, '') AS product_sku_hash,
                        hashed_url_clean AS hashed_url,
                        ROW_NUMBER() OVER (
                            PARTITION BY session_id_hash
                            ORDER BY event_timestamp_ms, source_record_number
                        ) AS event_sequence,
                        source_record_number,
                        (COUNT(*) OVER (PARTITION BY session_id_hash, event_timestamp_ms) > 1) AS is_timestamp_tie,
                        (
                            COUNT(*) OVER (PARTITION BY session_id_hash, event_timestamp_ms, hashed_url_clean) > 1
                            AND event_type_clean = 'pageview'
                        ) AS is_paired_pdp_pageview,
                        COALESCE(
                            source_record_number < LAG(source_record_number) OVER (
                                PARTITION BY session_id_hash
                                ORDER BY event_timestamp_ms, source_record_number
                            ),
                            FALSE
                        ) AS was_reordered_from_raw
                    FROM deduped
                )
                SELECT
                    session_id_hash || '_' || CAST(event_sequence AS VARCHAR) AS event_id,
                    session_id_hash,
                    event_timestamp,
                    event_type,
                    product_action,
                    product_sku_hash,
                    hashed_url,
                    event_sequence,
                    source_record_number,
                    is_timestamp_tie,
                    is_paired_pdp_pageview,
                    was_reordered_from_raw,
                    CASE
                        WHEN is_paired_pdp_pageview THEN 'paired_pdp_pageview'
                        WHEN is_timestamp_tie THEN 'timestamp_tie'
                        ELSE 'ok'
                    END AS data_quality_flag
                FROM ordered
                ORDER BY session_id_hash, event_sequence
            ) TO '{out_part.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
        clean_parts.append(out_part)
        shutil.rmtree(b_dir, ignore_errors=True)
        print(f"  [browsing] processed bucket {bucket} ({idx}/16)", flush=True)

    # Concatenate already-sorted buckets without global re-sorting
    if clean_parts:
        parts_glob = (bucket_clean_dir / "part_*.parquet").as_posix()
        con.execute("SET preserve_insertion_order = true;")
        con.execute(
            f"""
            COPY (
                SELECT * FROM read_parquet('{parts_glob}')
            ) TO '{output_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
    else:
        con.execute(
            f"""
            COPY (
                SELECT
                    CAST(NULL AS VARCHAR) AS event_id,
                    CAST(NULL AS VARCHAR) AS session_id_hash,
                    CAST(NULL AS BIGINT) AS event_timestamp,
                    CAST(NULL AS VARCHAR) AS event_type,
                    CAST(NULL AS VARCHAR) AS product_action,
                    CAST(NULL AS VARCHAR) AS product_sku_hash,
                    CAST(NULL AS VARCHAR) AS hashed_url,
                    CAST(NULL AS BIGINT) AS event_sequence,
                    CAST(NULL AS BIGINT) AS source_record_number,
                    CAST(NULL AS BOOLEAN) AS is_timestamp_tie,
                    CAST(NULL AS BOOLEAN) AS is_paired_pdp_pageview,
                    CAST(NULL AS BOOLEAN) AS was_reordered_from_raw,
                    CAST(NULL AS VARCHAR) AS data_quality_flag
                WHERE FALSE
            ) TO '{output_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )

    (
        retained_rows,
        distinct_sessions,
        timestamp_tie_rows,
        paired_pdp_rows,
        reordered_rows,
    ) = con.execute(
        f"""
        SELECT
            COUNT(*),
            COUNT(DISTINCT session_id_hash),
            COALESCE(COUNT(*) FILTER (WHERE is_timestamp_tie), 0),
            COALESCE(COUNT(*) FILTER (WHERE is_paired_pdp_pageview), 0),
            COALESCE(COUNT(*) FILTER (WHERE was_reordered_from_raw), 0)
        FROM read_parquet('{output_parquet.as_posix()}')
        """
    ).fetchone()
    con.close()
    shutil.rmtree(stage_dir, ignore_errors=True)

    return {
        "raw_rows": int(raw_rows),
        "valid_rows_before_dedup": int(valid_before_dedup),
        "exact_duplicates_removed": int(valid_before_dedup - retained_rows),
        "quarantined_rows": int(quarantined_rows),
        "retained_rows": int(retained_rows),
        "distinct_sessions": int(distinct_sessions),
        "timestamp_tie_rows": int(timestamp_tie_rows),
        "paired_pdp_pageview_rows": int(paired_pdp_rows),
        "reordered_rows": int(reordered_rows),
    }


def _flush_batch(writer: pq.ParquetWriter, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    if not rows:
        return
    table = pa.Table.from_pylist(rows, schema=schema)
    writer.write_table(table)
    rows.clear()


def _ingest_search_chunked(
    search_csv: Path,
    output_parquet: Path,
    quarantine_parquet: Path,
    temp_dir: Path,
    memory_limit: str,
    batch_size: int = 25000,
) -> dict[str, Any]:
    """Stream-parse search CSV in fixed-size Arrow batches, then deduplicate/sort in DuckDB."""
    _validate_csv_header(search_csv, SEARCH_COLUMNS)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    print("[Phase 2] Step 2/4: Streaming search CSV ingestion...", flush=True)

    staged_pq = temp_dir / "_search_staged.parquet"
    temp_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = 0
    quarantined_count = 0
    batch: list[dict[str, Any]] = []
    q_batch: list[dict[str, Any]] = []

    with (
        search_csv.open("r", encoding="utf-8", newline="") as handle,
        pq.ParquetWriter(staged_pq, _SEARCH_ARROW_SCHEMA, compression="zstd") as writer,
        pq.ParquetWriter(quarantine_parquet, _QUARANTINE_ARROW_SCHEMA, compression="zstd") as q_writer,
    ):
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader, start=1):
            raw_rows += 1
            if raw_rows % 200000 == 0:
                print(f"  [search] parsed {raw_rows:,} rows...", flush=True)
            sid = (row.get("session_id_hash") or "").strip()
            if not is_valid_hash64(sid):
                quarantined_count += 1
                q_batch.append(
                    {
                        "source_table": "search",
                        "source_record_number": idx,
                        "identifier": sid,
                        "quarantine_reason": "invalid_session_id",
                    }
                )
                if len(q_batch) >= batch_size:
                    _flush_batch(q_writer, q_batch, _QUARANTINE_ARROW_SCHEMA)
                continue

            try:
                ts = parse_epoch_ms(row.get("server_timestamp_epoch_ms"))
                qvec = parse_dense_vector(row.get("query_vector"), expected_dim=EXPECTED_VECTOR_DIM)
                if qvec is None:
                    raise ValueError("Missing query_vector")
                returned_skus = _fast_parse_sku_list(row.get("product_skus_hash"))
                clicked_skus = _fast_parse_sku_list(row.get("clicked_skus_hash"))
            except (ValueError, SyntaxError, json.JSONDecodeError) as exc:
                quarantined_count += 1
                q_batch.append(
                    {
                        "source_table": "search",
                        "source_record_number": idx,
                        "identifier": sid,
                        "quarantine_reason": f"parse_error: {exc}",
                    }
                )
                if len(q_batch) >= batch_size:
                    _flush_batch(q_writer, q_batch, _QUARANTINE_ARROW_SCHEMA)
                continue

            batch.append(
                {
                    "session_id_hash": sid,
                    "event_timestamp": ts,
                    "query_vector": qvec,
                    "returned_products": returned_skus,
                    "clicked_products": clicked_skus,
                    "returned_count": len(returned_skus),
                    "clicked_count": len(clicked_skus),
                    "source_record_number": idx,
                }
            )
            if len(batch) >= batch_size:
                _flush_batch(writer, batch, _SEARCH_ARROW_SCHEMA)

        _flush_batch(writer, batch, _SEARCH_ARROW_SCHEMA)
        _flush_batch(q_writer, q_batch, _QUARANTINE_ARROW_SCHEMA)

    con = _open_duckdb(temp_dir, memory_limit=memory_limit, preserve_order=False)
    staged_sql = staged_pq.as_posix()
    out_sql = output_parquet.as_posix()

    con.execute(
        f"""
        COPY (
            WITH deduped AS (
                SELECT *
                FROM read_parquet('{staged_sql}')
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY session_id_hash, event_timestamp, returned_products, clicked_products
                    ORDER BY source_record_number
                ) = 1
            ),
            ordered AS (
                SELECT
                    *,
                    ROW_NUMBER() OVER (
                        PARTITION BY session_id_hash
                        ORDER BY event_timestamp, source_record_number
                    ) AS search_sequence
                FROM deduped
            )
            SELECT
                session_id_hash || '_s' || CAST(search_sequence AS VARCHAR) AS search_event_id,
                session_id_hash,
                event_timestamp,
                query_vector,
                returned_products,
                clicked_products,
                returned_count,
                clicked_count,
                search_sequence,
                source_record_number
            FROM ordered
            ORDER BY session_id_hash, search_sequence
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )

    valid_before_dedup = con.execute(f"SELECT COUNT(*) FROM read_parquet('{staged_sql}')").fetchone()[0]
    retained_rows, distinct_sessions, with_returned, with_clicked = con.execute(
        f"""
        SELECT
            COUNT(*),
            COUNT(DISTINCT session_id_hash),
            COALESCE(COUNT(*) FILTER (WHERE returned_count > 0), 0),
            COALESCE(COUNT(*) FILTER (WHERE clicked_count > 0), 0)
        FROM read_parquet('{out_sql}')
        """
    ).fetchone()
    con.close()
    staged_pq.unlink(missing_ok=True)

    return {
        "raw_rows": int(raw_rows),
        "quarantined_rows": int(quarantined_count),
        "exact_duplicates_removed": int(valid_before_dedup - retained_rows),
        "retained_rows": int(retained_rows),
        "distinct_sessions": int(distinct_sessions),
        "rows_with_returned_products": int(with_returned),
        "rows_with_clicked_products": int(with_clicked),
    }


def _ingest_catalog_chunked(
    catalog_csv: Path,
    output_parquet: Path,
    quarantine_parquet: Path,
    temp_dir: Path,
    memory_limit: str,
    batch_size: int = 25000,
) -> dict[str, Any]:
    """Stream-parse catalog CSV in fixed Arrow batches, then deduplicate SKUs in DuckDB."""
    _validate_csv_header(catalog_csv, CATALOG_COLUMNS)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    print("[Phase 2] Step 3/4: Streaming catalog CSV ingestion...", flush=True)

    staged_pq = temp_dir / "_catalog_staged.parquet"
    temp_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = 0
    quarantined_count = 0
    batch: list[dict[str, Any]] = []
    q_batch: list[dict[str, Any]] = []

    with (
        catalog_csv.open("r", encoding="utf-8", newline="") as handle,
        pq.ParquetWriter(staged_pq, _CATALOG_ARROW_SCHEMA, compression="zstd") as writer,
        pq.ParquetWriter(quarantine_parquet, _QUARANTINE_ARROW_SCHEMA, compression="zstd") as q_writer,
    ):
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader, start=1):
            raw_rows += 1
            sku = (row.get("product_sku_hash") or "").strip()
            if not is_valid_hash64(sku):
                quarantined_count += 1
                q_batch.append(
                    {
                        "source_table": "catalog",
                        "source_record_number": idx,
                        "identifier": sku,
                        "quarantine_reason": "invalid_product_sku",
                    }
                )
                if len(q_batch) >= batch_size:
                    _flush_batch(q_writer, q_batch, _QUARANTINE_ARROW_SCHEMA)
                continue

            try:
                desc_vec = parse_dense_vector(row.get("description_vector"), expected_dim=EXPECTED_VECTOR_DIM)
                img_vec = parse_dense_vector(row.get("image_vector"), expected_dim=EXPECTED_VECTOR_DIM)
                price_bucket = parse_price_bucket(row.get("price_bucket"))
            except (ValueError, json.JSONDecodeError) as exc:
                quarantined_count += 1
                q_batch.append(
                    {
                        "source_table": "catalog",
                        "source_record_number": idx,
                        "identifier": sku,
                        "quarantine_reason": f"parse_error: {exc}",
                    }
                )
                if len(q_batch) >= batch_size:
                    _flush_batch(q_writer, q_batch, _QUARANTINE_ARROW_SCHEMA)
                continue

            cat_raw = (row.get("category_hash") or "").strip() or None
            cat_parts = cat_raw.split("/") if cat_raw else []
            batch.append(
                {
                    "product_sku_hash": sku,
                    "category_hash": cat_raw,
                    "category_level_1": cat_parts[0] if len(cat_parts) >= 1 else None,
                    "category_level_2": cat_parts[1] if len(cat_parts) >= 2 else None,
                    "category_level_3": cat_parts[2] if len(cat_parts) >= 3 else None,
                    "price_bucket": price_bucket,
                    "description_vector": desc_vec,
                    "image_vector": img_vec,
                    "has_description_vector": desc_vec is not None,
                    "has_image_vector": img_vec is not None,
                    "has_any_metadata": any(x is not None for x in (cat_raw, price_bucket, desc_vec, img_vec)),
                }
            )
            if len(batch) >= batch_size:
                _flush_batch(writer, batch, _CATALOG_ARROW_SCHEMA)

        _flush_batch(writer, batch, _CATALOG_ARROW_SCHEMA)
        _flush_batch(q_writer, q_batch, _QUARANTINE_ARROW_SCHEMA)

    con = _open_duckdb(temp_dir, memory_limit=memory_limit, preserve_order=False)
    staged_sql = staged_pq.as_posix()
    out_sql = output_parquet.as_posix()
    con.execute(
        f"""
        COPY (
            SELECT *
            FROM read_parquet('{staged_sql}')
            QUALIFY ROW_NUMBER() OVER (PARTITION BY product_sku_hash) = 1
            ORDER BY product_sku_hash
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )

    valid_before_dedup = con.execute(f"SELECT COUNT(*) FROM read_parquet('{staged_sql}')").fetchone()[0]
    retained_products, with_meta, with_desc, with_img = con.execute(
        f"""
        SELECT
            COUNT(*),
            COALESCE(COUNT(*) FILTER (WHERE has_any_metadata), 0),
            COALESCE(COUNT(*) FILTER (WHERE has_description_vector), 0),
            COALESCE(COUNT(*) FILTER (WHERE has_image_vector), 0)
        FROM read_parquet('{out_sql}')
        """
    ).fetchone()
    con.close()
    staged_pq.unlink(missing_ok=True)

    return {
        "raw_rows": int(raw_rows),
        "quarantined_rows": int(quarantined_count),
        "duplicate_skus_removed": int(valid_before_dedup - retained_products),
        "retained_products": int(retained_products),
        "products_with_any_metadata": int(with_meta),
        "products_with_description_vector": int(with_desc),
        "products_with_image_vector": int(with_img),
    }


def _merge_quarantine_parquets(parts: list[Path], final_parquet: Path, temp_dir: Path, memory_limit: str) -> int:
    con = _open_duckdb(temp_dir, memory_limit=memory_limit, preserve_order=False)
    union_sql = " UNION ALL ".join(f"SELECT * FROM read_parquet('{p.as_posix()}')" for p in parts)
    con.execute(f"COPY ({union_sql}) TO '{final_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
    total = con.execute(f"SELECT COUNT(*) FROM read_parquet('{final_parquet.as_posix()}')").fetchone()[0]
    con.close()
    for p in parts:
        p.unlink(missing_ok=True)
    return int(total)


def build_unified_timeline_bucketed(
    silver_dir: Path,
    sql_path: Path,
    temp_dir: Path,
    memory_limit: str = "2GB",
) -> int:
    """Build unified chronological session timelines bucket-by-bucket within bounded RAM."""
    print("[Phase 2] Step 4/4: Building unified timeline Parquet (16 hex buckets)...", flush=True)
    sql_template = sql_path.read_text(encoding="utf-8")
    con = _open_duckdb(temp_dir, memory_limit=memory_limit, preserve_order=False)

    browsing_pq = (silver_dir / "fact_session_event.parquet").as_posix()
    search_pq = (silver_dir / "fact_search_event.parquet").as_posix()
    catalog_pq = (silver_dir / "dim_product.parquet").as_posix()
    timeline_pq = (silver_dir / "fact_unified_session_timeline.parquet").as_posix()

    tl_stage = temp_dir / "timeline_buckets"
    tl_stage.mkdir(parents=True, exist_ok=True)

    # For small datasets (<= 500k rows), run sql/session_events.sql directly in one shot
    total_browsing = con.execute(f"SELECT COUNT(*) FROM read_parquet('{browsing_pq}')").fetchone()[0]
    if total_browsing <= 500_000:
        rendered_sql = (
            sql_template.replace("{{BROWSING_PARQUET}}", browsing_pq)
            .replace("{{SEARCH_PARQUET}}", search_pq)
            .replace("{{CATALOG_PARQUET}}", catalog_pq)
            .replace("{{TIMELINE_PARQUET}}", timeline_pq)
        )
        con.execute(rendered_sql)
        row_count = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{timeline_pq}')").fetchone()[0])
        con.close()
        shutil.rmtree(tl_stage, ignore_errors=True)
        return row_count

    # For multi-million-row datasets, run the exact same SQL logic per hex bucket
    for idx, bucket in enumerate(_HEX_BUCKETS, start=1):
        part_pq = (tl_stage / f"tl_{bucket}.parquet").as_posix()
        con.execute(
            f"""
            COPY (
                WITH browsing_enriched AS (
                    SELECT
                        b.event_id AS unified_event_id,
                        b.session_id_hash,
                        b.event_timestamp,
                        FALSE AS is_search,
                        b.event_type,
                        b.product_action,
                        b.product_sku_hash,
                        b.hashed_url,
                        CAST(NULL AS INTEGER) AS search_returned_count,
                        CAST(NULL AS INTEGER) AS search_clicked_count,
                        p.category_hash,
                        p.price_bucket,
                        COALESCE(p.has_any_metadata, FALSE) AS has_product_metadata,
                        b.is_paired_pdp_pageview,
                        b.data_quality_flag,
                        0 AS event_source_rank,
                        b.source_record_number
                    FROM read_parquet('{browsing_pq}') AS b
                    LEFT JOIN read_parquet('{catalog_pq}') AS p
                        ON b.product_sku_hash = p.product_sku_hash
                    WHERE LOWER(SUBSTR(b.session_id_hash, 1, 1)) = '{bucket}'
                ),
                search_enriched AS (
                    SELECT
                        s.search_event_id AS unified_event_id,
                        s.session_id_hash,
                        s.event_timestamp,
                        TRUE AS is_search,
                        'search' AS event_type,
                        '' AS product_action,
                        CAST(NULL AS VARCHAR) AS product_sku_hash,
                        CAST(NULL AS VARCHAR) AS hashed_url,
                        s.returned_count AS search_returned_count,
                        s.clicked_count AS search_clicked_count,
                        CAST(NULL AS VARCHAR) AS category_hash,
                        CAST(NULL AS TINYINT) AS price_bucket,
                        FALSE AS has_product_metadata,
                        FALSE AS is_paired_pdp_pageview,
                        'ok' AS data_quality_flag,
                        1 AS event_source_rank,
                        s.source_record_number
                    FROM read_parquet('{search_pq}') AS s
                    WHERE LOWER(SUBSTR(s.session_id_hash, 1, 1)) = '{bucket}'
                ),
                combined AS (
                    SELECT * FROM browsing_enriched
                    UNION ALL
                    SELECT * FROM search_enriched
                )
                SELECT
                    unified_event_id,
                    session_id_hash,
                    event_timestamp,
                    ROW_NUMBER() OVER (
                        PARTITION BY session_id_hash
                        ORDER BY event_timestamp, event_source_rank, source_record_number
                    ) AS timeline_sequence,
                    is_search,
                    event_type,
                    product_action,
                    product_sku_hash,
                    hashed_url,
                    search_returned_count,
                    search_clicked_count,
                    category_hash,
                    price_bucket,
                    has_product_metadata,
                    is_paired_pdp_pageview,
                    data_quality_flag
                FROM combined
                ORDER BY session_id_hash, timeline_sequence
            ) TO '{part_pq}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
        print(f"  [timeline] merged bucket {bucket} ({idx}/16)", flush=True)

    con.execute("SET preserve_insertion_order = true;")
    con.execute(
        f"""
        COPY (
            SELECT * FROM read_parquet('{(tl_stage / "tl_*.parquet").as_posix()}')
        ) TO '{timeline_pq}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )
    row_count = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{timeline_pq}')").fetchone()[0])
    con.close()
    shutil.rmtree(tl_stage, ignore_errors=True)
    return row_count


def _compute_referential_integrity(silver_dir: Path, temp_dir: Path, memory_limit: str) -> dict[str, int]:
    con = _open_duckdb(temp_dir, memory_limit=memory_limit, preserve_order=False)
    b_pq = (silver_dir / "fact_session_event.parquet").as_posix()
    s_pq = (silver_dir / "fact_search_event.parquet").as_posix()
    c_pq = (silver_dir / "dim_product.parquet").as_posix()

    browsing_distinct_skus, browsing_skus_in_catalog = con.execute(
        f"""
        WITH b_skus AS (
            SELECT DISTINCT product_sku_hash
            FROM read_parquet('{b_pq}')
            WHERE product_sku_hash IS NOT NULL
        )
        SELECT
            COUNT(*),
            COALESCE(COUNT(*) FILTER (WHERE c.product_sku_hash IS NOT NULL), 0)
        FROM b_skus AS b
        LEFT JOIN read_parquet('{c_pq}') AS c
            ON b.product_sku_hash = c.product_sku_hash
        """
    ).fetchone()

    catalog_distinct_skus = con.execute(f"SELECT COUNT(*) FROM read_parquet('{c_pq}')").fetchone()[0]

    session_overlap = con.execute(
        f"""
        WITH b_sess AS (SELECT DISTINCT session_id_hash FROM read_parquet('{b_pq}')),
             s_sess AS (SELECT DISTINCT session_id_hash FROM read_parquet('{s_pq}'))
        SELECT COUNT(*)
        FROM b_sess
        INNER JOIN s_sess USING (session_id_hash)
        """
    ).fetchone()[0]

    con.close()
    return {
        "browsing_distinct_skus": int(browsing_distinct_skus),
        "catalog_distinct_skus": int(catalog_distinct_skus),
        "browsing_skus_in_catalog": int(browsing_skus_in_catalog),
        "browsing_and_search_session_overlap": int(session_overlap),
    }


def run_silver_pipeline(
    raw_dir: Path,
    silver_dir: Path,
    sql_dir: Path,
    force: bool = False,
    memory_limit: str = "2GB",
) -> dict[str, Any]:
    """Execute the Phase 2 Bronze -> Silver pipeline within bounded memory."""
    sources = resolve_source_files(raw_dir)
    silver_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = silver_dir / ".duckdb_tmp"
    # Clean up any leftover temp files from prior interrupted runs
    shutil.rmtree(temp_dir, ignore_errors=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = silver_dir / "bronze_manifest.json"
    print("[Phase 2] Computing Bronze SHA-256 manifest...", flush=True)
    new_manifest = build_bronze_manifest(
        raw_dir,
        file_paths=[sources.browsing_csv, sources.search_csv, sources.catalog_csv],
        include_row_counts=False,
    )
    if not force and manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            existing.get("files") == new_manifest.get("files")
            and (silver_dir / "fact_unified_session_timeline.parquet").exists()
        ):
            shutil.rmtree(temp_dir, ignore_errors=True)
            return {
                "status": "skipped_unchanged",
                "message": "Bronze file checksums match existing Silver build; pass force=True to rebuild.",
                "silver_dir": silver_dir.as_posix(),
            }

    q_b = temp_dir / "_q_browsing.parquet"
    q_s = temp_dir / "_q_search.parquet"
    q_c = temp_dir / "_q_catalog.parquet"

    browsing_stats = _ingest_browsing_bucketed(
        sources.browsing_csv,
        silver_dir / "fact_session_event.parquet",
        q_b,
        temp_dir,
        memory_limit,
    )
    search_stats = _ingest_search_chunked(
        sources.search_csv,
        silver_dir / "fact_search_event.parquet",
        q_s,
        temp_dir,
        memory_limit,
    )
    catalog_stats = _ingest_catalog_chunked(
        sources.catalog_csv,
        silver_dir / "dim_product.parquet",
        q_c,
        temp_dir,
        memory_limit,
    )

    total_quarantined = _merge_quarantine_parquets(
        [q_b, q_s, q_c],
        silver_dir / "quarantine_records.parquet",
        temp_dir,
        memory_limit,
    )
    timeline_rows = build_unified_timeline_bucketed(
        silver_dir,
        sql_dir / "session_events.sql",
        temp_dir,
        memory_limit=memory_limit,
    )
    ref_integrity = _compute_referential_integrity(silver_dir, temp_dir, memory_limit)
    shutil.rmtree(temp_dir, ignore_errors=True)

    manifest_path.write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")

    summary = {
        "status": "completed",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dir": raw_dir.as_posix(),
        "silver_dir": silver_dir.as_posix(),
        "browsing": browsing_stats,
        "search": search_stats,
        "catalog": catalog_stats,
        "unified_timeline_rows": timeline_rows,
        "total_quarantined_rows": total_quarantined,
        "referential_integrity": ref_integrity,
    }
    (silver_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="CartIQ Phase 2 Bronze -> Silver Parquet Pipeline")
    project_root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=project_root / "data" / "raw" / "sample",
        help="Directory containing Coveo CSV files (sample or full).",
    )
    parser.add_argument(
        "--silver-dir",
        type=Path,
        default=project_root / "data" / "silver" / "sample",
        help="Destination directory for Silver Parquet tables.",
    )
    parser.add_argument(
        "--sql-dir",
        type=Path,
        default=project_root / "sql",
        help="Directory containing DuckDB SQL transformations.",
    )
    parser.add_argument(
        "--memory-limit",
        type=str,
        default="2GB",
        help="DuckDB memory limit (e.g., 2GB).",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild even if Bronze checksums are unchanged.")
    args = parser.parse_args()

    result = run_silver_pipeline(
        args.raw_dir,
        args.silver_dir,
        args.sql_dir,
        force=args.force,
        memory_limit=args.memory_limit,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
