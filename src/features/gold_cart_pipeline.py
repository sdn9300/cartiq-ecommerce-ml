"""Phase 3 Gold-layer pipeline: cart-intent checkpoint dataset, split manifest, and leakage audit."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from src.features.target_construction import (
    DEFAULT_SPLIT_SEED,
    OFFICIAL_CHECKPOINTS,
    BrowsingEvent,
    ProductMetadata,
    assign_session_split,
    extract_cart_snapshots,
    normalize_unit_vector,
)

_HEX_BUCKETS = tuple("0123456789abcdef")

_GOLD_CART_SCHEMA = pa.schema(
    [
        ("session_id_hash", pa.string()),
        ("target_product_sku", pa.string()),
        ("first_add_timestamp_ms", pa.int64()),
        ("checkpoint", pa.int8()),
        ("sku_purchase_target", pa.int8()),
        ("session_purchase_target", pa.int8()),
        ("has_timestamp_tie", pa.bool_()),
        ("split_assignment", pa.string()),
        ("event_count", pa.int32()),
        ("non_paired_event_count", pa.int32()),
        ("unique_products_viewed", pa.int32()),
        ("product_detail_count", pa.int32()),
        ("pageview_count", pa.int32()),
        ("search_count", pa.int32()),
        ("cart_item_count", pa.int32()),
        ("unique_products_added", pa.int32()),
        ("remove_count", pa.int32()),
        ("elapsed_session_time_ms", pa.int64()),
        ("events_after_first_add", pa.int16()),
        ("target_product_views", pa.int32()),
        ("target_product_additions", pa.int32()),
        ("target_product_remove_count", pa.int32()),
        ("target_product_interest_ratio", pa.float32()),
        ("target_product_price_bucket", pa.int8()),
        ("target_product_has_metadata", pa.bool_()),
        ("target_product_has_desc_vec", pa.bool_()),
        ("target_product_has_img_vec", pa.bool_()),
        ("target_product_category_l1", pa.string()),
        ("search_returned_total", pa.int32()),
        ("search_clicked_total", pa.int32()),
        ("search_ctr", pa.float32()),
        ("target_appeared_in_search_results", pa.int8()),
        ("target_clicked_from_search", pa.int8()),
        ("max_search_target_cosine_sim", pa.float32()),
        ("mean_search_target_cosine_sim", pa.float32()),
        ("time_to_first_add_ms", pa.int64()),
        ("time_since_first_add_ms", pa.int64()),
        ("time_since_last_product_ms", pa.int64()),
        ("time_since_prev_target_interaction_ms", pa.int64()),
        ("time_between_cart_events_ms", pa.float32()),
        ("target_views_per_session_event", pa.float32()),
        ("has_search_before_first_add", pa.int8()),
        ("repeated_target_detail_flag", pa.int8()),
        ("distinct_categories_explored", pa.int32()),
        ("target_removed_after_add_flag", pa.int8()),
    ]
)


def _load_catalog_lookup(catalog_pq: Path) -> dict[str, ProductMetadata]:
    """Load catalog metadata lookup (~66k rows -> ~25 MB RAM)."""
    table = pq.read_table(
        catalog_pq,
        columns=[
            "product_sku_hash",
            "category_level_1",
            "price_bucket",
            "has_any_metadata",
            "has_description_vector",
            "has_image_vector",
            "description_vector",
        ],
    )
    lookup: dict[str, ProductMetadata] = {}
    for row in table.to_pylist():
        lookup[row["product_sku_hash"]] = ProductMetadata(
            category_level_1=row["category_level_1"],
            price_bucket=row["price_bucket"],
            has_any_metadata=bool(row["has_any_metadata"]),
            has_description_vector=bool(row["has_description_vector"]),
            has_image_vector=bool(row["has_image_vector"]),
            description_unit_vector=normalize_unit_vector(row["description_vector"]),
        )
    return lookup


def _open_duckdb(temp_dir: Path, memory_limit: str = "2GB") -> duckdb.DuckDBPyConnection:
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit = '{memory_limit}';")
    con.execute(f"SET temp_directory = '{temp_dir.as_posix()}';")
    return con


def _flush_gold_batch(writer: pq.ParquetWriter, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    table = pa.Table.from_pylist(rows, schema=_GOLD_CART_SCHEMA)
    writer.write_table(table)
    rows.clear()


def build_gold_cart_dataset(
    silver_dir: Path,
    gold_dir: Path,
    report_dir: Path,
    seed: int = DEFAULT_SPLIT_SEED,
    memory_limit: str = "2GB",
) -> dict[str, Any]:
    """Construct Gold cart-intent snapshots, session-level splits, and leakage audit report."""
    browsing_pq = silver_dir / "fact_session_event.parquet"
    search_pq = silver_dir / "fact_search_event.parquet"
    catalog_pq = silver_dir / "dim_product.parquet"
    for p in (browsing_pq, search_pq, catalog_pq):
        if not p.exists():
            raise FileNotFoundError(f"Missing Silver Parquet table: {p}")

    gold_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = gold_dir / ".duckdb_tmp"
    shutil.rmtree(temp_dir, ignore_errors=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    print("[Phase 3] Loading catalog metadata lookup...", flush=True)
    catalog_lookup = _load_catalog_lookup(catalog_pq)

    con = _open_duckdb(temp_dir, memory_limit=memory_limit)
    cart_sessions_pq = (temp_dir / "cart_sessions.parquet").as_posix()

    print("[Phase 3] Identifying candidate cart sessions...", flush=True)
    con.execute(
        f"""
        COPY (
            SELECT DISTINCT session_id_hash
            FROM read_parquet('{browsing_pq.as_posix()}')
            WHERE product_action = 'add'
        ) TO '{cart_sessions_pq}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )
    total_cart_sessions = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{cart_sessions_pq}')").fetchone()[0])

    # Partition browsing + search events of cart sessions into 16 buckets for bounded-RAM streaming
    b_bucket_dir = temp_dir / "b_buckets"
    s_bucket_dir = temp_dir / "s_buckets"
    con.execute(
        f"""
        COPY (
            SELECT
                b.session_id_hash,
                b.event_type,
                b.product_action,
                COALESCE(b.product_sku_hash, '') AS product_sku_hash,
                b.event_timestamp,
                b.hashed_url,
                b.source_record_number,
                b.is_paired_pdp_pageview,
                LOWER(SUBSTR(b.session_id_hash, 1, 1)) AS hex_bucket
            FROM read_parquet('{browsing_pq.as_posix()}') AS b
            INNER JOIN read_parquet('{cart_sessions_pq}') AS cs
                USING (session_id_hash)
        ) TO '{b_bucket_dir.as_posix()}' (FORMAT PARQUET, PARTITION_BY (hex_bucket), COMPRESSION ZSTD);
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT
                s.session_id_hash,
                s.event_timestamp,
                s.query_vector,
                s.returned_products,
                s.clicked_products,
                s.source_record_number,
                LOWER(SUBSTR(s.session_id_hash, 1, 1)) AS hex_bucket
            FROM read_parquet('{search_pq.as_posix()}') AS s
            INNER JOIN read_parquet('{cart_sessions_pq}') AS cs
                USING (session_id_hash)
        ) TO '{s_bucket_dir.as_posix()}' (FORMAT PARQUET, PARTITION_BY (hex_bucket), COMPRESSION ZSTD);
        """
    )

    gold_pq = gold_dir / "fact_cart_prediction.parquet"
    exclusion_counts: Counter[str] = Counter()
    split_session_counts: Counter[str] = Counter()
    split_row_counts: Counter[str] = Counter()
    checkpoint_counts: Counter[int] = Counter()
    checkpoint_sku_pos: Counter[int] = Counter()
    checkpoint_sess_pos: Counter[int] = Counter()
    eligible_sessions = 0
    sessions_without_snapshots = 0
    sku_pos_sessions = 0
    sess_pos_sessions = 0
    multi_add_sessions = 0
    total_snapshots = 0

    with pq.ParquetWriter(gold_pq, _GOLD_CART_SCHEMA, compression="zstd") as writer:
        batch_rows: list[dict[str, Any]] = []
        for idx, bucket in enumerate(_HEX_BUCKETS, start=1):
            b_dir = b_bucket_dir / f"hex_bucket={bucket}"
            if not b_dir.exists() or not list(b_dir.glob("*.parquet")):
                continue

            b_rows = con.execute(
                f"""
                SELECT
                    session_id_hash,
                    event_type,
                    product_action,
                    product_sku_hash,
                    event_timestamp,
                    hashed_url,
                    source_record_number,
                    is_paired_pdp_pageview
                FROM read_parquet('{(b_dir / "*.parquet").as_posix()}')
                ORDER BY session_id_hash, event_timestamp, source_record_number
                """
            ).fetchall()

            session_events: dict[str, list[BrowsingEvent]] = {}
            for sid, et, pa_act, sku, ts, url, rec_no, is_paired in b_rows:
                meta = catalog_lookup.get(sku) if sku else None
                session_events.setdefault(sid, []).append(
                    BrowsingEvent(
                        session_id_hash=sid,
                        event_type=et,
                        product_action=pa_act,
                        product_sku_hash=sku,
                        server_timestamp_epoch_ms=int(ts),
                        hashed_url=url or "",
                        source_record_number=int(rec_no),
                        is_search=False,
                        is_paired_pdp_pageview=bool(is_paired),
                        category_level_1=meta.category_level_1 if meta else None,
                    )
                )

            s_dir = s_bucket_dir / f"hex_bucket={bucket}"
            if s_dir.exists() and list(s_dir.glob("*.parquet")):
                s_rows = con.execute(
                    f"""
                    SELECT
                        session_id_hash,
                        event_timestamp,
                        query_vector,
                        returned_products,
                        clicked_products,
                        source_record_number
                    FROM read_parquet('{(s_dir / "*.parquet").as_posix()}')
                    """
                ).fetchall()
                for sid, ts, qvec, ret_list, clk_list, rec_no in s_rows:
                    if sid not in session_events:
                        continue
                    session_events[sid].append(
                        BrowsingEvent(
                            session_id_hash=sid,
                            event_type="search",
                            product_action="",
                            product_sku_hash="",
                            server_timestamp_epoch_ms=int(ts),
                            hashed_url="",
                            source_record_number=int(rec_no),
                            is_search=True,
                            is_paired_pdp_pageview=False,
                            search_returned_products=tuple(ret_list or ()),
                            search_clicked_products=tuple(clk_list or ()),
                            query_unit_vector=normalize_unit_vector(qvec),
                        )
                    )

            for sid, evs in session_events.items():
                add_cnt = sum(1 for e in evs if e.product_action == "add")
                outcome = extract_cart_snapshots(
                    evs,
                    checkpoints=OFFICIAL_CHECKPOINTS,
                    catalog_lookup=catalog_lookup,
                )
                if outcome.exclusion_reason is not None:
                    exclusion_counts[outcome.exclusion_reason] += 1
                    continue

                if not outcome.snapshots:
                    sessions_without_snapshots += 1
                    continue

                eligible_sessions += 1
                if add_cnt > 1:
                    multi_add_sessions += 1

                split = assign_session_split(sid, seed=seed)
                split_session_counts[split] += 1
                if outcome.snapshots[0].sku_purchase_target == 1:
                    sku_pos_sessions += 1
                if outcome.snapshots[0].session_purchase_target == 1:
                    sess_pos_sessions += 1

                for snap in outcome.snapshots:
                    total_snapshots += 1
                    split_row_counts[split] += 1
                    checkpoint_counts[snap.checkpoint] += 1
                    checkpoint_sku_pos[snap.checkpoint] += snap.sku_purchase_target
                    checkpoint_sess_pos[snap.checkpoint] += snap.session_purchase_target
                    row_dict: dict[str, Any] = {
                        "session_id_hash": snap.session_id_hash,
                        "target_product_sku": snap.target_product_sku,
                        "first_add_timestamp_ms": snap.first_add_timestamp_ms,
                        "checkpoint": snap.checkpoint,
                        "sku_purchase_target": snap.sku_purchase_target,
                        "session_purchase_target": snap.session_purchase_target,
                        "has_timestamp_tie": snap.has_timestamp_tie,
                        "split_assignment": split,
                    }
                    row_dict.update(snap.features)
                    batch_rows.append(row_dict)
                    if len(batch_rows) >= 20000:
                        _flush_gold_batch(writer, batch_rows)

            shutil.rmtree(b_dir, ignore_errors=True)
            shutil.rmtree(s_dir, ignore_errors=True)
            print(f"  [gold] processed bucket {bucket} ({idx}/16) - snapshots so far: {total_snapshots:,}", flush=True)

        _flush_gold_batch(writer, batch_rows)

    # Verify zero session-ID overlap across train/val/test partitions via DuckDB
    overlap_check = con.execute(
        f"""
        SELECT COUNT(*) FROM (
            SELECT session_id_hash
            FROM read_parquet('{gold_pq.as_posix()}')
            GROUP BY session_id_hash
            HAVING COUNT(DISTINCT split_assignment) > 1
        )
        """
    ).fetchone()[0]
    con.close()
    shutil.rmtree(temp_dir, ignore_errors=True)

    checkpoint_summary = {}
    for k in OFFICIAL_CHECKPOINTS:
        cnt = checkpoint_counts[k]
        sku_p = checkpoint_sku_pos[k]
        sess_p = checkpoint_sess_pos[k]
        checkpoint_summary[str(k)] = {
            "rows": cnt,
            "sku_positive_count": sku_p,
            "sku_positive_rate_pct": round((sku_p / cnt) * 100.0, 2) if cnt else 0.0,
            "session_positive_count": sess_p,
            "session_positive_rate_pct": round((sess_p / cnt) * 100.0, 2) if cnt else 0.0,
        }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "gold_parquet": gold_pq.as_posix(),
        "total_cart_sessions_seen": total_cart_sessions,
        "eligible_sessions_with_snapshots": eligible_sessions,
        "sessions_with_zero_valid_snapshots": sessions_without_snapshots,
        "multi_add_sessions": multi_add_sessions,
        "exclusions": dict(exclusion_counts),
        "total_checkpoint_snapshots": total_snapshots,
        "session_split_leakage_count": int(overlap_check),
        "splits": {
            split: {
                "sessions": split_session_counts[split],
                "snapshots": split_row_counts[split],
            }
            for split in ("train", "val", "test")
        },
        "label_distribution": {
            "session_level": {
                "sku_purchase_positive_sessions": sku_pos_sessions,
                "sku_purchase_positive_rate_pct": round((sku_pos_sessions / eligible_sessions) * 100.0, 2)
                if eligible_sessions
                else 0.0,
                "session_purchase_positive_sessions": sess_pos_sessions,
                "session_purchase_positive_rate_pct": round((sess_pos_sessions / eligible_sessions) * 100.0, 2)
                if eligible_sessions
                else 0.0,
            },
            "by_checkpoint": checkpoint_summary,
        },
    }

    manifest_path = gold_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    _write_phase3_report(manifest, report_dir / "target_construction_and_leakage_report.md", report_dir / "target_construction_and_leakage_report.json")
    return manifest


def _write_phase3_report(manifest: dict[str, Any], md_path: Path, json_path: Path) -> None:
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    ex = manifest["exclusions"]
    ld = manifest["label_distribution"]
    sess_ld = ld["session_level"]

    lines = [
        "# CartIQ Phase 3: Target Construction, Split Manifest & Leakage Audit Report",
        "",
        f"- **Generated (UTC)**: `{manifest['generated_at_utc']}`",
        f"- **Gold Dataset**: `{manifest['gold_parquet']}`",
        f"- **Deterministic Split Seed**: `{manifest['seed']}` (70% train / 15% val / 15% test by `session_id_hash`)",
        f"- **Cross-Split Session Leakage Check**: `{manifest['session_split_leakage_count']}` overlapping sessions (must be `0`)",
        "",
        "## 1. Cart Session Filtering & Edge-Case Exclusions",
        f"- **Total candidate sessions with `add` event**: {manifest['total_cart_sessions_seen']:,}",
        f"- **Eligible sessions producing >= 1 checkpoint snapshot**: {manifest['eligible_sessions_with_snapshots']:,}",
        f"- **Sessions with zero valid pre-purchase checkpoints (e.g., immediate purchase after first add)**: {manifest['sessions_with_zero_valid_snapshots']:,}",
        f"- **Eligible sessions with > 1 `add` event (multi-add)**: {manifest['multi_add_sessions']:,}",
        f"- **Total checkpoint snapshots generated**: {manifest['total_checkpoint_snapshots']:,}",
        "",
        "| Exclusion Reason | Excluded Sessions |",
        "| :--- | ---: |",
    ]
    if ex:
        for reason, cnt in sorted(ex.items()):
            lines.append(f"| `{reason}` | {cnt:,} |")
    else:
        lines.append("| *(none)* | 0 |")

    lines.extend(
        [
            "",
            "## 2. Target Label Distribution (Primary SKU-Specific vs. Sensitivity Session-Level)",
            f"- **Primary (`sku_purchase_target == 1`)**: {sess_ld['sku_purchase_positive_sessions']:,} / {manifest['eligible_sessions_with_snapshots']:,} sessions (**{sess_ld['sku_purchase_positive_rate_pct']}%**)",
            f"- **Sensitivity (`session_purchase_target == 1`)**: {sess_ld['session_purchase_positive_sessions']:,} / {manifest['eligible_sessions_with_snapshots']:,} sessions (**{sess_ld['session_purchase_positive_rate_pct']}%**)",
            "",
            "| Checkpoint (`nb_after_add`) | Snapshots | `sku_purchase_target` Positives (%) | `session_purchase_target` Positives (%) |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for k, stats in ld["by_checkpoint"].items():
        lines.append(
            f"| `T{k}` | {stats['rows']:,} | {stats['sku_positive_count']:,} ({stats['sku_positive_rate_pct']}%) | {stats['session_positive_count']:,} ({stats['session_positive_rate_pct']}%) |"
        )

    lines.extend(
        [
            "",
            "## 3. Session-Level Train / Validation / Test Partition",
            "| Split | Sessions | Checkpoint Snapshots |",
            "| :--- | ---: | ---: |",
        ]
    )
    for split in ("train", "val", "test"):
        sp = manifest["splits"][split]
        lines.append(f"| `{split}` | {sp['sessions']:,} | {sp['snapshots']:,} |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="CartIQ Phase 3 Gold Cart-Intent Pipeline")
    project_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--silver-dir", type=Path, default=project_root / "data" / "silver" / "full")
    parser.add_argument("--gold-dir", type=Path, default=project_root / "data" / "gold" / "full")
    parser.add_argument("--report-dir", type=Path, default=project_root / "reports")
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--memory-limit", type=str, default="2GB")
    args = parser.parse_args()

    manifest = build_gold_cart_dataset(
        silver_dir=args.silver_dir,
        gold_dir=args.gold_dir,
        report_dir=args.report_dir,
        seed=args.seed,
        memory_limit=args.memory_limit,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
