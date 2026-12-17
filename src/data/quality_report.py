"""Generate measurable Data Quality Reports from Silver Parquet tables via streaming DuckDB."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb


def _duckdb_null_profile(con: duckdb.DuckDBPyConnection, parquet_path: Path) -> dict[str, dict[str, float | int]]:
    pq_sql = parquet_path.as_posix()
    cols = [row[0] for row in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{pq_sql}')").fetchall()]
    total = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{pq_sql}')").fetchone()[0])
    if total == 0:
        return {c: {"null_count": 0, "null_pct": 0.0} for c in cols}

    exprs = ", ".join(f"COUNT(*) - COUNT(\"{c}\") AS \"{c}\"" for c in cols)
    counts = con.execute(f"SELECT {exprs} FROM read_parquet('{pq_sql}')").fetchone()
    profile: dict[str, dict[str, float | int]] = {}
    for col, null_count in zip(cols, counts):
        nc = int(null_count)
        profile[col] = {"null_count": nc, "null_pct": round((nc / total) * 100.0, 2)}
    return profile


def generate_data_quality_report(
    silver_dir: Path,
    json_out: Path,
    md_out: Path,
    memory_limit: str = "3GB",
) -> dict[str, Any]:
    """Compute completeness, validity, uniqueness, consistency, and sequence metrics out-of-core."""
    browsing_pq = silver_dir / "fact_session_event.parquet"
    search_pq = silver_dir / "fact_search_event.parquet"
    catalog_pq = silver_dir / "dim_product.parquet"
    timeline_pq = silver_dir / "fact_unified_session_timeline.parquet"
    quarantine_pq = silver_dir / "quarantine_records.parquet"
    summary_json = silver_dir / "pipeline_summary.json"

    for required in (browsing_pq, search_pq, catalog_pq, timeline_pq, quarantine_pq):
        if not required.exists():
            raise FileNotFoundError(f"Missing Silver Parquet artifact: {required}")

    pipeline_summary = (
        json.loads(summary_json.read_text(encoding="utf-8"))
        if summary_json.exists()
        else {}
    )

    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit = '{memory_limit}';")

    browsing_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{browsing_pq.as_posix()}')").fetchone()[0])
    search_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{search_pq.as_posix()}')").fetchone()[0])
    catalog_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{catalog_pq.as_posix()}')").fetchone()[0])
    timeline_rows = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{timeline_pq.as_posix()}')").fetchone()[0])

    consistency_rows = con.execute(
        f"""
        SELECT event_type, product_action, COUNT(*) AS cnt
        FROM read_parquet('{browsing_pq.as_posix()}')
        GROUP BY event_type, product_action
        ORDER BY cnt DESC
        """
    ).fetchall()

    paired_count, tie_count, reordered_count = con.execute(
        f"""
        SELECT
            COALESCE(COUNT(*) FILTER (WHERE is_paired_pdp_pageview), 0),
            COALESCE(COUNT(*) FILTER (WHERE is_timestamp_tie), 0),
            COALESCE(COUNT(*) FILTER (WHERE was_reordered_from_raw), 0)
        FROM read_parquet('{browsing_pq.as_posix()}')
        """
    ).fetchone()

    q_total = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{quarantine_pq.as_posix()}')").fetchone()[0])
    q_breakdown_rows = con.execute(
        f"""
        SELECT source_table, quarantine_reason, COUNT(*) AS len
        FROM read_parquet('{quarantine_pq.as_posix()}')
        GROUP BY source_table, quarantine_reason
        ORDER BY len DESC
        """
    ).fetchall()

    completeness = {
        "fact_session_event": _duckdb_null_profile(con, browsing_pq),
        "fact_search_event": _duckdb_null_profile(con, search_pq),
        "dim_product": _duckdb_null_profile(con, catalog_pq),
    }
    con.close()

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "silver_dir": silver_dir.as_posix(),
        "pipeline_summary": pipeline_summary,
        "completeness": completeness,
        "consistency": {
            "event_type_x_product_action": [
                {"event_type": et, "product_action": pa, "count": int(cnt)}
                for et, pa, cnt in consistency_rows
            ],
            "paired_pdp_pageview_count": int(paired_count),
        },
        "sequence_quality": {
            "timeline_total_rows": timeline_rows,
            "browsing_timestamp_ties": int(tie_count),
            "browsing_reordered_from_raw": int(reordered_count),
        },
        "quarantine": {
            "total_quarantined": q_total,
            "breakdown": [
                {"source_table": st, "quarantine_reason": qr, "len": int(cnt)}
                for st, qr, cnt in q_breakdown_rows
            ],
        },
    }

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    b_stats = pipeline_summary.get("browsing", {})
    s_stats = pipeline_summary.get("search", {})
    c_stats = pipeline_summary.get("catalog", {})
    ref = pipeline_summary.get("referential_integrity", {})

    lines = [
        "# CartIQ Phase 2 Data Quality Report",
        "",
        f"- **Generated (UTC)**: `{report['generated_at_utc']}`",
        f"- **Silver Directory**: `{silver_dir.as_posix()}`",
        "",
        "## 1. Ingestion, Validity & Deduplication Summary",
        "",
        "| Table | Raw Rows | Quarantined | Exact Duplicates Removed | Retained Rows | Distinct Sessions / SKUs |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| `fact_session_event` | {b_stats.get('raw_rows', browsing_rows):,} | {b_stats.get('quarantined_rows', 0):,} | {b_stats.get('exact_duplicates_removed', 0):,} | {browsing_rows:,} | {b_stats.get('distinct_sessions', 0):,} sessions |",
        f"| `fact_search_event` | {s_stats.get('raw_rows', search_rows):,} | {s_stats.get('quarantined_rows', 0):,} | {s_stats.get('exact_duplicates_removed', 0):,} | {search_rows:,} | {s_stats.get('distinct_sessions', 0):,} sessions |",
        f"| `dim_product` | {c_stats.get('raw_rows', catalog_rows):,} | {c_stats.get('quarantined_rows', 0):,} | {c_stats.get('duplicate_skus_removed', 0):,} | {catalog_rows:,} | {catalog_rows:,} SKUs |",
        "",
        "## 2. Sequence & Consistency Checks",
        f"- **Unified timeline rows (`fact_unified_session_timeline`)**: {timeline_rows:,}",
        f"- **Browsing timestamp ties flagged**: {report['sequence_quality']['browsing_timestamp_ties']:,}",
        f"- **Paired PDP `detail` + `pageview` rows flagged**: {report['consistency']['paired_pdp_pageview_count']:,}",
        f"- **Rows reordered relative to raw file position**: {report['sequence_quality']['browsing_reordered_from_raw']:,}",
        "",
        "### Event Type × Product Action Distribution",
        "| `event_type` | `product_action` | Count |",
        "| :--- | :--- | ---: |",
    ]
    for item in report["consistency"]["event_type_x_product_action"]:
        pa_disp = item["product_action"] or "<EMPTY>"
        lines.append(f"| `{item['event_type']}` | `{pa_disp}` | {item['count']:,} |")

    lines.extend(
        [
            "",
            "## 3. Referential Integrity & Vector/Metadata Completeness",
            f"- **Browsing SKUs found in `dim_product`**: {ref.get('browsing_skus_in_catalog', 0):,} / {ref.get('browsing_distinct_skus', 0):,}",
            f"- **Browsing & Search session overlap**: {ref.get('browsing_and_search_session_overlap', 0):,}",
            f"- **Catalog products with any metadata**: {c_stats.get('products_with_any_metadata', 0):,} / {catalog_rows:,}",
            f"- **Catalog products with 50-dim `description_vector`**: {c_stats.get('products_with_description_vector', 0):,} / {catalog_rows:,}",
            f"- **Catalog products with 50-dim `image_vector`**: {c_stats.get('products_with_image_vector', 0):,} / {catalog_rows:,}",
            f"- **Total quarantined rows**: {q_total:,}",
            "",
        ]
    )

    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 2 Data Quality Report")
    project_root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--silver-dir",
        type=Path,
        default=project_root / "data" / "silver" / "sample",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=project_root / "reports" / "data_quality_report.json",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=project_root / "reports" / "data_quality_report.md",
    )
    parser.add_argument("--memory-limit", type=str, default="3GB")
    args = parser.parse_args()
    report = generate_data_quality_report(
        args.silver_dir, args.json_out, args.md_out, memory_limit=args.memory_limit
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "md_out": args.md_out.as_posix(),
                "timeline_rows": report["sequence_quality"]["timeline_total_rows"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
