"""Exploratory audit script for Coveo SIGIR eCommerce CSV files."""

from __future__ import annotations

import ast
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def _parse_json_vector(raw: str) -> list[float] | None:
    if not raw or not raw.strip():
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("Expected list for dense vector")
    return [float(x) for x in parsed]


def _parse_sku_list(raw: str) -> list[str]:
    if not raw or not raw.strip():
        return []
    parsed = ast.literal_eval(raw)
    if not isinstance(parsed, list):
        raise ValueError("Expected list for SKU hash array")
    return [str(x) for x in parsed]


def audit_sample_dataset(raw_dir: Path) -> dict:
    """Inspect schemas, frequencies, nulls, ordering, vectors, and cross-file overlap."""
    browsing_path = raw_dir / "browsing_train_sample.csv"
    search_path = raw_dir / "search_train_sample.csv"
    sku_path = raw_dir / "sku_to_content_sample.csv"

    with browsing_path.open("r", encoding="utf-8", newline="") as f:
        browsing_reader = csv.DictReader(f)
        browsing_cols = browsing_reader.fieldnames or []
        browsing_rows = list(browsing_reader)

    with search_path.open("r", encoding="utf-8", newline="") as f:
        search_reader = csv.DictReader(f)
        search_cols = search_reader.fieldnames or []
        search_rows = list(search_reader)

    with sku_path.open("r", encoding="utf-8", newline="") as f:
        sku_reader = csv.DictReader(f)
        sku_cols = sku_reader.fieldnames or []
        sku_rows = list(sku_reader)

    event_types = Counter(r["event_type"] for r in browsing_rows)
    product_actions = Counter(r["product_action"] or "<EMPTY>" for r in browsing_rows)
    browsing_nulls = {
        col: sum(1 for r in browsing_rows if not r[col]) for col in browsing_cols
    }
    browsing_exact_dups = len(browsing_rows) - len(
        {tuple(r[c] for c in browsing_cols) for r in browsing_rows}
    )

    sessions: dict[str, list[dict]] = defaultdict(list)
    for r in browsing_rows:
        sessions[r["session_id_hash"]].append(r)

    session_summaries = {}
    for sid, evts in sessions.items():
        raw_ts = [int(e["server_timestamp_epoch_ms"]) for e in evts]
        is_sorted_in_file = raw_ts == sorted(raw_ts)
        ts_counts = Counter(raw_ts)
        tie_timestamps = {ts: cnt for ts, cnt in ts_counts.items() if cnt > 1}
        sorted_evts = sorted(evts, key=lambda e: int(e["server_timestamp_epoch_ms"]))
        duration_sec = (max(raw_ts) - min(raw_ts)) / 1000.0
        session_summaries[sid] = {
            "event_count": len(evts),
            "is_chronological_in_file": is_sorted_in_file,
            "timestamp_ties": len(tie_timestamps),
            "duration_seconds": round(duration_sec, 3),
            "distinct_skus": len({e["product_sku_hash"] for e in evts if e["product_sku_hash"]}),
            "actions_sequence": [
                e["product_action"] if e["product_action"] else e["event_type"]
                for e in sorted_evts
            ],
        }

    search_nulls = {col: sum(1 for r in search_rows if not r[col]) for col in search_cols}
    query_dims = Counter(
        len(_parse_json_vector(r["query_vector"]) or []) for r in search_rows
    )
    returned_counts = [len(_parse_sku_list(r["product_skus_hash"])) for r in search_rows]
    clicked_counts = [len(_parse_sku_list(r["clicked_skus_hash"])) for r in search_rows]

    sku_nulls = {col: sum(1 for r in sku_rows if not r[col]) for col in sku_cols}
    desc_dims = Counter(
        len(v) for r in sku_rows if (v := _parse_json_vector(r["description_vector"])) is not None
    )
    img_dims = Counter(
        len(v) for r in sku_rows if (v := _parse_json_vector(r["image_vector"])) is not None
    )
    price_buckets = [r["price_bucket"] for r in sku_rows if r["price_bucket"]]

    browsing_sessions = set(sessions.keys())
    search_sessions = {r["session_id_hash"] for r in search_rows}
    browsing_skus = {r["product_sku_hash"] for r in browsing_rows if r["product_sku_hash"]}
    search_returned_skus = {
        sku for r in search_rows for sku in _parse_sku_list(r["product_skus_hash"])
    }
    catalog_skus = {r["product_sku_hash"] for r in sku_rows if r["product_sku_hash"]}

    return {
        "browsing": {
            "columns": browsing_cols,
            "row_count": len(browsing_rows),
            "distinct_sessions": len(browsing_sessions),
            "distinct_skus": len(browsing_skus),
            "event_types": dict(event_types),
            "product_actions": dict(product_actions),
            "null_counts": browsing_nulls,
            "exact_duplicate_rows": browsing_exact_dups,
            "sessions": session_summaries,
        },
        "search": {
            "columns": search_cols,
            "row_count": len(search_rows),
            "distinct_sessions": len(search_sessions),
            "null_counts": search_nulls,
            "query_vector_dims": dict(query_dims),
            "returned_sku_counts": returned_counts,
            "clicked_sku_counts": clicked_counts,
        },
        "catalog": {
            "columns": sku_cols,
            "row_count": len(sku_rows),
            "distinct_skus": len(catalog_skus),
            "null_counts": sku_nulls,
            "description_vector_dims": dict(desc_dims),
            "image_vector_dims": dict(img_dims),
            "non_null_price_buckets": price_buckets,
        },
        "cross_file_overlap": {
            "browsing_and_search_session_overlap": len(browsing_sessions & search_sessions),
            "browsing_and_catalog_sku_overlap": len(browsing_skus & catalog_skus),
            "search_returned_and_catalog_sku_overlap": len(search_returned_skus & catalog_skus),
        },
    }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    report = audit_sample_dataset(project_root / "data" / "raw" / "sample")
    print(json.dumps(report, indent=2))
