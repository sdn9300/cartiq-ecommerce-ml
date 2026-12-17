"""Phase 6 Gold pipeline: construct session-prefix recommendation examples without leakage."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from src.features.target_construction import DEFAULT_SPLIT_SEED, assign_session_split

_HEX_BUCKETS = tuple("0123456789abcdef")

_GOLD_REC_SCHEMA = pa.schema(
    [
        ("session_id_hash", pa.string()),
        ("split_assignment", pa.string()),
        ("prefix_length", pa.int32()),
        ("prefix_product_skus", pa.list_(pa.string())),
        ("prefix_product_actions", pa.list_(pa.string())),
        ("prefix_has_search", pa.bool_()),
        ("prefix_last_query_vector", pa.list_(pa.float32())),
        ("next_product_target", pa.string()),
        ("subsequent_products_target", pa.list_(pa.string())),
        ("is_cold_start_prefix", pa.bool_()),
        ("is_repeat_next_item", pa.bool_()),
    ]
)


def _deterministic_cut_index(session_id_hash: str, n_prod: int, seed: int) -> int:
    """Pick a deterministic cut point in [1, n_prod - 1] (requires n_prod >= 2)."""
    digest = hashlib.blake2b(f"cut:{seed}:{session_id_hash}".encode("utf-8"), digest_size=8).digest()
    return 1 + (int.from_bytes(digest, "big") % (n_prod - 1))


def _dedup_preserve_order(items: list[str], limit: int = 20) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
            if len(out) >= limit:
                break
    return out


def _flush_rec_batch(writer: pq.ParquetWriter, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    writer.write_table(pa.Table.from_pylist(rows, schema=_GOLD_REC_SCHEMA))
    rows.clear()


def build_gold_recommendation_dataset(
    silver_dir: Path,
    gold_dir: Path,
    report_dir: Path,
    seed: int = DEFAULT_SPLIT_SEED,
    memory_limit: str = "2GB",
) -> dict[str, Any]:
    """Build single-prefix-per-session Gold recommendation examples for val and test splits."""
    timeline_pq = silver_dir / "fact_unified_session_timeline.parquet"
    search_pq = silver_dir / "fact_search_event.parquet"
    for p in (timeline_pq, search_pq):
        if not p.exists():
            raise FileNotFoundError(f"Missing Silver Parquet table: {p}")

    gold_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = gold_dir / ".duckdb_rec_tmp"
    shutil.rmtree(temp_dir, ignore_errors=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit = '{memory_limit}';")
    con.execute(f"SET temp_directory = '{temp_dir.as_posix()}';")

    rec_pq = gold_dir / "fact_recommendation_example.parquet"
    split_counts: Counter[str] = Counter()
    repeat_counts: Counter[str] = Counter()
    cold_start_counts: Counter[str] = Counter()
    search_prefix_counts: Counter[str] = Counter()
    train_eligible_sessions = 0

    with pq.ParquetWriter(rec_pq, _GOLD_REC_SCHEMA, compression="zstd") as writer:
        batch_rows: list[dict[str, Any]] = []
        for idx, bucket in enumerate(_HEX_BUCKETS, start=1):
            # Aggregate per session inside one 1/16th bucket (bounded RAM)
            sess_rows = con.execute(
                f"""
                WITH bucket_tl AS (
                    SELECT
                        session_id_hash,
                        timeline_sequence,
                        event_timestamp,
                        is_search,
                        product_action,
                        product_sku_hash,
                        unified_event_id
                    FROM read_parquet('{timeline_pq.as_posix()}')
                    WHERE LOWER(SUBSTR(session_id_hash, 1, 1)) = '{bucket}'
                ),
                eligible AS (
                    SELECT session_id_hash
                    FROM bucket_tl
                    GROUP BY session_id_hash
                    HAVING COUNT(*) FILTER (WHERE product_sku_hash IS NOT NULL) >= 2
                        OR (
                            COUNT(*) FILTER (WHERE product_sku_hash IS NOT NULL) = 1
                            AND MIN(timeline_sequence) FILTER (WHERE product_sku_hash IS NOT NULL) > 1
                        )
                )
                SELECT
                    t.session_id_hash,
                    LIST(t.product_sku_hash ORDER BY t.timeline_sequence) AS tl_skus,
                    LIST(t.product_action ORDER BY t.timeline_sequence) AS tl_actions,
                    LIST(t.is_search ORDER BY t.timeline_sequence) AS tl_is_search,
                    LIST(t.unified_event_id ORDER BY t.timeline_sequence) AS tl_event_ids
                FROM bucket_tl AS t
                INNER JOIN eligible USING (session_id_hash)
                GROUP BY t.session_id_hash
                """
            ).fetchall()

            if not sess_rows:
                continue

            # Load search query vectors for sessions in this bucket that have searches
            search_lookup: dict[str, list[float]] = {}
            s_rows = con.execute(
                f"""
                SELECT search_event_id, query_vector
                FROM read_parquet('{search_pq.as_posix()}')
                WHERE LOWER(SUBSTR(session_id_hash, 1, 1)) = '{bucket}'
                """
            ).fetchall()
            for seid, qvec in s_rows:
                if qvec is not None:
                    search_lookup[seid] = qvec

            for sid, tl_skus, tl_actions, tl_is_search, tl_event_ids in sess_rows:
                split = assign_session_split(sid, seed=seed)
                if split == "train":
                    train_eligible_sessions += 1
                    continue

                prod_positions = [i for i, sku in enumerate(tl_skus) if sku is not None]
                n_prod = len(prod_positions)
                if n_prod == 0:
                    continue

                if n_prod == 1:
                    # Pure cold-start example: prefix has only pageviews/searches before the single product interaction
                    cut_tl_idx = prod_positions[0]
                    is_cold = True
                else:
                    cut_prod_idx = _deterministic_cut_index(sid, n_prod, seed=seed)
                    cut_tl_idx = prod_positions[cut_prod_idx]
                    is_cold = False

                prefix_skus = [tl_skus[i] for i in range(cut_tl_idx) if tl_skus[i] is not None]
                prefix_actions = [tl_actions[i] for i in range(cut_tl_idx) if tl_skus[i] is not None]
                prefix_searches = [tl_event_ids[i] for i in range(cut_tl_idx) if tl_is_search[i]]
                last_qvec = search_lookup.get(prefix_searches[-1]) if prefix_searches else None

                # Remaining product interactions up to 20 events after cut_tl_idx (Coveo protocol)
                suffix_skus = [
                    tl_skus[i]
                    for i in range(cut_tl_idx, min(len(tl_skus), cut_tl_idx + 20))
                    if tl_skus[i] is not None
                ]
                if not suffix_skus:
                    continue

                next_target = suffix_skus[0]
                subsequent_targets = _dedup_preserve_order(suffix_skus, limit=20)
                is_repeat = next_target in set(prefix_skus)

                split_counts[split] += 1
                if is_repeat:
                    repeat_counts[split] += 1
                if is_cold:
                    cold_start_counts[split] += 1
                if prefix_searches:
                    search_prefix_counts[split] += 1

                batch_rows.append(
                    {
                        "session_id_hash": sid,
                        "split_assignment": split,
                        "prefix_length": int(cut_tl_idx),
                        "prefix_product_skus": prefix_skus,
                        "prefix_product_actions": prefix_actions,
                        "prefix_has_search": bool(prefix_searches),
                        "prefix_last_query_vector": last_qvec,
                        "next_product_target": next_target,
                        "subsequent_products_target": subsequent_targets,
                        "is_cold_start_prefix": is_cold,
                        "is_repeat_next_item": is_repeat,
                    }
                )
                if len(batch_rows) >= 20000:
                    _flush_rec_batch(writer, batch_rows)

            print(
                f"  [rec-gold] processed bucket {bucket} ({idx}/16) - val={split_counts['val']:,}, test={split_counts['test']:,}",
                flush=True,
            )

        _flush_rec_batch(writer, batch_rows)

    con.close()
    shutil.rmtree(temp_dir, ignore_errors=True)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "gold_parquet": rec_pq.as_posix(),
        "train_eligible_sessions_count": train_eligible_sessions,
        "splits": {
            sp: {
                "examples": split_counts[sp],
                "cold_start_examples": cold_start_counts[sp],
                "prefix_with_search_examples": search_prefix_counts[sp],
                "repeat_next_item_examples": repeat_counts[sp],
                "repeat_next_item_pct": round((repeat_counts[sp] / split_counts[sp]) * 100.0, 2)
                if split_counts[sp]
                else 0.0,
            }
            for sp in ("val", "test")
        },
    }
    (gold_dir / "rec_split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="CartIQ Phase 6 Gold Recommendation Prefix Builder")
    project_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--silver-dir", type=Path, default=project_root / "data" / "silver" / "full")
    parser.add_argument("--gold-dir", type=Path, default=project_root / "data" / "gold" / "full")
    parser.add_argument("--report-dir", type=Path, default=project_root / "reports")
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--memory-limit", type=str, default="2GB")
    args = parser.parse_args()

    res = build_gold_recommendation_dataset(
        silver_dir=args.silver_dir,
        gold_dir=args.gold_dir,
        report_dir=args.report_dir,
        seed=args.seed,
        memory_limit=args.memory_limit,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
