"""Phase 6 Session-Based Recommendation Baselines: Popularity & Sparse Item-Item CF."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import joblib
import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

from src.evaluation.recommendation_metrics import evaluate_recommendations
from src.features.target_construction import DEFAULT_SPLIT_SEED, assign_session_split

_HEX_BUCKETS = tuple("0123456789abcdef")

ACTION_WEIGHTS: dict[str, float] = {
    "detail": 1.0,
    "add": 3.0,
    "purchase": 5.0,
    "remove": 0.5,
}


def _row_l2_normalize(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    norms = np.sqrt(mat.power(2).sum(axis=1)).A1
    inv = np.zeros_like(norms, dtype=np.float32)
    nz = norms > 0
    inv[nz] = 1.0 / norms[nz]
    return sparse.diags(inv) @ mat


def _col_l2_normalize(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    return _row_l2_normalize(mat.T).T.tocsr()


def _prune_top_k_per_row(mat: sparse.csr_matrix, top_k: int = 100, zero_diag: bool = True) -> sparse.csr_matrix:
    """Keep at most ``top_k`` largest entries per row in CSR format."""
    mat = mat.tocsr(copy=True)
    if zero_diag:
        mat.setdiag(0.0)
        mat.eliminate_zeros()

    n_rows = mat.shape[0]
    indptr = mat.indptr
    indices = mat.indices
    data = mat.data

    new_indptr = np.zeros(n_rows + 1, dtype=np.int32)
    kept_indices: list[np.ndarray] = []
    kept_data: list[np.ndarray] = []

    for r in range(n_rows):
        start, end = indptr[r], indptr[r + 1]
        length = end - start
        if length == 0:
            new_indptr[r + 1] = new_indptr[r]
            continue
        row_idx = indices[start:end]
        row_val = data[start:end]
        if length > top_k:
            top_pos = np.argpartition(row_val, -top_k)[-top_k:]
            top_pos = top_pos[np.argsort(row_val[top_pos])[::-1]]
            row_idx = row_idx[top_pos]
            row_val = row_val[top_pos]
        kept_indices.append(row_idx)
        kept_data.append(row_val.astype(np.float32))
        new_indptr[r + 1] = new_indptr[r] + len(row_idx)

    if not kept_indices:
        return sparse.csr_matrix(mat.shape, dtype=np.float32)
    return sparse.csr_matrix(
        (np.concatenate(kept_data), np.concatenate(kept_indices), new_indptr),
        shape=mat.shape,
        dtype=np.float32,
    )


class PopularityRecommender:
    """Global popularity recommender built from training session interactions."""

    def __init__(self, ranked_skus: list[str], item_counts: dict[str, int]) -> None:
        self.ranked_skus = ranked_skus
        self.item_counts = item_counts

    def recommend(
        self,
        prefix_skus: Sequence[str],
        top_k: int = 20,
        exclude_prefix: bool = False,
    ) -> list[str]:
        if not exclude_prefix or not prefix_skus:
            return self.ranked_skus[:top_k]
        seen = set(prefix_skus)
        out: list[str] = []
        for sku in self.ranked_skus:
            if sku not in seen:
                out.append(sku)
                if len(out) >= top_k:
                    break
        return out

    def recommend_batch(
        self,
        prefixes: Sequence[Sequence[str]],
        top_k: int = 20,
        exclude_prefix: bool = False,
    ) -> list[list[str]]:
        if not exclude_prefix:
            top_list = self.ranked_skus[:top_k]
            return [top_list for _ in range(len(prefixes))]
        return [self.recommend(p, top_k=top_k, exclude_prefix=True) for p in prefixes]


class SparseItemItemCFRecommender:
    """Sparse item-item collaborative filtering with recency decay & popularity fallback."""

    def __init__(
        self,
        sku_to_idx: dict[str, int],
        idx_to_sku: list[str],
        similarity_matrix: sparse.csr_matrix,
        popularity_fallback: list[str],
        recency_decay: float = 0.75,
        action_weights: Mapping[str, float] | None = None,
    ) -> None:
        self.sku_to_idx = sku_to_idx
        self.idx_to_sku = idx_to_sku
        self.similarity_matrix = similarity_matrix.tocsr()
        self.popularity_fallback = popularity_fallback
        self.recency_decay = recency_decay
        self.action_weights = dict(action_weights) if action_weights else None

    def recommend_batch(
        self,
        prefixes: Sequence[Sequence[str]],
        actions_list: Sequence[Sequence[str]] | None = None,
        top_k: int = 20,
        exclude_prefix: bool = False,
        chunk_size: int = 20000,
    ) -> list[list[str]]:
        n_items = len(self.idx_to_sku)
        n_queries = len(prefixes)
        results: list[list[str]] = []

        for start in range(0, n_queries, chunk_size):
            end = min(start + chunk_size, n_queries)
            row_ids: list[int] = []
            col_ids: list[int] = []
            vals: list[float] = []
            prefix_idx_sets: list[set[int]] = []

            for local_r, q_idx in enumerate(range(start, end)):
                skus = prefixes[q_idx]
                acts = actions_list[q_idx] if actions_list is not None else None
                seen_idx: set[int] = set()
                n_p = len(skus)
                if n_p > 0:
                    # Aggregate weights per SKU (taking recency-decayed action weights)
                    agg: dict[int, float] = {}
                    for pos, sku in enumerate(skus):
                        s_idx = self.sku_to_idx.get(sku)
                        if s_idx is None:
                            continue
                        seen_idx.add(s_idx)
                        decay = self.recency_decay ** (n_p - 1 - pos)
                        act_w = (
                            self.action_weights.get(acts[pos], 1.0)
                            if (self.action_weights is not None and acts is not None and pos < len(acts))
                            else 1.0
                        )
                        agg[s_idx] = agg.get(s_idx, 0.0) + (decay * act_w)
                    for s_idx, w in agg.items():
                        row_ids.append(local_r)
                        col_ids.append(s_idx)
                        vals.append(w)
                prefix_idx_sets.append(seen_idx)

            chunk_len = end - start
            if not row_ids:
                for _ in range(chunk_len):
                    results.append(self.popularity_fallback[:top_k])
                continue

            q_mat = sparse.csr_matrix(
                (np.asarray(vals, dtype=np.float32), (row_ids, col_ids)),
                shape=(chunk_len, n_items),
                dtype=np.float32,
            )
            scores_mat = (q_mat @ self.similarity_matrix).tocsr()

            indptr = scores_mat.indptr
            indices = scores_mat.indices
            data = scores_mat.data
            for local_r in range(chunk_len):
                s, e = indptr[local_r], indptr[local_r + 1]
                if s == e:
                    results.append(self.popularity_fallback[:top_k])
                    continue
                r_idx = indices[s:e]
                r_val = data[s:e]
                if exclude_prefix and prefix_idx_sets[local_r]:
                    seen_set = prefix_idx_sets[local_r]
                    mask = np.fromiter((c not in seen_set for c in r_idx), dtype=bool, count=len(r_idx))
                    r_idx = r_idx[mask]
                    r_val = r_val[mask]
                if len(r_idx) > top_k:
                    top_pos = np.argpartition(r_val, -top_k)[-top_k:]
                    top_pos = top_pos[np.argsort(r_val[top_pos])[::-1]]
                    r_idx = r_idx[top_pos]
                else:
                    r_idx = r_idx[np.argsort(r_val)[::-1]]

                recs = [self.idx_to_sku[int(i)] for i in r_idx]
                if len(recs) < top_k:
                    rec_set = set(recs)
                    excl = prefix_idx_sets[local_r] if exclude_prefix else set()
                    for fb in self.popularity_fallback:
                        fb_idx = self.sku_to_idx.get(fb)
                        if fb not in rec_set and (not exclude_prefix or fb_idx not in excl):
                            recs.append(fb)
                            rec_set.add(fb)
                            if len(recs) >= top_k:
                                break
                results.append(recs[:top_k])

        return results


def _build_training_matrices(
    silver_dir: Path,
    seed: int = DEFAULT_SPLIT_SEED,
    memory_limit: str = "2GB",
) -> dict[str, Any]:
    """Stream training-split sessions from Silver Parquet and build sparse matrices."""
    browsing_pq = silver_dir / "fact_session_event.parquet"
    catalog_pq = silver_dir / "dim_product.parquet"

    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit = '{memory_limit}';")
    catalog_size = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{catalog_pq.as_posix()}')").fetchone()[0])

    raw_item_counts: Counter[str] = Counter()
    weighted_item_counts: Counter[str] = Counter()
    sku_to_idx: dict[str, int] = {}
    idx_to_sku: list[str] = []

    sess_rows_bin: list[int] = []
    sess_cols_bin: list[int] = []
    sess_vals_wt: list[float] = []

    trans_rows: list[int] = []
    trans_cols: list[int] = []
    trans_vals: list[float] = []

    n_train_sessions = 0
    for idx, bucket in enumerate(_HEX_BUCKETS, start=1):
        rows = con.execute(
            f"""
            SELECT
                session_id_hash,
                LIST(product_sku_hash ORDER BY event_sequence) AS skus,
                LIST(product_action ORDER BY event_sequence) AS actions
            FROM read_parquet('{browsing_pq.as_posix()}')
            WHERE product_sku_hash IS NOT NULL
              AND LOWER(SUBSTR(session_id_hash, 1, 1)) = '{bucket}'
            GROUP BY session_id_hash
            """
        ).fetchall()

        for sid, skus, actions in rows:
            if assign_session_split(sid, seed=seed) != "train":
                continue
            s_idx = n_train_sessions
            n_train_sessions += 1

            sess_item_wt: dict[int, float] = {}
            seq_indices: list[int] = []
            for sku, act in zip(skus, actions):
                raw_item_counts[sku] += 1
                w = ACTION_WEIGHTS.get(act, 1.0)
                weighted_item_counts[sku] += w
                item_idx = sku_to_idx.get(sku)
                if item_idx is None:
                    item_idx = len(idx_to_sku)
                    sku_to_idx[sku] = item_idx
                    idx_to_sku.append(sku)
                sess_item_wt[item_idx] = sess_item_wt.get(item_idx, 0.0) + w
                seq_indices.append(item_idx)

            for item_idx, total_w in sess_item_wt.items():
                sess_rows_bin.append(s_idx)
                sess_cols_bin.append(item_idx)
                sess_vals_wt.append(float(np.log1p(total_w)))

            # Directed transitions up to lag 3 within session
            n_seq = len(seq_indices)
            for pos in range(n_seq - 1):
                src = seq_indices[pos]
                for lag in (1, 2, 3):
                    if pos + lag >= n_seq:
                        break
                    dst = seq_indices[pos + lag]
                    if src != dst:
                        trans_rows.append(src)
                        trans_cols.append(dst)
                        trans_vals.append(1.0 / lag)

        print(
            f"  [rec-train] ingested bucket {bucket} ({idx}/16) - train sessions={n_train_sessions:,}, vocab={len(idx_to_sku):,}",
            flush=True,
        )

    con.close()
    n_items = len(idx_to_sku)

    if n_train_sessions == 0 or n_items == 0:
        raise ValueError("No training product interactions found to build recommender baselines.")

    X_bin = sparse.csr_matrix(
        (np.ones(len(sess_rows_bin), dtype=np.float32), (sess_rows_bin, sess_cols_bin)),
        shape=(n_train_sessions, n_items),
        dtype=np.float32,
    )
    X_wt = sparse.csr_matrix(
        (np.asarray(sess_vals_wt, dtype=np.float32), (sess_rows_bin, sess_cols_bin)),
        shape=(n_train_sessions, n_items),
        dtype=np.float32,
    )
    T_dir = sparse.csr_matrix(
        (np.asarray(trans_vals, dtype=np.float32), (trans_rows, trans_cols)),
        shape=(n_items, n_items),
        dtype=np.float32,
    )

    # Cosine item-item co-occurrence (col-normalize session-item matrix -> X^T @ X)
    X_bin_col = _col_l2_normalize(X_bin)
    S_bin = _prune_top_k_per_row((X_bin_col.T @ X_bin_col).tocsr(), top_k=100, zero_diag=True)

    X_wt_col = _col_l2_normalize(X_wt)
    S_wt = _prune_top_k_per_row((X_wt_col.T @ X_wt_col).tocsr(), top_k=100, zero_diag=True)

    # Row-normalize directed transitions and blend with weighted CF
    T_norm = _prune_top_k_per_row(_row_l2_normalize(T_dir), top_k=100, zero_diag=True)
    S_hybrid = _prune_top_k_per_row((0.5 * S_wt + 0.5 * T_norm).tocsr(), top_k=100, zero_diag=True)

    return {
        "catalog_size": max(catalog_size, n_items),
        "n_train_sessions": n_train_sessions,
        "sku_to_idx": sku_to_idx,
        "idx_to_sku": idx_to_sku,
        "raw_item_counts": dict(raw_item_counts),
        "weighted_item_counts": dict(weighted_item_counts),
        "S_bin": S_bin,
        "S_wt": S_wt,
        "S_hybrid": S_hybrid,
    }


def train_and_benchmark_recommender_baselines(
    silver_dir: Path,
    gold_rec_parquet: Path,
    model_dir: Path,
    report_dir: Path,
    seed: int = DEFAULT_SPLIT_SEED,
    memory_limit: str = "2GB",
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Fit Phase 6 Popularity & Item-Item CF models on train and evaluate on val."""
    if not gold_rec_parquet.exists():
        raise FileNotFoundError(f"Gold recommendation dataset not found: {gold_rec_parquet}")

    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    print("[Phase 6] Building sparse co-occurrence & transition matrices from train split...", flush=True)
    t0 = time.perf_counter()
    mats = _build_training_matrices(silver_dir, seed=seed, memory_limit=memory_limit)
    fit_sec = round(time.perf_counter() - t0, 2)

    raw_counts: dict[str, int] = mats["raw_item_counts"]
    wt_counts: dict[str, float] = mats["weighted_item_counts"]
    ranked_raw = [sku for sku, _ in sorted(raw_counts.items(), key=lambda x: (-x[1], x[0]))]
    ranked_wt = [sku for sku, _ in sorted(wt_counts.items(), key=lambda x: (-x[1], x[0]))]

    pop_raw = PopularityRecommender(ranked_raw, raw_counts)
    pop_wt = PopularityRecommender(ranked_wt, raw_counts)
    cf_cosine = SparseItemItemCFRecommender(
        sku_to_idx=mats["sku_to_idx"],
        idx_to_sku=mats["idx_to_sku"],
        similarity_matrix=mats["S_bin"],
        popularity_fallback=ranked_raw,
        recency_decay=1.0,
        action_weights=None,
    )
    cf_weighted = SparseItemItemCFRecommender(
        sku_to_idx=mats["sku_to_idx"],
        idx_to_sku=mats["idx_to_sku"],
        similarity_matrix=mats["S_wt"],
        popularity_fallback=ranked_wt,
        recency_decay=0.75,
        action_weights=ACTION_WEIGHTS,
    )
    cf_transition = SparseItemItemCFRecommender(
        sku_to_idx=mats["sku_to_idx"],
        idx_to_sku=mats["idx_to_sku"],
        similarity_matrix=mats["S_hybrid"],
        popularity_fallback=ranked_wt,
        recency_decay=0.70,
        action_weights=ACTION_WEIGHTS,
    )

    print("[Phase 6] Loading val examples from Gold recommendation Parquet...", flush=True)
    con = duckdb.connect(database=":memory:")
    val_df = con.execute(
        f"""
        SELECT
            prefix_product_skus,
            prefix_product_actions,
            next_product_target,
            subsequent_products_target,
            is_cold_start_prefix,
            is_repeat_next_item
        FROM read_parquet('{gold_rec_parquet.as_posix()}')
        WHERE split_assignment = 'val'
        """
    ).df()
    con.close()

    prefixes = val_df["prefix_product_skus"].tolist()
    actions_list = val_df["prefix_product_actions"].tolist()
    next_labels = [[x] for x in val_df["next_product_target"].tolist()]
    sub_labels = [list(x) for x in val_df["subsequent_products_target"].tolist()]
    is_cold = val_df["is_cold_start_prefix"].to_numpy(dtype=bool)

    catalog_size = mats["catalog_size"]
    eval_results: list[dict[str, Any]] = []

    candidates: list[tuple[str, Any, bool]] = [
        ("popularity_count", pop_raw, False),
        ("popularity_weighted", pop_wt, False),
        ("item_cf_cosine", cf_cosine, False),
        ("item_cf_weighted_recency", cf_weighted, False),
        ("item_cf_transition_hybrid", cf_transition, False),
        ("item_cf_transition_hybrid_no_repeat", cf_transition, True),
    ]

    for name, model, excl_prefix in candidates:
        ts = time.perf_counter()
        if isinstance(model, PopularityRecommender):
            preds = model.recommend_batch(prefixes, top_k=20, exclude_prefix=excl_prefix)
        else:
            preds = model.recommend_batch(
                prefixes, actions_list=actions_list, top_k=20, exclude_prefix=excl_prefix
            )
        infer_sec = round(time.perf_counter() - ts, 2)
        metrics = evaluate_recommendations(
            preds=preds,
            next_item_labels=next_labels,
            subsequent_labels=sub_labels,
            catalog_size=catalog_size,
            train_item_counts=raw_counts,
        )

        # Cold-start vs warm-prefix breakdown
        warm_idx = [i for i, c in enumerate(is_cold) if not c]
        cold_idx = [i for i, c in enumerate(is_cold) if c]
        warm_mrr = (
            evaluate_recommendations(
                [preds[i] for i in warm_idx],
                [next_labels[i] for i in warm_idx],
                [sub_labels[i] for i in warm_idx],
                catalog_size,
                raw_counts,
            )["mrr_at_20"]
            if warm_idx
            else 0.0
        )
        cold_mrr = (
            evaluate_recommendations(
                [preds[i] for i in cold_idx],
                [next_labels[i] for i in cold_idx],
                [sub_labels[i] for i in cold_idx],
                catalog_size,
                raw_counts,
            )["mrr_at_20"]
            if cold_idx
            else 0.0
        )

        eval_results.append(
            {
                "model_name": name,
                "exclude_prefix_items": excl_prefix,
                "inference_seconds": infer_sec,
                "metrics": metrics,
                "warm_mrr_at_20": warm_mrr,
                "cold_start_mrr_at_20": cold_mrr,
            }
        )
        print(
            f"  -> {name}: MRR@20={metrics['mrr_at_20']:.5f}, F1@20={metrics['f1_at_20']:.5f}, "
            f"Recall@10={metrics['recall_at_10']:.4f}, NDCG@20={metrics['ndcg_at_20']:.4f}, "
            f"Cov@20={metrics['coverage_at_20']:.4f}",
            flush=True,
        )

    if save_artifacts:
        pop_wt.__class__.__module__ = "src.models.recommender.baselines"
        cf_transition.__class__.__module__ = "src.models.recommender.baselines"
        joblib.dump(pop_wt, model_dir / "popularity_baseline.joblib")
        joblib.dump(cf_transition, model_dir / "item_item_cf.joblib")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gold_rec_parquet": gold_rec_parquet.as_posix(),
        "evaluation_split": "val",
        "test_split_touched": False,
        "train_sessions_count": mats["n_train_sessions"],
        "train_vocab_size": len(mats["idx_to_sku"]),
        "catalog_size": catalog_size,
        "fit_seconds": fit_sec,
        "val_examples": len(val_df),
        "val_cold_start_examples": int(is_cold.sum()),
        "val_repeat_next_item_pct": round(float(val_df["is_repeat_next_item"].mean() * 100.0), 2) if len(val_df) else 0.0,
        "models": eval_results,
    }
    _write_phase6_report(
        summary,
        report_dir / "phase6_recommender_baseline_report.md",
        report_dir / "phase6_recommender_baseline_report.json",
    )
    return summary


def _write_phase6_report(summary: dict[str, Any], md_path: Path, json_path: Path) -> None:
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# CartIQ Phase 6: Session-Based Recommendation Baseline Report",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Training Source**: `train` sessions (`{summary['train_sessions_count']:,}` sessions, `{summary['train_vocab_size']:,}` interacted SKUs; matrix build `{summary['fit_seconds']:.2f}s`)",
        f"- **Evaluation Partition**: `val` (`{summary['val_examples']:,}` examples, `{summary['val_cold_start_examples']:,}` cold-start prefixes, `{summary['val_repeat_next_item_pct']:.2f}%` repeat-next-item rate) — **`test` untouched**",
        "",
        "## 1. Validation Ranking & Coverage Comparison",
        "",
        "| Model | MRR@20 | F1@20 | NDCG@20 | MAP@20 | Recall@5 | Recall@10 | Recall@20 | Coverage@20 | Top-10 Concentration | Warm MRR@20 | Cold-Start MRR@20 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in summary["models"]:
        mt = m["metrics"]
        pb = mt["popularity_bias_at_20"]
        lines.append(
            f"| `{m['model_name']}` | {mt['mrr_at_20']:.5f} | {mt['f1_at_20']:.5f} | {mt['ndcg_at_20']:.5f} | "
            f"{mt['map_at_20']:.5f} | {mt['recall_at_5']:.4f} | {mt['recall_at_10']:.4f} | {mt['recall_at_20']:.4f} | "
            f"{mt['coverage_at_20']:.4f} | {pb['top10_rec_concentration']:.4f} | {m['warm_mrr_at_20']:.5f} | {m['cold_start_mrr_at_20']:.5f} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="CartIQ Phase 6 Recommendation Baselines")
    project_root = Path(__file__).resolve().parents[3]
    parser.add_argument("--silver-dir", type=Path, default=project_root / "data" / "silver" / "full")
    parser.add_argument(
        "--gold-rec-parquet",
        type=Path,
        default=project_root / "data" / "gold" / "full" / "fact_recommendation_example.parquet",
    )
    parser.add_argument("--model-dir", type=Path, default=project_root / "models" / "recommender")
    parser.add_argument("--report-dir", type=Path, default=project_root / "reports")
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--memory-limit", type=str, default="2GB")
    args = parser.parse_args()

    train_and_benchmark_recommender_baselines(
        silver_dir=args.silver_dir,
        gold_rec_parquet=args.gold_rec_parquet,
        model_dir=args.model_dir,
        report_dir=args.report_dir,
        seed=args.seed,
        memory_limit=args.memory_limit,
    )


if __name__ == "__main__":
    from src.models.recommender.baselines import main as _module_main

    _module_main()
