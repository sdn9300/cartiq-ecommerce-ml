"""Phase 7 Advanced Recommenders: Content-Based (Text/Image), Learned Search Projection, and Hybrid Ranking."""

from __future__ import annotations

import argparse
import json
import time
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
from src.models.recommender.baselines import (
    ACTION_WEIGHTS,
    SparseItemItemCFRecommender,
)


def _normalize_rows_dense(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """L2-normalize non-zero finite rows of a 2D float32 array."""
    norms = np.linalg.norm(mat, axis=1)
    valid = np.isfinite(norms) & (norms > 0) & np.all(np.isfinite(mat), axis=1)
    out = np.zeros_like(mat, dtype=np.float32)
    out[valid] = mat[valid] / norms[valid, None]
    return out, valid


def fit_search_to_description_projection(
    search_pq: Path,
    sku_to_idx: Mapping[str, int],
    desc_unit_matrix: np.ndarray,
    desc_valid_mask: np.ndarray,
    seed: int = DEFAULT_SPLIT_SEED,
    ridge_alpha: float = 10.0,
) -> tuple[np.ndarray, int]:
    """Learn a 50x50 Ridge projection from query_vector -> description_vector using train search clicks."""
    dim = desc_unit_matrix.shape[1]
    con = duckdb.connect(database=":memory:")
    rows = con.execute(
        f"""
        SELECT session_id_hash, query_vector, clicked_products
        FROM read_parquet('{search_pq.as_posix()}')
        WHERE clicked_count > 0
        """
    ).fetchall()
    con.close()

    q_list: list[np.ndarray] = []
    d_list: list[np.ndarray] = []
    for sid, qv, clks in rows:
        if assign_session_split(sid, seed=seed) != "train":
            continue
        if qv is None or len(qv) != dim or not clks:
            continue
        q_arr = np.asarray(qv, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if not np.isfinite(q_norm) or q_norm <= 0:
            continue
        q_unit = q_arr / q_norm
        for sku in clks:
            idx = sku_to_idx.get(sku)
            if idx is not None and desc_valid_mask[idx]:
                q_list.append(q_unit)
                d_list.append(desc_unit_matrix[idx])

    if len(q_list) < 10:
        return np.eye(dim, dtype=np.float32), len(q_list)

    q_mat = np.vstack(q_list)
    d_mat = np.vstack(d_list)
    reg = ridge_alpha * np.eye(dim, dtype=np.float32)
    w_proj = np.linalg.solve(q_mat.T @ q_mat + reg, q_mat.T @ d_mat).astype(np.float32)
    return w_proj, len(q_list)


def build_topk_cosine_sparse(
    unit_vectors: np.ndarray,
    valid_mask: np.ndarray,
    top_k: int = 50,
    chunk_size: int = 1000,
) -> sparse.csr_matrix:
    """Compute top-k cosine neighbors per item in bounded-RAM chunks."""
    n_items = unit_vectors.shape[0]
    valid_indices = np.where(valid_mask)[0]
    if len(valid_indices) == 0:
        return sparse.csr_matrix((n_items, n_items), dtype=np.float32)

    valid_vecs = unit_vectors[valid_indices]
    valid_vecs_t = valid_vecs.T

    row_indptr = np.zeros(n_items + 1, dtype=np.int32)
    col_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    pos_in_valid = {int(orig_i): pos for pos, orig_i in enumerate(valid_indices)}

    row_cols: dict[int, np.ndarray] = {}
    row_vals: dict[int, np.ndarray] = {}

    for start in range(0, len(valid_indices), chunk_size):
        end = min(start + chunk_size, len(valid_indices))
        sub_vecs = valid_vecs[start:end]
        sims = sub_vecs @ valid_vecs_t
        for local_r in range(end - start):
            orig_r = int(valid_indices[start + local_r])
            row_sim = sims[local_r]
            row_sim[pos_in_valid[orig_r]] = -1.0
            k_eff = min(top_k, len(valid_indices) - 1)
            if k_eff <= 0:
                continue
            top_pos = np.argpartition(row_sim, -k_eff)[-k_eff:]
            top_pos = top_pos[row_sim[top_pos] > 0]
            if len(top_pos) == 0:
                continue
            top_pos = top_pos[np.argsort(row_sim[top_pos])[::-1]]
            row_cols[orig_r] = valid_indices[top_pos].astype(np.int32)
            row_vals[orig_r] = row_sim[top_pos].astype(np.float32)

    for r in range(n_items):
        if r in row_cols:
            col_chunks.append(row_cols[r])
            val_chunks.append(row_vals[r])
            row_indptr[r + 1] = row_indptr[r] + len(row_cols[r])
        else:
            row_indptr[r + 1] = row_indptr[r]

    if not col_chunks:
        return sparse.csr_matrix((n_items, n_items), dtype=np.float32)
    return sparse.csr_matrix(
        (np.concatenate(val_chunks), np.concatenate(col_chunks), row_indptr),
        shape=(n_items, n_items),
        dtype=np.float32,
    )


def _score_sparse_prefix_queries(
    prefixes: Sequence[Sequence[str]],
    actions_list: Sequence[Sequence[str]] | None,
    sku_to_idx: Mapping[str, int],
    sim_matrix: sparse.csr_matrix,
    recency_decay: float = 0.70,
    action_weights: Mapping[str, float] | None = ACTION_WEIGHTS,
) -> sparse.csr_matrix:
    """Multiply sparse session-prefix weights by an item-item sparse similarity matrix."""
    n_queries = len(prefixes)
    n_items = sim_matrix.shape[0]
    row_ids: list[int] = []
    col_ids: list[int] = []
    vals: list[float] = []

    for r, skus in enumerate(prefixes):
        n_p = len(skus)
        if n_p == 0:
            continue
        acts = actions_list[r] if actions_list is not None else None
        agg: dict[int, float] = {}
        for pos, sku in enumerate(skus):
            s_idx = sku_to_idx.get(sku)
            if s_idx is None:
                continue
            decay = recency_decay ** (n_p - 1 - pos)
            act_w = (
                action_weights.get(acts[pos], 1.0)
                if (action_weights is not None and acts is not None and pos < len(acts))
                else 1.0
            )
            agg[s_idx] = agg.get(s_idx, 0.0) + decay * act_w
        for s_idx, w in agg.items():
            row_ids.append(r)
            col_ids.append(s_idx)
            vals.append(w)

    if not row_ids:
        return sparse.csr_matrix((n_queries, n_items), dtype=np.float32)
    q_mat = sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (row_ids, col_ids)),
        shape=(n_queries, n_items),
        dtype=np.float32,
    )
    return (q_mat @ sim_matrix).tocsr()


def _score_search_queries(
    query_vectors: Sequence[Sequence[float] | None],
    desc_unit_matrix: np.ndarray,
    desc_valid_mask: np.ndarray,
    search_projection: np.ndarray | None = None,
    top_k: int = 40,
) -> sparse.csr_matrix:
    """Compute top-k projected search query -> catalog description cosine scores."""
    n_queries = len(query_vectors)
    n_items = desc_unit_matrix.shape[0]
    valid_item_idx = np.where(desc_valid_mask)[0]
    if len(valid_item_idx) == 0:
        return sparse.csr_matrix((n_queries, n_items), dtype=np.float32)

    valid_q_rows: list[int] = []
    valid_q_vecs: list[np.ndarray] = []
    dim = desc_unit_matrix.shape[1]
    for r, qv in enumerate(query_vectors):
        if qv is None or not isinstance(qv, (list, tuple, np.ndarray)) or len(qv) != dim:
            continue
        arr = np.asarray(qv, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if np.isfinite(norm) and norm > 0 and np.all(np.isfinite(arr)):
            q_unit = arr / norm
            if search_projection is not None:
                q_proj = q_unit @ search_projection
                p_norm = float(np.linalg.norm(q_proj))
                if np.isfinite(p_norm) and p_norm > 0:
                    q_unit = q_proj / p_norm
            valid_q_rows.append(r)
            valid_q_vecs.append(q_unit)

    if not valid_q_rows:
        return sparse.csr_matrix((n_queries, n_items), dtype=np.float32)

    q_mat = np.vstack(valid_q_vecs)
    desc_valid_t = desc_unit_matrix[valid_item_idx].T
    sims = q_mat @ desc_valid_t

    k_eff = min(top_k, len(valid_item_idx))
    row_ids: list[int] = []
    col_ids: list[int] = []
    vals: list[float] = []
    for pos, orig_r in enumerate(valid_q_rows):
        row_s = sims[pos]
        top_pos = np.argpartition(row_s, -k_eff)[-k_eff:]
        top_pos = top_pos[row_s[top_pos] > 0]
        for tp in top_pos:
            row_ids.append(orig_r)
            col_ids.append(int(valid_item_idx[tp]))
            vals.append(float(row_s[tp]))

    if not row_ids:
        return sparse.csr_matrix((n_queries, n_items), dtype=np.float32)
    return sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (row_ids, col_ids)),
        shape=(n_queries, n_items),
        dtype=np.float32,
    )


def _rowwise_max_normalize(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    """Scale each non-empty row by its maximum positive score so signals blend fairly."""
    mat = mat.tocsr(copy=True)
    n_rows = mat.shape[0]
    row_max = np.ones(n_rows, dtype=np.float32)
    for r in range(n_rows):
        s, e = mat.indptr[r], mat.indptr[r + 1]
        if s < e:
            m = float(np.max(mat.data[s:e]))
            if m > 0:
                row_max[r] = m
    return sparse.diags(1.0 / row_max) @ mat


def _extract_top_k_from_scores(
    scores_mat: sparse.csr_matrix,
    idx_to_sku: Sequence[str],
    popularity_fallback: Sequence[str],
    top_k: int = 20,
) -> list[list[str]]:
    """Extract top-k ranked SKU lists from a sparse score matrix with popularity fallback."""
    scores_mat = scores_mat.tocsr()
    indptr = scores_mat.indptr
    indices = scores_mat.indices
    data = scores_mat.data
    n_rows = scores_mat.shape[0]
    results: list[list[str]] = []

    for r in range(n_rows):
        s, e = indptr[r], indptr[r + 1]
        if s == e:
            results.append(list(popularity_fallback[:top_k]))
            continue
        r_idx = indices[s:e]
        r_val = data[s:e]
        if len(r_idx) > top_k:
            top_pos = np.argpartition(r_val, -top_k)[-top_k:]
            top_pos = top_pos[np.argsort(r_val[top_pos])[::-1]]
            r_idx = r_idx[top_pos]
        else:
            r_idx = r_idx[np.argsort(r_val)[::-1]]

        recs = [idx_to_sku[int(i)] for i in r_idx]
        if len(recs) < top_k:
            seen = set(recs)
            for fb in popularity_fallback:
                if fb not in seen:
                    recs.append(fb)
                    seen.add(fb)
                    if len(recs) >= top_k:
                        break
        results.append(recs[:top_k])
    return results


class HybridRecommender:
    """Unified Behavioral CF + Multi-Modal Content + Projected Search Hybrid Recommender."""

    def __init__(
        self,
        sku_to_idx: dict[str, int],
        idx_to_sku: list[str],
        behav_matrix: sparse.csr_matrix,
        desc_sim_matrix: sparse.csr_matrix,
        img_sim_matrix: sparse.csr_matrix,
        desc_unit_matrix: np.ndarray,
        desc_valid_mask: np.ndarray,
        popularity_fallback: list[str],
        search_projection: np.ndarray | None = None,
        alpha_behaviour: float = 0.85,
        beta_content: float = 0.10,
        gamma_search: float = 0.05,
        image_weight_within_content: float = 0.35,
    ) -> None:
        self.sku_to_idx = sku_to_idx
        self.idx_to_sku = idx_to_sku
        self.behav_matrix = behav_matrix.tocsr()
        self.desc_sim_matrix = desc_sim_matrix.tocsr()
        self.img_sim_matrix = img_sim_matrix.tocsr()
        self.desc_unit_matrix = desc_unit_matrix
        self.desc_valid_mask = desc_valid_mask
        self.popularity_fallback = popularity_fallback
        self.search_projection = search_projection
        self.alpha_behaviour = alpha_behaviour
        self.beta_content = beta_content
        self.gamma_search = gamma_search
        self.image_weight_within_content = image_weight_within_content

    def recommend_batch(
        self,
        prefixes: Sequence[Sequence[str]],
        actions_list: Sequence[Sequence[str]] | None = None,
        query_vectors: Sequence[Sequence[float] | None] | None = None,
        top_k: int = 20,
        chunk_size: int = 20000,
    ) -> list[list[str]]:
        n_queries = len(prefixes)
        n_items = len(self.idx_to_sku)
        results: list[list[str]] = []

        for start in range(0, n_queries, chunk_size):
            end = min(start + chunk_size, n_queries)
            p_chunk = prefixes[start:end]
            a_chunk = actions_list[start:end] if actions_list is not None else None
            q_chunk = query_vectors[start:end] if query_vectors is not None else None

            total_scores = sparse.csr_matrix((end - start, n_items), dtype=np.float32)

            if self.alpha_behaviour > 0:
                s_b = _score_sparse_prefix_queries(
                    p_chunk, a_chunk, self.sku_to_idx, self.behav_matrix
                )
                total_scores = total_scores + (self.alpha_behaviour * _rowwise_max_normalize(s_b))

            if self.beta_content > 0:
                s_d = _score_sparse_prefix_queries(
                    p_chunk, a_chunk, self.sku_to_idx, self.desc_sim_matrix
                )
                if self.image_weight_within_content > 0:
                    s_i = _score_sparse_prefix_queries(
                        p_chunk, a_chunk, self.sku_to_idx, self.img_sim_matrix
                    )
                    w_i = self.image_weight_within_content
                    s_c = ((1.0 - w_i) * s_d) + (w_i * s_i)
                else:
                    s_c = s_d
                total_scores = total_scores + (self.beta_content * _rowwise_max_normalize(s_c))

            if self.gamma_search > 0 and q_chunk is not None:
                s_q = _score_search_queries(
                    q_chunk,
                    self.desc_unit_matrix,
                    self.desc_valid_mask,
                    search_projection=self.search_projection,
                    top_k=40,
                )
                total_scores = total_scores + (self.gamma_search * _rowwise_max_normalize(s_q))

            results.extend(
                _extract_top_k_from_scores(
                    total_scores, self.idx_to_sku, self.popularity_fallback, top_k=top_k
                )
            )
        return results


def _align_cf_to_unified_vocab(
    cf_model: SparseItemItemCFRecommender,
    catalog_pq: Path,
) -> tuple[dict[str, int], list[str], sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expand Phase 6 vocab with unseen catalog SKUs and load 50-dim content matrices."""
    idx_to_sku = list(cf_model.idx_to_sku)
    sku_to_idx = dict(cf_model.sku_to_idx)

    cat_table = pq.read_table(
        catalog_pq,
        columns=["product_sku_hash", "description_vector", "image_vector"],
    )
    cat_rows = cat_table.to_pylist()
    for row in cat_rows:
        sku = row["product_sku_hash"]
        if sku not in sku_to_idx:
            sku_to_idx[sku] = len(idx_to_sku)
            idx_to_sku.append(sku)

    n_total = len(idx_to_sku)
    cf_mat = cf_model.similarity_matrix.tocoo()
    behav_expanded = sparse.csr_matrix(
        (cf_mat.data, (cf_mat.row, cf_mat.col)),
        shape=(n_total, n_total),
        dtype=np.float32,
    )

    dim = 50
    desc_raw = np.zeros((n_total, dim), dtype=np.float32)
    img_raw = np.zeros((n_total, dim), dtype=np.float32)
    for row in cat_rows:
        pos = sku_to_idx[row["product_sku_hash"]]
        dv = row["description_vector"]
        iv = row["image_vector"]
        if dv is not None and len(dv) == dim:
            desc_raw[pos] = np.asarray(dv, dtype=np.float32)
        if iv is not None and len(iv) == dim:
            img_raw[pos] = np.asarray(iv, dtype=np.float32)

    desc_unit, desc_valid = _normalize_rows_dense(desc_raw)
    img_unit, img_valid = _normalize_rows_dense(img_raw)
    return sku_to_idx, idx_to_sku, behav_expanded, desc_unit, desc_valid, img_unit, img_valid


def train_and_benchmark_advanced_recommenders(
    silver_dir: Path,
    gold_rec_parquet: Path,
    model_dir: Path,
    report_dir: Path,
    seed: int = DEFAULT_SPLIT_SEED,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Build Content/Search/Hybrid models, run ablations & weight tuning on val, and save best hybrid."""
    cf_path = model_dir / "item_item_cf.joblib"
    pop_path = model_dir / "popularity_baseline.joblib"
    catalog_pq = silver_dir / "dim_product.parquet"
    search_pq = silver_dir / "fact_search_event.parquet"

    for req in (cf_path, pop_path, catalog_pq, search_pq, gold_rec_parquet):
        if not req.exists():
            raise FileNotFoundError(f"Required artifact missing: {req}")

    print("[Phase 7] Loading Phase 6 CF model & catalog embeddings...", flush=True)
    cf_model: SparseItemItemCFRecommender = joblib.load(cf_path)
    pop_model = joblib.load(pop_path)
    train_item_counts: dict[str, int] = pop_model.item_counts

    t0 = time.perf_counter()
    (
        sku_to_idx,
        idx_to_sku,
        behav_matrix,
        desc_unit,
        desc_valid,
        img_unit,
        img_valid,
    ) = _align_cf_to_unified_vocab(cf_model, catalog_pq)

    print("[Phase 7] Fitting 50x50 search-to-description Ridge projection on train clicks...", flush=True)
    search_proj, proj_pairs = fit_search_to_description_projection(
        search_pq, sku_to_idx, desc_unit, desc_valid, seed=seed
    )

    print("[Phase 7] Computing top-50 cosine content similarity matrices (text & image)...", flush=True)
    desc_sim = build_topk_cosine_sparse(desc_unit, desc_valid, top_k=50)
    img_sim = build_topk_cosine_sparse(img_unit, img_valid, top_k=50)
    build_sec = round(time.perf_counter() - t0, 2)

    print("[Phase 7] Loading val recommendation examples...", flush=True)
    con = duckdb.connect(database=":memory:")
    val_df = con.execute(
        f"""
        SELECT
            prefix_product_skus,
            prefix_product_actions,
            prefix_last_query_vector,
            next_product_target,
            subsequent_products_target,
            is_cold_start_prefix,
            prefix_has_search
        FROM read_parquet('{gold_rec_parquet.as_posix()}')
        WHERE split_assignment = 'val'
        """
    ).df()
    con.close()

    prefixes = val_df["prefix_product_skus"].tolist()
    actions_list = val_df["prefix_product_actions"].tolist()
    query_vectors = val_df["prefix_last_query_vector"].tolist()
    next_labels = [[x] for x in val_df["next_product_target"].tolist()]
    sub_labels = [list(x) for x in val_df["subsequent_products_target"].tolist()]
    is_cold = val_df["is_cold_start_prefix"].to_numpy(dtype=bool)
    has_search = val_df["prefix_has_search"].to_numpy(dtype=bool)

    catalog_size = len(idx_to_sku)
    pop_fb = cf_model.popularity_fallback

    # Tune (alpha, beta, gamma) cleanly on first 20% of val, evaluate all ablations on full val
    n_tune = max(1, min(60000, len(prefixes) // 5))
    tune_grid = [
        (0.92, 0.05, 0.03),
        (0.85, 0.10, 0.05),
        (0.80, 0.10, 0.10),
        (0.75, 0.15, 0.10),
    ]
    best_weights = tune_grid[0]
    best_tune_mrr = -1.0
    tuning_records: list[dict[str, Any]] = []
    for alpha, beta, gamma in tune_grid:
        cand = HybridRecommender(
            sku_to_idx=sku_to_idx,
            idx_to_sku=idx_to_sku,
            behav_matrix=behav_matrix,
            desc_sim_matrix=desc_sim,
            img_sim_matrix=img_sim,
            desc_unit_matrix=desc_unit,
            desc_valid_mask=desc_valid,
            popularity_fallback=pop_fb,
            search_projection=search_proj,
            alpha_behaviour=alpha,
            beta_content=beta,
            gamma_search=gamma,
        )
        t_preds = cand.recommend_batch(
            prefixes[:n_tune], actions_list[:n_tune], query_vectors[:n_tune], top_k=20
        )
        t_metrics = evaluate_recommendations(
            t_preds, next_labels[:n_tune], sub_labels[:n_tune], catalog_size, train_item_counts
        )
        tuning_records.append(
            {
                "alpha": alpha,
                "beta": beta,
                "gamma": gamma,
                "mrr_at_20": t_metrics["mrr_at_20"],
                "f1_at_20": t_metrics["f1_at_20"],
            }
        )
        if float(t_metrics["mrr_at_20"]) > best_tune_mrr:
            best_tune_mrr = float(t_metrics["mrr_at_20"])
            best_weights = (alpha, beta, gamma)

    a_best, b_best, g_best = best_weights
    ablation_specs = [
        ("content_description_only", (0.0, 1.0, 0.0, 0.0)),
        ("content_image_only", (0.0, 1.0, 0.0, 1.0)),
        ("content_multimodal", (0.0, 1.0, 0.0, 0.35)),
        ("search_projected_only", (0.0, 0.0, 1.0, 0.35)),
        ("cf_behaviour_only", (1.0, 0.0, 0.0, 0.35)),
        ("hybrid_no_image", (a_best, b_best, g_best, 0.0)),
        ("hybrid_no_search", (a_best + g_best * 0.7, b_best + g_best * 0.3, 0.0, 0.35)),
        ("hybrid_full_tuned", (a_best, b_best, g_best, 0.35)),
    ]

    cold_search_idx = [i for i in range(len(prefixes)) if is_cold[i] and has_search[i]]
    warm_idx = [i for i in range(len(prefixes)) if not is_cold[i]]

    ablation_results: list[dict[str, Any]] = []
    selected_model: HybridRecommender | None = None

    for name, (a, b, g, img_w) in ablation_specs:
        model = HybridRecommender(
            sku_to_idx=sku_to_idx,
            idx_to_sku=idx_to_sku,
            behav_matrix=behav_matrix,
            desc_sim_matrix=desc_sim,
            img_sim_matrix=img_sim,
            desc_unit_matrix=desc_unit,
            desc_valid_mask=desc_valid,
            popularity_fallback=pop_fb,
            search_projection=search_proj,
            alpha_behaviour=a,
            beta_content=b,
            gamma_search=g,
            image_weight_within_content=img_w,
        )
        if name == "hybrid_full_tuned":
            selected_model = model

        ts = time.perf_counter()
        preds = model.recommend_batch(prefixes, actions_list, query_vectors, top_k=20)
        infer_sec = round(time.perf_counter() - ts, 2)

        metrics = evaluate_recommendations(
            preds, next_labels, sub_labels, catalog_size, train_item_counts
        )
        warm_mrr = (
            evaluate_recommendations(
                [preds[i] for i in warm_idx],
                [next_labels[i] for i in warm_idx],
                [sub_labels[i] for i in warm_idx],
                catalog_size,
                train_item_counts,
            )["mrr_at_20"]
            if warm_idx
            else 0.0
        )
        cold_search_mrr = (
            evaluate_recommendations(
                [preds[i] for i in cold_search_idx],
                [next_labels[i] for i in cold_search_idx],
                [sub_labels[i] for i in cold_search_idx],
                catalog_size,
                train_item_counts,
            )["mrr_at_20"]
            if cold_search_idx
            else 0.0
        )

        ablation_results.append(
            {
                "model_name": name,
                "weights": {"alpha": a, "beta": b, "gamma": g, "image_weight": img_w},
                "inference_seconds": infer_sec,
                "metrics": metrics,
                "warm_mrr_at_20": warm_mrr,
                "cold_start_with_search_mrr_at_20": cold_search_mrr,
            }
        )
        print(
            f"  -> {name}: MRR@20={metrics['mrr_at_20']:.5f}, F1@20={metrics['f1_at_20']:.5f}, "
            f"Cov@20={metrics['coverage_at_20']:.4f}, ColdSearchMRR={cold_search_mrr:.5f}",
            flush=True,
        )

    hybrid_path = model_dir / "hybrid_recommender.joblib"
    if save_artifacts and selected_model is not None:
        joblib.dump(selected_model, hybrid_path)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_split": "val",
        "test_split_touched": False,
        "unified_vocab_size": catalog_size,
        "skus_with_desc_vec": int(desc_valid.sum()),
        "skus_with_img_vec": int(img_valid.sum()),
        "search_projection_train_pairs": proj_pairs,
        "content_matrix_build_seconds": build_sec,
        "val_examples": len(prefixes),
        "val_cold_start_with_search_examples": len(cold_search_idx),
        "tuning_subset_size": n_tune,
        "tuning_grid": tuning_records,
        "selected_weights": {"alpha": a_best, "beta": b_best, "gamma": g_best},
        "artifact_path": hybrid_path.as_posix() if save_artifacts else None,
        "models": ablation_results,
    }
    _write_phase7_report(
        summary,
        report_dir / "phase7_advanced_recommender_report.md",
        report_dir / "phase7_advanced_recommender_report.json",
    )
    return summary


def _write_phase7_report(summary: dict[str, Any], md_path: Path, json_path: Path) -> None:
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sw = summary["selected_weights"]
    lines = [
        "# CartIQ Phase 7: Content-Based, Projected Search & Hybrid Recommendation Report",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Unified Catalogue Vocabulary**: `{summary['unified_vocab_size']:,}` SKUs (`{summary['skus_with_desc_vec']:,}` with 50-dim `description_vector`, `{summary['skus_with_img_vec']:,}` with 50-dim `image_vector`)",
        f"- **Search Projection**: `50×50` Ridge projection fitted on `{summary['search_projection_train_pairs']:,}` `train` search-click pairs (aligning `query_vector` into `description_vector` space)",
        f"- **Evaluation Partition**: `val` (`{summary['val_examples']:,}` examples, `{summary['val_cold_start_with_search_examples']:,}` cold-start-with-search examples) — **`test` untouched**",
        f"- **Tuned Hybrid Weights**: `α={sw['alpha']}` (Behaviour), `β={sw['beta']}` (Content), `γ={sw['gamma']}` (Projected Search)",
        "",
        "## 1. Ablation & Model Comparison (`val`)",
        "",
        "| Model | MRR@20 | F1@20 | NDCG@20 | Recall@10 | Coverage@20 | Top-10 Conc. | Warm MRR@20 | Cold-Start+Search MRR@20 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in summary["models"]:
        mt = m["metrics"]
        pb = mt["popularity_bias_at_20"]
        lines.append(
            f"| `{m['model_name']}` | {mt['mrr_at_20']:.5f} | {mt['f1_at_20']:.5f} | {mt['ndcg_at_20']:.5f} | "
            f"{mt['recall_at_10']:.4f} | {mt['coverage_at_20']:.4f} | {pb['top10_rec_concentration']:.4f} | "
            f"{m['warm_mrr_at_20']:.5f} | {m['cold_start_with_search_mrr_at_20']:.5f} |"
        )

    lines.extend(["", "## 2. Hybrid Weight Grid Tuning (`val` Tuning Slice)", "", "| α (Behaviour) | β (Content) | γ (Search) | MRR@20 | F1@20 |", "| ---: | ---: | ---: | ---: | ---: |"])
    for tr in summary["tuning_grid"]:
        lines.append(f"| {tr['alpha']:.2f} | {tr['beta']:.2f} | {tr['gamma']:.2f} | {tr['mrr_at_20']:.5f} | {tr['f1_at_20']:.5f} |")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="CartIQ Phase 7 Advanced Content & Hybrid Recommenders")
    project_root = Path(__file__).resolve().parents[3]
    parser.add_argument("--silver-dir", type=Path, default=project_root / "data" / "silver" / "full")
    parser.add_argument(
        "--gold-rec-parquet",
        type=Path,
        default=project_root / "data" / "gold" / "full" / "fact_recommendation_example.parquet",
    )
    parser.add_argument("--model-dir", type=Path, default=project_root / "models" / "recommender")
    parser.add_argument("--report-dir", type=Path, default=project_root / "reports")
    args = parser.parse_args()

    train_and_benchmark_advanced_recommenders(
        silver_dir=args.silver_dir,
        gold_rec_parquet=args.gold_rec_parquet,
        model_dir=args.model_dir,
        report_dir=args.report_dir,
    )


if __name__ == "__main__":
    from src.models.recommender.advanced import main as _module_main

    _module_main()
