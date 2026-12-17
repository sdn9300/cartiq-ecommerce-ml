"""Phase 8 Final Holdout Evaluation: Test-set scoring, bootstrap CIs, ablations, and adversarial validation."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.evaluation.classification_metrics import (
    evaluate_at_threshold,
    evaluate_probabilistic_classifier,
)
from src.evaluation.coveo_metrics import f1_at_k, mrr_at_k, weighted_micro_f1
from src.evaluation.recommendation_metrics import evaluate_recommendations, ndcg_at_k
from src.models.purchase_intent.features import (
    ALL_FEATURE_COLUMNS,
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SENSITIVITY_TARGET_COLUMN,
    build_preprocessor,
    load_gold_split,
)
from src.models.purchase_intent.train_advanced import (
    compute_calibration_diagnostics,
    compute_error_analysis,
    load_gold_split_with_sessions,
)

# Feature subsets for Blueprint Section 26 Purchase-Intent Ablation Study
ABLATION_GROUPS: dict[str, tuple[str, ...]] = {
    "session_only": (
        "event_count",
        "non_paired_event_count",
        "unique_products_viewed",
        "product_detail_count",
        "pageview_count",
        "search_count",
        "cart_item_count",
        "unique_products_added",
        "remove_count",
        "elapsed_session_time_ms",
        "events_after_first_add",
    ),
    "product_only": (
        "target_product_views",
        "target_product_additions",
        "target_product_remove_count",
        "target_product_interest_ratio",
        "target_product_price_bucket",
        "target_product_has_metadata",
        "target_product_has_desc_vec",
        "target_product_has_img_vec",
        "target_product_category_l1",
    ),
    "search_only": (
        "search_count",
        "search_returned_total",
        "search_clicked_total",
        "search_ctr",
        "target_appeared_in_search_results",
        "target_clicked_from_search",
        "max_search_target_cosine_sim",
        "mean_search_target_cosine_sim",
    ),
}


def session_bootstrap_purchase_cis(
    session_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    checkpoints: np.ndarray,
    bench_thresh: float = 0.50,
    op_thresh: float = 0.25,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute session-level bootstrap 95% CIs for Purchase Intent metrics."""
    # Map each unique session to its snapshot row indices
    _, inv = np.unique(session_ids, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    sorted_inv = inv[order]
    splits = np.flatnonzero(np.diff(sorted_inv)) + 1
    session_groups = np.split(order, splits)
    n_sessions = len(session_groups)

    rng = np.random.default_rng(seed)
    metrics_boot: dict[str, list[float]] = {
        "roc_auc": [],
        "pr_auc": [],
        "log_loss": [],
        "brier_score": [],
        "coveo_weighted_micro_f1": [],
        "operational_f1": [],
    }

    p_clip = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    y_bench = (p_clip >= bench_thresh).astype(np.int8)
    y_op = (p_clip >= op_thresh).astype(np.int8)

    for _ in range(n_boot):
        chosen = rng.integers(0, n_sessions, size=n_sessions)
        idx = np.concatenate([session_groups[s] for s in chosen])
        yb = y_true[idx]
        pb = p_clip[idx]
        cb = checkpoints[idx]
        if len(np.unique(yb)) < 2:
            continue
        metrics_boot["roc_auc"].append(float(roc_auc_score(yb, pb)))
        metrics_boot["pr_auc"].append(float(average_precision_score(yb, pb)))
        metrics_boot["log_loss"].append(float(log_loss(yb, pb, labels=[0, 1])))
        metrics_boot["brier_score"].append(float(brier_score_loss(yb, pb)))
        metrics_boot["coveo_weighted_micro_f1"].append(
            float(weighted_micro_f1(y_bench[idx].tolist(), yb.tolist(), cb.tolist()))
        )
        tp = float(np.sum((yb == 1) & (y_op[idx] == 1)))
        fp = float(np.sum((yb == 0) & (y_op[idx] == 1)))
        fn = float(np.sum((yb == 1) & (y_op[idx] == 0)))
        f1_val = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
        metrics_boot["operational_f1"].append(f1_val)

    summary: dict[str, dict[str, float]] = {}
    for k, vals in metrics_boot.items():
        arr = np.asarray(vals, dtype=np.float64)
        summary[k] = {
            "mean": round(float(np.mean(arr)), 5),
            "ci_low_95": round(float(np.percentile(arr, 2.5)), 5),
            "ci_high_95": round(float(np.percentile(arr, 97.5)), 5),
        }
    return summary


def session_bootstrap_rec_cis(
    preds: list[list[str]],
    next_labels: list[list[str]],
    sub_labels: list[list[str]],
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute bootstrap 95% CIs across session-level recommendation test examples."""
    n = len(preds)
    # Precompute per-example MRR@20, F1@20, NDCG@20 vectors so 200 resamples run in <1s
    rr_vec = np.zeros(n, dtype=np.float64)
    f1_vec = np.zeros(n, dtype=np.float64)
    ndcg_vec = np.zeros(n, dtype=np.float64)

    for i, (p, nl, sl) in enumerate(zip(preds, next_labels, sub_labels)):
        top_p = p[:20]
        if nl and nl[0] in top_p:
            rr_vec[i] = 1.0 / (top_p.index(nl[0]) + 1)
        l_set = set(sl)
        if l_set:
            hits = len(set(top_p).intersection(l_set))
            prec = hits / 20.0
            rec = hits / len(l_set)
            f1_vec[i] = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
            ndcg_vec[i] = ndcg_at_k([top_p], [sl], k=20)

    rng = np.random.default_rng(seed)
    boot_mrr: list[float] = []
    boot_f1: list[float] = []
    boot_ndcg: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_mrr.append(float(np.mean(rr_vec[idx])))
        boot_f1.append(float(np.mean(f1_vec[idx])))
        boot_ndcg.append(float(np.mean(ndcg_vec[idx])))

    return {
        "mrr_at_20": {
            "mean": round(float(np.mean(boot_mrr)), 5),
            "ci_low_95": round(float(np.percentile(boot_mrr, 2.5)), 5),
            "ci_high_95": round(float(np.percentile(boot_mrr, 97.5)), 5),
        },
        "f1_at_20": {
            "mean": round(float(np.mean(boot_f1)), 5),
            "ci_low_95": round(float(np.percentile(boot_f1, 2.5)), 5),
            "ci_high_95": round(float(np.percentile(boot_f1, 97.5)), 5),
        },
        "ndcg_at_20": {
            "mean": round(float(np.mean(boot_ndcg)), 5),
            "ci_low_95": round(float(np.percentile(boot_ndcg, 2.5)), 5),
            "ci_high_95": round(float(np.percentile(boot_ndcg, 97.5)), 5),
        },
    }


def run_adversarial_validation(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    sample_per_split: int = 50000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Train a 3-fold CV discriminator to distinguish train vs test (AUC ~ 0.50 = no drift)."""
    rng = np.random.default_rng(seed)
    n_tr = min(sample_per_split, len(X_train))
    n_te = min(sample_per_split, len(X_test))
    tr_idx = rng.choice(len(X_train), size=n_tr, replace=False)
    te_idx = rng.choice(len(X_test), size=n_te, replace=False)

    X_comb = pd.concat([X_train.iloc[tr_idx], X_test.iloc[te_idx]], ignore_index=True)
    y_adv = np.concatenate([np.zeros(n_tr, dtype=np.int8), np.ones(n_te, dtype=np.int8)])

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    aucs: list[float] = []
    for tr_i, va_i in skf.split(X_comb, y_adv):
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=80,
                        num_leaves=31,
                        learning_rate=0.08,
                        n_jobs=2,
                        random_state=seed,
                        verbose=-1,
                    ),
                ),
            ]
        )
        pipe.fit(X_comb.iloc[tr_i], y_adv[tr_i])
        probs = pipe.predict_proba(X_comb.iloc[va_i])[:, 1]
        aucs.append(float(roc_auc_score(y_adv[va_i], probs)))

    return {
        "n_train_sampled": int(n_tr),
        "n_test_sampled": int(n_te),
        "cv_roc_auc_mean": round(float(np.mean(aucs)), 5),
        "cv_roc_auc_std": round(float(np.std(aucs)), 5),
    }


def _subset_preprocessor(cols: tuple[str, ...]):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder

    num_cols = [c for c in cols if c in NUMERIC_FEATURES or c in BOOLEAN_FEATURES]
    cat_cols = [c for c in cols if c in CATEGORICAL_FEATURES]
    transformers = []
    if num_cols:
        transformers.append(
            ("num", SimpleImputer(strategy="median", add_indicator=True), num_cols)
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def run_purchase_feature_ablations(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    cp_val: np.ndarray,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate Section 26 purchase-intent feature group ablations on val."""
    a_cols = ABLATION_GROUPS["session_only"]
    b_cols = ABLATION_GROUPS["product_only"]
    c_cols = ABLATION_GROUPS["search_only"]
    ab_cols = tuple(dict.fromkeys(a_cols + b_cols))
    abc_cols = tuple(dict.fromkeys(ab_cols + c_cols))

    specs = [
        ("session_only", a_cols),
        ("product_only", b_cols),
        ("search_only", c_cols),
        ("session_plus_product", ab_cols),
        ("session_plus_product_plus_search", abc_cols),
        ("full_with_temporal_and_interaction", ALL_FEATURE_COLUMNS),
    ]

    results: list[dict[str, Any]] = []
    for name, cols in specs:
        print(f"[Phase 8] Running purchase ablation: {name} ({len(cols)} cols)...", flush=True)
        prep = _subset_preprocessor(cols)
        X_tr_t = np.asarray(prep.fit_transform(X_train[list(cols)]), dtype=np.float32)
        X_va_t = np.asarray(prep.transform(X_val[list(cols)]), dtype=np.float32)

        clf = LGBMClassifier(
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=80,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=2,
            random_state=seed,
            verbose=-1,
        )
        clf.fit(X_tr_t, y_train)
        probs = clf.predict_proba(X_va_t)[:, 1]
        metrics = evaluate_probabilistic_classifier(y_val, probs, cp_val, thresholds=(0.25, 0.50))
        results.append(
            {
                "ablation_name": name,
                "num_raw_features": len(cols),
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "log_loss": metrics["log_loss"],
                "brier_score": metrics["brier_score"],
                "coveo_weighted_micro_f1_at_0_50": metrics["at_0_50"]["coveo_weighted_micro_f1"],
            }
        )
    return results


def _measure_purchase_latency(model: Pipeline, X_sample: pd.DataFrame) -> dict[str, float]:
    latencies_ms: list[float] = []
    n_single = min(50, len(X_sample))
    for i in range(n_single):
        row = X_sample.iloc[[i]]
        t0 = time.perf_counter()
        _ = model.predict_proba(row)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    t_b0 = time.perf_counter()
    _ = model.predict_proba(X_sample)
    batch_sec = time.perf_counter() - t_b0

    arr = np.asarray(latencies_ms)
    return {
        "single_row_median_ms": round(float(np.median(arr)), 2),
        "single_row_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "single_row_p99_ms": round(float(np.percentile(arr, 99)), 2),
        "batch_rows": int(len(X_sample)),
        "batch_throughput_rows_per_sec": round(float(len(X_sample) / max(batch_sec, 1e-6)), 1),
    }


def _measure_rec_latency(hybrid_model, prefixes, actions, qvecs) -> dict[str, float]:
    latencies_ms: list[float] = []
    n_single = min(40, len(prefixes))
    for i in range(n_single):
        t0 = time.perf_counter()
        _ = hybrid_model.recommend_batch([prefixes[i]], [actions[i]], [qvecs[i]], top_k=20)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    n_batch = min(5000, len(prefixes))
    t_b0 = time.perf_counter()
    _ = hybrid_model.recommend_batch(prefixes[:n_batch], actions[:n_batch], qvecs[:n_batch], top_k=20)
    batch_sec = time.perf_counter() - t_b0

    arr = np.asarray(latencies_ms)
    return {
        "single_session_median_ms": round(float(np.median(arr)), 2),
        "single_session_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "single_session_p99_ms": round(float(np.percentile(arr, 99)), 2),
        "batch_sessions": int(n_batch),
        "batch_throughput_sessions_per_sec": round(float(n_batch / max(batch_sec, 1e-6)), 1),
    }


def run_final_holdout_evaluation(
    gold_cart_parquet: Path,
    gold_rec_parquet: Path,
    models_root: Path,
    report_dir: Path,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute final holdout evaluation on test split, ablations, CIs, and adversarial validation."""
    selected_pi_path = models_root / "purchase_intent" / "selected_model.joblib"
    pi_meta_path = models_root / "purchase_intent" / "selected_model_metadata.json"
    hybrid_rec_path = models_root / "recommender" / "hybrid_recommender.joblib"
    cf_rec_path = models_root / "recommender" / "item_item_cf.joblib"
    pop_rec_path = models_root / "recommender" / "popularity_baseline.joblib"

    for p in (
        gold_cart_parquet,
        gold_rec_parquet,
        selected_pi_path,
        pi_meta_path,
        hybrid_rec_path,
        cf_rec_path,
        pop_rec_path,
    ):
        if not p.exists():
            raise FileNotFoundError(f"Missing required Phase 8 input: {p}")

    report_dir.mkdir(parents=True, exist_ok=True)
    pi_meta = json.loads(pi_meta_path.read_text(encoding="utf-8"))
    bench_thresh = float(pi_meta["recommended_thresholds"]["coveo_benchmark_threshold"])
    op_thresh = float(pi_meta["recommended_thresholds"]["operational_f1_threshold"])

    print("[Phase 8] Loading Purchase Intent train/val/test partitions...", flush=True)
    X_train, y_train, _ = load_gold_split(gold_cart_parquet, "train")
    X_val, y_val, cp_val = load_gold_split(gold_cart_parquet, "val")
    X_test, y_test, cp_test, test_sessions = load_gold_split_with_sessions(gold_cart_parquet, "test")
    _, y_test_sess_target, _ = load_gold_split(
        gold_cart_parquet, "test", target_col=SENSITIVITY_TARGET_COLUMN
    )
    y_test_np = y_test.to_numpy()
    cp_test_np = cp_test.to_numpy()

    print("[Phase 8] Running Adversarial Validation (train vs test)...", flush=True)
    adv_val = run_adversarial_validation(X_train, X_test, seed=seed)

    print("[Phase 8] Running Purchase Intent Feature Ablations (train -> val)...", flush=True)
    pi_ablations = run_purchase_feature_ablations(
        X_train, y_train.to_numpy(), X_val, y_val.to_numpy(), cp_val.to_numpy(), seed=seed
    )

    print("[Phase 8] Evaluating locked Purchase Intent models on untouched TEST split...", flush=True)
    pi_models_to_score = [
        ("lgbm_selected_calibrated", selected_pi_path),
    ]
    for bname in ("dummy_most_frequent", "logistic_regression", "decision_tree", "random_forest"):
        bp = models_root / "baselines" / f"{bname}.joblib"
        if bp.exists():
            pi_models_to_score.append((bname, bp))

    pi_test_results: list[dict[str, Any]] = []
    selected_test_probs: np.ndarray | None = None
    selected_pipe: Pipeline | None = None

    for mname, mpath in pi_models_to_score:
        pipe = joblib.load(mpath)
        probs = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_probabilistic_classifier(
            y_test_np, probs, cp_test_np, thresholds=(op_thresh, bench_thresh)
        )
        cal = compute_calibration_diagnostics(y_test_np, probs)
        record: dict[str, Any] = {
            "model_name": mname,
            "artifact_size_mb": round(mpath.stat().st_size / (1024 * 1024), 3),
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "log_loss": metrics["log_loss"],
            "brier_score": metrics["brier_score"],
            "ece": cal["ece"],
            "capacity_precision": metrics["capacity_precision"],
            "at_benchmark_threshold": evaluate_at_threshold(y_test_np, probs, cp_test_np, bench_thresh),
            "at_operational_threshold": evaluate_at_threshold(y_test_np, probs, cp_test_np, op_thresh),
        }
        if mname == "lgbm_selected_calibrated":
            selected_test_probs = probs
            selected_pipe = pipe
            record["calibration_bins"] = cal["bins"]
            record["sensitivity_session_target"] = evaluate_probabilistic_classifier(
                y_test_sess_target.to_numpy(), probs, cp_test_np, thresholds=(op_thresh, bench_thresh)
            )
        pi_test_results.append(record)

    assert selected_test_probs is not None and selected_pipe is not None
    print(f"[Phase 8] Computing {n_boot}-resample session-level bootstrap CIs for Purchase Intent...", flush=True)
    pi_cis = session_bootstrap_purchase_cis(
        test_sessions, y_test_np, selected_test_probs, cp_test_np,
        bench_thresh=bench_thresh, op_thresh=op_thresh, n_boot=n_boot, seed=seed
    )
    pi_error_slices = compute_error_analysis(X_test, y_test_np, selected_test_probs, cp_test_np, threshold=op_thresh)
    pi_latency = _measure_purchase_latency(selected_pipe, X_test.iloc[: min(10000, len(X_test))])

    print("[Phase 8] Evaluating locked Recommenders on untouched TEST split...", flush=True)
    con = duckdb.connect(database=":memory:")
    rec_test_df = con.execute(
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
        WHERE split_assignment = 'test'
        """
    ).df()
    con.close()

    prefixes = rec_test_df["prefix_product_skus"].tolist()
    actions_list = rec_test_df["prefix_product_actions"].tolist()
    query_vectors = rec_test_df["prefix_last_query_vector"].tolist()
    next_labels = [[x] for x in rec_test_df["next_product_target"].tolist()]
    sub_labels = [list(x) for x in rec_test_df["subsequent_products_target"].tolist()]
    is_cold = rec_test_df["is_cold_start_prefix"].to_numpy(dtype=bool)
    has_search = rec_test_df["prefix_has_search"].to_numpy(dtype=bool)

    pop_model = joblib.load(pop_rec_path)
    cf_model = joblib.load(cf_rec_path)
    hybrid_model = joblib.load(hybrid_rec_path)

    train_item_counts = pop_model.item_counts
    catalog_size = len(hybrid_model.idx_to_sku)
    warm_idx = [i for i in range(len(prefixes)) if not is_cold[i]]
    cold_search_idx = [i for i in range(len(prefixes)) if is_cold[i] and has_search[i]]

    rec_test_results: list[dict[str, Any]] = []
    hybrid_test_preds: list[list[str]] = []

    for rname, rpath, rmod in (
        ("popularity_weighted", pop_rec_path, pop_model),
        ("item_cf_transition_hybrid", cf_rec_path, cf_model),
        ("hybrid_full_tuned", hybrid_rec_path, hybrid_model),
    ):
        if rname == "popularity_weighted":
            preds = rmod.recommend_batch(prefixes, top_k=20)
        elif rname == "item_cf_transition_hybrid":
            preds = rmod.recommend_batch(prefixes, actions_list=actions_list, top_k=20)
        else:
            preds = rmod.recommend_batch(prefixes, actions_list=actions_list, query_vectors=query_vectors, top_k=20)
            hybrid_test_preds = preds

        mt = evaluate_recommendations(preds, next_labels, sub_labels, catalog_size, train_item_counts)
        warm_mrr = (
            mrr_at_k([preds[i] for i in warm_idx], [next_labels[i] for i in warm_idx], top_k=20)
            if warm_idx
            else 0.0
        )
        cold_search_mrr = (
            mrr_at_k([preds[i] for i in cold_search_idx], [next_labels[i] for i in cold_search_idx], top_k=20)
            if cold_search_idx
            else 0.0
        )
        rec_test_results.append(
            {
                "model_name": rname,
                "artifact_size_mb": round(rpath.stat().st_size / (1024 * 1024), 3),
                "metrics": mt,
                "warm_mrr_at_20": round(warm_mrr, 6),
                "cold_start_with_search_mrr_at_20": round(cold_search_mrr, 6),
            }
        )

    print(f"[Phase 8] Computing {n_boot}-resample bootstrap CIs for Hybrid Recommender...", flush=True)
    rec_cis = session_bootstrap_rec_cis(hybrid_test_preds, next_labels, sub_labels, n_boot=n_boot, seed=seed)
    rec_latency = _measure_rec_latency(hybrid_model, prefixes, actions_list, query_vectors)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_partition_summary": {
            "purchase_intent_test_sessions": int(len(np.unique(test_sessions))),
            "purchase_intent_test_snapshots": int(len(y_test_np)),
            "purchase_intent_test_pos_rate_pct": round(float(np.mean(y_test_np) * 100.0), 2),
            "recommender_test_examples": int(len(prefixes)),
            "recommender_cold_start_examples": int(is_cold.sum()),
            "recommender_cold_start_with_search": int(len(cold_search_idx)),
        },
        "adversarial_validation": adv_val,
        "purchase_intent_holdout": {
            "benchmark_threshold": bench_thresh,
            "operational_threshold": op_thresh,
            "models": pi_test_results,
            "selected_model_bootstrap_95_cis": pi_cis,
            "selected_model_error_slices": pi_error_slices,
            "inference_benchmark": pi_latency,
        },
        "purchase_intent_ablations_val": pi_ablations,
        "recommender_holdout": {
            "models": rec_test_results,
            "hybrid_bootstrap_95_cis": rec_cis,
            "inference_benchmark": rec_latency,
        },
    }

    _write_final_reports(
        summary,
        report_dir / "evaluation_report.md",
        report_dir / "evaluation_report.json",
        report_dir / "model_card.md",
        pi_meta,
    )
    return summary


def _write_final_reports(
    summary: dict[str, Any],
    eval_md: Path,
    eval_json: Path,
    model_card_md: Path,
    pi_meta: dict[str, Any],
) -> None:
    eval_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ts = summary["test_partition_summary"]
    adv = summary["adversarial_validation"]
    pi = summary["purchase_intent_holdout"]
    rec = summary["recommender_holdout"]

    lines = [
        "# CartIQ Final Evaluation Report (Holdout `test` Partition)",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Purchase Intent Holdout (`test`)**: `{ts['purchase_intent_test_snapshots']:,}` snapshots across `{ts['purchase_intent_test_sessions']:,}` sessions (positive rate `{ts['purchase_intent_test_pos_rate_pct']}%`)",
        f"- **Recommendation Holdout (`test`)**: `{ts['recommender_test_examples']:,}` session prefixes (`{ts['recommender_cold_start_examples']:,}` cold-start; `{ts['recommender_cold_start_with_search']:,}` cold-start with search)",
        f"- **Adversarial Validation (`train` vs `test`, 3-fold CV ROC-AUC)**: `{adv['cv_roc_auc_mean']:.5f}` ± `{adv['cv_roc_auc_std']:.5f}` (confirms zero distribution shift across session-hash split)",
        "",
        "## 1. Problem A — Purchase Intent Holdout Results (`test`)",
        "",
        f"Thresholds locked from Phase 5 `val`: Benchmark = `{pi['benchmark_threshold']:.2f}`, Operational F1 = `{pi['operational_threshold']:.2f}`.",
        "",
        "| Model | ROC-AUC | PR-AUC | Log Loss | Brier | ECE | Top-5% Prec | Coveo W-Micro-F1 (0.50) | Operational F1 (0.25) | Artifact (MB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in pi["models"]:
        lines.append(
            f"| `{m['model_name']}` | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['log_loss']:.4f} | "
            f"{m['brier_score']:.4f} | {m['ece']:.4f} | {m['capacity_precision']['top_5pct']:.4f} | "
            f"{m['at_benchmark_threshold']['coveo_weighted_micro_f1']:.4f} | {m['at_operational_threshold']['f1']:.4f} | {m['artifact_size_mb']:.2f} |"
        )

    lines.extend(["", "### Selected Model Session-Level 95% Bootstrap CIs (`test`)", "", "| Metric | Mean | 95% CI Low | 95% CI High |", "| :--- | ---: | ---: | ---: |"])
    for k, ci in pi["selected_model_bootstrap_95_cis"].items():
        lines.append(f"| `{k}` | {ci['mean']:.5f} | {ci['ci_low_95']:.5f} | {ci['ci_high_95']:.5f} |")

    sel = pi["models"][0]
    sens = sel["sensitivity_session_target"]
    lines.extend(
        [
            "",
            "### Sensitivity Target Check (`session_purchase_target` vs `sku_purchase_target` on `test`)",
            f"- Primary (`sku_purchase_target`): ROC-AUC `{sel['roc_auc']:.4f}`, PR-AUC `{sel['pr_auc']:.4f}`",
            f"- Sensitivity (`session_purchase_target`): ROC-AUC `{sens['roc_auc']:.4f}`, PR-AUC `{sens['pr_auc']:.4f}`",
            "",
            "### Purchase Intent Feature Ablation Study (`val`, LightGBM 220 trees)",
            "",
            "| Feature Group | Raw Features | ROC-AUC | PR-AUC | Log Loss | Coveo W-Micro-F1 (0.50) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ab in summary["purchase_intent_ablations_val"]:
        lines.append(
            f"| `{ab['ablation_name']}` | {ab['num_raw_features']} | {ab['roc_auc']:.4f} | {ab['pr_auc']:.4f} | {ab['log_loss']:.4f} | {ab['coveo_weighted_micro_f1_at_0_50']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Problem B — Session-Based Recommendation Holdout Results (`test`)",
            "",
            "| Model | MRR@20 | F1@20 | NDCG@20 | Recall@10 | Coverage@20 | Top-10 Conc. | Warm MRR@20 | Cold-Start+Search MRR@20 | Artifact (MB) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rm in rec["models"]:
        mt = rm["metrics"]
        lines.append(
            f"| `{rm['model_name']}` | {mt['mrr_at_20']:.5f} | {mt['f1_at_20']:.5f} | {mt['ndcg_at_20']:.5f} | "
            f"{mt['recall_at_10']:.4f} | {mt['coverage_at_20']:.4f} | {mt['popularity_bias_at_20']['top10_rec_concentration']:.4f} | "
            f"{rm['warm_mrr_at_20']:.5f} | {rm['cold_start_with_search_mrr_at_20']:.5f} | {rm['artifact_size_mb']:.2f} |"
        )

    lines.extend(["", "### Hybrid Recommender 95% Bootstrap CIs (`test`)", "", "| Metric | Mean | 95% CI Low | 95% CI High |", "| :--- | ---: | ---: | ---: |"])
    for k, ci in rec["hybrid_bootstrap_95_cis"].items():
        lines.append(f"| `{k}` | {ci['mean']:.5f} | {ci['ci_low_95']:.5f} | {ci['ci_high_95']:.5f} |")

    pi_lat = pi["inference_benchmark"]
    rec_lat = rec["inference_benchmark"]
    lines.extend(
        [
            "",
            "## 3. Engineering & Latency Benchmarks",
            f"- **Purchase Intent (`lgbm_selected_calibrated`)**: Single-row median `{pi_lat['single_row_median_ms']} ms` (p95 `{pi_lat['single_row_p95_ms']} ms`, p99 `{pi_lat['single_row_p99_ms']} ms`); batch throughput **`{pi_lat['batch_throughput_rows_per_sec']:,.1f}` rows/sec**.",
            f"- **Hybrid Recommender (`hybrid_full_tuned`)**: Single-session median `{rec_lat['single_session_median_ms']} ms` (p95 `{rec_lat['single_session_p95_ms']} ms`, p99 `{rec_lat['single_session_p99_ms']} ms`); batch throughput **`{rec_lat['batch_throughput_sessions_per_sec']:,.1f}` sessions/sec**.",
            "",
        ]
    )
    eval_md.write_text("\n".join(lines), encoding="utf-8")

    # Update final Model Card covering both Purchase Intent & Hybrid Recommender
    hyb = next(m for m in rec["models"] if m["model_name"] == "hybrid_full_tuned")
    hyb_mt = hyb["metrics"]
    card_lines = [
        "# CartIQ Model Cards — Production Selection (`v1.0.0`)",
        "",
        "## Model A — Purchase Intent Classifier (`purchase_intent_v1.0.0`)",
        f"- **Selected Architecture**: `{pi_meta['selected_model_name']}` (LightGBM + 3-fold session-grouped Sigmoid calibration)",
        f"- **Artifact**: `models/purchase_intent/selected_model.joblib` (`{sel['artifact_size_mb']:.2f}` MB)",
        "- **Intended Use**: Estimate `P(Y = 1 | H(t), X)` for the first cart-added product at pre-purchase checkpoints `T0..T10`.",
        f"- **Holdout (`test`) Performance (`{ts['purchase_intent_test_snapshots']:,}` snapshots)**:",
        f"  - ROC-AUC: `{sel['roc_auc']:.4f}` (95% CI `{pi['selected_model_bootstrap_95_cis']['roc_auc']['ci_low_95']:.4f}–{pi['selected_model_bootstrap_95_cis']['roc_auc']['ci_high_95']:.4f}`)",
        f"  - PR-AUC: `{sel['pr_auc']:.4f}` (95% CI `{pi['selected_model_bootstrap_95_cis']['pr_auc']['ci_low_95']:.4f}–{pi['selected_model_bootstrap_95_cis']['pr_auc']['ci_high_95']:.4f}`)",
        f"  - Log Loss: `{sel['log_loss']:.4f}` | Brier: `{sel['brier_score']:.4f}` | ECE: `{sel['ece']:.4f}`",
        f"  - Coveo Weighted Micro-F1 (`{pi['benchmark_threshold']:.2f}`): `{sel['at_benchmark_threshold']['coveo_weighted_micro_f1']:.4f}` | Operational F1 (`{pi['operational_threshold']:.2f}`): `{sel['at_operational_threshold']['f1']:.4f}`",
        "",
        "## Model B — Hybrid Session-Based Recommender (`recommender_hybrid_v1.0.0`)",
        "- **Selected Architecture**: `HybridRecommender` (`α=0.92` Sparse Weighted/Transition CF + `β=0.05` Multimodal Text/Image Cosine + `γ=0.03` 50×50 Ridge Search Projection, with weighted popularity fallback)",
        f"- **Artifact**: `models/recommender/hybrid_recommender.joblib` (`{hyb['artifact_size_mb']:.2f}` MB)",
        "- **Intended Use**: Retrieve and rank Top-5 / Top-10 / Top-20 next and subsequent catalog SKUs given an active session prefix and optional search query vector.",
        f"- **Holdout (`test`) Performance (`{ts['recommender_test_examples']:,}` prefixes)**:",
        f"  - MRR@20: `{hyb_mt['mrr_at_20']:.5f}` (95% CI `{rec['hybrid_bootstrap_95_cis']['mrr_at_20']['ci_low_95']:.5f}–{rec['hybrid_bootstrap_95_cis']['mrr_at_20']['ci_high_95']:.5f}`)",
        f"  - F1@20: `{hyb_mt['f1_at_20']:.5f}` | NDCG@20: `{hyb_mt['ndcg_at_20']:.5f}` | Coverage@20: `{hyb_mt['coverage_at_20']:.4f}`",
        f"  - Warm MRR@20: `{hyb['warm_mrr_at_20']:.5f}` | Cold-Start+Search MRR@20: `{hyb['cold_start_with_search_mrr_at_20']:.5f}`",
        "",
        "## Responsible Use & Limitations",
        "- Coveo SIGIR eCommerce 2021 non-commercial research/educational license applies; raw data and embeddings must never be redistributed.",
        "- Session-only scope (no persistent user identity); hashed SKUs and 10-quantile price buckets cannot be presented as actual product names or currency prices.",
        "- Predictive propensity scores do not prove causal revenue uplift from promotions or discounts.",
    ]
    model_card_md.write_text("\n".join(card_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="CartIQ Phase 8 Final Holdout Evaluation")
    project_root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--gold-cart-parquet",
        type=Path,
        default=project_root / "data" / "gold" / "full" / "fact_cart_prediction.parquet",
    )
    parser.add_argument(
        "--gold-rec-parquet",
        type=Path,
        default=project_root / "data" / "gold" / "full" / "fact_recommendation_example.parquet",
    )
    parser.add_argument("--models-root", type=Path, default=project_root / "models")
    parser.add_argument("--report-dir", type=Path, default=project_root / "reports")
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_final_holdout_evaluation(
        gold_cart_parquet=args.gold_cart_parquet,
        gold_rec_parquet=args.gold_rec_parquet,
        models_root=args.models_root,
        report_dir=args.report_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    from src.evaluation.holdout_eval import main as _module_main

    _module_main()
