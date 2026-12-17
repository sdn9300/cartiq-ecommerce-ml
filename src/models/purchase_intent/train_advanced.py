"""Phase 5 Advanced Purchase Intent: LightGBM tuning, calibration, SHAP, error analysis, and selection."""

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
from lightgbm import LGBMClassifier, early_stopping
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.evaluation.classification_metrics import (
    evaluate_at_threshold,
    evaluate_probabilistic_classifier,
)
from src.models.purchase_intent.explain import compute_shap_summary
from src.models.purchase_intent.features import (
    ALL_FEATURE_COLUMNS,
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
    load_gold_split,
)

FINE_THRESHOLDS = tuple(round(0.20 + 0.05 * i, 2) for i in range(12))  # 0.20 .. 0.75


def load_gold_split_with_sessions(
    gold_parquet: Path,
    split_name: str,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, np.ndarray]:
    """Load Gold split features, target, checkpoints, and session_id_hash for group CV."""
    X, y, cp = load_gold_split(gold_parquet, split_name, target_col=TARGET_COLUMN)
    con = duckdb.connect(database=":memory:")
    sessions = con.execute(
        f"""
        SELECT session_id_hash
        FROM read_parquet('{gold_parquet.as_posix()}')
        WHERE split_assignment = '{split_name}'
        """
    ).fetchnumpy()["session_id_hash"]
    con.close()
    return X, y, cp, sessions


def compute_calibration_diagnostics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute uniform 10-bin calibration curve and Expected Calibration Error (ECE)."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(y_prob, bin_edges[1:-1], right=False), 0, n_bins - 1)
    n = len(y_true)
    ece = 0.0
    bins_summary: list[dict[str, float | int]] = []
    for b in range(n_bins):
        mask = bin_ids == b
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        obs = float(np.mean(y_true[mask]))
        pred = float(np.mean(y_prob[mask]))
        ece += (cnt / n) * abs(obs - pred)
        bins_summary.append(
            {
                "bin": b,
                "count": cnt,
                "mean_predicted_prob": round(pred, 5),
                "observed_positive_rate": round(obs, 5),
                "abs_gap": round(abs(obs - pred), 5),
            }
        )
    return {
        "ece": round(float(ece), 6),
        "n_bins_non_empty": len(prob_true),
        "bins": bins_summary,
    }


def compute_error_analysis(
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    y_prob: np.ndarray,
    checkpoints: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Slice validation errors by checkpoint, metadata availability, search, removal, and price."""
    y_pred = (y_prob >= threshold).astype(np.int8)

    def _slice_stats(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(np.sum(mask))
        if cnt == 0:
            return {"count": 0}
        yt = y_val[mask]
        yp = y_pred[mask]
        pr = y_prob[mask]
        acc = float(np.mean(yt == yp))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        return {
            "count": cnt,
            "actual_positive_rate": round(float(np.mean(yt)), 4),
            "mean_predicted_prob": round(float(np.mean(pr)), 4),
            "accuracy": round(acc, 4),
            "false_positive_rate_of_slice": round(fp / cnt, 4),
            "false_negative_rate_of_slice": round(fn / cnt, 4),
        }

    by_checkpoint = {
        f"T{cp}": _slice_stats(checkpoints == cp)
        for cp in (0, 2, 4, 6, 8, 10)
    }
    has_meta = X_val["target_product_has_metadata"].fillna(0).to_numpy() > 0.5
    has_search = X_val["search_count"].fillna(0).to_numpy() > 0
    removed_after_add = X_val["target_removed_after_add_flag"].fillna(0).to_numpy() > 0.5

    price_vals = X_val["target_product_price_bucket"].to_numpy()
    by_price = {
        "low_1_to_3": _slice_stats((~np.isnan(price_vals)) & (price_vals <= 3)),
        "mid_4_to_7": _slice_stats((~np.isnan(price_vals)) & (price_vals >= 4) & (price_vals <= 7)),
        "high_8_to_10": _slice_stats((~np.isnan(price_vals)) & (price_vals >= 8)),
        "missing_price": _slice_stats(np.isnan(price_vals)),
    }

    return {
        "threshold_used": threshold,
        "by_checkpoint": by_checkpoint,
        "by_metadata_presence": {
            "has_metadata": _slice_stats(has_meta),
            "missing_metadata": _slice_stats(~has_meta),
        },
        "by_search_presence": {
            "has_search": _slice_stats(has_search),
            "no_search": _slice_stats(~has_search),
        },
        "by_target_removed_after_add": {
            "removed_after_add": _slice_stats(removed_after_add),
            "not_removed_after_add": _slice_stats(~removed_after_add),
        },
        "by_price_bucket_band": by_price,
    }


def _candidate_lgbm_configs(random_state: int = 42) -> list[tuple[str, dict[str, Any]]]:
    base = {
        "n_estimators": 800,
        "subsample_freq": 1,
        "n_jobs": 2,
        "random_state": random_state,
        "verbose": -1,
    }
    return [
        (
            "lgbm_shallow_reg",
            {
                **base,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "min_child_samples": 100,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_alpha": 0.5,
                "reg_lambda": 2.0,
            },
        ),
        (
            "lgbm_medium_63",
            {
                **base,
                "learning_rate": 0.04,
                "num_leaves": 63,
                "min_child_samples": 80,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
            },
        ),
        (
            "lgbm_high_cap_127",
            {
                **base,
                "learning_rate": 0.03,
                "num_leaves": 127,
                "min_child_samples": 120,
                "subsample": 0.8,
                "colsample_bytree": 0.75,
                "reg_alpha": 2.0,
                "reg_lambda": 10.0,
            },
        ),
        (
            "lgbm_balanced_63",
            {
                **base,
                "learning_rate": 0.04,
                "num_leaves": 63,
                "min_child_samples": 80,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
                "is_unbalance": True,
            },
        ),
    ]


def train_and_select_advanced_model(
    gold_parquet: Path,
    model_dir: Path,
    report_dir: Path,
    random_state: int = 42,
    shap_sample_size: int = 8000,
    cv_splits: int = 3,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Tune LightGBM on train->val, compare calibration, run SHAP + error analysis, save best model."""
    if not gold_parquet.exists():
        raise FileNotFoundError(f"Gold dataset not found: {gold_parquet}")

    print("[Phase 5] Loading train and validation splits...", flush=True)
    X_train, y_train, _, train_sessions = load_gold_split_with_sessions(gold_parquet, "train")
    X_val, y_val, cp_val, _ = load_gold_split_with_sessions(gold_parquet, "val")
    y_train_np = y_train.to_numpy()
    y_val_np = y_val.to_numpy()
    cp_val_np = cp_val.to_numpy()

    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # Fit shared preprocessor once on train for fast candidate tuning
    preprocessor = build_preprocessor(scale_numeric=False)
    X_train_t = np.asarray(preprocessor.fit_transform(X_train), dtype=np.float32)
    X_val_t = np.asarray(preprocessor.transform(X_val), dtype=np.float32)

    candidates_summary: list[dict[str, Any]] = []
    fitted_candidates: dict[str, tuple[Pipeline, dict[str, Any], np.ndarray]] = {}

    for name, params in _candidate_lgbm_configs(random_state=random_state):
        print(f"[Phase 5] Training {name} (early stopping on val AUC)...", flush=True)
        t0 = time.perf_counter()
        clf = LGBMClassifier(**params)
        clf.fit(
            X_train_t,
            y_train_np,
            eval_set=[(X_val_t, y_val_np)],
            eval_metric="auc",
            callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
        )
        train_sec = round(time.perf_counter() - t0, 3)

        val_probs = clf.predict_proba(X_val_t)[:, 1]
        metrics = evaluate_probabilistic_classifier(
            y_val_np, val_probs, cp_val_np, thresholds=FINE_THRESHOLDS
        )
        cal = compute_calibration_diagnostics(y_val_np, val_probs)

        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", clf)])
        best_iter = int(getattr(clf, "best_iteration_", params["n_estimators"]) or params["n_estimators"])
        rec = {
            "model_name": name,
            "best_iteration": best_iter,
            "train_seconds": train_sec,
            "params": {k: v for k, v in params.items() if k != "verbose"},
            "validation_metrics": metrics,
            "calibration": cal,
        }
        candidates_summary.append(rec)
        fitted_candidates[name] = (pipe, rec, val_probs)
        print(
            f"  -> {name} (iter={best_iter}): PR-AUC={metrics['pr_auc']:.4f}, "
            f"ROC-AUC={metrics['roc_auc']:.4f}, LogLoss={metrics['log_loss']:.4f}, "
            f"ECE={cal['ece']:.4f}, BestCoveoW-F1={metrics['best_by_coveo_weighted_micro_f1']['coveo_weighted_micro_f1']:.4f}",
            flush=True,
        )

    # Select best unweighted candidate by validation PR-AUC (primary ranking metric under imbalance)
    unweighted_names = [c["model_name"] for c in candidates_summary if not c["params"].get("is_unbalance")]
    best_base_name = max(
        unweighted_names,
        key=lambda n: fitted_candidates[n][1]["validation_metrics"]["pr_auc"],
    )
    best_base_pipe, best_base_rec, best_base_probs = fitted_candidates[best_base_name]
    best_params = dict(best_base_rec["params"])
    best_params["n_estimators"] = best_base_rec["best_iteration"]

    # Evaluate post-hoc probability calibration using session-grouped CV on TRAIN ONLY (no val leakage)
    calibration_variants: list[dict[str, Any]] = [
        {
            "variant": f"{best_base_name}_uncalibrated",
            "pr_auc": best_base_rec["validation_metrics"]["pr_auc"],
            "roc_auc": best_base_rec["validation_metrics"]["roc_auc"],
            "log_loss": best_base_rec["validation_metrics"]["log_loss"],
            "brier_score": best_base_rec["validation_metrics"]["brier_score"],
            "ece": best_base_rec["calibration"]["ece"],
        }
    ]
    best_final_pipe = best_base_pipe
    best_final_name = f"{best_base_name}_uncalibrated"
    best_final_probs = best_base_probs
    best_final_metrics = best_base_rec["validation_metrics"]
    best_final_cal = best_base_rec["calibration"]
    best_logloss = best_base_rec["validation_metrics"]["log_loss"]

    n_unique_sessions = len(np.unique(train_sessions))
    effective_cv = min(cv_splits, n_unique_sessions)
    if effective_cv >= 2:
        for cal_method in ("sigmoid", "isotonic"):
            print(f"[Phase 5] Fitting {cal_method} calibration via {effective_cv}-fold session-grouped CV on train...", flush=True)
            sgkf = StratifiedGroupKFold(n_splits=effective_cv)
            splits_iter = list(sgkf.split(X_train_t, y_train_np, groups=train_sessions))
            cal_clf = CalibratedClassifierCV(
                estimator=LGBMClassifier(**best_params, verbose=-1),
                method=cal_method,
                cv=splits_iter,
            )
            cal_clf.fit(X_train_t, y_train_np)
            cal_probs = cal_clf.predict_proba(X_val_t)[:, 1]
            cal_metrics = evaluate_probabilistic_classifier(
                y_val_np, cal_probs, cp_val_np, thresholds=FINE_THRESHOLDS
            )
            cal_diag = compute_calibration_diagnostics(y_val_np, cal_probs)
            vname = f"{best_base_name}_{cal_method}"
            calibration_variants.append(
                {
                    "variant": vname,
                    "pr_auc": cal_metrics["pr_auc"],
                    "roc_auc": cal_metrics["roc_auc"],
                    "log_loss": cal_metrics["log_loss"],
                    "brier_score": cal_metrics["brier_score"],
                    "ece": cal_diag["ece"],
                }
            )
            if cal_metrics["log_loss"] < best_logloss and cal_metrics["pr_auc"] >= best_base_rec["validation_metrics"]["pr_auc"] - 0.002:
                best_logloss = cal_metrics["log_loss"]
                best_final_pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", cal_clf)])
                best_final_name = vname
                best_final_probs = cal_probs
                best_final_metrics = cal_metrics
                best_final_cal = cal_diag

    # Threshold selection: benchmark threshold (Coveo W-Micro-F1) & operational threshold (F1)
    coveo_best = best_final_metrics["best_by_coveo_weighted_micro_f1"]
    f1_best = best_final_metrics["best_by_f1"]

    print(f"[Phase 5] Computing TreeSHAP explanations on {min(shap_sample_size, len(X_val)):,} val rows...", flush=True)
    shap_summary = compute_shap_summary(
        best_final_pipe,
        X_val,
        y_val_np,
        cp_val_np,
        sample_size=shap_sample_size,
        random_state=random_state,
    )

    print("[Phase 5] Running subgroup error analysis on validation predictions...", flush=True)
    error_analysis = compute_error_analysis(
        X_val,
        y_val_np,
        best_final_probs,
        cp_val_np,
        threshold=f1_best["threshold"],
    )

    selected_artifact_path = model_dir / "selected_model.joblib"
    metadata_path = model_dir / "selected_model_metadata.json"

    metadata = {
        "model_version": "purchase_intent_v1.0.0",
        "selected_model_name": best_final_name,
        "base_candidate": best_base_name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gold_parquet": gold_parquet.as_posix(),
        "test_split_touched": False,
        "feature_columns": list(ALL_FEATURE_COLUMNS),
        "numeric_features": list(NUMERIC_FEATURES),
        "boolean_features": list(BOOLEAN_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "recommended_thresholds": {
            "coveo_benchmark_threshold": coveo_best["threshold"],
            "operational_f1_threshold": f1_best["threshold"],
        },
        "validation_performance": best_final_metrics,
        "validation_calibration": best_final_cal,
    }

    if save_artifacts:
        joblib.dump(best_final_pipe, selected_artifact_path)
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    summary = {
        "generated_at_utc": metadata["generated_at_utc"],
        "gold_parquet": gold_parquet.as_posix(),
        "test_split_touched": False,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "candidates": candidates_summary,
        "calibration_comparison": calibration_variants,
        "selected_model": {
            "name": best_final_name,
            "model_version": metadata["model_version"],
            "artifact_path": selected_artifact_path.as_posix() if save_artifacts else None,
            "coveo_benchmark_threshold": coveo_best["threshold"],
            "operational_f1_threshold": f1_best["threshold"],
            "validation_metrics": best_final_metrics,
            "calibration": best_final_cal,
        },
        "shap_analysis": shap_summary,
        "error_analysis": error_analysis,
    }

    _write_phase5_reports(
        summary,
        report_dir / "phase5_advanced_model_report.md",
        report_dir / "phase5_advanced_model_report.json",
        report_dir / "model_card.md",
    )
    return summary


def _write_phase5_reports(
    summary: dict[str, Any],
    md_path: Path,
    json_path: Path,
    model_card_path: Path,
) -> None:
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sel = summary["selected_model"]
    svm = sel["validation_metrics"]
    coveo_best = svm["best_by_coveo_weighted_micro_f1"]
    f1_best = svm["best_by_f1"]

    lines = [
        "# CartIQ Phase 5: Advanced Purchase Prediction Report (LightGBM, Calibration, SHAP & Error Analysis)",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Evaluation Split**: `val` (`{summary['val_rows']:,}` snapshots) — **`test` partition untouched**",
        f"- **Selected Model**: `{sel['name']}` (`{sel['model_version']}`)",
        "",
        "## 1. Hyperparameter & Class-Weight Candidate Comparison (`val`)",
        "",
        "| Candidate | Best Iter | ROC-AUC | PR-AUC | Log Loss | Brier | ECE | Top 5% Prec | Best Coveo W-Micro-F1 (Thresh) | Best F1 (Thresh) | Train (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in summary["candidates"]:
        vm = c["validation_metrics"]
        bc = vm["best_by_coveo_weighted_micro_f1"]
        bf = vm["best_by_f1"]
        lines.append(
            f"| `{c['model_name']}` | {c['best_iteration']} | {vm['roc_auc']:.4f} | {vm['pr_auc']:.4f} | "
            f"{vm['log_loss']:.4f} | {vm['brier_score']:.4f} | {c['calibration']['ece']:.4f} | "
            f"{vm['capacity_precision']['top_5pct']:.4f} | {bc['coveo_weighted_micro_f1']:.4f} ({bc['threshold']:.2f}) | "
            f"{bf['f1']:.4f} ({bf['threshold']:.2f}) | {c['train_seconds']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Probability Calibration Comparison (`val`, fitted on `train` only)",
            "",
            "| Variant | ROC-AUC | PR-AUC | Log Loss | Brier Score | ECE |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cv in summary["calibration_comparison"]:
        lines.append(
            f"| `{cv['variant']}` | {cv['roc_auc']:.4f} | {cv['pr_auc']:.4f} | {cv['log_loss']:.4f} | {cv['brier_score']:.4f} | {cv['ece']:.4f} |"
        )

    lines.extend(
        [
            "",
            f"## 3. Selected Model Performance Across Checkpoints (`{sel['name']}`)",
            f"- **Benchmark Threshold (`Coveo W-Micro-F1`)**: `{coveo_best['threshold']:.2f}` -> **{coveo_best['coveo_weighted_micro_f1']:.4f}** (Accuracy `{coveo_best['accuracy']:.4f}`)",
            f"- **Operational Threshold (`F1`)**: `{f1_best['threshold']:.2f}` -> **F1 `{f1_best['f1']:.4f}`** (Precision `{f1_best['precision']:.4f}`, Recall `{f1_best['recall']:.4f}`)",
            "",
            "| Checkpoint | Snapshots | Positive Rate | Accuracy @ Operational Thresh | Accuracy @ Benchmark Thresh |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    err = summary["error_analysis"]
    for cp in (0, 2, 4, 6, 8, 10):
        k = f"T{cp}"
        sl = err["by_checkpoint"].get(k, {})
        bm_acc = coveo_best["checkpoint_accuracy"].get(str(cp), 0.0)
        lines.append(
            f"| `{k}` | {sl.get('count', 0):,} | {sl.get('actual_positive_rate', 0.0)*100:.2f}% | {sl.get('accuracy', 0.0):.4f} | {bm_acc:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. SHAP Global Feature Importance (TreeSHAP)",
            "",
            "| Rank | Feature | Mean |SHAP| | Mean SHAP (Purchase Y=1) | Mean SHAP (Abandon Y=0) |",
            "| ---: | :--- | ---: | ---: | ---: |",
        ]
    )
    for rank, feat in enumerate(summary["shap_analysis"]["global_top_features"], start=1):
        lines.append(
            f"| {rank} | `{feat['feature']}` | {feat['mean_abs_shap']:.4f} | {feat['mean_shap_positive_outcome']:+.4f} | {feat['mean_shap_negative_outcome']:+.4f} |"
        )

    lines.extend(["", "### Checkpoint Driver Shift (`T0` vs `T10` Top SHAP Features)", ""])
    for cp_key, items in summary["shap_analysis"]["checkpoint_comparison"].items():
        top_str = ", ".join(f"`{x['feature']}` ({x['mean_abs_shap']:.4f})" for x in items[:5])
        lines.append(f"- **{cp_key}**: {top_str}")

    lines.extend(
        [
            "",
            "## 5. Error Analysis Slices (at Operational Threshold)",
            "",
            "| Slice | Count | Actual Pos Rate | Mean Pred Prob | Accuracy | FP Rate | FN Rate |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for group_name in (
        "by_metadata_presence",
        "by_search_presence",
        "by_target_removed_after_add",
        "by_price_bucket_band",
    ):
        for sname, svals in err[group_name].items():
            if svals.get("count", 0) == 0:
                continue
            lines.append(
                f"| `{group_name}: {sname}` | {svals['count']:,} | {svals['actual_positive_rate']*100:.2f}% | "
                f"{svals['mean_predicted_prob']:.4f} | {svals['accuracy']:.4f} | "
                f"{svals['false_positive_rate_of_slice']:.4f} | {svals['false_negative_rate_of_slice']:.4f} |"
            )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Draft Model Card (Section 39)
    card = [
        "# CartIQ Model Card — Purchase Intent Classifier (`purchase_intent_v1.0.0`)",
        "",
        "## Model Details",
        f"- **Model Type**: `{sel['name']}` (LightGBM binary classifier with median/missing-indicator & one-hot preprocessing)",
        f"- **Version**: `{sel['model_version']}`",
        f"- **Artifact**: `{sel['artifact_path']}`",
        "",
        "## Intended Use",
        "- Predict the probability `P(Y = 1 | H(t), X)` that the first cart-added product `X` in an active shopping session will be purchased before the session ends.",
        "- Intended for research, analytical cart-propensity scoring, and portfolio demonstration. Predictive scores do **not** imply causal uplift from marketing interventions.",
        "",
        "## Training & Validation Data",
        "- **Source**: Coveo SIGIR eCommerce Challenge 2021 (non-commercial research/educational license).",
        f"- **Training Set**: `train` split (`{summary['train_rows']:,}` pre-purchase checkpoint snapshots across `T0, T2, T4, T6, T8, T10`).",
        f"- **Validation Set**: `val` split (`{summary['val_rows']:,}` snapshots, session-disjoint from `train`). Final `test` holdout remains untouched until Phase 8.",
        "",
        "## Validation Performance Summary",
        f"- **ROC-AUC**: `{svm['roc_auc']:.4f}`",
        f"- **PR-AUC**: `{svm['pr_auc']:.4f}`",
        f"- **Log Loss**: `{svm['log_loss']:.4f}` | **Brier Score**: `{svm['brier_score']:.4f}` | **ECE (10-bin)**: `{sel['calibration']['ece']:.4f}`",
        f"- **Coveo Weighted Micro-F1**: `{coveo_best['coveo_weighted_micro_f1']:.4f}` (at threshold `{coveo_best['threshold']:.2f}`)",
        f"- **Operational F1**: `{f1_best['f1']:.4f}` (Precision `{f1_best['precision']:.4f}`, Recall `{f1_best['recall']:.4f}` at threshold `{f1_best['threshold']:.2f}`)",
        "",
        "## Limitations & Ethical / Governance Considerations",
        "- **Session-only scope**: No cross-session user identifiers exist; predictions reflect intra-session behavior only.",
        "- **Anonymized inputs**: Product IDs/categories are SHA-256 hashes, prices are 10-quantile buckets, and timestamps are week-shifted.",
        "- **Missing metadata**: Roughly half of catalog SKUs lack metadata vectors/price buckets; missingness is explicitly encoded rather than imputed silently.",
        "- **No automated pricing/discounting**: High/low propensity predictions should not trigger automated discounting without controlled A/B experimentation.",
    ]
    model_card_path.write_text("\n".join(card) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="CartIQ Phase 5 Advanced Purchase Intent Training")
    project_root = Path(__file__).resolve().parents[3]
    parser.add_argument(
        "--gold-parquet",
        type=Path,
        default=project_root / "data" / "gold" / "full" / "fact_cart_prediction.parquet",
    )
    parser.add_argument("--model-dir", type=Path, default=project_root / "models" / "purchase_intent")
    parser.add_argument("--report-dir", type=Path, default=project_root / "reports")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shap-sample-size", type=int, default=8000)
    args = parser.parse_args()

    train_and_select_advanced_model(
        gold_parquet=args.gold_parquet,
        model_dir=args.model_dir,
        report_dir=args.report_dir,
        random_state=args.seed,
        shap_sample_size=args.shap_sample_size,
    )


if __name__ == "__main__":
    main()
