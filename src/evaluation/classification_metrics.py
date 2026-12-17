"""Classification, threshold, business-capacity, and Coveo benchmark metrics."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.evaluation.coveo_metrics import (
    checkpoint_accuracy_breakdown,
    weighted_micro_f1,
)

DEFAULT_THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70)


def evaluate_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    checkpoints: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute binary metrics, confusion matrix, and Coveo weighted_micro_f1 at a threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    cp_list = checkpoints.tolist()
    y_list = y_true.tolist()
    pred_list = y_pred.tolist()

    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "coveo_weighted_micro_f1": round(float(weighted_micro_f1(pred_list, y_list, cp_list)), 6),
        "checkpoint_accuracy": {
            str(k): round(v, 6)
            for k, v in checkpoint_accuracy_breakdown(pred_list, y_list, cp_list).items()
        },
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def precision_at_top_fraction(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fraction: float,
) -> float:
    """Precision among the top ``fraction`` highest-scored examples."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    k = max(1, int(round(len(y_true) * fraction)))
    top_idx = np.argsort(y_prob, kind="mergesort")[-k:]
    return round(float(np.mean(y_true[top_idx])), 6)


def evaluate_probabilistic_classifier(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    checkpoints: Sequence[int] | np.ndarray,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Compute full Section 23 evaluation suite for a binary purchase-intent model."""
    y_arr = np.asarray(y_true, dtype=np.int8)
    p_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    c_arr = np.asarray(checkpoints, dtype=np.int16)

    has_both_classes = len(np.unique(y_arr)) > 1
    roc_auc = float(roc_auc_score(y_arr, p_arr)) if has_both_classes else 0.5
    pr_auc = float(average_precision_score(y_arr, p_arr)) if has_both_classes else float(np.mean(y_arr))

    threshold_results = [
        evaluate_at_threshold(y_arr, p_arr, c_arr, threshold=t) for t in thresholds
    ]
    default_05 = next(
        (r for r in threshold_results if abs(r["threshold"] - 0.50) < 1e-6),
        threshold_results[0],
    )
    best_coveo = max(threshold_results, key=lambda r: r["coveo_weighted_micro_f1"])
    best_f1 = max(threshold_results, key=lambda r: r["f1"])

    return {
        "n_samples": int(len(y_arr)),
        "positive_rate": round(float(np.mean(y_arr)), 6),
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "log_loss": round(float(log_loss(y_arr, p_arr, labels=[0, 1])), 6),
        "brier_score": round(float(brier_score_loss(y_arr, p_arr)), 6),
        "capacity_precision": {
            "top_5pct": precision_at_top_fraction(y_arr, p_arr, 0.05),
            "top_10pct": precision_at_top_fraction(y_arr, p_arr, 0.10),
            "top_20pct": precision_at_top_fraction(y_arr, p_arr, 0.20),
        },
        "at_0_50": default_05,
        "best_by_coveo_weighted_micro_f1": best_coveo,
        "best_by_f1": best_f1,
        "threshold_sweep": threshold_results,
    }
