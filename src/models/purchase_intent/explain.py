"""SHAP explainability utilities for tree-based purchase-intent models."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap
from sklearn.pipeline import Pipeline

from src.models.purchase_intent.features import get_transformed_feature_names


def _extract_tree_estimator_and_matrix(pipeline: Pipeline, X_df) -> tuple[Any, np.ndarray, list[str]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    # Unwrap CalibratedClassifierCV if wrapped, taking first base estimator for TreeSHAP
    if hasattr(estimator, "calibrated_classifiers_") and estimator.calibrated_classifiers_:
        base_est = estimator.calibrated_classifiers_[0].estimator
    else:
        base_est = estimator
    X_trans = preprocessor.transform(X_df)
    feat_names = get_transformed_feature_names(preprocessor)
    return base_est, np.asarray(X_trans, dtype=np.float32), feat_names


def _positive_class_shap(shap_values: Any) -> np.ndarray:
    if isinstance(shap_values, list):
        return np.asarray(shap_values[-1], dtype=np.float64)
    arr = np.asarray(shap_values, dtype=np.float64)
    if arr.ndim == 3:
        return arr[:, :, -1]
    return arr


def explain_local_instance(
    pipeline: Pipeline,
    X_row_df,
    top_k: int = 8,
) -> dict[str, Any]:
    """Compute local TreeSHAP contributions for a single-row DataFrame."""
    base_est, X_trans, feat_names = _extract_tree_estimator_and_matrix(pipeline, X_row_df)
    explainer = shap.TreeExplainer(base_est)
    sv = _positive_class_shap(explainer.shap_values(X_trans))[0]
    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = float(np.asarray(base_val).ravel()[-1])
    else:
        base_val = float(base_val)

    prob = float(pipeline.predict_proba(X_row_df)[0, 1])
    order = np.argsort(np.abs(sv))[::-1][:top_k]
    contributions = [
        {
            "feature": feat_names[i],
            "transformed_value": round(float(X_trans[0, i]), 6),
            "shap_value": round(float(sv[i]), 6),
            "direction": "increases_purchase_intent" if sv[i] >= 0 else "increases_abandonment_risk",
        }
        for i in order
    ]
    return {
        "predicted_probability": round(prob, 6),
        "base_log_odds": round(base_val, 6),
        "top_contributions": contributions,
    }


def compute_shap_summary(
    pipeline: Pipeline,
    X_val_df,
    y_val: np.ndarray,
    checkpoints: np.ndarray,
    sample_size: int = 8000,
    random_state: int = 42,
    top_n: int = 15,
) -> dict[str, Any]:
    """Compute global, checkpoint-sliced (T0 vs T10), and local SHAP summaries."""
    rng = np.random.default_rng(random_state)
    n_total = len(X_val_df)
    take = min(sample_size, n_total)
    idx = rng.choice(n_total, size=take, replace=False) if n_total > take else np.arange(n_total)

    X_sample = X_val_df.iloc[idx]
    y_sample = np.asarray(y_val)[idx]
    cp_sample = np.asarray(checkpoints)[idx]

    base_est, X_trans, feat_names = _extract_tree_estimator_and_matrix(pipeline, X_sample)
    explainer = shap.TreeExplainer(base_est)
    sv = _positive_class_shap(explainer.shap_values(X_trans))

    mean_abs = np.mean(np.abs(sv), axis=0)
    pos_mask = y_sample == 1
    neg_mask = y_sample == 0
    mean_pos = np.mean(sv[pos_mask], axis=0) if np.any(pos_mask) else np.zeros(len(feat_names))
    mean_neg = np.mean(sv[neg_mask], axis=0) if np.any(neg_mask) else np.zeros(len(feat_names))

    top_order = np.argsort(mean_abs)[::-1][:top_n]
    global_top = [
        {
            "feature": feat_names[i],
            "mean_abs_shap": round(float(mean_abs[i]), 6),
            "mean_shap_positive_outcome": round(float(mean_pos[i]), 6),
            "mean_shap_negative_outcome": round(float(mean_neg[i]), 6),
        }
        for i in top_order
    ]

    checkpoint_top: dict[str, list[dict[str, Any]]] = {}
    for cp in (0, 10):
        mask = cp_sample == cp
        if not np.any(mask):
            continue
        cp_abs = np.mean(np.abs(sv[mask]), axis=0)
        cp_order = np.argsort(cp_abs)[::-1][:8]
        checkpoint_top[f"T{cp}"] = [
            {"feature": feat_names[i], "mean_abs_shap": round(float(cp_abs[i]), 6)}
            for i in cp_order
        ]

    # Representative local explanations: highest and lowest propensity examples in sample
    probs = pipeline.predict_proba(X_sample)[:, 1]
    high_pos = int(np.argmax(probs))
    low_pos = int(np.argmin(probs))

    local_examples = {
        "high_propensity_example": {
            "actual_label": int(y_sample[high_pos]),
            "checkpoint": int(cp_sample[high_pos]),
            **explain_local_instance(pipeline, X_sample.iloc[[high_pos]], top_k=8),
        },
        "low_propensity_example": {
            "actual_label": int(y_sample[low_pos]),
            "checkpoint": int(cp_sample[low_pos]),
            **explain_local_instance(pipeline, X_sample.iloc[[low_pos]], top_k=8),
        },
    }

    return {
        "shap_sample_size": int(take),
        "global_top_features": global_top,
        "checkpoint_comparison": checkpoint_top,
        "local_examples": local_examples,
    }
