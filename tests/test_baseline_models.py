"""Unit tests for Phase 4 baseline preprocessing, training, and evaluation metrics."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.evaluation.classification_metrics import (
    evaluate_probabilistic_classifier,
    precision_at_top_fraction,
)
from src.models.purchase_intent.features import (
    ALL_FEATURE_COLUMNS,
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
)
from src.models.purchase_intent.train_baselines import train_and_benchmark_baselines


def test_classification_metrics_and_capacity_precision() -> None:
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.2, 0.1, 0.1, 0.05, 0.05])
    checkpoints = np.array([0, 2, 0, 2, 4, 6, 8, 10, 0, 2])

    res = evaluate_probabilistic_classifier(y_true, y_prob, checkpoints)
    assert res["roc_auc"] == pytest.approx(1.0)
    assert res["pr_auc"] == pytest.approx(1.0)
    assert precision_at_top_fraction(y_true, y_prob, 0.20) == pytest.approx(1.0)
    assert res["at_0_50"]["confusion_matrix"] == {"tn": 7, "fp": 1, "fn": 0, "tp": 2}


def test_train_and_benchmark_baselines_synthetic_gold(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_train, n_val = 240, 80
    total = n_train + n_val

    rows: dict[str, list] = {
        "session_id_hash": [f"s_{i}" for i in range(total)],
        "target_product_sku": [f"sku_{i % 5}" for i in range(total)],
        "first_add_timestamp_ms": [1_550_000_000_000 + i * 1000 for i in range(total)],
        "checkpoint": [int([0, 2, 4, 6, 8, 10][i % 6]) for i in range(total)],
        "split_assignment": ["train"] * n_train + ["val"] * n_val,
    }

    signal = rng.normal(0.0, 1.0, size=total)
    y = (signal > 0.7).astype(int)
    rows["sku_purchase_target"] = y.tolist()
    rows["session_purchase_target"] = y.tolist()
    rows["has_timestamp_tie"] = [False] * total

    for col in NUMERIC_FEATURES:
        if col == "events_after_first_add":
            rows[col] = rows["checkpoint"]
        elif col == "target_product_views":
            rows[col] = (np.maximum(1, (signal * 2 + 3).astype(int))).tolist()
        elif col == "max_search_target_cosine_sim":
            # Include intentional nulls to verify median imputer + missingness indicator
            rows[col] = [None if i % 3 == 0 else float(rng.uniform(-1, 1)) for i in range(total)]
        else:
            rows[col] = [float(rng.integers(0, 10)) for _ in range(total)]

    for col in BOOLEAN_FEATURES:
        rows[col] = [bool(i % 2 == 0) for i in range(total)]

    for col in CATEGORICAL_FEATURES:
        # Include unseen category in val split
        rows[col] = [
            f"cat_{i % 3}" if i < n_train else "unseen_cat"
            for i in range(total)
        ]

    gold_pq = tmp_path / "fact_cart_prediction.parquet"
    pq.write_table(pa.Table.from_pydict(rows), gold_pq)

    model_dir = tmp_path / "models"
    report_dir = tmp_path / "reports"
    summary = train_and_benchmark_baselines(
        gold_parquet=gold_pq,
        model_dir=model_dir,
        report_dir=report_dir,
        random_state=42,
        save_artifacts=True,
    )

    assert summary["train_rows"] == n_train
    assert summary["val_rows"] == n_val
    assert summary["test_split_touched"] is False
    assert summary["feature_count_raw"] == len(ALL_FEATURE_COLUMNS)
    assert len(summary["models"]) == 5
    assert (report_dir / "phase4_baseline_report.md").exists()

    # Verify saved artifact reloads and predicts cleanly on unseen category
    rf_pipe = joblib.load(model_dir / "random_forest.joblib")
    assert rf_pipe.predict_proba(
        pa.Table.from_pydict({c: rows[c][n_train:] for c in ALL_FEATURE_COLUMNS}).to_pandas()
    ).shape == (n_val, 2)
