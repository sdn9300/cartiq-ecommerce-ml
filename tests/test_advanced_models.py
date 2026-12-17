"""Unit tests for Phase 5 LightGBM training, calibration, SHAP explainability, and error analysis."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.models.purchase_intent.explain import explain_local_instance
from src.models.purchase_intent.features import (
    ALL_FEATURE_COLUMNS,
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
)
from src.models.purchase_intent.train_advanced import (
    compute_calibration_diagnostics,
    train_and_select_advanced_model,
)


def test_calibration_diagnostics_ece_bounds() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.9])
    diag = compute_calibration_diagnostics(y_true, y_prob, n_bins=10)
    assert 0.0 <= diag["ece"] <= 0.15
    assert diag["n_bins_non_empty"] == 2


def test_train_and_select_advanced_model_synthetic(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_train, n_val = 240, 90
    total = n_train + n_val

    rows: dict[str, list] = {
        "session_id_hash": [f"sess_{i // 2}" for i in range(total)],
        "target_product_sku": [f"sku_{i % 6}" for i in range(total)],
        "first_add_timestamp_ms": [1_550_000_000_000 + i * 1000 for i in range(total)],
        "checkpoint": [int([0, 2, 4, 6, 8, 10][i % 6]) for i in range(total)],
        "split_assignment": ["train"] * n_train + ["val"] * n_val,
        "has_timestamp_tie": [False] * total,
    }

    signal = rng.normal(0.0, 1.0, size=total)
    y = (signal > 0.6).astype(int)
    rows["sku_purchase_target"] = y.tolist()
    rows["session_purchase_target"] = y.tolist()

    for col in NUMERIC_FEATURES:
        if col == "events_after_first_add":
            rows[col] = rows["checkpoint"]
        elif col == "target_product_views":
            rows[col] = np.maximum(1, (signal * 2 + 4).astype(int)).tolist()
        elif col == "max_search_target_cosine_sim":
            rows[col] = [None if i % 2 == 0 else float(rng.uniform(-1, 1)) for i in range(total)]
        else:
            rows[col] = [float(rng.integers(0, 10)) for _ in range(total)]

    for col in BOOLEAN_FEATURES:
        rows[col] = [bool(i % 2 == 0) for i in range(total)]
    for col in CATEGORICAL_FEATURES:
        rows[col] = [f"cat_{i % 4}" for i in range(total)]

    gold_pq = tmp_path / "fact_cart_prediction.parquet"
    pq.write_table(pa.Table.from_pydict(rows), gold_pq)

    model_dir = tmp_path / "models"
    report_dir = tmp_path / "reports"
    summary = train_and_select_advanced_model(
        gold_parquet=gold_pq,
        model_dir=model_dir,
        report_dir=report_dir,
        random_state=42,
        shap_sample_size=40,
        cv_splits=2,
        save_artifacts=True,
    )

    assert summary["test_split_touched"] is False
    assert len(summary["candidates"]) == 4
    assert len(summary["calibration_comparison"]) == 3
    assert summary["shap_analysis"]["shap_sample_size"] == 40
    assert len(summary["shap_analysis"]["global_top_features"]) > 0
    assert (model_dir / "selected_model.joblib").exists()
    assert (model_dir / "selected_model_metadata.json").exists()
    assert (report_dir / "phase5_advanced_model_report.md").exists()
    assert (report_dir / "model_card.md").exists()

    # Reload selected pipeline and test single-row SHAP explanation
    loaded = joblib.load(model_dir / "selected_model.joblib")
    sample_df = pa.Table.from_pydict(
        {c: rows[c][n_train : n_train + 1] for c in ALL_FEATURE_COLUMNS}
    ).to_pandas()
    local_exp = explain_local_instance(loaded, sample_df, top_k=5)
    assert 0.0 <= local_exp["predicted_probability"] <= 1.0
    assert len(local_exp["top_contributions"]) == 5
