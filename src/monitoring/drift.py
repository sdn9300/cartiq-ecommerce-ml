"""Feature, prediction, and missingness drift utilities for CartIQ."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


EPSILON = 1e-6


def classify_psi(psi_value: float) -> str:
    """Standard PSI severity thresholds."""
    if psi_value < 0.10:
        return "stable"
    if psi_value < 0.25:
        return "moderate_shift"
    return "significant_drift"


def compute_psi(
    reference_values: Sequence[float] | np.ndarray | pd.Series,
    current_values: Sequence[float] | np.ndarray | pd.Series,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Population Stability Index (PSI) and summary shift metrics for a numeric feature."""
    ref_arr = np.asarray(reference_values, dtype=float)
    cur_arr = np.asarray(current_values, dtype=float)

    ref_missing_rate = float(np.isnan(ref_arr).mean()) if ref_arr.size else 0.0
    cur_missing_rate = float(np.isnan(cur_arr).mean()) if cur_arr.size else 0.0

    ref_valid = ref_arr[~np.isnan(ref_arr)]
    cur_valid = cur_arr[~np.isnan(cur_arr)]

    if ref_valid.size == 0 or cur_valid.size == 0:
        return {
            "psi": 0.0,
            "status": "insufficient_data",
            "ref_mean": None if ref_valid.size == 0 else float(ref_valid.mean()),
            "cur_mean": None if cur_valid.size == 0 else float(cur_valid.mean()),
            "ref_std": None,
            "cur_std": None,
            "mean_shift_z": 0.0,
            "ref_missing_rate": round(ref_missing_rate, 4),
            "cur_missing_rate": round(cur_missing_rate, 4),
            "missing_rate_delta": round(cur_missing_rate - ref_missing_rate, 4),
            "n_ref": int(ref_arr.size),
            "n_cur": int(cur_arr.size),
        }

    ref_mean = float(ref_valid.mean())
    cur_mean = float(cur_valid.mean())
    ref_std = float(ref_valid.std())
    cur_std = float(cur_valid.std())
    mean_shift_z = float((cur_mean - ref_mean) / max(ref_std, EPSILON))

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref_valid, quantiles)
    edges = np.unique(edges)

    if edges.size < 2:
        # Constant reference feature: check proportion different from constant value
        ref_const = ref_valid[0]
        same_cur = float(np.mean(np.isclose(cur_valid, ref_const)))
        diff_cur = max(1.0 - same_cur, EPSILON)
        same_cur = max(same_cur, EPSILON)
        psi = float((1.0 - EPSILON - same_cur) * np.log((1.0 - EPSILON) / same_cur))
        if np.isclose(same_cur, 1.0, atol=1e-4):
            psi = 0.0
        else:
            psi = abs(psi) + abs((EPSILON - diff_cur) * np.log(EPSILON / diff_cur)) * 0.1
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref_valid, bins=edges)
        cur_counts, _ = np.histogram(cur_valid, bins=edges)

        ref_pct = np.clip(ref_counts / ref_valid.size, EPSILON, None)
        cur_pct = np.clip(cur_counts / cur_valid.size, EPSILON, None)
        ref_pct = ref_pct / ref_pct.sum()
        cur_pct = cur_pct / cur_pct.sum()
        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

    return {
        "psi": round(psi, 6),
        "status": classify_psi(psi),
        "ref_mean": round(ref_mean, 4),
        "cur_mean": round(cur_mean, 4),
        "ref_std": round(ref_std, 4),
        "cur_std": round(cur_std, 4),
        "mean_shift_z": round(mean_shift_z, 4),
        "ref_missing_rate": round(ref_missing_rate, 4),
        "cur_missing_rate": round(cur_missing_rate, 4),
        "missing_rate_delta": round(cur_missing_rate - ref_missing_rate, 4),
        "n_ref": int(ref_arr.size),
        "n_cur": int(cur_arr.size),
    }


def compute_feature_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_columns: Sequence[str] | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compare feature distributions between a reference split and a current batch."""
    if numeric_columns is None:
        numeric_columns = [
            col
            for col in reference_df.columns
            if col in current_df.columns and pd.api.types.is_numeric_dtype(reference_df[col])
        ]

    rows: list[dict[str, Any]] = []
    for col in numeric_columns:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        res = compute_psi(
            pd.to_numeric(reference_df[col], errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(current_df[col], errors="coerce").to_numpy(dtype=float),
            n_bins=n_bins,
        )
        rows.append({"feature": col, **res})

    rows.sort(key=lambda r: r["psi"], reverse=True)
    max_psi = max((r["psi"] for r in rows), default=0.0)
    significant = [r["feature"] for r in rows if r["status"] == "significant_drift"]
    moderate = [r["feature"] for r in rows if r["status"] == "moderate_shift"]

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_features_checked": len(rows),
        "overall_status": classify_psi(max_psi),
        "max_psi": round(max_psi, 6),
        "significant_drift_count": len(significant),
        "moderate_shift_count": len(moderate),
        "drifted_features": significant,
        "moderate_features": moderate,
        "features": rows,
    }


def load_reference_quantiles(
    gold_parquet: Path,
    split_name: str = "val",
    columns: Sequence[str] | None = None,
    max_rows: int = 25000,
) -> pd.DataFrame:
    """Load bounded numeric sample from Gold Parquet via DuckDB for fast drift baselines."""
    import duckdb
    from src.models.purchase_intent.features import NUMERIC_FEATURES

    cols = list(columns or NUMERIC_FEATURES)
    col_sql = ", ".join(f'"{c}"' for c in cols)
    con = duckdb.connect(database=":memory:")
    df = con.execute(
        f"""
        SELECT {col_sql}
        FROM read_parquet('{gold_parquet.as_posix()}')
        WHERE split_assignment = '{split_name}'
        LIMIT {int(max_rows)}
        """
    ).df()
    con.close()
    return df


def read_inference_log_records(log_path: Path, max_recent: int = 2000) -> list[dict[str, Any]]:
    """Read recent inference JSONL events safely."""
    if not log_path.exists():
        return []
    lines = log_path.read_text(encoding="utf-8").splitlines()[-max_recent:]
    return [json.loads(line) for line in lines if line.strip()]
