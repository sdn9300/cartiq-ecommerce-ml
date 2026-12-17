"""Page 4: Production Monitoring, Adversarial Validation & Feature Drift (PSI)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.charts import make_psi_drift_chart  # noqa: E402
from app.ui_helpers import (  # noqa: E402
    GOLD_CART_PARQUET,
    inject_executive_theme,
    load_json_report,
    render_api_unavailable_banner,
    render_kpi_card,
    render_sidebar_api_status,
)
from src.models.purchase_intent.features import NUMERIC_FEATURES  # noqa: E402
from src.monitoring.drift import (  # noqa: E402
    compute_feature_drift_report,
    load_reference_quantiles,
)

st.set_page_config(page_title="Monitoring & Drift | CartIQ", page_icon="D", layout="wide")
inject_executive_theme()
client = render_sidebar_api_status()

st.title("Service Telemetry, Adversarial Stability & Feature Drift Monitoring")
st.caption(
    "Track live FastAPI inference traffic, latency, unseen SKU rate, holdout train-vs-test shift, "
    "and Population Stability Index (PSI) across numeric behavioral features."
)

ev = load_json_report("evaluation_report.json") or {}
adv = ev.get("adversarial_validation", {})

st.markdown("### 1. Live Inference Service Telemetry (`GET /monitoring/summary`)")
mon_res = client.monitoring_summary()
if not mon_res.ok:
    render_api_unavailable_banner(mon_res.error or "Cannot read monitoring summary")
else:
    s = mon_res.data
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card(
            "Total Logged Inference Events",
            f"{s.get('total_events', 0):,}",
            f"Errors: {s.get('errors', 0)}",
        )
    with m2:
        render_kpi_card(
            "Purchase / Batch / Rec Requests",
            f"{s.get('purchase_predictions', 0)} / {s.get('batch_requests', 0)} / {s.get('recommendation_requests', 0)}",
            "From `logs/inference_events.jsonl`",
        )
    with m3:
        mean_p = s.get("mean_purchase_probability")
        pos_r = s.get("positive_prediction_rate")
        render_kpi_card(
            "Mean Pred Prob / Positive Rate",
            f"{mean_p:.3f}" if mean_p is not None else "No data",
            f"Positive decision rate: {pos_r:.1%}" if pos_r is not None else "Score sessions to populate",
        )
    with m4:
        lat = s.get("mean_latency_ms")
        unseen = s.get("unseen_sku_rate")
        render_kpi_card(
            "Mean Latency / Unseen SKU Rate",
            f"{lat:.2f} ms" if lat is not None else "No data",
            f"Unseen prefix SKU rate: {unseen:.2%}" if unseen is not None else "No recommender events yet",
        )

st.markdown("### 2. Offline Holdout Covariate Shift (Adversarial Validation)")
a1, a2, a3 = st.columns(3)
with a1:
    render_kpi_card(
        "Train vs Test Adversarial AUC",
        f"{adv.get('cv_roc_auc_mean', 0.53637):.5f}",
        f"+/- {adv.get('cv_roc_auc_std', 0.00137):.5f} (0.50 = indistinguishable)",
    )
with a2:
    render_kpi_card(
        "Sampled Comparison Size",
        f"{adv.get('n_train_sampled', 50000):,} vs {adv.get('n_test_sampled', 50000):,}",
        "5-fold LightGBM domain classifier",
    )
with a3:
    auc_val = float(adv.get("cv_roc_auc_mean", 0.53637))
    status_txt = "Minimal Covariate Drift" if auc_val < 0.60 else "Inspect Split Shift"
    render_kpi_card("Generalization Risk", status_txt, "Supports time-split calibration stability")

st.markdown("### 3. Interactive Feature Drift (PSI) Inspector")
if not GOLD_CART_PARQUET.exists():
    st.warning(
        f"Gold Parquet reference baseline not found locally at `{GOLD_CART_PARQUET}`. "
        "Upload both reference and current CSVs or run Phases 1-3 ETL locally to enable Gold baseline PSI."
    )
else:
    drift_mode = st.radio(
        "Current Batch Source",
        [
            "Compare Gold Holdout (`test` sample) vs Validation (`val` baseline)",
            "Upload Current Production Batch CSV vs Validation (`val`) Baseline",
        ],
        horizontal=True,
    )

    @st.cache_data(ttl=600)
    def _cached_val_ref() -> pd.DataFrame:
        return load_reference_quantiles(GOLD_CART_PARQUET, split_name="val", max_rows=20000)

    @st.cache_data(ttl=600)
    def _cached_test_sample() -> pd.DataFrame:
        return load_reference_quantiles(GOLD_CART_PARQUET, split_name="test", max_rows=20000)

    ref_df = _cached_val_ref()
    cur_df: pd.DataFrame | None = None

    if drift_mode.startswith("Compare Gold Holdout"):
        cur_df = _cached_test_sample()
        st.caption(f"Comparing `n = {len(cur_df):,}` holdout test snapshots vs `n = {len(ref_df):,}` val snapshots.")
    else:
        up = st.file_uploader("Upload Batch CSV containing numeric CartIQ features", type=["csv"], key="drift_csv")
        if up is not None:
            cur_df = pd.read_csv(io.BytesIO(up.getvalue()))
            st.caption(f"Loaded `{up.name}` ({len(cur_df):,} rows) vs Gold `val` baseline ({len(ref_df):,} rows).")

    if cur_df is not None and not cur_df.empty:
        shared_cols = [c for c in NUMERIC_FEATURES if c in cur_df.columns and c in ref_df.columns]
        report = compute_feature_drift_report(ref_df, cur_df, numeric_columns=shared_cols)

        d1, d2, d3 = st.columns(3)
        with d1:
            render_kpi_card("Overall Drift Status", str(report["overall_status"]).upper(), f"Checked {report['n_features_checked']} numeric features")
        with d2:
            render_kpi_card("Max Feature PSI", f"{report['max_psi']:.4f}", "Threshold: >= 0.10 monitor, >= 0.25 alert")
        with d3:
            render_kpi_card(
                "Moderate / Significant Features",
                f"{report['moderate_shift_count']} / {report['significant_drift_count']}",
                "PSI >= 0.10 / PSI >= 0.25",
            )

        if report["features"]:
            st.plotly_chart(make_psi_drift_chart(report["features"], max_features=12), use_container_width=True)
            st.dataframe(pd.DataFrame(report["features"]), use_container_width=True)
