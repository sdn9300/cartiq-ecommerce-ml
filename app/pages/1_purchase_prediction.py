"""Page 1: Purchase Intent Prediction, Batch CSV Scoring & Local SHAP Explanations."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.charts import (  # noqa: E402
    make_probability_distribution_chart,
    make_shap_deviation_chart,
)
from app.ui_helpers import (  # noqa: E402
    inject_executive_theme,
    render_api_unavailable_banner,
    render_kpi_card,
    render_sidebar_api_status,
)
from src.models.purchase_intent.features import ALL_FEATURE_COLUMNS  # noqa: E402

st.set_page_config(page_title="Purchase Intent | CartIQ", page_icon="P", layout="wide")
inject_executive_theme()
client = render_sidebar_api_status()

st.title("Purchase Intent Prediction & Local SHAP Workbench")
st.caption(
    "Predict calibrated SKU purchase probability at after-add checkpoints (T0..T10) using the "
    "selected Platt-calibrated LightGBM model (`purchase_intent_v1.0.0`)."
)

PRESET_SESSIONS: dict[str, dict[str, Any]] = {
    "High-Intent Engaged Buyer (Mid-Price, Repeated Views)": {
        "event_count": 28,
        "non_paired_event_count": 19,
        "unique_products_viewed": 4,
        "product_detail_count": 12,
        "pageview_count": 11,
        "search_count": 2,
        "cart_item_count": 1,
        "unique_products_added": 1,
        "remove_count": 0,
        "elapsed_session_time_ms": 420000,
        "events_after_first_add": 6,
        "target_product_views": 4,
        "target_product_additions": 2,
        "target_product_remove_count": 0,
        "target_product_interest_ratio": 0.45,
        "target_product_price_bucket": 4,
        "search_returned_total": 18,
        "search_clicked_total": 3,
        "search_ctr": 0.167,
        "target_appeared_in_search_results": 1,
        "target_clicked_from_search": 1,
        "max_search_target_cosine_sim": 0.62,
        "mean_search_target_cosine_sim": 0.48,
        "time_to_first_add_ms": 140000,
        "time_since_first_add_ms": 280000,
        "time_since_last_product_ms": 4500,
        "time_since_prev_target_interaction_ms": 5000,
        "time_between_cart_events_ms": 30000,
        "target_views_per_session_event": 0.143,
        "has_search_before_first_add": 1,
        "repeated_target_detail_flag": 1,
        "distinct_categories_explored": 2,
        "target_removed_after_add_flag": 0,
        "target_product_has_metadata": 1,
        "target_product_has_desc_vec": 1,
        "target_product_has_img_vec": 1,
        "target_product_category_l1": "missing",
    },
    "Low-Intent Window Shopper (High Price, Cart Removal)": {
        "event_count": 35,
        "non_paired_event_count": 29,
        "unique_products_viewed": 14,
        "product_detail_count": 18,
        "pageview_count": 14,
        "search_count": 0,
        "cart_item_count": 1,
        "unique_products_added": 2,
        "remove_count": 1,
        "elapsed_session_time_ms": 780000,
        "events_after_first_add": 10,
        "target_product_views": 1,
        "target_product_additions": 1,
        "target_product_remove_count": 1,
        "target_product_interest_ratio": 0.06,
        "target_product_price_bucket": 9,
        "search_returned_total": 0,
        "search_clicked_total": 0,
        "search_ctr": 0.0,
        "target_appeared_in_search_results": 0,
        "target_clicked_from_search": 0,
        "max_search_target_cosine_sim": None,
        "mean_search_target_cosine_sim": None,
        "time_to_first_add_ms": 50000,
        "time_since_first_add_ms": 730000,
        "time_since_last_product_ms": 180000,
        "time_since_prev_target_interaction_ms": 540000,
        "time_between_cart_events_ms": 95000,
        "target_views_per_session_event": 0.029,
        "has_search_before_first_add": 0,
        "repeated_target_detail_flag": 0,
        "distinct_categories_explored": 6,
        "target_removed_after_add_flag": 1,
        "target_product_has_metadata": 1,
        "target_product_has_desc_vec": 1,
        "target_product_has_img_vec": 1,
        "target_product_category_l1": "missing",
    },
    "Early T0 Checkpoint (First Add Only)": {
        "event_count": 6,
        "non_paired_event_count": 4,
        "unique_products_viewed": 2,
        "product_detail_count": 3,
        "pageview_count": 2,
        "search_count": 1,
        "cart_item_count": 1,
        "unique_products_added": 1,
        "remove_count": 0,
        "elapsed_session_time_ms": 65000,
        "events_after_first_add": 0,
        "target_product_views": 2,
        "target_product_additions": 1,
        "target_product_remove_count": 0,
        "target_product_interest_ratio": 0.67,
        "target_product_price_bucket": 3,
        "search_returned_total": 10,
        "search_clicked_total": 1,
        "search_ctr": 0.1,
        "target_appeared_in_search_results": 1,
        "target_clicked_from_search": 1,
        "max_search_target_cosine_sim": 0.71,
        "mean_search_target_cosine_sim": 0.71,
        "time_to_first_add_ms": 65000,
        "time_since_first_add_ms": 0,
        "time_since_last_product_ms": 2000,
        "time_since_prev_target_interaction_ms": 2000,
        "time_between_cart_events_ms": 0,
        "target_views_per_session_event": 0.333,
        "has_search_before_first_add": 1,
        "repeated_target_detail_flag": 1,
        "distinct_categories_explored": 1,
        "target_removed_after_add_flag": 0,
        "target_product_has_metadata": 1,
        "target_product_has_desc_vec": 1,
        "target_product_has_img_vec": 0,
        "target_product_category_l1": "missing",
    },
}

tab_single, tab_batch = st.tabs(["Single Session Prediction + SHAP", "Batch CSV Upload"])

with tab_single:
    col_cfg1, col_cfg2, col_cfg3 = st.columns([2, 1, 1])
    with col_cfg1:
        preset_name = st.selectbox("Session Behavioral Profile", list(PRESET_SESSIONS.keys()))
    with col_cfg2:
        threshold_mode = st.selectbox(
            "Threshold Policy",
            ["operational", "benchmark"],
            format_func=lambda m: "Operational F1 (0.25)" if m == "operational" else "Coveo Benchmark (0.50)",
        )
    with col_cfg3:
        use_custom_thresh = st.checkbox("Override Cutoff", value=False)
        custom_thresh = (
            st.slider("Custom Threshold", 0.05, 0.95, 0.25, 0.01) if use_custom_thresh else None
        )

    base = dict(PRESET_SESSIONS[preset_name])

    st.markdown("#### Adjust Key Session & Product Signals")
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    checkpoint = r1c1.selectbox(
        "Checkpoint (`events_after_first_add`)",
        [0, 2, 4, 6, 8, 10],
        index=[0, 2, 4, 6, 8, 10].index(int(base["events_after_first_add"])),
    )
    base["events_after_first_add"] = checkpoint
    base["target_product_price_bucket"] = r1c2.slider(
        "Price Bucket (1=Low, 10=High)",
        1,
        10,
        int(base["target_product_price_bucket"]),
    )
    base["unique_products_viewed"] = r1c3.number_input(
        "Unique Products Viewed",
        min_value=1,
        max_value=200,
        value=int(base["unique_products_viewed"]),
    )
    base["target_product_additions"] = r1c4.number_input(
        "Target Additions Count",
        min_value=1,
        max_value=50,
        value=int(base["target_product_additions"]),
    )

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    base["target_product_remove_count"] = r2c1.number_input(
        "Target Removals",
        min_value=0,
        max_value=20,
        value=int(base["target_product_remove_count"]),
    )
    base["target_removed_after_add_flag"] = int(base["target_product_remove_count"] > 0)
    base["target_product_interest_ratio"] = r2c2.slider(
        "Target Interest Ratio",
        0.0,
        1.0,
        float(base["target_product_interest_ratio"]),
        0.01,
    )
    base["time_since_last_product_ms"] = r2c3.number_input(
        "Time Since Last Product (ms)",
        min_value=0,
        max_value=3_600_000,
        value=int(base["time_since_last_product_ms"]),
        step=1000,
    )
    base["search_count"] = r2c4.number_input(
        "Search Queries in Prefix",
        min_value=0,
        max_value=100,
        value=int(base["search_count"]),
    )

    if st.button("Score Purchase Intent & Explain", type="primary", use_container_width=True):
        payload: dict[str, Any] = {
            "features": base,
            "checkpoint": int(checkpoint),
            "threshold_mode": threshold_mode,
            "include_explanation": True,
        }
        if custom_thresh is not None:
            payload["threshold"] = float(custom_thresh)

        res = client.predict_purchase(payload)
        if not res.ok:
            render_api_unavailable_banner(res.error or "Unknown API error")
        else:
            out = res.data
            prob = float(out["predicted_probability"])
            pred = int(out["binary_prediction"])
            thresh_used = float(out["threshold_used"])

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card(
                    "Predicted Purchase Prob",
                    f"{prob:.1%}",
                    f"Model `{out.get('model_version')}`",
                )
            with k2:
                decision_text = "LIKELY TO BUY (1)" if pred == 1 else "NON-PURCHASE / ABANDON (0)"
                render_kpi_card(
                    "Decision Outcome",
                    decision_text,
                    f"Cutoff applied: {thresh_used:.2f}",
                )
            with k3:
                render_kpi_card(
                    "Evaluation Checkpoint",
                    f"T{out.get('checkpoint')}",
                    f"Events after first add = {out.get('checkpoint')}",
                )
            with k4:
                expl = out.get("explanation") or {}
                base_lo = expl.get("base_log_odds")
                render_kpi_card(
                    "SHAP Base Log-Odds",
                    f"{base_lo:.3f}" if base_lo is not None else "N/A",
                    "TreeSHAP additive prior",
                )

            if expl and expl.get("top_contributions"):
                st.plotly_chart(
                    make_shap_deviation_chart(expl["top_contributions"], prob),
                    use_container_width=True,
                )
                with st.expander("Inspect Top Local SHAP Table & Full Input Features"):
                    st.dataframe(pd.DataFrame(expl["top_contributions"]), use_container_width=True)
                    st.json(out.get("behavioral_features", {}))

with tab_batch:
    st.markdown("Upload a CSV containing CartIQ feature columns (`ALL_FEATURE_COLUMNS`, e.g. exported cart snapshots) to score via `POST /predict/batch/csv`.")
    sample_df = pd.DataFrame(list(PRESET_SESSIONS.values()))[list(ALL_FEATURE_COLUMNS)]
    st.download_button(
        "Download Sample Batch CSV Template (3 Rows)",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="cartiq_sample_batch.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload Batch Features CSV", type=["csv"])
    b_col1, b_col2 = st.columns(2)
    b_mode = b_col1.selectbox(
        "Batch Threshold Policy",
        ["operational", "benchmark"],
        key="batch_thresh_mode",
    )
    b_custom = b_col2.checkbox("Override Batch Cutoff", value=False)
    b_cutoff = st.slider("Batch Cutoff", 0.05, 0.95, 0.25, 0.01, key="batch_cutoff") if b_custom else None

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        preview_df = pd.read_csv(io.BytesIO(raw_bytes))
        st.caption(f"Loaded `{uploaded.name}`: {len(preview_df):,} rows x {len(preview_df.columns)} columns.")
        st.dataframe(preview_df.head(10), use_container_width=True)

        if st.button("Run Batch Scoring via FastAPI", type="primary"):
            res = client.predict_batch_csv(
                raw_bytes,
                filename=uploaded.name,
                threshold_mode=b_mode,
                threshold=b_cutoff,
            )
            if not res.ok:
                render_api_unavailable_banner(res.error or "Batch scoring failed")
            else:
                batch_out = res.data
                preds_df = pd.DataFrame(batch_out["predictions"])
                scored_df = preview_df.copy()
                scored_df["predicted_probability"] = preds_df["predicted_probability"]
                scored_df["binary_prediction"] = preds_df["binary_prediction"]

                c1, c2, c3 = st.columns(3)
                with c1:
                    render_kpi_card("Rows Scored", f"{batch_out['count']:,}", f"Version `{batch_out['model_version']}`")
                with c2:
                    render_kpi_card(
                        "Predicted Conversion Rate",
                        f"{scored_df['binary_prediction'].mean():.1%}",
                        f"At cutoff {batch_out['threshold_used']:.2f}",
                    )
                with c3:
                    render_kpi_card(
                        "Mean Probability",
                        f"{scored_df['predicted_probability'].mean():.3f}",
                        f"Max {scored_df['predicted_probability'].max():.3f}",
                    )

                st.plotly_chart(
                    make_probability_distribution_chart(
                        scored_df["predicted_probability"].tolist(),
                        float(batch_out["threshold_used"]),
                    ),
                    use_container_width=True,
                )
                st.dataframe(scored_df, use_container_width=True)
                st.download_button(
                    "Download Scored Predictions CSV",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"scored_{uploaded.name}",
                    mime="text/csv",
                )
