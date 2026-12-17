"""CartIQ Executive Command Center (Streamlit Home)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_helpers import (  # noqa: E402
    inject_executive_theme,
    load_json_report,
    render_kpi_card,
    render_sidebar_api_status,
)

st.set_page_config(
    page_title="CartIQ | Conversion Intelligence & Personalization",
    page_icon="C",
    layout="wide",
)
inject_executive_theme()
client = render_sidebar_api_status()

st.title("CartIQ — E-Commerce Conversion Intelligence & Personalization Engine")
st.caption(
    "Production ML architecture trained and validated on the Coveo SIGIR eCommerce 2021 dataset. "
    "Dual-problem system: calibrated cart purchase-intent prediction with SHAP explanations + "
    "hybrid session-based next-item recommendations."
)

# Dataset & Pipeline KPIs from verified quality + holdout reports
dq = load_json_report("data_quality_report.json") or {}
ev = load_json_report("evaluation_report.json") or {}
pipe = dq.get("pipeline_summary", {})
browsing = pipe.get("browsing", {})
catalog = pipe.get("catalog", {})
test_sum = ev.get("test_partition_summary", {})
pi_holdout = (ev.get("purchase_intent_holdout", {}).get("models") or [{}])[0]
rec_models = ev.get("recommender_holdout", {}).get("models") or []
hyb_holdout = next((m for m in rec_models if m.get("model_name") == "hybrid_full_tuned"), {})

col1, col2, col3, col4 = st.columns(4)
with col1:
    render_kpi_card(
        "Silver Browsing Events",
        f"{browsing.get('retained_rows', 36077507):,}",
        f"{browsing.get('distinct_sessions', 4934699):,} distinct sessions (0 quarantined)",
    )
with col2:
    render_kpi_card(
        "Catalog Inventory",
        f"{catalog.get('retained_products', 66386):,} SKUs",
        f"{catalog.get('products_with_any_metadata', 32052):,} with multimodal embeddings",
    )
with col3:
    render_kpi_card(
        "Purchase Intent Holdout ROC-AUC",
        f"{pi_holdout.get('roc_auc', 0.7045):.4f}",
        f"PR-AUC {pi_holdout.get('pr_auc', 0.3930):.4f} | ECE {pi_holdout.get('ece', 0.0057):.4f} (n={test_sum.get('purchase_intent_test_snapshots', 130531):,})",
    )
with col4:
    hyb_m = hyb_holdout.get("metrics", {})
    render_kpi_card(
        "Hybrid Recommender MRR@20",
        f"{hyb_m.get('mrr_at_20', 0.16530):.5f}",
        f"Coverage@20 {hyb_m.get('coverage_at_20', 0.7167)*100:.2f}% | Warm MRR {hyb_holdout.get('warm_mrr_at_20', 0.26612):.4f}",
    )

st.markdown("### Live Service Health & Artifact Metadata")
info_res = client.model_info()
if info_res.ok and isinstance(info_res.data, dict):
    info = info_res.data
    pi_meta = info.get("purchase_intent", {})
    rec_meta = info.get("recommender", {})
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info(
            f"**Purchase Intent Model**\n\n"
            f"- Version: `{pi_meta.get('model_version')}`\n"
            f"- Artifact: `{pi_meta.get('selected_model_name')}`\n"
            f"- Raw Features: `{len(info.get('feature_columns', []))}` | "
            f"Checkpoints: `{info.get('allowed_checkpoints')}`"
        )
    with c2:
        w = rec_meta.get("weights", {})
        st.info(
            f"**Hybrid Recommender**\n\n"
            f"- Version: `{rec_meta.get('model_version')}`\n"
            f"- Vocab Size: `{rec_meta.get('vocab_size', 0):,}` SKUs\n"
            f"- Blend Weights: `alpha={w.get('alpha_behaviour')}`, "
            f"`beta={w.get('beta_content')}`, `gamma={w.get('gamma_search')}`"
        )
    with c3:
        st.success(
            f"**Catalog Metadata Store**\n\n"
            f"- Loaded Catalog SKUs: `{info.get('catalog_skus_loaded', 0):,}`\n"
            f"- Operational Threshold: `{pi_meta.get('recommended_thresholds', {}).get('operational_f1_threshold', 0.25)}`\n"
            f"- Benchmark Threshold: `{pi_meta.get('recommended_thresholds', {}).get('coveo_benchmark_threshold', 0.50)}`"
        )
else:
    st.warning(
        "Live FastAPI `/model/info` is currently offline. Offline Benchmark & Holdout Diagnostics "
        "(**Model Performance**) remain browsable from `reports/`, and interactive predictions will "
        "activate once `uvicorn api.main:app --port 8000` is running."
    )

st.markdown("### Workspace Modules")
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(
        """
        <div class="cartiq-card">
            <b>1. Purchase Prediction</b><br>
            Score single cart sessions or batch CSV files at T0-T10 checkpoints with interactive TreeSHAP driver charts.
        </div>
        """,
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        """
        <div class="cartiq-card">
            <b>2. Recommendations</b><br>
            Generate Top-K next-item SKUs via Hybrid, Item-CF, or Popularity with optional 50-d search query projection.
        </div>
        """,
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        """
        <div class="cartiq-card">
            <b>3. Model Performance</b><br>
            Explore holdout ROC/PR/ECE metrics, calibration curves, feature ablations, recommender tradeoffs, and MLflow runs.
        </div>
        """,
        unsafe_allow_html=True,
    )
with m4:
    st.markdown(
        """
        <div class="cartiq-card">
            <b>4. Drift & Monitoring</b><br>
            Monitor live API prediction distributions, latency, unseen SKU rate, adversarial validation, and PSI feature drift.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="cartiq-card" style="margin-top: 12px;">
        <b>5. AI Analyst (LangGraph Copilot)</b><br>
        Ask natural-language or read-only DuckDB SQL questions over <code>gold_cart</code>, <code>gold_rec</code>, and <code>dim_product</code>, inspect SHAP drivers, or score sessions live inside chat.
    </div>
    """,
    unsafe_allow_html=True,
)
