"""Shared UI helpers, styling CSS, report loaders, and catalog lookup utilities."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api_client import CartIQAPIClient, get_api_base_url  # noqa: E402


REPORTS_DIR = PROJECT_ROOT / "reports"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
GOLD_CART_PARQUET = PROJECT_ROOT / "data" / "gold" / "full" / "fact_cart_prediction.parquet"
SILVER_CATALOG_PARQUET = PROJECT_ROOT / "data" / "silver" / "full" / "dim_product.parquet"


EXECUTIVE_CSS = """
<style>
.stApp {
    background-color: #F1F5F9;
    color: #0F172A;
}
.cartiq-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.cartiq-kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin-bottom: 4px;
}
.cartiq-kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.15;
}
.cartiq-kpi-delta {
    font-size: 0.80rem;
    color: #334155;
    margin-top: 6px;
}
.cartiq-badge-ok {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background-color: #DCFCE7;
    color: #166534;
}
.cartiq-badge-warn {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background-color: #FEF3C7;
    color: #92400E;
}
.cartiq-badge-err {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    background-color: #FEE2E2;
    color: #991B1B;
}
</style>
"""


def inject_executive_theme() -> None:
    st.markdown(EXECUTIVE_CSS, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, caption: str = "") -> None:
    st.markdown(
        f"""
        <div class="cartiq-card">
            <div class="cartiq-kpi-label">{label}</div>
            <div class="cartiq-kpi-value">{value}</div>
            <div class="cartiq-kpi-delta">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_api_status() -> CartIQAPIClient:
    """Render sidebar FastAPI endpoint config and live connectivity check."""
    with st.sidebar:
        st.markdown("### CartIQ Inference Backend")
        default_url = st.session_state.get("cartiq_api_url", get_api_base_url())
        api_url = st.text_input("FastAPI Base URL", value=default_url, key="cartiq_api_url_input")
        st.session_state["cartiq_api_url"] = api_url
        client = CartIQAPIClient(base_url=api_url)
        health = client.health()
        if health.ok and isinstance(health.data, dict):
            st.markdown(
                "<span class='cartiq-badge-ok'>API Connected & Models Ready</span>",
                unsafe_allow_html=True,
            )
            loaded = health.data.get("loaded_at_utc", "")[:19].replace("T", " ")
            if loaded:
                st.caption(f"Loaded UTC: {loaded}")
        else:
            st.markdown(
                "<span class='cartiq-badge-err'>API Unavailable</span>",
                unsafe_allow_html=True,
            )
            st.caption("Start backend: `uvicorn api.main:app --port 8000`")
        st.divider()
        st.caption(
            "Dataset Guardrail: Coveo SIGIR eCom 2021 non-commercial research. "
            "Displays anonymized SKU/category hashes and price buckets (1-10) only."
        )
    return client


def render_api_unavailable_banner(error_msg: str) -> None:
    st.error(
        f"**FastAPI Inference Backend Unavailable**\n\n"
        f"{error_msg}\n\n"
        "Start the backend locally in another terminal:\n"
        "```bash\nuvicorn api.main:app --host 127.0.0.1 --port 8000\n```"
    )


@st.cache_data(ttl=300)
def load_json_report(filename: str) -> dict[str, Any] | None:
    path = REPORTS_DIR / filename
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(ttl=600)
def load_sample_catalog_skus(limit: int = 30) -> list[dict[str, Any]]:
    """Read real anonymized catalog SKUs from Silver Parquet (never invent SKU IDs)."""
    if not SILVER_CATALOG_PARQUET.exists():
        return []
    pf = pq.ParquetFile(SILVER_CATALOG_PARQUET)
    batch = next(
        pf.iter_batches(
            batch_size=max(limit * 4, 120),
            columns=["product_sku_hash", "category_hash", "price_bucket", "has_any_metadata"],
        ),
        None,
    )
    if batch is None:
        return []
    rows = batch.to_pylist()
    with_meta = [r for r in rows if r.get("has_any_metadata")]
    selected = with_meta[:limit] if len(with_meta) >= limit else rows[:limit]
    return selected
