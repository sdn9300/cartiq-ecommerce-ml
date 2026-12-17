"""Page 2: Session-Based Next-Item Recommendation Studio."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.charts import make_recommendation_scores_chart  # noqa: E402
from app.ui_helpers import (  # noqa: E402
    inject_executive_theme,
    load_sample_catalog_skus,
    render_api_unavailable_banner,
    render_kpi_card,
    render_sidebar_api_status,
)

st.set_page_config(page_title="Recommendations | CartIQ", page_icon="R", layout="wide")
inject_executive_theme()
client = render_sidebar_api_status()

st.title("Session-Based Next-Item Recommendation Studio")
st.caption(
    "Generate Top-K catalog SKU recommendations using the fitted Hybrid Recommender "
    "(`alpha=0.92` Item-CF/Transition + `beta=0.05` Multimodal Content + `gamma=0.03` Ridge Search Projection). "
    "Product displays show anonymized `product_sku_hash`, `category_hash`, and `price_bucket` (1-10)."
)

sample_catalog = load_sample_catalog_skus(limit=24)
sample_sku_list = [row["product_sku_hash"] for row in sample_catalog]

c1, c2, c3 = st.columns([2, 1, 1])
with c1:
    if sample_sku_list:
        selected_skus = st.multiselect(
            "Select Anonymized Catalog SKUs in Current Session Prefix",
            options=sample_sku_list,
            default=sample_sku_list[:2],
        )
    else:
        selected_skus = []
with c2:
    method = st.selectbox("Recommendation Strategy", ["hybrid", "cf", "popularity"])
with c3:
    top_k = st.slider("Top-K Items", 5, 20, 10, 1)

custom_sku_text = st.text_input(
    "Optional Additional `product_sku_hash` Sequence (comma-separated, overrides/appends)",
    value="",
    placeholder="Paste real 64-char product_sku_hash values if desired...",
)

extra_skus = [s.strip() for s in custom_sku_text.split(",") if s.strip()]
prefix_skus = extra_skus if extra_skus else selected_skus

col_act, col_search = st.columns(2)
with col_act:
    default_actions = ", ".join(["detail"] * max(0, len(prefix_skus) - 1) + (["add"] if prefix_skus else []))
    actions_text = st.text_input(
        "Session Actions Matching Prefix SKUs (`detail`, `add`, `purchase`, `remove`)",
        value=default_actions,
    )
    prefix_actions = [a.strip() for a in actions_text.split(",") if a.strip()] or None
    if prefix_actions and len(prefix_actions) != len(prefix_skus):
        st.warning(
            f"Actions count ({len(prefix_actions)}) differs from prefix SKU count ({len(prefix_skus)}); "
            "align lengths or clear actions before submitting."
        )

with col_search:
    use_search_vec = st.checkbox(
        "Attach 50-d Search Query Vector (enables cold-start Ridge projection)",
        value=False,
    )
    query_vec_json = None
    if use_search_vec:
        # Normalized deterministic unit test vector so users can probe cold-start projection
        unit_vec = np.zeros(50, dtype=float)
        unit_vec[:5] = 1.0 / np.sqrt(5.0)
        raw_q = st.text_area(
            "50-d Query Vector JSON Array",
            value=json.dumps([round(float(x), 4) for x in unit_vec]),
            height=90,
        )
        try:
            parsed_q = json.loads(raw_q)
            if isinstance(parsed_q, list) and len(parsed_q) == 50:
                query_vec_json = [float(x) for x in parsed_q]
            else:
                st.error("Query vector must be a JSON list of exactly 50 floats.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Invalid JSON vector: {exc}")

if st.button("Generate Recommendations", type="primary", use_container_width=True):
    payload: dict[str, object] = {
        "prefix_skus": prefix_skus,
        "top_k": int(top_k),
        "method": method,
    }
    if prefix_actions and len(prefix_actions) == len(prefix_skus):
        payload["prefix_actions"] = prefix_actions
    if query_vec_json is not None:
        payload["query_vector"] = query_vec_json

    res = client.recommend_session(payload)
    if not res.ok:
        render_api_unavailable_banner(res.error or "Recommendation request failed")
    else:
        data = res.data
        recs = data.get("recommendations", [])
        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card("Method Used", str(data.get("method")), f"Version `{data.get('model_version')}`")
        with k2:
            render_kpi_card("Prefix Length", f"{len(prefix_skus)} SKUs", "Warm + Cold-Start Router")
        with k3:
            render_kpi_card(
                "Returned Candidates",
                f"{len(recs)}",
                f"Top score: {recs[0]['score']:.4f}" if recs else "No scores",
            )

        if recs:
            st.plotly_chart(
                make_recommendation_scores_chart(recs, method=str(data.get("method"))),
                use_container_width=True,
            )
            st.markdown("#### Ranked Catalog Recommendations")
            rec_df = pd.DataFrame(recs)[
                ["rank", "product_sku_hash", "score", "category_hash", "price_bucket", "has_metadata"]
            ]
            st.dataframe(rec_df, use_container_width=True)
