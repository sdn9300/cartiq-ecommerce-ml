"""Page 3: Executive Model Benchmarks, Calibration, SHAP, Ablations & MLflow Registry."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.charts import (  # noqa: E402
    make_ablation_progression_chart,
    make_calibration_curve_chart,
    make_model_ranking_chart,
    make_recommender_tradeoff_chart,
)
from app.ui_helpers import (  # noqa: E402
    MLRUNS_DIR,
    inject_executive_theme,
    load_json_report,
    render_kpi_card,
    render_sidebar_api_status,
)
from src.monitoring.mlflow_tracker import load_mlflow_summary  # noqa: E402

st.set_page_config(page_title="Model Performance | CartIQ", page_icon="M", layout="wide")
inject_executive_theme()
render_sidebar_api_status()

st.title("Model Performance, Calibration & Experiment Diagnostics")
st.caption(
    "Strictly evaluated on time-ordered holdout partitions: Validation (`val`) used for model selection, "
    "calibration & ablations; Holdout (`test`) evaluated once for final certification."
)

ev = load_json_report("evaluation_report.json") or {}
p4 = load_json_report("phase4_baseline_report.json") or {}
p5 = load_json_report("phase5_advanced_model_report.json") or {}
p6 = load_json_report("phase6_recommender_baseline_report.json") or {}
p7 = load_json_report("phase7_advanced_recommender_report.json") or {}

tab_pi, tab_rec, tab_mlflow = st.tabs(
    ["Purchase Intent (Holdout & Diagnostics)", "Session Recommender (Holdout)", "MLflow Experiment Registry"]
)

with tab_pi:
    pi_hold = ev.get("purchase_intent_holdout", {})
    hold_models = pi_hold.get("models", [])
    selected_hold = next(
        (m for m in hold_models if m.get("model_name") == "lgbm_selected_calibrated"),
        hold_models[0] if hold_models else {},
    )
    cis = pi_hold.get("selected_model_bootstrap_95_cis", {})
    bench = pi_hold.get("inference_benchmark", {})
    test_sum = ev.get("test_partition_summary", {})

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        roc_ci = cis.get("roc_auc", {})
        render_kpi_card(
            "Holdout ROC-AUC",
            f"{selected_hold.get('roc_auc', 0.0):.4f}",
            f"95% CI [{roc_ci.get('ci_low_95', 0.0):.4f}, {roc_ci.get('ci_high_95', 0.0):.4f}]",
        )
    with k2:
        pr_ci = cis.get("pr_auc", {})
        render_kpi_card(
            "Holdout PR-AUC",
            f"{selected_hold.get('pr_auc', 0.0):.4f}",
            f"Baseline rate 0.2138 | 95% CI [{pr_ci.get('ci_low_95', 0.0):.4f}, {pr_ci.get('ci_high_95', 0.0):.4f}]",
        )
    with k3:
        op_f1 = selected_hold.get("at_operational_threshold", {}).get("f1", 0.0)
        w_f1 = selected_hold.get("at_benchmark_threshold", {}).get("coveo_weighted_micro_f1", 0.0)
        render_kpi_card(
            "Operational F1 / W-Micro-F1",
            f"{op_f1:.4f} / {w_f1:.3f}",
            "Op @ 0.25 cutoff | Coveo @ 0.50 cutoff",
        )
    with k4:
        render_kpi_card(
            "Calibration ECE & Latency",
            f"{selected_hold.get('ece', 0.0):.4f} / {bench.get('single_row_median_ms', 0.0):.2f} ms",
            f"Batch throughput: {bench.get('batch_throughput_rows_per_sec', 0.0):,.1f} rows/s",
        )

    c1, c2 = st.columns(2)
    with c1:
        if hold_models:
            st.plotly_chart(
                make_model_ranking_chart(
                    hold_models,
                    metric_key="pr_auc",
                    metric_label="Holdout PR-AUC",
                    title="Purchase Intent Holdout Ranking (PR-AUC)",
                    subtitle=(
                        f"Final untouched test partition (n = {test_sum.get('purchase_intent_test_snapshots', 130531):,} snapshots across "
                        f"{test_sum.get('purchase_intent_test_sessions', 32247):,} sessions)"
                    ),
                ),
                use_container_width=True,
            )
    with c2:
        cal_bins = selected_hold.get("calibration_bins", [])
        if cal_bins:
            st.plotly_chart(
                make_calibration_curve_chart(
                    cal_bins,
                    ece=float(selected_hold.get("ece", 0.0)),
                    n_samples=int(test_sum.get("purchase_intent_test_snapshots", 130531)),
                ),
                use_container_width=True,
            )

    c3, c4 = st.columns(2)
    with c3:
        global_shap = p5.get("shap_analysis", {}).get("global_top_features", [])
        if global_shap:
            shap_rows = [
                {
                    "model_name": str(r["feature"])[:34],
                    "mean_abs_shap": float(r["mean_abs_shap"]),
                }
                for r in global_shap[:12]
            ]
            st.plotly_chart(
                make_model_ranking_chart(
                    shap_rows,
                    metric_key="mean_abs_shap",
                    metric_label="Mean |SHAP value| (log-odds)",
                    title="Global Purchase Intent Feature Importance (TreeSHAP)",
                    subtitle=f"Validation stratified sample (n = {p5.get('shap_analysis', {}).get('shap_sample_size', 8000):,} snapshots)",
                    highlight_names=(shap_rows[0]["model_name"], shap_rows[1]["model_name"], shap_rows[2]["model_name"]),
                ),
                use_container_width=True,
            )
    with c4:
        ablations = ev.get("purchase_intent_ablations_val", [])
        if ablations:
            st.plotly_chart(
                make_ablation_progression_chart(ablations),
                use_container_width=True,
            )

    st.markdown("#### Holdout Error Slices & Segment Behavior (Threshold = 0.25)")
    slices = pi_hold.get("selected_model_error_slices", {})
    s_tab1, s_tab2, s_tab3 = st.tabs(["By Checkpoint (T0..T10)", "By Price Bucket Band", "By Search Presence"])
    with s_tab1:
        by_cp = slices.get("by_checkpoint", {})
        if by_cp:
            cp_df = pd.DataFrame.from_dict(by_cp, orient="index").reset_index(names="checkpoint")
            st.dataframe(cp_df, use_container_width=True)
    with s_tab2:
        by_price = slices.get("by_price_bucket_band", {})
        if by_price:
            pr_df = pd.DataFrame.from_dict(by_price, orient="index").reset_index(names="price_band")
            st.dataframe(pr_df, use_container_width=True)
    with s_tab3:
        by_search = slices.get("by_search_presence", {})
        if by_search:
            se_df = pd.DataFrame.from_dict(by_search, orient="index").reset_index(names="search_segment")
            st.dataframe(se_df, use_container_width=True)

    with st.expander("Validation Candidate Comparison (Phase 4 Baselines + Phase 5 LightGBM Candidates)"):
        val_rows = []
        for entry in p4.get("models", []):
            vm = entry.get("validation_metrics", {})
            val_rows.append(
                {
                    "stage": "Phase 4 Baseline",
                    "model_name": entry["model_name"],
                    "roc_auc": vm.get("roc_auc"),
                    "pr_auc": vm.get("pr_auc"),
                    "log_loss": vm.get("log_loss"),
                    "coveo_w_micro_f1_0.50": vm.get("at_0_50", {}).get("coveo_weighted_micro_f1"),
                    "operational_f1": vm.get("best_by_f1", {}).get("f1"),
                }
            )
        for entry in p5.get("candidates", []):
            vm = entry.get("validation_metrics", {})
            val_rows.append(
                {
                    "stage": "Phase 5 LightGBM",
                    "model_name": entry["model_name"],
                    "roc_auc": vm.get("roc_auc"),
                    "pr_auc": vm.get("pr_auc"),
                    "log_loss": vm.get("log_loss"),
                    "coveo_w_micro_f1_0.50": vm.get("at_0_50", {}).get("coveo_weighted_micro_f1"),
                    "operational_f1": vm.get("best_by_f1", {}).get("f1"),
                }
            )
        if val_rows:
            st.dataframe(pd.DataFrame(val_rows), use_container_width=True)

with tab_rec:
    rec_hold = ev.get("recommender_holdout", {})
    rec_models = rec_hold.get("models", [])
    hyb_rec = next((m for m in rec_models if m.get("model_name") == "hybrid_full_tuned"), {})
    hyb_m = hyb_rec.get("metrics", {})
    rec_cis = rec_hold.get("hybrid_bootstrap_95_cis", {})
    rec_bench = rec_hold.get("inference_benchmark", {})
    n_rec_test = int(ev.get("test_partition_summary", {}).get("recommender_test_examples", 394056))

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        mrr_ci = rec_cis.get("mrr_at_20", {})
        render_kpi_card(
            "Hybrid Holdout MRR@20",
            f"{hyb_m.get('mrr_at_20', 0.0):.5f}",
            f"95% CI [{mrr_ci.get('ci_low_95', 0.0):.5f}, {mrr_ci.get('ci_high_95', 0.0):.5f}]",
        )
    with r2:
        render_kpi_card(
            "Recall@20 & NDCG@20",
            f"{hyb_m.get('recall_at_20', 0.0):.4f} / {hyb_m.get('ndcg_at_20', 0.0):.4f}",
            f"F1@20 = {hyb_m.get('f1_at_20', 0.0):.5f}",
        )
    with r3:
        render_kpi_card(
            "Warm vs Cold+Search MRR@20",
            f"{hyb_rec.get('warm_mrr_at_20', 0.0):.4f} / {hyb_rec.get('cold_start_with_search_mrr_at_20', 0.0):.4f}",
            "12.5x cold+search lift vs Popularity (0.00210)",
        )
    with r4:
        render_kpi_card(
            "Catalog Coverage@20 & Latency",
            f"{hyb_m.get('coverage_at_20', 0.0)*100:.2f}% / {rec_bench.get('single_session_median_ms', 0.0):.2f} ms",
            f"Batch throughput: {rec_bench.get('batch_throughput_sessions_per_sec', 0.0):,.1f} sess/s",
        )

    rc1, rc2 = st.columns(2)
    with rc1:
        if rec_models:
            rec_rank_rows = [
                {
                    "model_name": m["model_name"],
                    "mrr_at_20": float(m["metrics"]["mrr_at_20"]),
                }
                for m in rec_models
            ]
            st.plotly_chart(
                make_model_ranking_chart(
                    rec_rank_rows,
                    metric_key="mrr_at_20",
                    metric_label="Holdout MRR@20",
                    title="Session Recommender Holdout Ranking (MRR@20)",
                    subtitle=f"Next-item holdout test prefixes (n = {n_rec_test:,})",
                    value_format=".5f",
                ),
                use_container_width=True,
            )
    with rc2:
        if rec_models:
            st.plotly_chart(
                make_recommender_tradeoff_chart(rec_models, n_examples=n_rec_test),
                use_container_width=True,
            )

    with st.expander("Phase 6 & 7 Validation Ablations + Hybrid Weight Tuning Grid"):
        if p7.get("tuning_grid"):
            st.markdown("**Hybrid Weight Grid Search (`val` subset n=60,000)**")
            st.dataframe(pd.DataFrame(p7["tuning_grid"]), use_container_width=True)
        val_rec_rows = []
        for entry in (p6.get("models", []) + p7.get("models", [])):
            m = entry.get("metrics", {})
            val_rec_rows.append(
                {
                    "model_name": entry["model_name"],
                    "mrr_at_20": m.get("mrr_at_20"),
                    "f1_at_20": m.get("f1_at_20"),
                    "ndcg_at_20": m.get("ndcg_at_20"),
                    "recall_at_20": m.get("recall_at_20"),
                    "coverage_at_20": m.get("coverage_at_20"),
                    "warm_mrr_at_20": entry.get("warm_mrr_at_20"),
                }
            )
        if val_rec_rows:
            st.dataframe(pd.DataFrame(val_rec_rows), use_container_width=True)

with tab_mlflow:
    runs = load_mlflow_summary(MLRUNS_DIR)
    if not runs:
        st.warning(
            "No local MLflow runs found in `mlruns/` yet. Populate experiment tracking with:\n\n"
            "`python -m src.monitoring.mlflow_tracker`"
        )
    else:
        exp_filter = st.multiselect(
            "Filter MLflow Experiments",
            sorted({r["experiment"] for r in runs}),
            default=sorted({r["experiment"] for r in runs}),
        )
        filtered = [r for r in runs if r["experiment"] in exp_filter]
        table_rows = []
        for r in filtered:
            row = {
                "experiment": r["experiment"],
                "run_name": r["run_name"],
                "stage": r["stage"],
                "split": r["split"],
                "run_id": r["run_id"][:8],
            }
            for mk, mv in r["metrics"].items():
                row[mk] = round(float(mv), 5)
            table_rows.append(row)
        st.caption(f"Loaded {len(filtered)} runs from local `mlruns/` tracking store.")
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True)
