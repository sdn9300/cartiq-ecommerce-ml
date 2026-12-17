"""Financial Times Visual Vocabulary-aligned Plotly chart builders for CartIQ."""

from __future__ import annotations

from typing import Any, Sequence

import plotly.graph_objects as go


PALETTE = {
    "backdrop": "#F1F5F9",
    "surface": "#FFFFFF",
    "grid": "#E2E8F0",
    "ink": "#0F172A",
    "secondary": "#334155",
    "muted": "#64748B",
    "primary": "#1D4ED8",
    "teal": "#0D9488",
    "emerald": "#059669",
    "amber": "#D97706",
    "red": "#DC2626",
    "neutral": "#94A3B8",
}


def _apply_executive_layout(
    fig: go.Figure,
    title: str,
    subtitle: str,
    height: int = 380,
    x_title: str | None = None,
    y_title: str | None = None,
    margin_l: int = 160,
    margin_r: int = 64,
) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><br><span style='font-size:12px;color:{PALETTE['muted']}'>{subtitle}</span>",
            x=0.0,
            xanchor="left",
            font=dict(size=15, color=PALETTE["ink"]),
        ),
        height=height,
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=PALETTE["secondary"]),
        margin=dict(l=margin_l, r=margin_r, t=72, b=48),
        hoverlabel=dict(bgcolor=PALETTE["ink"], font_color=PALETTE["surface"]),
    )
    fig.update_xaxes(
        title_text=x_title or "",
        showgrid=True,
        gridcolor=PALETTE["grid"],
        griddash="dot",
        zeroline=False,
        linecolor=PALETTE["grid"],
        tickfont=dict(color=PALETTE["muted"], size=11),
    )
    fig.update_yaxes(
        title_text=y_title or "",
        showgrid=False,
        zeroline=False,
        linecolor=PALETTE["grid"],
        tickfont=dict(color=PALETTE["secondary"], size=11),
    )
    return fig


def make_shap_deviation_chart(
    contributions: Sequence[dict[str, Any]],
    predicted_probability: float,
) -> go.Figure:
    """Diverging bar chart (FT Deviation) of local SHAP log-odds contributions."""
    items = list(contributions)
    # Sort by absolute contribution ascending so largest ends up at top
    items.sort(key=lambda x: abs(float(x.get("shap_value", 0.0))))

    features = [str(item.get("feature", "")) for item in items]
    vals = [float(item.get("shap_value", 0.0)) for item in items]
    colors = [PALETTE["emerald"] if v >= 0 else PALETTE["red"] for v in vals]
    labels = [f"{v:+.3f}" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=features,
            orientation="h",
            marker_color=colors,
            text=labels,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>SHAP log-odds: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_width=1.5, line_color=PALETTE["ink"])
    max_abs = max((abs(v) for v in vals), default=0.2) * 1.32
    _apply_executive_layout(
        fig,
        title="Local Feature Drivers of Purchase Intent",
        subtitle=(
            f"TreeSHAP log-odds contributions around base prior | "
            f"Calibrated probability = {predicted_probability:.1%}"
        ),
        height=max(320, 42 * len(items) + 120),
        x_title="SHAP contribution (log-odds; green increases intent, red decreases)",
        margin_l=215,
        margin_r=72,
    )
    fig.update_xaxes(range=[-max_abs, max_abs])
    return fig


def make_model_ranking_chart(
    rows: Sequence[dict[str, Any]],
    metric_key: str,
    metric_label: str,
    title: str,
    subtitle: str,
    highlight_names: Sequence[str] = ("lgbm_selected_calibrated", "lgbm_high_cap_127_sigmoid", "hybrid_full_tuned"),
    value_format: str = ".4f",
) -> go.Figure:
    """Horizontal bar chart (FT Ranking) sorted by metric value descending."""
    sorted_rows = sorted(rows, key=lambda r: float(r.get(metric_key, 0.0)))
    names = [str(r["model_name"]) for r in sorted_rows]
    vals = [float(r.get(metric_key, 0.0)) for r in sorted_rows]
    colors = [
        PALETTE["primary"] if n in highlight_names else PALETTE["neutral"]
        for n in names
    ]
    labels = [format(v, value_format) for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker_color=colors,
            text=labels,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>" + metric_label + ": %{x:.5f}<extra></extra>",
        )
    )
    max_val = max(vals, default=1.0) * 1.18
    _apply_executive_layout(
        fig,
        title=title,
        subtitle=subtitle,
        height=max(300, 40 * len(sorted_rows) + 120),
        x_title=metric_label,
        margin_l=205,
        margin_r=72,
    )
    fig.update_xaxes(range=[0.0, max_val])
    return fig


def make_calibration_curve_chart(
    calibration_bins: Sequence[dict[str, Any]],
    ece: float,
    n_samples: int = 130531,
) -> go.Figure:
    """Calibration reliability diagram (FT Correlation / Reference Equality)."""
    xs = [float(b["mean_predicted_prob"]) for b in calibration_bins]
    ys = [float(b["observed_positive_rate"]) for b in calibration_bins]
    counts = [int(b["count"]) for b in calibration_bins]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0.0, 0.85],
            y=[0.0, 0.85],
            mode="lines",
            name="Perfect Calibration (y = x)",
            line=dict(color=PALETTE["neutral"], dash="dash", width=1.5),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines+markers+text",
            name="Platt-Calibrated LightGBM",
            line=dict(color=PALETTE["primary"], width=2.5),
            marker=dict(size=9, color=PALETTE["primary"], line=dict(color="#FFFFFF", width=1.5)),
            text=[f"{y:.2f}" for y in ys],
            textposition="top left",
            customdata=counts,
            hovertemplate=(
                "Mean predicted: %{x:.3f}<br>"
                "Observed purchase rate: %{y:.3f}<br>"
                "Bin snapshots: %{customdata:,}<extra></extra>"
            ),
        )
    )
    _apply_executive_layout(
        fig,
        title="Holdout Probability Calibration Reliability Curve",
        subtitle=(
            f"Test snapshots (n = {n_samples:,}) across 10% probability bins | "
            f"Expected Calibration Error (ECE) = {ece:.4f}"
        ),
        height=390,
        x_title="Mean predicted purchase probability",
        y_title="Observed SKU purchase rate",
        margin_l=72,
        margin_r=40,
    )
    fig.update_yaxes(showgrid=True, gridcolor=PALETTE["grid"], griddash="dot", range=[0.0, 1.05])
    fig.update_xaxes(range=[0.0, 0.88])
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.08, x=0.0))
    return fig


def make_ablation_progression_chart(ablations: Sequence[dict[str, Any]]) -> go.Figure:
    """Feature group ablation chart (FT Change / Progression across feature sets)."""
    ordered = list(ablations)
    labels = [f"{a['ablation_name']} ({a['num_raw_features']}f)" for a in ordered]
    roc_vals = [float(a["roc_auc"]) for a in ordered]
    pr_vals = [float(a["pr_auc"]) for a in ordered]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=roc_vals,
            mode="lines+markers+text",
            name="ROC-AUC",
            line=dict(color=PALETTE["primary"], width=2.5),
            marker=dict(size=9, color=PALETTE["primary"]),
            text=[f"{v:.3f}" for v in roc_vals],
            textposition="top center",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=pr_vals,
            mode="lines+markers+text",
            name="PR-AUC",
            line=dict(color=PALETTE["teal"], width=2.5),
            marker=dict(size=9, color=PALETTE["teal"]),
            text=[f"{v:.3f}" for v in pr_vals],
            textposition="bottom center",
        )
    )
    _apply_executive_layout(
        fig,
        title="Feature Group Ablation Progression (Validation Split)",
        subtitle="LightGBM shallow benchmark on val split (n = 130,544 snapshots) — adding temporal + interaction features lifts PR-AUC +0.031",
        height=390,
        x_title="Feature configuration",
        y_title="Validation score",
        margin_l=72,
        margin_r=40,
    )
    fig.update_yaxes(showgrid=True, gridcolor=PALETTE["grid"], griddash="dot", range=[0.18, 0.78])
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.08, x=0.0))
    return fig


def make_recommender_tradeoff_chart(
    models: Sequence[dict[str, Any]],
    n_examples: int = 394056,
) -> go.Figure:
    """Scatter plot (FT Correlation/Tradeoff) of MRR@20 vs Catalog Coverage@20."""
    xs = [float(m["metrics"]["coverage_at_20"]) * 100.0 for m in models]
    ys = [float(m["metrics"]["mrr_at_20"]) for m in models]
    names = [str(m["model_name"]) for m in models]
    colors = [
        PALETTE["primary"] if "hybrid" in n else PALETTE["teal"] if "cf" in n else PALETTE["amber"]
        for n in names
    ]

    fig = go.Figure(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            text=names,
            textposition=["middle right" if x < 40 else "top left" for x in xs],
            marker=dict(size=14, color=colors, line=dict(color="#FFFFFF", width=2)),
            hovertemplate="<b>%{text}</b><br>Coverage@20: %{x:.2f}%<br>MRR@20: %{y:.5f}<extra></extra>",
        )
    )
    _apply_executive_layout(
        fig,
        title="Session Recommender Accuracy vs Catalog Coverage (Holdout Test)",
        subtitle=f"Next-item evaluation across n = {n_examples:,} test prefixes | 66,386 catalog SKUs",
        height=370,
        x_title="Catalog Coverage@20 (% of catalog SKUs recommended)",
        y_title="MRR@20",
        margin_l=72,
        margin_r=48,
    )
    fig.update_yaxes(showgrid=True, gridcolor=PALETTE["grid"], griddash="dot", range=[0.0, 0.20])
    fig.update_xaxes(range=[-5.0, 82.0])
    return fig


def make_recommendation_scores_chart(recommendations: Sequence[dict[str, Any]], method: str) -> go.Figure:
    """Horizontal bar ranking chart of recommended SKUs and similarity/transition scores."""
    items = list(recommendations)
    items.sort(key=lambda r: float(r.get("score", 0.0)))
    labels = [f"#{r['rank']} | {str(r['product_sku_hash'])[:10]}..." for r in items]
    scores = [float(r.get("score", 0.0)) for r in items]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker_color=PALETTE["primary"],
            text=[f"{s:.4f}" for s in scores],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Score: %{x:.5f}<extra></extra>",
        )
    )
    max_s = max(scores, default=1.0) * 1.22
    _apply_executive_layout(
        fig,
        title="Top Recommended Catalog SKUs",
        subtitle=f"Method = {method} | Ranked by session relevance score (anonymized SKU hashes)",
        height=max(300, 34 * len(items) + 120),
        x_title="Relevance score",
        margin_l=175,
        margin_r=64,
    )
    fig.update_xaxes(range=[0.0, max_s if max_s > 0 else 1.0])
    return fig


def make_psi_drift_chart(drift_features: Sequence[dict[str, Any]], max_features: int = 12) -> go.Figure:
    """Horizontal bar ranking chart of top feature PSI values with alert thresholds."""
    top = sorted(drift_features, key=lambda r: float(r.get("psi", 0.0)), reverse=True)[:max_features]
    top = list(reversed(top))
    names = [str(r["feature"]) for r in top]
    psis = [float(r.get("psi", 0.0)) for r in top]
    colors = [
        PALETTE["red"]
        if p >= 0.25
        else PALETTE["amber"]
        if p >= 0.10
        else PALETTE["emerald"]
        for p in psis
    ]

    fig = go.Figure(
        go.Bar(
            x=psis,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{p:.3f}" for p in psis],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>PSI: %{x:.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.10, line_dash="dash", line_color=PALETTE["amber"], annotation_text="0.10 Monitor")
    fig.add_vline(x=0.25, line_dash="dash", line_color=PALETTE["red"], annotation_text="0.25 Alert")
    max_x = max(max(psis, default=0.3), 0.30) * 1.2
    _apply_executive_layout(
        fig,
        title="Feature Distribution Drift (Population Stability Index)",
        subtitle="Comparing current batch vs Gold validation baseline | PSI < 0.10 stable, >= 0.25 drift",
        height=max(320, 36 * len(top) + 120),
        x_title="Population Stability Index (PSI)",
        margin_l=225,
        margin_r=64,
    )
    fig.update_xaxes(range=[0.0, max_x])
    return fig


def make_probability_distribution_chart(probabilities: Sequence[float], threshold: float) -> go.Figure:
    """Histogram (FT Distribution) of batch predicted probabilities with decision threshold."""
    probs = [float(p) for p in probabilities]
    fig = go.Figure(
        go.Histogram(
            x=probs,
            nbinsx=20,
            marker_color=PALETTE["primary"],
            marker_line_color="#FFFFFF",
            marker_line_width=1,
            opacity=0.9,
        )
    )
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_width=2,
        line_color=PALETTE["red"],
        annotation_text=f"Threshold ({threshold:.2f})",
    )
    _apply_executive_layout(
        fig,
        title="Batch Predicted Purchase Probability Distribution",
        subtitle=f"Scored n = {len(probs):,} cart snapshots | Decision cutoff = {threshold:.2f}",
        height=320,
        x_title="Predicted purchase probability",
        y_title="Snapshot count",
        margin_l=64,
        margin_r=36,
    )
    fig.update_yaxes(showgrid=True, gridcolor=PALETTE["grid"], griddash="dot")
    fig.update_xaxes(range=[0.0, 1.0])
    return fig
