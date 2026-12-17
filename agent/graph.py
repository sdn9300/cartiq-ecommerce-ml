"""LangGraph StateGraph conversational analytics orchestrator for CartIQ."""

from __future__ import annotations

import json
import os
import re
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from agent.tools import (
    dispatch_tool,
    list_openai_tool_schemas,
)

SYSTEM_PROMPT = """You are CartIQ AI Analytics Copilot, an executive ML and e-commerce conversion analyst for the Coveo SIGIR eCommerce 2021 dataset.

Strict Rules:
1. ALWAYS rely on CartIQ tools (`get_model_performance_metrics`, `query_duckdb_analytics`, `score_purchase_intent_session`, `recommend_next_items`, `inspect_service_telemetry_and_drift`) for numbers, metrics, SKU hashes, and SQL counts. Never fabricate metrics or product details.
2. Enforce Coveo SIGIR dataset governance: refer strictly to anonymized `product_sku_hash`, `category_hash`, and `price_bucket` (1-10) — never invent brand names, product titles, or currency prices.
3. For DuckDB SQL queries, write single read-only SELECT or WITH queries against views `gold_cart`, `gold_rec`, and `dim_product` only.
4. Keep answers concise, executive-ready, and explicitly cite denominators, splits (`val` vs `test`), and thresholds (`0.25` operational vs `0.50` Coveo benchmark)."""

SQL_START_PATTERN = re.compile(r"^\s*(SELECT|WITH)\b", flags=re.IGNORECASE)


class CartIQAgentState(TypedDict):
    question: str
    history: list[dict[str, str]]
    provider: str
    api_key: str | None
    model_name: str | None
    api_base_url: str | None
    llm_messages: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]
    charts: list[Any]
    tables: list[list[dict[str, Any]]]
    final_answer: str
    active_mode: str
    iterations: int


def _resolve_provider_and_key(
    requested: str,
    explicit_key: str | None,
) -> tuple[str, str | None]:
    req = (requested or "auto").lower().strip()
    groq_key = explicit_key if req == "groq" and explicit_key else os.getenv("GROQ_API_KEY")
    openai_key = explicit_key if req == "openai" and explicit_key else os.getenv("OPENAI_API_KEY")

    if req == "deterministic":
        return "deterministic_router", None
    if req == "groq":
        return ("llm_groq", explicit_key or groq_key) if (explicit_key or groq_key) else ("deterministic_router", None)
    if req == "openai":
        return ("llm_openai", explicit_key or openai_key) if (explicit_key or openai_key) else ("deterministic_router", None)

    # Auto-detect available provider
    if groq_key:
        return "llm_groq", groq_key
    if openai_key:
        return "llm_openai", openai_key
    return "deterministic_router", None


def _plan_deterministic_tools(question: str) -> list[dict[str, Any]]:
    """Route analytical questions deterministically to grounded CartIQ tools."""
    q = question.strip()
    q_low = q.lower()

    if SQL_START_PATTERN.match(q):
        return [{"id": "det_sql", "name": "query_duckdb_analytics", "arguments": {"sql_query": q, "max_rows": 25}}]

    # Natural-language DuckDB queries on Gold / Silver Parquet views
    if any(k in q_low for k in ("sql", "query", "conversion rate by checkpoint", "by checkpoint", "gold_cart")):
        if "price" in q_low:
            sql = (
                "SELECT target_product_price_bucket AS price_bucket, COUNT(*) AS snapshots, "
                "ROUND(AVG(sku_purchase_target) * 100, 2) AS sku_purchase_pct "
                "FROM gold_cart WHERE split_assignment = 'val' "
                "GROUP BY target_product_price_bucket ORDER BY target_product_price_bucket"
            )
        else:
            sql = (
                "SELECT checkpoint, COUNT(*) AS snapshots, "
                "ROUND(AVG(sku_purchase_target) * 100, 2) AS sku_purchase_pct, "
                "ROUND(AVG(session_purchase_target) * 100, 2) AS session_purchase_pct "
                "FROM gold_cart WHERE split_assignment = 'val' "
                "GROUP BY checkpoint ORDER BY checkpoint"
            )
        return [{"id": "det_sql_nl", "name": "query_duckdb_analytics", "arguments": {"sql_query": sql, "max_rows": 25}}]

    if "price" in q_low and any(k in q_low for k in ("bucket", "distribution", "band", "slice")):
        return [{"id": "det_slices", "name": "get_model_performance_metrics", "arguments": {"scope": "error_slices"}}]

    if any(k in q_low for k in ("shap", "driver", "feature importance", "top feature", "ablation")):
        return [{"id": "det_shap", "name": "get_model_performance_metrics", "arguments": {"scope": "shap"}}]

    if any(k in q_low for k in ("calibration", "ece", "brier", "reliability")):
        return [{"id": "det_cal", "name": "get_model_performance_metrics", "arguments": {"scope": "calibration"}}]

    if any(k in q_low for k in ("drift", "psi", "monitor", "telemetry", "latency", "adversarial", "unseen sku")):
        return [{"id": "det_drift", "name": "inspect_service_telemetry_and_drift", "arguments": {}}]

    if any(k in q_low for k in ("score", "predict", "simulate")) and any(
        k in q_low for k in ("session", "high intent", "low intent", "buyer", "intent", "checkpoint")
    ):
        preset = "low_intent" if "low" in q_low or "abandon" in q_low else "high_intent"
        cp_match = re.search(r"\bt(0|2|4|6|8|10)\b", q_low)
        checkpoint = int(cp_match.group(1)) if cp_match else (10 if preset == "low_intent" else 6)
        return [
            {
                "id": "det_score",
                "name": "score_purchase_intent_session",
                "arguments": {"preset_name": preset, "checkpoint": checkpoint, "threshold_mode": "operational"},
            }
        ]

    if any(k in q_low for k in ("recommend", "next item", "next-item", "next sku")):
        if ("purchase" in q_low or "intent" in q_low) and any(
            k in q_low for k in ("metric", "holdout", "benchmark", "summarize", "summary", "overview")
        ):
            return [{"id": "det_all", "name": "get_model_performance_metrics", "arguments": {"scope": "all"}}]
        if any(k in q_low for k in ("mrr", "coverage", "metric", "holdout", "benchmark", "cold-start", "cold start", "ndcg")):
            return [{"id": "det_rec_metrics", "name": "get_model_performance_metrics", "arguments": {"scope": "recommender"}}]
        method = "cf" if "cf" in q_low else "popularity" if "popularity" in q_low else "hybrid"
        return [
            {
                "id": "det_rec_live",
                "name": "recommend_next_items",
                "arguments": {"method": method, "top_k": 10},
            }
        ]

    return [{"id": "det_all", "name": "get_model_performance_metrics", "arguments": {"scope": "all"}}]


def _format_deterministic_answer(question: str, trace: list[dict[str, Any]]) -> str:
    """Synthesize a crisp markdown response strictly from grounded tool outputs."""
    if not trace:
        return "No analytical tools were executed for this query."

    lines = ["**Mode:** Deterministic Tool Router *(configure `GROQ_API_KEY` or `OPENAI_API_KEY` for LLM synthesis)*\n"]
    for step in trace:
        tool = step["tool_name"]
        ok = step["ok"]
        data = step["data"]
        if not ok:
            lines.append(f"- **`{tool}`**: Unavailable / rejected — {data.get('error', step['summary_text'])}")
            continue

        if tool == "get_model_performance_metrics":
            scope = data.get("scope")
            if "purchase_intent_selected" in data:
                pi = data["purchase_intent_selected"]
                op = pi.get("at_operational_0_25") or {}
                bm = pi.get("at_benchmark_0_50") or {}
                lines.append(
                    f"### Purchase Intent Holdout (`test`, n = {data.get('test_partition_summary', {}).get('purchase_intent_test_snapshots', 130531):,} snapshots)\n"
                    f"- **ROC-AUC:** `{pi.get('roc_auc')}` | **PR-AUC:** `{pi.get('pr_auc')}` | **Calibration ECE:** `{pi.get('ece')}`\n"
                    f"- **Operational F1 (@ 0.25):** `{op.get('f1')}` (Recall `{op.get('recall')}`, Precision `{op.get('precision')}`)\n"
                    f"- **Coveo W-Micro-F1 (@ 0.50):** `{bm.get('coveo_weighted_micro_f1')}`"
                )
            if "global_top_shap_features" in data:
                top_f = data["global_top_shap_features"][:5]
                feat_str = ", ".join(f"`{f['feature']}` ({f['mean_abs_shap']:.3f})" for f in top_f)
                lines.append(f"### Top Global TreeSHAP Drivers (Val n = 8,000)\n- {feat_str}")
            if "purchase_intent_ablations_val" in data:
                ab = data["purchase_intent_ablations_val"]
                ab_str = " -> ".join(f"{a['ablation_name']} (PR-AUC {a['pr_auc']:.3f})" for a in ab)
                lines.append(f"### Feature Ablations (`val`)\n- {ab_str}")
            if "recommender_holdout" in data:
                hyb = next((m for m in data["recommender_holdout"] if m["model_name"] == "hybrid_full_tuned"), {})
                lines.append(
                    f"### Hybrid Session Recommender Holdout (`test`, n = {data.get('test_partition_summary', {}).get('recommender_test_examples', 394056):,} prefixes)\n"
                    f"- **MRR@20:** `{hyb.get('mrr_at_20')}` | **NDCG@20:** `{hyb.get('ndcg_at_20')}` | **Recall@20:** `{hyb.get('recall_at_20')}`\n"
                    f"- **Catalog Coverage@20:** `{float(hyb.get('coverage_at_20', 0.0)) * 100:.2f}%` | **Warm MRR@20:** `{hyb.get('warm_mrr_at_20')}` | **Cold+Search MRR@20:** `{hyb.get('cold_start_with_search_mrr_at_20')}`"
                )
            if "error_slices" in data and scope == "error_slices":
                by_price = data["error_slices"].get("by_price_bucket_band", {})
                if by_price:
                    parts = [
                        f"`{k}`: actual `{v.get('actual_positive_rate')}` vs pred `{v.get('mean_predicted_prob')}` (n={v.get('count', 0):,})"
                        for k, v in by_price.items()
                    ]
                    lines.append("### Price-Band Error Slices (`test`, threshold 0.25)\n- " + " | ".join(parts))

        elif tool == "query_duckdb_analytics":
            lines.append(
                f"### Read-Only DuckDB Query Result (`{data.get('row_count', 0)}` rows)\n"
                f"```sql\n{data.get('sql')}\n```\nSee the interactive result table below."
            )

        elif tool == "score_purchase_intent_session":
            lines.append(
                f"### Live Purchase Intent Scoring (`{data.get('model_version')}`, `T{data.get('checkpoint')}`)\n"
                f"- **Predicted Probability:** `{data.get('predicted_probability'):.1%}`\n"
                f"- **Binary Prediction:** `{data.get('binary_prediction')}` (threshold `{data.get('threshold_used')}`)"
            )

        elif tool == "recommend_next_items":
            top_5 = data.get("top_5_skus", [])
            lines.append(
                f"### Live Next-Item Recommendations (`method={data.get('method')}`, `{data.get('model_version')}`)\n"
                f"- **Top-5 Anonymized SKU Hashes:** `{', '.join(s[:12] + '...' for s in top_5)}`"
            )

        elif tool == "inspect_service_telemetry_and_drift":
            adv = data.get("adversarial_validation", {})
            drift = data.get("feature_drift_val_vs_test", {})
            mon = data.get("live_api_monitoring", {})
            lines.append(
                "### Service Telemetry & Feature Drift (PSI)\n"
                f"- **Adversarial Validation (Train vs Test AUC):** `{adv.get('cv_roc_auc_mean')}` (+/- `{adv.get('cv_roc_auc_std')}`)\n"
                f"- **Val vs Test Max Feature PSI:** `{drift.get('max_psi', 'N/A')}` (`{drift.get('overall_status', 'N/A')}`)\n"
                f"- **Live API Logged Events:** `{mon.get('total_events', 'API offline')}`"
            )

    return "\n\n".join(lines)


def _call_llm_completion(
    mode: str,
    api_key: str,
    model_name: str | None,
    messages: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    tools = list_openai_tool_schemas()
    if mode == "llm_groq":
        from groq import Groq

        client = Groq(api_key=api_key)
        model = model_name or "llama-3.3-70b-versatile"
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0.1,
            max_tokens=1024,
        )
    else:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        model = model_name or "gpt-4o-mini"
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=0.1,
            max_tokens=1024,
        )

    msg = resp.choices[0].message
    parsed_calls: list[dict[str, Any]] = []
    for tc in getattr(msg, "tool_calls", None) or []:
        raw_args = tc.function.arguments or "{}"
        parsed_calls.append(
            {
                "id": tc.id,
                "name": tc.function.name,
                "arguments": json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args),
            }
        )
    return msg.content, parsed_calls


def build_cartiq_agent_graph() -> Any:
    """Compile the LangGraph StateGraph for CartIQ multi-step tool analytics."""

    def planner_node(state: CartIQAgentState) -> dict[str, Any]:
        mode = state["active_mode"]
        if mode in ("llm_groq", "llm_openai") and state.get("api_key"):
            try:
                content, calls = _call_llm_completion(
                    mode=mode,
                    api_key=str(state["api_key"]),
                    model_name=state.get("model_name"),
                    messages=state["llm_messages"],
                )
                if calls:
                    assistant_msg = {
                        "role": "assistant",
                        "content": content or "",
                        "tool_calls": [
                            {
                                "id": c["id"],
                                "type": "function",
                                "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
                            }
                            for c in calls
                        ],
                    }
                    return {
                        "llm_messages": [*state["llm_messages"], assistant_msg],
                        "pending_tool_calls": calls,
                    }
                return {
                    "pending_tool_calls": [],
                    "final_answer": content or "Completed analysis.",
                }
            except Exception as exc:  # noqa: BLE001 - graceful fallback on provider/network issue
                fallback_calls = _plan_deterministic_tools(state["question"])
                return {
                    "active_mode": "deterministic_router",
                    "pending_tool_calls": fallback_calls,
                    "tool_trace": [
                        *state["tool_trace"],
                        {
                            "tool_name": "llm_provider_fallback",
                            "ok": True,
                            "summary_text": f"Switched to deterministic router ({exc})",
                            "data": {"note": str(exc)},
                        },
                    ],
                }

        calls = _plan_deterministic_tools(state["question"])
        return {"pending_tool_calls": calls}

    def execute_tools_node(state: CartIQAgentState) -> dict[str, Any]:
        new_trace = list(state["tool_trace"])
        new_charts = list(state["charts"])
        new_tables = list(state["tables"])
        new_msgs = list(state["llm_messages"])

        for call in state["pending_tool_calls"]:
            result = dispatch_tool(
                tool_name=call["name"],
                arguments=call.get("arguments", {}),
                api_base_url=state.get("api_base_url"),
            )
            new_trace.append(
                {
                    "tool_name": result["tool_name"],
                    "arguments": call.get("arguments", {}),
                    "ok": result["ok"],
                    "summary_text": result["summary_text"],
                    "data": result["data"],
                }
            )
            if result.get("charts"):
                new_charts.extend(result["charts"])
            if result.get("table_rows"):
                new_tables.append(result["table_rows"])
            if state["active_mode"] in ("llm_groq", "llm_openai"):
                new_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": result["summary_text"][:6000],
                    }
                )

        return {
            "tool_trace": new_trace,
            "charts": new_charts,
            "tables": new_tables,
            "llm_messages": new_msgs,
            "pending_tool_calls": [],
            "iterations": state["iterations"] + 1,
        }

    def synthesizer_node(state: CartIQAgentState) -> dict[str, Any]:
        if state.get("final_answer"):
            return {}
        return {"final_answer": _format_deterministic_answer(state["question"], state["tool_trace"])}

    def route_after_planner(state: CartIQAgentState) -> str:
        if state.get("pending_tool_calls"):
            return "execute_tools"
        return END

    def route_after_tools(state: CartIQAgentState) -> str:
        if state["active_mode"] in ("llm_groq", "llm_openai") and state["iterations"] < 4:
            return "planner"
        return "synthesizer"

    graph = StateGraph(CartIQAgentState)
    graph.add_node("planner", planner_node)
    graph.add_node("execute_tools", execute_tools_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.set_entry_point("planner")
    graph.add_conditional_edges("planner", route_after_planner, {"execute_tools": "execute_tools", END: END})
    graph.add_conditional_edges(
        "execute_tools",
        route_after_tools,
        {"planner": "planner", "synthesizer": "synthesizer"},
    )
    graph.add_edge("synthesizer", END)
    return graph.compile()


_COMPILED_GRAPH = None


def get_compiled_agent_graph() -> Any:
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_cartiq_agent_graph()
    return _COMPILED_GRAPH


def run_agent_turn(
    question: str,
    history: list[dict[str, str]] | None = None,
    provider: str = "auto",
    api_key: str | None = None,
    model_name: str | None = None,
    api_base_url: str | None = None,
) -> dict[str, Any]:
    """Run one conversational turn through the CartIQ LangGraph workflow."""
    active_mode, resolved_key = _resolve_provider_and_key(provider, api_key)
    msgs: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for item in (history or [])[-6:]:
        if item.get("role") in ("user", "assistant") and item.get("content"):
            msgs.append({"role": item["role"], "content": item["content"]})
    msgs.append({"role": "user", "content": question})

    initial_state: CartIQAgentState = {
        "question": question,
        "history": history or [],
        "provider": provider,
        "api_key": resolved_key,
        "model_name": model_name,
        "api_base_url": api_base_url,
        "llm_messages": msgs,
        "pending_tool_calls": [],
        "tool_trace": [],
        "charts": [],
        "tables": [],
        "final_answer": "",
        "active_mode": active_mode,
        "iterations": 0,
    }
    compiled = get_compiled_agent_graph()
    result = compiled.invoke(initial_state)
    return {
        "answer": result["final_answer"],
        "mode": result["active_mode"],
        "tool_trace": result["tool_trace"],
        "charts": result["charts"],
        "tables": result["tables"],
    }
