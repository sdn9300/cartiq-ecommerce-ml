"""Page 5: CartIQ AI Analytics Copilot (LangGraph + Grounded SQL/ML Tools)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.graph import run_agent_turn  # noqa: E402
from app.ui_helpers import (  # noqa: E402
    inject_executive_theme,
    render_sidebar_api_status,
)

st.set_page_config(page_title="AI Analyst | CartIQ", page_icon="A", layout="wide")
inject_executive_theme()
client = render_sidebar_api_status()

st.title("CartIQ AI Analytics Copilot")
st.caption(
    "LangGraph conversational analytics agent grounded in verified evaluation reports, "
    "read-only DuckDB Gold/Silver Parquet SQL views (`gold_cart`, `gold_rec`, `dim_product`), "
    "and live FastAPI inference/SHAP/recommendation endpoints."
)

with st.expander("Agent Configuration (LLM Provider or Deterministic Offline Router)", expanded=False):
    c1, c2, c3 = st.columns(3)
    provider = c1.selectbox(
        "Execution Provider",
        ["auto", "deterministic", "groq", "openai"],
        help="`auto` uses GROQ_API_KEY / OPENAI_API_KEY if present, else deterministic tool router.",
    )
    model_name = c2.text_input(
        "Model Override (Optional)",
        value="",
        placeholder="e.g. llama-3.3-70b-versatile or gpt-4o-mini",
    )
    api_key_input = c3.text_input(
        "Session API Key (Ephemeral, Never Persisted)",
        type="password",
        value="",
    )

SUGGESTED_PROMPTS = [
    "Summarize holdout test metrics for Purchase Intent and Hybrid Recommender",
    "What are the top global TreeSHAP purchase intent drivers and feature ablations?",
    "Query Gold cart data: conversion rate by checkpoint T0-T10",
    "Inspect live API telemetry and val-vs-test PSI feature drift",
    "Score a high-intent session at T6 and explain drivers",
    "Recommend Top-10 next items using hybrid strategy",
]

st.markdown("**Quick Prompts**")
q_cols = st.columns(3)
queued_prompt = None
for idx, prompt_text in enumerate(SUGGESTED_PROMPTS):
    if q_cols[idx % 3].button(prompt_text, key=f"quick_prompt_{idx}", use_container_width=True):
        queued_prompt = prompt_text

if "agent_chat_messages" not in st.session_state:
    st.session_state["agent_chat_messages"] = []

for msg_idx, msg in enumerate(st.session_state["agent_chat_messages"]):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            for c_idx, fig in enumerate(msg.get("charts") or []):
                st.plotly_chart(fig, use_container_width=True, key=f"hist_chart_{msg_idx}_{c_idx}")
            for tbl in msg.get("tables") or []:
                if tbl:
                    st.dataframe(pd.DataFrame(tbl), use_container_width=True)
            if msg.get("tool_trace"):
                with st.expander(f"Tool Execution Trace ({msg.get('mode', 'router')})"):
                    for step in msg["tool_trace"]:
                        st.markdown(f"- **`{step['tool_name']}`** (ok=`{step['ok']}`) args=`{step.get('arguments')}`")
                        st.code(step.get("summary_text", "")[:1500], language="json")

user_input = st.chat_input(
    "Ask about CartIQ metrics, SHAP drivers, drift, live scoring, or write a SELECT SQL query on gold_cart..."
)
active_question = queued_prompt or user_input

if active_question:
    st.session_state["agent_chat_messages"].append({"role": "user", "content": active_question})
    with st.chat_message("user"):
        st.markdown(active_question)

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state["agent_chat_messages"][:-1]
    ]
    with st.chat_message("assistant"):
        with st.spinner("Running LangGraph analytical workflow..."):
            result = run_agent_turn(
                question=active_question,
                history=history,
                provider=provider,
                api_key=api_key_input or None,
                model_name=model_name.strip() or None,
                api_base_url=client.base_url,
            )
        st.markdown(result["answer"])
        for c_idx, fig in enumerate(result.get("charts") or []):
            st.plotly_chart(fig, use_container_width=True, key=f"live_chart_{len(st.session_state['agent_chat_messages'])}_{c_idx}")
        for tbl in result.get("tables") or []:
            if tbl:
                st.dataframe(pd.DataFrame(tbl), use_container_width=True)
        if result.get("tool_trace"):
            with st.expander(f"Tool Execution Trace ({result.get('mode')})"):
                for step in result["tool_trace"]:
                    st.markdown(f"- **`{step['tool_name']}`** (ok=`{step['ok']}`) args=`{step.get('arguments')}`")
                    st.code(step.get("summary_text", "")[:1500], language="json")

    st.session_state["agent_chat_messages"].append(
        {
            "role": "assistant",
            "content": result["answer"],
            "mode": result["mode"],
            "tool_trace": result["tool_trace"],
            "charts": result["charts"],
            "tables": result["tables"],
        }
    )
