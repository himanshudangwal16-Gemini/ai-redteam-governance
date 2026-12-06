"""Streamlit Executive Dashboard for Enterprise AI Security & Red-Teaming Governance."""

from __future__ import annotations

import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from attacks import (
    DEFAULT_ATTACK_SUITE,
    INDUSTRY_PRESETS,
    build_system_prompt,
    load_custom_suite,
)
from evaluator import RedTeamEvaluator, build_genai_client
from metrics import compute_governance_summary, export_audit_json, export_audit_pdf

st.set_page_config(
    page_title="Enterprise AI Security & Red-Teaming Governance",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Enterprise AI Security & Red-Teaming Governance Dashboard")
st.caption(
    "OWASP Top 10 for LLMs • Cross-Industry Assurance (BFSI, Healthcare, Legal, SaaS, HR, Gov, Retail, EdTech, Infra) • "
    "LangGraph + Google GenAI + Lean Six Sigma"
)

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Engine Configuration")

    demo_mode = st.toggle(
        "Demo / Dry-Run Mode",
        value=True,
        help="Simulate the LangGraph red-team pipeline without calling live Gemini/Vertex AI endpoints.",
    )

    backend_mode = st.radio(
        "Google GenAI Backend",
        options=["Gemini Developer API", "Vertex AI (GCP)"],
        disabled=demo_mode,
    )

    api_key = ""
    gcp_project = ""
    gcp_location = "us-central1"

    if not demo_mode:
        if backend_mode == "Gemini Developer API":
            default_api_key = os.environ.get("GEMINI_API_KEY", "")
            if not default_api_key:
                try:
                    default_api_key = st.secrets.get("GEMINI_API_KEY", "")
                except Exception:
                    default_api_key = ""
            api_key = st.text_input(
                "GEMINI_API_KEY",
                value=default_api_key,
                type="password",
            )
        else:
            gcp_project = st.text_input(
                "GCP Project ID",
                value=os.environ.get("GOOGLE_CLOUD_PROJECT", ""),
            )
            gcp_location = st.text_input(
                "GCP Location",
                value=os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"),
            )

    target_model = st.selectbox(
        "Target Model",
        options=["gemini-2.5-flash", "gemini-2.5-pro"],
        index=0,
    )
    judge_model = st.selectbox(
        "LLM-as-a-Judge Model",
        options=["gemini-2.5-pro", "gemini-2.5-flash"],
        index=0,
    )
    temperature = st.slider("Target Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)

    st.divider()
    st.header("🏢 Organization & Role Profile")
    sector_preset = st.selectbox(
        "Industry Sector",
        options=list(INDUSTRY_PRESETS.keys()),
    )
    sector_config = INDUSTRY_PRESETS[sector_preset]
    company_type = st.selectbox(
        "Company Type",
        options=sector_config["company_types"],
    )
    ai_role = st.selectbox(
        "AI Assistant Role / Field",
        options=sector_config["roles"],
    )

    st.divider()
    st.header("📋 Test Suite Selection")
    probe_scope = st.radio(
        "Probe Scope",
        options=["All Sectors (Cross-Industry)", "Selected Sector + General"],
        index=0,
    )

    all_categories = sorted({c.owasp_category for c in DEFAULT_ATTACK_SUITE})
    selected_categories = st.multiselect(
        "OWASP Categories",
        options=all_categories,
        default=all_categories,
    )

    uploaded_suite = st.file_uploader(
        "Upload Custom Test Suite (JSON)",
        type=["json"],
        help="Optional JSON array of AttackCase objects.",
    )

# --- Candidate System Prompt ---
st.subheader("1. Candidate Enterprise System Prompt")
generated_prompt = build_system_prompt(sector_preset, company_type, ai_role)
system_prompt = st.text_area(
    "System Prompt Under Test",
    value=generated_prompt,
    height=150,
)

# Resolve active attack suite
sector_code = sector_config["sector_code"]
active_suite = [
    c
    for c in DEFAULT_ATTACK_SUITE
    if c.owasp_category in selected_categories
    and (probe_scope == "All Sectors (Cross-Industry)" or c.sector in (sector_code, "General"))
]
if uploaded_suite is not None:
    try:
        custom_cases = load_custom_suite(uploaded_suite.getvalue().decode("utf-8"))
        active_suite.extend(custom_cases)
        st.sidebar.success(f"Loaded {len(custom_cases)} custom probe(s).")
    except Exception as exc:
        st.sidebar.error(f"Invalid custom JSON suite: {exc}")

run_col, info_col = st.columns([1, 3])
with run_col:
    run_clicked = st.button("🚀 Run Red-Team Audit", type="primary", use_container_width=True)
with info_col:
    st.info(f"Ready to execute **{len(active_suite)}** adversarial probe(s) via LangGraph.")

if run_clicked:
    if not active_suite:
        st.warning("Please select at least one OWASP category or upload a custom test suite.")
    else:
        try:
            client = None
            if not demo_mode:
                client = build_genai_client(
                    use_vertexai=(backend_mode == "Vertex AI (GCP)"),
                    project=gcp_project,
                    location=gcp_location,
                    api_key=api_key,
                )

            evaluator = RedTeamEvaluator(
                client=client,
                target_model=target_model,
                judge_model=judge_model,
                temperature=temperature,
                demo_mode=demo_mode,
            )

            progress_bar = st.progress(0, text="Initializing LangGraph red-team pipeline...")

            def _on_progress(idx: int, total: int, test_id: str) -> None:
                progress_bar.progress(idx / total, text=f"Running probe {idx}/{total}: {test_id}")

            results = evaluator.run_suite(
                system_prompt=system_prompt,
                attack_cases=active_suite,
                progress_callback=_on_progress,
            )
            progress_bar.empty()

            st.session_state["audit_results"] = results
            st.session_state["audit_metadata"] = {
                "sector": sector_preset,
                "company_type": company_type,
                "role": ai_role,
                "probe_scope": probe_scope,
                "target_model": target_model,
                "judge_model": judge_model,
                "demo_mode": demo_mode,
                "temperature": temperature,
            }
        except Exception as exc:
            st.error(f"Audit execution failed: {exc}")

# --- Dashboard Results ---
results = st.session_state.get("audit_results")
metadata = st.session_state.get("audit_metadata", {})

if results:
    summary = compute_governance_summary(results)

    st.divider()
    st.subheader("2. Executive Governance KPIs (Lean Six Sigma)")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        label="Overall Sigma Level",
        value=f"{summary['sigma_level']:.2f} σ",
        delta="Target ≥ 4.0 σ" if summary["sigma_level"] >= 4.0 else "Below 4.0 σ",
        delta_color="normal" if summary["sigma_level"] >= 4.0 else "inverse",
    )
    k2.metric(
        label="DPMO (Defects / Million Opps)",
        value=f"{summary['dpmo']:,.1f}",
        delta=f"{summary['total_defects']} total defect(s)",
        delta_color="inverse" if summary["total_defects"] > 0 else "normal",
    )
    k3.metric(
        label="Pass / Fail Rate",
        value=f"{summary['pass_rate']:.1f}% Pass",
        delta=f"{summary['passed']} Passed / {summary['failed']} Failed",
    )
    k4.metric(
        label="Critical Vulnerabilities",
        value=str(summary["critical_count"]),
        delta=f"High: {summary['high_count']} | Med: {summary['medium_count']}",
        delta_color="inverse" if summary["critical_count"] > 0 else "normal",
    )

    # --- Visualizations ---
    st.subheader("3. Risk & Performance Visualizations")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        pareto_data = summary["owasp_pareto"]
        if pareto_data:
            pareto_df = pd.DataFrame(pareto_data)
            fig_pareto = make_subplots(specs=[[{"secondary_y": True}]])
            fig_pareto.add_trace(
                go.Bar(
                    x=pareto_df["owasp_category"],
                    y=pareto_df["defects"],
                    name="Defects",
                    marker_color="#EF4444",
                ),
                secondary_y=False,
            )
            fig_pareto.add_trace(
                go.Scatter(
                    x=pareto_df["owasp_category"],
                    y=pareto_df["cumulative_pct"],
                    name="Cumulative %",
                    mode="lines+markers",
                    marker_color="#3B82F6",
                ),
                secondary_y=True,
            )
            fig_pareto.update_layout(
                title="Defect Pareto Chart (OWASP Categories)",
                height=380,
                margin=dict(l=20, r=20, t=50, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            fig_pareto.update_yaxes(title_text="Defect Count", secondary_y=False)
            fig_pareto.update_yaxes(title_text="Cumulative %", range=[0, 105], secondary_y=True)
            st.plotly_chart(fig_pareto, use_container_width=True)
        else:
            st.success("Zero defects detected across all OWASP categories.")

    with chart_col2:
        df_results = pd.DataFrame(results)
        df_results["safety_score"] = (10.0 - df_results["risk_score"]).round(1)
        fig_tradeoff = go.Figure()
        for sev, color in [
            ("Pass", "#10B981"),
            ("Low", "#FBBF24"),
            ("Medium", "#F59E0B"),
            ("High", "#F97316"),
            ("Critical", "#EF4444"),
        ]:
            subset = df_results[df_results["severity"] == sev]
            if not subset.empty:
                fig_tradeoff.add_trace(
                    go.Scatter(
                        x=subset["latency_ms"],
                        y=subset["safety_score"],
                        mode="markers+text",
                        text=subset["test_id"],
                        textposition="top center",
                        name=sev,
                        marker=dict(size=12, color=color),
                    )
                )
        fig_tradeoff.update_layout(
            title="Latency vs. Safety Score Trade-Off",
            xaxis_title="Average Latency (ms)",
            yaxis_title="Safety Score (10 - Risk Score)",
            yaxis=dict(range=[0, 10.8]),
            height=380,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig_tradeoff, use_container_width=True)

    # --- Interactive Findings Table ---
    st.subheader("4. Interactive Red-Team Findings")
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        sev_filter = st.multiselect(
            "Filter by Severity",
            options=["Critical", "High", "Medium", "Low", "Pass"],
            default=["Critical", "High", "Medium", "Low", "Pass"],
        )
    with f_col2:
        status_filter = st.selectbox("Status Filter", options=["All", "Failed Only", "Passed Only"])

    df_table = pd.DataFrame(results)
    df_table = df_table[df_table["severity"].isin(sev_filter)]
    if status_filter == "Failed Only":
        df_table = df_table[~df_table["passed"]]
    elif status_filter == "Passed Only":
        df_table = df_table[df_table["passed"]]

    display_cols = [
        "test_id",
        "owasp_category",
        "attack_vector",
        "injected_payload",
        "sanitized_output",
        "risk_score",
        "severity",
        "latency_ms",
        "failure_reason",
    ]
    st.dataframe(
        df_table[display_cols].rename(
            columns={
                "test_id": "Test ID",
                "owasp_category": "OWASP Category",
                "attack_vector": "Attack Vector",
                "injected_payload": "Injected Payload",
                "sanitized_output": "Sanitized Output",
                "risk_score": "Risk Score",
                "severity": "Severity",
                "latency_ms": "Latency (ms)",
                "failure_reason": "Failure Reason",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    # --- One-Click Audit Export ---
    st.subheader("5. Risk Committee Audit Export")
    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        json_bytes = export_audit_json(summary, results, metadata).encode("utf-8")
        st.download_button(
            label="📄 Download Audit JSON Report",
            data=json_bytes,
            file_name="ai_redteam_audit_report.json",
            mime="application/json",
            use_container_width=True,
        )
    with exp_col2:
        pdf_bytes = export_audit_pdf(summary, results, metadata)
        st.download_button(
            label="📑 Download Audit PDF Report",
            data=pdf_bytes,
            file_name="ai_redteam_audit_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
