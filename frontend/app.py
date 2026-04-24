"""
MeshEval Streamlit frontend.

Run:  streamlit run frontend/app.py
Talks to the FastAPI backend at BACKEND_URL (defaults to localhost:8000).
"""

from __future__ import annotations

import json
import os
from typing import Any

import requests
import streamlit as st


BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="MeshEval",
    page_icon="▤",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Styling - editorial / technical / not generic AI dashboard
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Fraunces:opsz,wght@9..144,400;9..144,700;9..144,900&display=swap');

      html, body, [class*="css"]  {
        font-family: 'JetBrains Mono', monospace;
      }
      h1, h2, h3 {
        font-family: 'Fraunces', serif !important;
        font-weight: 900 !important;
        letter-spacing: -0.02em;
      }
      .mesh-hero {
        border-top: 2px solid #111;
        border-bottom: 2px solid #111;
        padding: 28px 0;
        margin-bottom: 24px;
      }
      .mesh-tag {
        font-size: 11px;
        letter-spacing: 0.2em;
        text-transform: uppercase;
        color: #666;
      }
      .mesh-badge {
        display: inline-block;
        padding: 2px 10px;
        border: 1px solid #111;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-right: 6px;
        color: #111;
      }
      .mesh-badge.high { background: #111; color: #fff; }
      .mesh-badge.low { background: #fff; color: #111; }
      .mesh-fail-card {
        border: 1px solid #111;
        padding: 16px;
        margin-bottom: 12px;
        background: #fafaf6;
      }
      .mesh-evidence {
        border-left: 3px solid #c0392b;
        padding-left: 12px;
        font-style: italic;
        color: #333;
        margin: 8px 0;
      }
      .mesh-score {
        font-family: 'Fraunces', serif;
        font-size: 96px;
        font-weight: 900;
        line-height: 1;
        letter-spacing: -0.04em;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Sidebar - load a sample or paste your own
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### MeshEval")
    st.markdown("<span class='mesh-tag'>Multi-agent failure detector</span>",
                unsafe_allow_html=True)
    st.write("")

    st.markdown("**Sample traces**")
    try:
        samples_resp = requests.get(f"{BACKEND_URL}/samples", timeout=5)
        samples = samples_resp.json().get("samples", [])
    except requests.RequestException:
        samples = []
        st.error("Cannot reach backend. Is it running on port 8000?")

    choice = st.selectbox("Pick a sample", ["(none)"] + samples)
    load_btn = st.button("Load sample", use_container_width=True)

    st.write("")
    st.markdown("**Backend**")
    st.code(BACKEND_URL, language="text")


# ---------------------------------------------------------------------------
# Initialize session state
# ---------------------------------------------------------------------------

if "user_intent" not in st.session_state:
    st.session_state.user_intent = ""
if "trace_json" not in st.session_state:
    st.session_state.trace_json = ""
if "report" not in st.session_state:
    st.session_state.report = None

if load_btn and choice != "(none)":
    try:
        resp = requests.get(f"{BACKEND_URL}/samples/{choice}", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        st.session_state.user_intent = data["user_intent"]
        st.session_state.trace_json = json.dumps(data["trace"], indent=2)
        st.session_state.report = None
    except requests.RequestException as e:
        st.error(f"Failed to load sample: {e}")


# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="mesh-hero">
      <div class="mesh-tag">Eval tool / v0.1</div>
      <h1 style="margin: 4px 0 0 0;">MeshEval</h1>
      <p style="margin: 4px 0 0 0; color: #555;">
        Catches the multi-agent failures your unit tests miss:
        handoff loss, task drift, premature closure.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown("#### Input")
    user_intent = st.text_input(
        "User intent",
        value=st.session_state.user_intent,
        placeholder="What did the user originally want?",
    )
    trace_json = st.text_area(
        "Trace (JSON array of turns)",
        value=st.session_state.trace_json,
        height=380,
        placeholder='[{"role":"user","content":"..."}, ...]',
    )
    run_btn = st.button("Run eval", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Run eval
# ---------------------------------------------------------------------------

if run_btn:
    try:
        trace = json.loads(trace_json) if trace_json.strip() else []
    except json.JSONDecodeError as e:
        st.error(f"Trace is not valid JSON: {e}")
        st.stop()

    if not user_intent.strip():
        st.error("Please enter a user intent.")
        st.stop()
    if not isinstance(trace, list) or not trace:
        st.error("Trace must be a non-empty JSON array.")
        st.stop()

    with st.spinner("Running two judges in parallel..."):
        try:
            resp = requests.post(
                f"{BACKEND_URL}/evaluate",
                json={
                    "trace_id": "adhoc",
                    "user_intent": user_intent,
                    "trace": trace,
                },
                timeout=120,
            )
            resp.raise_for_status()
            st.session_state.report = resp.json()
        except requests.RequestException as e:
            st.error(f"Eval failed: {e}")
            st.session_state.report = None


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

with right:
    st.markdown("#### Report")
    report: dict[str, Any] | None = st.session_state.report

    if report is None:
        st.markdown(
            "<div style='color:#888; padding: 40px 0;'>"
            "Load a sample or paste a trace, then click Run eval."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        score = report.get("overall_score", 0.0)
        score_pct = int(round(score * 100))
        score_color = "#2c7a3e" if score >= 0.75 else "#b37400" if score >= 0.4 else "#b3261e"

        st.markdown(
            f"""
            <div style="display:flex; align-items:baseline; gap:16px; margin-bottom:8px;">
              <div class="mesh-score" style="color:{score_color};">{score_pct}</div>
              <div style="color:#666;">overall score / 100</div>
            </div>
            <div style="color:#333; margin-bottom: 20px;">{report.get("summary","")}</div>
            """,
            unsafe_allow_html=True,
        )

        failures = report.get("failures", [])
        if not failures:
            st.success("No failures detected.")
        else:
            st.markdown("**Flagged failures**")
            for f in failures:
                conf = f.get("confidence", "none")
                conf_class = "high" if conf == "high" else "low"
                st.markdown(
                    f"""
                    <div class="mesh-fail-card">
                      <div>
                        <span class="mesh-badge {conf_class}">{conf} conf</span>
                        <span class="mesh-badge">{f.get("failure_type","")}</span>
                        <span class="mesh-badge">turn {f.get("turn_index","")}</span>
                        <span class="mesh-badge">{f.get("severity","")}</span>
                      </div>
                      <div class="mesh-evidence">&ldquo;{f.get("evidence","")}&rdquo;</div>
                      <div><b>Why:</b> {f.get("explanation","")}</div>
                      <div><b>Fix:</b> {f.get("suggested_fix","")}</div>
                      <div style="font-size:11px; color:#888; margin-top:6px;">
                        Gemini flagged: {f.get("gemini_agreed")} &nbsp;|&nbsp;
                        Groq flagged: {f.get("groq_agreed")}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with st.expander("Raw JSON"):
            st.json(report)
