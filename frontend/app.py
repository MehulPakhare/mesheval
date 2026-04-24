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

# ---------------------------------------------------------------------------
# Trace normalization: code-first, LLM fallback
# ---------------------------------------------------------------------------

GREETING_PATTERNS = {
    "hi", "hey", "hello", "yo", "sup", "howdy", "hola",
    "good morning", "good afternoon", "good evening",
    "hi there", "hello there", "hey there",
}


def _looks_like_greeting(text: str) -> bool:
    cleaned = text.strip().lower().rstrip("!.?,")
    return len(cleaned) < 15 or cleaned in GREETING_PATTERNS


def _extract_intent(trace: list[dict]) -> str:
    """
    Pick the first user turn that looks like an actual request,
    skipping greetings and very short openers.
    """
    user_turns = [t for t in trace if t.get("role") == "user"]
    for turn in user_turns:
        content = turn.get("content", "").strip()
        if content and not _looks_like_greeting(content):
            return content
    # Fallback: use first user turn even if it's a greeting
    if user_turns:
        return user_turns[0].get("content", "").strip()
    return ""


def _code_normalize(raw: Any) -> list[dict] | None:
    """
    Try to extract a standard turn list from common shapes.
    Returns None if the shape is unrecognized (caller can fall back to LLM).
    """
    # Shape 1: MeshEval native {"user_intent": ..., "trace": [...]}
    if isinstance(raw, dict) and "trace" in raw and isinstance(raw["trace"], list):
        return _validate_turns(raw["trace"])

    # Shape 2: OpenAI style {"messages": [...]}
    if isinstance(raw, dict) and "messages" in raw and isinstance(raw["messages"], list):
        return _validate_turns(raw["messages"])

    # Shape 3: LangChain style {"chat_history": [...]} or similar
    for key in ("chat_history", "history", "conversation", "turns"):
        if isinstance(raw, dict) and key in raw and isinstance(raw[key], list):
            return _validate_turns(raw[key])

    # Shape 4: Raw list of turns
    if isinstance(raw, list):
        return _validate_turns(raw)

    # Shape 5: CrewAI-ish {"tasks": [{"agent": ..., "output": ...}]}
    if isinstance(raw, dict) and "tasks" in raw and isinstance(raw["tasks"], list):
        converted = []
        for t in raw["tasks"]:
            if isinstance(t, dict) and "output" in t:
                converted.append({
                    "role": "assistant",
                    "content": str(t["output"]),
                    "agent_name": t.get("agent") or t.get("agent_name"),
                })
        return converted if converted else None

    return None


def _validate_turns(turns: list) -> list[dict] | None:
    """
    Ensure each turn has at minimum a role and content. Returns a cleaned
    list or None if the data fails basic shape checks.
    """
    if not isinstance(turns, list) or not turns:
        return None
    cleaned = []
    for t in turns:
        if not isinstance(t, dict):
            return None
        role = t.get("role") or t.get("sender") or t.get("type")
        content = t.get("content") or t.get("message") or t.get("text")
        if not role or not content:
            return None
        # Normalize role names that some frameworks use
        role = {"human": "user", "ai": "assistant", "bot": "assistant"}.get(
            str(role).lower(), str(role).lower()
        )
        turn = {"role": role, "content": str(content)}
        agent = t.get("agent_name") or t.get("agent") or t.get("name")
        if agent:
            turn["agent_name"] = str(agent)
        cleaned.append(turn)
    return cleaned


def _llm_normalize(raw: Any) -> list[dict]:
    """
    Last-resort LLM normalization for unrecognized shapes.
    Calls the backend (which has Gemini access) to normalize.
    """
    resp = requests.post(
        f"{BACKEND_URL}/normalize",
        json={"raw": raw},
        timeout=60,
    )
    resp.raise_for_status()
    result = resp.json()
    turns = result.get("trace", [])
    validated = _validate_turns(turns)
    if validated is None:
        raise ValueError("LLM normalization returned an unusable shape.")
    return validated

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

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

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

    # choice = st.selectbox("Pick a sample", ["(none)"] + samples)
    # load_btn = st.button("Load sample", use_container_width=True)

    st.markdown("**Load a sample**")
    choice = st.selectbox(
        "Pick a sample",
        ["(none)"] + samples,
        label_visibility="collapsed",
    )
    load_btn = st.button("Load sample", use_container_width=True)

    st.write("")
    st.markdown("**Or upload your own**")
    uploaded = st.file_uploader(
        "Drop a conversation JSON",
        type=["json"],
        label_visibility="collapsed",
        key=f"uploader_{st.session_state.uploader_key}",
    )
    st.caption(
        "Handles OpenAI, LangChain, CrewAI, or MeshEval native format. "
        "Falls back to LLM normalization if the shape is unusual."
    )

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
        st.session_state.uploader_key += 1  # clears the file uploader widget
    except requests.RequestException as e:
        st.error(f"Failed to load sample: {e}")

elif uploaded is not None:
    try:
        raw = json.loads(uploaded.read().decode("utf-8"))

        # Try deterministic normalization first
        trace = _code_normalize(raw)
        normalization_method = "code"

        # Fall back to LLM only if code path fails
        if trace is None:
            with st.sidebar:
                with st.spinner("Unrecognized shape. Asking LLM to normalize..."):
                    trace = _llm_normalize(raw)
            normalization_method = "llm"

        intent = _extract_intent(trace)

        st.session_state.user_intent = intent
        st.session_state.trace_json = json.dumps(trace, indent=2)
        st.session_state.report = None

        method_label = (
            "Deterministic parser." if normalization_method == "code"
            else "LLM-assisted normalization (slower, less reliable)."
        )
        if intent:
            st.sidebar.success(
                f"Loaded {len(trace)} turns. {method_label} "
                "Intent auto-extracted. Edit if wrong."
            )
        else:
            st.sidebar.warning(
                f"Loaded {len(trace)} turns but no user message found. "
                "Please type an intent."
            )
    except json.JSONDecodeError as e:
        st.sidebar.error(f"Not valid JSON: {e}")
    except ValueError as e:
        st.sidebar.error(f"{e}")
    except Exception as e:
        st.sidebar.error(f"Upload failed: {e}")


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
