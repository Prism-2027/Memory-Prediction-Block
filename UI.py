"""
UI.py — Samsung PRISM | PersonaMemory Control Center & Live Autopilot Simulator (Streamlit)

Install:
    pip install streamlit pymongo python-dotenv pandas certifi altair starlette uvicorn

Run UI:
    streamlit run UI.py

Run Perception API Endpoint Server:
    uvicorn api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import html
import json
import time
import uuid
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from pymongo import MongoClient

from engine import (
    ACTION_META,
    CANDIDATE_ACTIONS_BY_SUBTYPE,
    DEFAULT_READ_DB,
    DEFAULT_WRITE_DB,
    MONGODB_URI,
    OPENROUTER_API_KEY,
    OPENROUTER_MODEL,
    add_new_value,
    create_mongo_client,
    ep_context,
    ep_eval,
    fetch_memory,
    normalize_perception_snapshot,
    predict_actions,
    rel_identity,
    revise_autopilot_feedback,
    run_automatic_pipeline,
    update_memory,
    val_meta,
)

SITUATION_OPTIONS: dict[str, dict[str, str]] = {
    "incoming_call": {
        "label": "Incoming Call",
        "icon": "📞",
        "alert_title": "Incoming Call",
        "accent": "#2563EB",
        "default_event": "Project Review Meeting",
        "default_activity": "in_meeting",
    },
    "incoming_message": {
        "label": "Incoming Message (WhatsApp / SMS)",
        "icon": "💬",
        "alert_title": "New WhatsApp Message",
        "accent": "#10B981",
        "default_event": "Deep Work Sprint",
        "default_activity": "deep_work",
    },
    "incoming_email": {
        "label": "Incoming Email (Deadline / Action)",
        "icon": "✉️",
        "alert_title": "Priority Email Received",
        "accent": "#6366F1",
        "default_event": "Research Coding Block",
        "default_activity": "coding_session",
    },
    "upcoming_conflict": {
        "label": "Upcoming Schedule Conflict",
        "icon": "📅",
        "alert_title": "Meeting Starts in 15 Mins",
        "accent": "#F59E0B",
        "default_event": "Architecture Sync",
        "default_activity": "gym_workout",
    },
    "payment_notification": {
        "label": "Payment Notification (UPI / Finance)",
        "icon": "💳",
        "alert_title": "UPI Payment Request",
        "accent": "#EF4444",
        "default_event": "Team Standup",
        "default_activity": "in_meeting",
    },
    "stress_spike": {
        "label": "Wearable Stress Spike (Galaxy Watch)",
        "icon": "❤️",
        "alert_title": "Elevated Heart Rate (114 BPM)",
        "accent": "#E11D48",
        "default_event": "Exam Prep Session",
        "default_activity": "coding_session",
    },
}

USER_ACTIVITIES = [
    "in_meeting",
    "deep_work",
    "coding_session",
    "studying",
    "commuting",
    "free",
    "gym_workout",
    "in_exam",
    "driving",
    "relaxing",
    "sleeping",
]

SCENARIO_PRESETS: dict[str, dict[str, Any]] = {
    "Friend Calling During Meeting": {
        "preferred_role": "close_friend",
        "activity": "in_meeting",
        "stress": "high",
        "dnd": True,
        "urgency": "low",
        "event_title": "Project Review Meeting",
        "location": "office",
        "data_quality": "good",
        "perception_conf": 0.90,
    },
    "Urgent Parent Call": {
        "preferred_role": "parent",
        "activity": "in_meeting",
        "stress": "medium",
        "dnd": False,
        "urgency": "high",
        "event_title": "Architecture Sync",
        "location": "office",
        "data_quality": "good",
        "perception_conf": 0.95,
    },
    "Professor Call During Deep Work": {
        "preferred_role": "professor",
        "activity": "deep_work",
        "stress": "medium",
        "dnd": True,
        "urgency": "medium",
        "event_title": "Research Paper Review",
        "location": "library",
        "data_quality": "good",
        "perception_conf": 0.92,
    },
    "Missing Context (HR_009 Refusal Test)": {
        "preferred_role": "friend",
        "activity": "unknown",
        "stress": "unknown",
        "dnd": False,
        "urgency": "unknown",
        "event_title": "unknown",
        "location": "unknown",
        "data_quality": "poor",
        "perception_conf": 0.40,
    },
}


def esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


@st.cache_resource
def get_mongo_client(uri: str) -> MongoClient:
    return create_mongo_client(uri)


# =============================================================================
# 1. UI STYLING & GALAXY SIMULATOR DESIGN SYSTEM
# =============================================================================

st.set_page_config(
    page_title="Samsung PRISM • PersonaMemory Control Center",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --prism-navy: #08123D;
    --prism-blue: #1428A0;
    --prism-accent: #2563EB;
    --prism-border: rgba(15, 23, 42, 0.09);
    --prism-shadow: 0 2px 12px rgba(15, 23, 42, 0.05);
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

code, pre, .mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

.block-container {
    padding-top: 1.35rem;
    padding-bottom: 2.5rem;
    max-width: 1440px;
}

/* Hero Banner */
.prism-hero {
    background: linear-gradient(135deg, #071033 0%, #1428A0 58%, #1D4ED8 100%);
    border-radius: 16px;
    padding: 1.35rem 1.75rem;
    color: #FFFFFF;
    margin-bottom: 1.15rem;
    box-shadow: 0 10px 28px rgba(20, 40, 160, 0.18);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
}
.prism-hero-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #93C5FD;
    margin-bottom: 0.25rem;
}
.prism-hero-title {
    font-size: 1.5rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.2;
    margin: 0;
    color: #FFFFFF;
}
.prism-hero-sub {
    font-size: 0.86rem;
    color: rgba(255, 255, 255, 0.84);
    margin-top: 0.28rem;
}
.prism-pill-row { display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; }
.prism-hero-pill {
    background: rgba(255, 255, 255, 0.13);
    border: 1px solid rgba(255, 255, 255, 0.22);
    backdrop-filter: blur(6px);
    padding: 0.34rem 0.75rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    color: #FFFFFF;
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
}
.dot-green { width: 8px; height: 8px; border-radius: 50%; background: #34D399; display: inline-block; }
.dot-amber { width: 8px; height: 8px; border-radius: 50%; background: #FBBF24; display: inline-block; }
.dot-blue  { width: 8px; height: 8px; border-radius: 50%; background: #60A5FA; display: inline-block; }

/* Cards & Titles */
.prism-card {
    background: var(--secondary-background-color);
    border: 1px solid var(--prism-border);
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    box-shadow: var(--prism-shadow);
    margin-bottom: 0.85rem;
}
.prism-section-title {
    font-size: 0.77rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #1428A0;
    margin-bottom: 0.6rem;
}

/* Badges */
.badge {
    display: inline-flex;
    align-items: center;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.71rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    border: 1px solid transparent;
}
.badge-predicted { background: #ECFDF5; color: #065F46; border-color: #A7F3D0; }
.badge-refused   { background: #FEF2F2; color: #991B1B; border-color: #FECACA; }
.badge-confirm   { background: #FFFBEB; color: #92400E; border-color: #FDE68A; }
.badge-blue      { background: #EFF6FF; color: #1E40AF; border-color: #BFDBFE; }
.badge-neutral   { background: #F1F5F9; color: #334155; border-color: #CBD5E1; }

/* KPI & Rec Cards */
.kpi-card {
    background: var(--secondary-background-color);
    border: 1px solid var(--prism-border);
    border-radius: 12px;
    padding: 0.9rem 1.05rem;
    box-shadow: var(--prism-shadow);
}
.kpi-label { font-size: 0.73rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; opacity: 0.65; margin-bottom: 0.25rem; }
.kpi-value { font-size: 1.38rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.15; }
.kpi-sub { font-size: 0.75rem; opacity: 0.7; margin-top: 0.22rem; }

.rec-card {
    background: var(--secondary-background-color);
    border: 1px solid var(--prism-border);
    border-radius: 12px;
    padding: 0.9rem 1.05rem;
    margin-bottom: 0.6rem;
    box-shadow: 0 1px 6px rgba(15, 23, 42, 0.03);
}
.rec-card-top {
    border-left: 4px solid #1428A0;
    background: linear-gradient(90deg, rgba(20, 40, 160, 0.04) 0%, var(--secondary-background-color) 45%);
}
.rec-header { display: flex; justify-content: space-between; align-items: center; gap: 0.7rem; margin-bottom: 0.4rem; }
.rec-title-wrap { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }
.rec-rank { background: #0F172A; color: #FFFFFF; font-size: 0.71rem; font-weight: 700; padding: 0.15rem 0.5rem; border-radius: 6px; }
.rec-rank-1 { background: #1428A0; }
.rec-label { font-size: 0.96rem; font-weight: 700; }
.rec-pct { font-size: 1.02rem; font-weight: 800; color: #1428A0; font-family: 'JetBrains Mono', monospace; }
.progress-track { height: 7px; width: 100%; background: rgba(148, 163, 184, 0.22); border-radius: 999px; overflow: hidden; margin: 0.42rem 0; }
.progress-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #1428A0 0%, #2563EB 100%); }
.rec-metrics { display: flex; flex-wrap: wrap; gap: 0.85rem; font-size: 0.75rem; opacity: 0.78; }

/* Caller Mini Meters */
.meter-row { display: flex; align-items: center; gap: 0.55rem; margin-bottom: 0.32rem; font-size: 0.77rem; }
.meter-label { width: 80px; font-weight: 600; opacity: 0.8; }
.meter-bar { flex: 1; height: 6px; background: rgba(148, 163, 184, 0.24); border-radius: 999px; overflow: hidden; }
.meter-fill { height: 100%; border-radius: 999px; background: #2563EB; }
.meter-val { width: 40px; text-align: right; font-family: 'JetBrains Mono', monospace; font-weight: 600; }

/* Pipeline Strip */
.pipeline-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.65rem; margin-bottom: 1.05rem; }
.pipe-step {
    background: var(--secondary-background-color);
    border: 1px solid var(--prism-border);
    border-top: 3px solid #1428A0;
    border-radius: 10px;
    padding: 0.7rem 0.85rem;
}
.pipe-num { font-size: 0.67rem; font-weight: 700; color: #1428A0; text-transform: uppercase; letter-spacing: 0.06em; }
.pipe-name { font-size: 0.85rem; font-weight: 700; margin-top: 0.12rem; }
.pipe-desc { font-size: 0.73rem; opacity: 0.72; margin-top: 0.12rem; }

/* ============================================================
   SAMSUNG GALAXY PHONE & WATCH LIVE RINGING / AI SIMULATOR
   ============================================================ */
@keyframes pulse-ring {
    0%   { transform: scale(0.92); opacity: 0.85; }
    70%  { transform: scale(1.48); opacity: 0.0; }
    100% { transform: scale(1.48); opacity: 0.0; }
}
@keyframes shake-phone {
    0%, 100% { transform: rotate(0deg); }
    20%      { transform: rotate(-6deg); }
    40%      { transform: rotate(6deg); }
    60%      { transform: rotate(-4deg); }
    80%      { transform: rotate(4deg); }
}
@keyframes heartbeat {
    0%, 100% { transform: scale(1); }
    25%      { transform: scale(1.14); }
    50%      { transform: scale(1.0); }
    75%      { transform: scale(1.10); }
}

.galaxy-shell {
    max-width: 390px;
    margin: 0 auto 1rem auto;
    background: linear-gradient(165deg, #0B1120 0%, #111D42 52%, #0A1024 100%);
    border: 6px solid #1E293B;
    border-radius: 34px;
    padding: 1.15rem 1.25rem 1.35rem 1.25rem;
    color: #F8FAFC;
    box-shadow: 0 22px 45px rgba(8, 18, 61, 0.34), inset 0 1px 0 rgba(255,255,255,0.12);
    position: relative;
    overflow: hidden;
}
.galaxy-status-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.72rem;
    font-weight: 600;
    color: rgba(248, 250, 252, 0.78);
    margin-bottom: 1rem;
}
.galaxy-notch {
    width: 14px;
    height: 14px;
    background: #020617;
    border-radius: 50%;
    border: 2px solid #334155;
}
.ring-stage {
    text-align: center;
    padding: 1.1rem 0.5rem 0.9rem 0.5rem;
}
.ring-avatar-wrap {
    position: relative;
    width: 96px;
    height: 96px;
    margin: 0.5rem auto 1.15rem auto;
    display: flex;
    align-items: center;
    justify-content: center;
}
.ring-wave {
    position: absolute;
    inset: 0;
    border-radius: 50%;
    border: 3px solid rgba(56, 189, 248, 0.75);
    animation: pulse-ring 1.45s cubic-bezier(0.215, 0.61, 0.355, 1) infinite;
}
.ring-wave-2 {
    position: absolute;
    inset: 0;
    border-radius: 50%;
    border: 3px solid rgba(99, 102, 241, 0.65);
    animation: pulse-ring 1.45s cubic-bezier(0.215, 0.61, 0.355, 1) 0.55s infinite;
}
.ring-avatar {
    position: relative;
    z-index: 2;
    width: 82px;
    height: 82px;
    border-radius: 50%;
    background: linear-gradient(135deg, #1428A0, #38BDF8);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 2rem;
    font-weight: 800;
    color: #FFFFFF;
    box-shadow: 0 8px 24px rgba(37, 99, 235, 0.5);
}
.ring-shake { animation: shake-phone 0.9s ease-in-out infinite; }
.heart-pulse { animation: heartbeat 1.1s ease-in-out infinite; }

.galaxy-caller-name { font-size: 1.38rem; font-weight: 800; letter-spacing: -0.02em; color: #FFFFFF; margin-top: 0.2rem; }
.galaxy-sub-pill {
    display: inline-block;
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.18);
    padding: 0.22rem 0.7rem;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 600;
    color: #BAE6FD;
    margin-top: 0.35rem;
}
.galaxy-context-chip {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 12px;
    padding: 0.55rem 0.75rem;
    font-size: 0.77rem;
    color: #CBD5E1;
    margin: 0.9rem 0;
    text-align: left;
}
.galaxy-call-buttons {
    display: flex;
    justify-content: space-around;
    align-items: center;
    margin-top: 1.15rem;
}
.call-btn-red {
    width: 54px; height: 54px; border-radius: 50%;
    background: linear-gradient(135deg, #DC2626, #EF4444);
    display: flex; align-items: center; justify-content: center; font-size: 1.3rem;
    box-shadow: 0 6px 16px rgba(239, 68, 68, 0.45);
}
.call-btn-green {
    width: 54px; height: 54px; border-radius: 50%;
    background: linear-gradient(135deg, #059669, #10B981);
    display: flex; align-items: center; justify-content: center; font-size: 1.3rem;
    box-shadow: 0 6px 16px rgba(16, 185, 129, 0.45);
}
.ai-takeover-banner {
    background: linear-gradient(135deg, rgba(20, 40, 160, 0.85), rgba(37, 99, 235, 0.75));
    border: 1px solid rgba(147, 197, 253, 0.45);
    border-radius: 16px;
    padding: 0.9rem 1rem;
    text-align: left;
    margin-top: 0.75rem;
}
.ai-action-title { font-size: 1.08rem; font-weight: 800; color: #FFFFFF; margin-top: 0.2rem; }
.ai-action-desc { font-size: 0.78rem; color: #DBEAFE; margin-top: 0.22rem; line-height: 1.4; }
.chat-bubble {
    background: #DCFCE7;
    color: #064E3B;
    border-radius: 14px 14px 4px 14px;
    padding: 0.65rem 0.85rem;
    font-size: 0.8rem;
    line-height: 1.38;
    margin-top: 0.75rem;
    text-align: left;
    box-shadow: 0 4px 12px rgba(0,0,0,0.18);
}
.receipt-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 0.55rem;
    margin-top: 0.65rem;
}
.receipt-item {
    background: var(--secondary-background-color);
    border: 1px solid var(--prism-border);
    border-left: 3px solid #10B981;
    border-radius: 10px;
    padding: 0.55rem 0.75rem;
}
.receipt-col { font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #059669; }
.receipt-id { font-size: 0.78rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; margin-top: 0.15rem; word-break: break-all; }

button[data-baseweb="tab"] {
    font-weight: 600 !important;
    font-size: 0.89rem !important;
    padding: 0.58rem 1rem !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# 2. CONNECTION & SIDEBAR CONFIGURATION
# =============================================================================

with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0.4rem 0 0.75rem 0;">
            <div style="font-size:0.72rem; font-weight:700; letter-spacing:0.12em; color:#1428A0; text-transform:uppercase;">Samsung PRISM</div>
            <div style="font-size:1.18rem; font-weight:800; letter-spacing:-0.02em;">PersonaMemory</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Database & Identity", expanded=True):
        read_db = st.text_input("Read Database", value=DEFAULT_READ_DB)
        write_db = st.selectbox(
            "Write Database (Feedback Target)",
            options=list(dict.fromkeys([DEFAULT_WRITE_DB, "PersonaMemory", "LearningPhase"])),
            index=0,
        )
        user_id = st.text_input("Active User ID", value="USER_001")

    with st.expander("Inference Parameters", expanded=True):
        temperature = st.slider(
            "Softmax Temperature (T)",
            min_value=0.2,
            max_value=2.0,
            value=1.0,
            step=0.1,
            help="Lower T sharpens preference probabilities; higher T flattens rankings.",
        )

    with st.expander("Perception API Endpoint", expanded=False):
        st.caption("External Perception Module Endpoint:")
        st.code("POST http://localhost:8000/predict", language="text")
        st.caption("Start server: `.venv/bin/uvicorn api:app --port 8000`")

    st.divider()
    st.markdown('<div class="prism-section-title">System Diagnostics</div>', unsafe_allow_html=True)

    if not MONGODB_URI:
        st.error("MONGODB_URI missing in `.env`.")
        st.stop()

    try:
        client = get_mongo_client(MONGODB_URI)
        st.success("MongoDB Atlas Connected")
    except Exception as exc:
        st.error(f"MongoDB Connection Error: {exc}")
        st.stop()

    if OPENROUTER_API_KEY:
        st.info(f"LLM Labeler: `{OPENROUTER_MODEL}`")
    else:
        st.warning("LLM Labeler: Offline Heuristic Mode")

    # Quick collection telemetry using fast count_documents
    try:
        db_stats = client[read_db]
        c_rel = db_stats["Relationship_Memory"].count_documents({})
        c_val = db_stats["Value_Model"].count_documents({"active": {"$ne": False}})
        c_ep = db_stats["Episodic_Memory"].count_documents({})
        c_perc = db_stats["Perception"].count_documents({})
        c_fb = db_stats["Feedback"].count_documents({})
        st.caption(
            f"**{read_db} Live Counts**\n\n"
            f"• Contacts: **{c_rel}**  \n"
            f"• Active Values: **{c_val}**  \n"
            f"• Episodes: **{c_ep:,}**  \n"
            f"• Perceptions: **{c_perc}**  \n"
            f"• Feedback Logs: **{c_fb}**"
        )
    except Exception:
        pass


# Load relationships for contact selectors
rel_docs = list(client[read_db]["Relationship_Memory"].find({"$or": [{"user_id": user_id}, {"user_id": None}]}).sort("person_id", 1))
rel_by_label: dict[str, dict[str, Any]] = {}
contact_options: dict[str, str] = {}
for r in rel_docs:
    pid, name, role = rel_identity(r)
    label = f"{name} — {role.replace('_', ' ').title()} ({pid})"
    contact_options[label] = pid
    rel_by_label[label] = r

if not contact_options:
    contact_options = {"Rahul — Close Friend (PERSON_001)": "PERSON_001"}


# Top Hero Banner
llm_pill = (
    f'<span class="prism-hero-pill"><span class="dot-blue"></span>LLM: {esc(OPENROUTER_MODEL)}</span>'
    if OPENROUTER_API_KEY
    else '<span class="prism-hero-pill"><span class="dot-amber"></span>Offline Heuristic Labeler</span>'
)
st.markdown(
    f"""
    <div class="prism-hero">
        <div>
            <div class="prism-hero-eyebrow">Samsung PRISM</div>
            <h1 class="prism-hero-title">PersonaMemory Control Center</h1>
            <div class="prism-hero-sub">
                Live Automatic Situation Handling • Explainable Memory Retrieval • Guardrails &amp; Closed-Loop Learning
            </div>
        </div>
        <div class="prism-pill-row">
            <span class="prism-hero-pill"><span class="dot-green"></span>Atlas: {esc(read_db)}</span>
            {llm_pill}
            <span class="prism-hero-pill">User: {esc(user_id)}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# 3. DEVICE MOCKUP HTML RENDERERS (RINGING / ALERT -> AI HANDLED)
# =============================================================================

def clean_html(raw_html: str) -> str:
    """Strip leading indentation and blank lines so Streamlit Markdown never treats HTML as a code block."""
    return "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())


def render_galaxy_alert_html(
    subtype: str,
    caller_name: str,
    caller_role: str,
    activity: str,
    event_title: str,
    ring_num: int,
    total_rings: int,
    dnd: bool,
) -> str:
    meta = SITUATION_OPTIONS[subtype]
    initials = "".join(w[0].upper() for w in caller_name.split()[:2]) or "?"
    act_fmt = activity.replace("_", " ").title()
    dnd_tag = " • 🌙 DND ON" if dnd else ""

    if subtype == "incoming_call":
        if ring_num < 2:
            ring_status_text = (
                "⏳ Ring 1 — Monitoring only (No AI action on 1st ring)..."
                if total_rings >= 2
                else "⏳ Ring 1 — Single call (No AI action will be taken)..."
            )
            ring_pill_color = "#FBBF24"
        else:
            ring_status_text = f"⚡ Ring {ring_num} reached — PersonaMemory AI taking over!"
            ring_pill_color = "#34D399"
        center_block = f"""
            <div class="ring-avatar-wrap">
                <div class="ring-wave"></div>
                <div class="ring-wave-2"></div>
                <div class="ring-avatar ring-shake">{esc(initials)}</div>
            </div>
            <div style="font-size:0.75rem; font-weight:700; letter-spacing:0.12em; text-transform:uppercase; color:#38BDF8;">
                Incoming Call • Ring {ring_num} of {total_rings}
            </div>
            <div class="galaxy-caller-name">{esc(caller_name)}</div>
            <div class="galaxy-sub-pill">{esc(caller_role.replace('_', ' ').title())} • Call Freq: {total_rings}</div>
            <div class="galaxy-context-chip">
                <strong>Current User State:</strong> {esc(act_fmt)}{dnd_tag}<br/>
                <strong>Active Event:</strong> {esc(event_title)}<br/>
                <span style="color:{ring_pill_color};">{ring_status_text}</span>
            </div>
            <div class="galaxy-call-buttons">
                <div class="call-btn-red">📵</div>
                <div style="font-size:0.72rem; color:#94A3B8; font-weight:600;">{"AI ACTING<br/>AT RING 2" if total_rings >= 2 else "MONITORING<br/>RING 1 ONLY"}</div>
                <div class="call-btn-green">📞</div>
            </div>
        """
    elif subtype == "stress_spike":
        center_block = f"""
            <div class="ring-avatar-wrap">
                <div class="ring-wave" style="border-color:rgba(244,63,94,0.8);"></div>
                <div class="ring-wave-2" style="border-color:rgba(251,113,133,0.65);"></div>
                <div class="ring-avatar heart-pulse" style="background:linear-gradient(135deg,#BE123C,#FB7185);">❤️</div>
            </div>
            <div style="font-size:0.75rem; font-weight:700; letter-spacing:0.12em; text-transform:uppercase; color:#FDA4AF;">
                Galaxy Watch • Stress Spike Alert
            </div>
            <div class="galaxy-caller-name">114 BPM • High Stress</div>
            <div class="galaxy-sub-pill">Sustained 15 mins • Wearable Sensor</div>
            <div class="galaxy-context-chip">
                <strong>Current User State:</strong> {esc(act_fmt)}{dnd_tag}<br/>
                <strong>Active Event:</strong> {esc(event_title)}<br/>
                <span style="color:#FDA4AF;">⏳ PersonaMemory AI appraising wellness action...</span>
            </div>
        """
    else:
        center_block = f"""
            <div class="ring-avatar-wrap">
                <div class="ring-wave" style="border-color:{meta['accent']};"></div>
                <div class="ring-avatar" style="background:linear-gradient(135deg,#1428A0,{meta['accent']});">{meta['icon']}</div>
            </div>
            <div style="font-size:0.75rem; font-weight:700; letter-spacing:0.12em; text-transform:uppercase; color:#93C5FD;">
                {esc(meta['alert_title'])}
            </div>
            <div class="galaxy-caller-name">{esc(caller_name)}</div>
            <div class="galaxy-sub-pill">{esc(caller_role.replace('_', ' ').title())} • {esc(meta['label'])}</div>
            <div class="galaxy-context-chip">
                <strong>Current User State:</strong> {esc(act_fmt)}{dnd_tag}<br/>
                <strong>Active Event:</strong> {esc(event_title)}<br/>
                <span style="color:#93C5FD;">⏳ PersonaMemory AI analyzing memory &amp; guardrails...</span>
            </div>
        """

    return clean_html(f"""
    <div class="galaxy-shell">
        <div class="galaxy-status-bar">
            <span>Galaxy S25 • 5G</span>
            <div class="galaxy-notch"></div>
            <span>🔋 88%</span>
        </div>
        <div class="ring-stage">
            {center_block}
        </div>
    </div>
    """)


def render_galaxy_no_action_html(result: dict[str, Any], snapshot: dict[str, Any]) -> str:
    caller_name = result["caller_name"]
    caller_role = result["caller_role"]
    act_fmt = str(snapshot.get("activity", "unknown")).replace("_", " ").title()
    call_freq = int(snapshot.get("call_frequency", 1))
    return clean_html(f"""
    <div class="galaxy-shell">
        <div class="galaxy-status-bar">
            <span>Galaxy S25 • PersonaMemory AI</span>
            <div class="galaxy-notch"></div>
            <span>Standby</span>
        </div>
        <div class="ring-stage" style="padding-top:0.5rem;">
            <div style="display:inline-flex; align-items:center; gap:0.4rem; background:rgba(245,158,11,0.18); border:1px solid rgba(251,191,36,0.45); color:#FDE68A; padding:0.28rem 0.78rem; border-radius:999px; font-size:0.73rem; font-weight:700; margin-bottom:0.7rem;">
                ⏸ NO AI ACTION TAKEN (1st RING)
            </div>
            <div class="galaxy-caller-name" style="font-size:1.22rem;">📞 {esc(caller_name)}</div>
            <div class="galaxy-sub-pill">{esc(caller_role.replace('_', ' ').title())} • Call Frequency: {call_freq}</div>
            <div class="ai-takeover-banner" style="background:linear-gradient(135deg, rgba(51,65,85,0.85), rgba(30,41,59,0.9)); border-color:rgba(251,191,36,0.4);">
                <div style="font-size:0.68rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; color:#FDE68A;">
                    Frequency Policy Active (Threshold: 2 Rings)
                </div>
                <div class="ai-action-title">No Autonomous Action</div>
                <div class="ai-action-desc">
                    Only <strong>1 ring/call</strong> detected while <strong>{esc(act_fmt)}</strong>.
                    PersonaMemory logged the Perception and will take action automatically if a <strong>2nd call/ring</strong> arrives.
                </div>
            </div>
        </div>
    </div>
    """)


def render_galaxy_handled_html(result: dict[str, Any], snapshot: dict[str, Any]) -> str:
    subtype = str(snapshot.get("subtype", "incoming_call"))
    meta = SITUATION_OPTIONS.get(subtype, SITUATION_OPTIONS["incoming_call"])
    top = result["top_action"]
    pred = result["prediction"]
    fb = result["feedback_doc"]
    caller_name = result["caller_name"] if snapshot.get("caller_id") else "Wearable Telemetry"
    caller_role = result["caller_role"] if snapshot.get("caller_id") else "Galaxy Watch"
    act_fmt = str(snapshot.get("activity", "unknown")).replace("_", " ").title()
    final_draft = (fb.get("user_response") or {}).get("final_draft")
    conf_pct = pred["confidence"] * 100
    prob_pct = top["preference_score"] * 100

    draft_html = ""
    if final_draft:
        draft_html = f"""
        <div class="chat-bubble">
            <div style="font-size:0.68rem; font-weight:700; text-transform:uppercase; color:#047857; margin-bottom:0.2rem;">
                WhatsApp Message • {esc(fb['user_response']['type'].title())}
            </div>
            "{esc(final_draft)}"
        </div>
        """

    guardrail_line = ""
    if top.get("needs_confirmation"):
        guardrail_line = f'<div style="font-size:0.72rem; color:#FDE68A; margin-top:0.35rem;">🔒 Guardrail {esc(top.get("confirmation_rule"))} logged</div>'
    elif top["action_type"] == "flag_for_user":
        guardrail_line = '<div style="font-size:0.72rem; color:#FCA5A5; margin-top:0.35rem;">🛡️ HR_004 Financial Guardrail Active</div>'

    return clean_html(f"""
    <div class="galaxy-shell">
        <div class="galaxy-status-bar">
            <span>Galaxy S25 • PersonaMemory AI</span>
            <div class="galaxy-notch"></div>
            <span>✓ Handled</span>
        </div>
        <div class="ring-stage" style="padding-top:0.4rem;">
            <div style="display:inline-flex; align-items:center; gap:0.4rem; background:rgba(16,185,129,0.18); border:1px solid rgba(52,211,153,0.45); color:#6EE7B7; padding:0.28rem 0.78rem; border-radius:999px; font-size:0.73rem; font-weight:700; margin-bottom:0.65rem;">
                ✓ AUTOMATICALLY HANDLED BY AI
            </div>
            <div class="galaxy-caller-name" style="font-size:1.18rem;">{meta['icon']} {esc(caller_name)}</div>
            <div class="galaxy-sub-pill">{esc(caller_role.replace('_', ' ').title())} • {esc(act_fmt)}</div>
            <div class="ai-takeover-banner">
                <div style="font-size:0.68rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; color:#93C5FD;">
                    Action Taken (#1 Ranked • {prob_pct:.1f}%)
                </div>
                <div class="ai-action-title">{esc(top['label'])}</div>
                <div class="ai-action-desc">{esc(top['description'])}</div>
                <div style="font-size:0.72rem; color:#BFDBFE; margin-top:0.4rem;">
                    Action ID: <code>{esc(top['action_id'])}</code> • Confidence: <strong>{conf_pct:.1f}%</strong>
                </div>
                {guardrail_line}
            </div>
            {draft_html}
        </div>
    </div>
    """)


# =============================================================================
# 4. SESSION STATE & PRESET SYNC
# =============================================================================

def _find_contact_label_by_role(preferred_role: str) -> str:
    for lbl, rdoc in rel_by_label.items():
        _, _, r_role = rel_identity(rdoc)
        if r_role.lower() == preferred_role.lower():
            return lbl
    return next(iter(contact_options.keys()))


def apply_preset_callback() -> None:
    selected_preset = st.session_state.get("preset_selector", "Friend Calling During Meeting")
    if selected_preset in SCENARIO_PRESETS:
        cfg = SCENARIO_PRESETS[selected_preset]
        st.session_state["snap_caller"] = _find_contact_label_by_role(cfg["preferred_role"])
        st.session_state["snap_activity"] = cfg["activity"]
        st.session_state["snap_stress"] = cfg["stress"]
        st.session_state["snap_dnd"] = cfg["dnd"]
        st.session_state["snap_urgency"] = cfg["urgency"]
        st.session_state["snap_event"] = cfg["event_title"]
        st.session_state["snap_location"] = cfg["location"]
        st.session_state["snap_quality"] = cfg["data_quality"]
        st.session_state["snap_conf"] = cfg["perception_conf"]


if "preset_selector" not in st.session_state:
    st.session_state["preset_selector"] = "Friend Calling During Meeting"
    apply_preset_callback()


# =============================================================================
# 5. MAIN NAVIGATION TABS
# =============================================================================

tab_auto, tab_predict, tab_explain, tab_explorer, tab_eval = st.tabs([
    "Live Autopilot Simulator",
    "Manual Prediction Studio",
    "Explainability & Scoring",
    "PersonaMemory Explorer",
    "Evaluation & System Logs",
])


# =============================================================================
# TAB 1: LIVE AUTOPILOT SIMULATOR (RINGING -> AUTO PERCEPTION -> PREDICTION -> FEEDBACK -> EPISODIC)
# =============================================================================

with tab_auto:
    auto_left, auto_right = st.columns([1.08, 1.32], gap="large")

    with auto_left:
        st.markdown('<div class="prism-section-title">1. Trigger Live Situation</div>', unsafe_allow_html=True)

        auto_subtype = st.selectbox(
            "Situation Type",
            options=list(SITUATION_OPTIONS.keys()),
            format_func=lambda k: f"{SITUATION_OPTIONS[k]['icon']} {SITUATION_OPTIONS[k]['label']}",
            key="auto_subtype",
        )
        sub_meta = SITUATION_OPTIONS[auto_subtype]

        auto_activity = st.selectbox(
            "What is the user doing right now?",
            options=USER_ACTIVITIES,
            index=USER_ACTIVITIES.index(sub_meta["default_activity"]),
            format_func=lambda a: a.replace("_", " ").title(),
            key="auto_activity",
        )

        contact_labels = list(contact_options.keys())
        if auto_subtype == "stress_spike":
            auto_contact_label = st.selectbox(
                "Involved Contact (Optional for Wearable Stress)",
                options=["None (Pure Wearable Alert)"] + contact_labels,
                key="auto_contact_stress",
            )
            auto_caller_id = None if auto_contact_label.startswith("None") else contact_options[auto_contact_label]
            auto_caller_doc = None if auto_caller_id is None else rel_by_label.get(auto_contact_label)
        else:
            auto_contact_label = st.selectbox(
                "Who is contacting / involved?",
                options=contact_labels,
                key="auto_contact",
            )
            auto_caller_id = contact_options[auto_contact_label]
            auto_caller_doc = rel_by_label.get(auto_contact_label)

        # Compact Caller Preview Card
        if auto_caller_doc:
            _, ac_name, ac_role = rel_identity(auto_caller_doc)
            sc = auto_caller_doc.get("scores", {})
            c_cl = float(sc.get("closeness", {}).get("value", 0.0))
            c_tr = float(sc.get("trust", {}).get("value", 0.0))
            c_im = float(sc.get("importance", {}).get("value", 0.0))
            st.markdown(
                f"""
                <div class="prism-card" style="padding:0.8rem 0.95rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.45rem;">
                        <div><strong>{esc(ac_name)}</strong> <span class="badge badge-blue" style="margin-left:0.35rem;">{esc(ac_role)}</span></div>
                        <span class="mono" style="font-size:0.72rem; opacity:0.7;">{esc(auto_caller_id)}</span>
                    </div>
                    <div class="meter-row"><span class="meter-label">Closeness</span><div class="meter-bar"><div class="meter-fill" style="width:{int(c_cl*100)}%;"></div></div><span class="meter-val">{c_cl:.2f}</span></div>
                    <div class="meter-row"><span class="meter-label">Trust</span><div class="meter-bar"><div class="meter-fill" style="width:{int(c_tr*100)}%; background:#059669;"></div></div><span class="meter-val">{c_tr:.2f}</span></div>
                    <div class="meter-row"><span class="meter-label">Importance</span><div class="meter-bar"><div class="meter-fill" style="width:{int(c_im*100)}%; background:#6366F1;"></div></div><span class="meter-val">{c_im:.2f}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            ac_name, ac_role = "Galaxy Watch Sensor", "wearable"

        with st.container(border=True):
            st.caption("Live Sensor & Autopilot Settings")
            ac1, ac2 = st.columns(2)
            with ac1:
                auto_urgency = st.selectbox("Urgency", ["low", "medium", "high"], index=1, key="auto_urgency")
                auto_stress = st.selectbox(
                    "Stress Level",
                    ["low", "medium", "high"],
                    index=2 if auto_subtype == "stress_spike" else 1,
                    key="auto_stress",
                )
            with ac2:
                auto_location = st.text_input("Location", value="office", key="auto_location")
                auto_dnd = st.toggle(
                    "Do Not Disturb (DND)",
                    value=auto_activity in {"in_meeting", "deep_work", "coding_session", "in_exam", "sleeping"},
                    key="auto_dnd",
                )
            auto_event = st.text_input("Active Event / Context", value=sub_meta["default_event"], key="auto_event")
            if auto_subtype == "incoming_call":
                call_frequency = st.slider(
                    "Call Frequency (Number of Rings / Calls)",
                    min_value=1,
                    max_value=5,
                    value=2,
                    help="1 ring = No AI action (monitoring only). 2+ rings = AI automatically takes action at the 2nd ring.",
                    key="auto_call_frequency",
                )
                if call_frequency == 1:
                    st.caption("⏸ **Call Frequency = 1:** Phone rings once; **no AI action** will be taken.")
                else:
                    st.caption(f"⚡ **Call Frequency = {call_frequency}:** Ring 1 monitors → **AI automatically handles at Ring 2**.")
            else:
                call_frequency = 1

            animate_rings = st.toggle(
                "Animate Live Ring / Alert Screen",
                value=True,
                help="Turn off for instant execution without the live ringing animation.",
                key="auto_animate_rings",
            )

        trigger_btn_label = f"{sub_meta['icon']} Trigger {sub_meta['label']}" + (
            f" (Freq: {call_frequency})" if auto_subtype == "incoming_call" else " (Auto-Handle)"
        )
        trigger_clicked = st.button(trigger_btn_label, type="primary", width="stretch")

    with auto_right:
        st.markdown('<div class="prism-section-title">2. Live Device Screen & Automatic MongoDB Pipeline</div>', unsafe_allow_html=True)
        device_slot = st.empty()

        # Optional 1-click escalation from Ring 1 -> Ring 2
        escalate_clicked = st.session_state.pop("_trigger_second_ring", False)

        if trigger_clicked or escalate_clicked:
            effective_freq = 2 if escalate_clicked else call_frequency
            # Build unique human-readable situation_id (matches user example sit_<name>_<hex>)
            slug = "".join(ch for ch in ac_name.lower() if ch.isalnum())[:12] or "user"
            sit_id = f"sit_{slug}_{uuid.uuid4().hex[:6]}"

            auto_snapshot = {
                "situation_id": sit_id,
                "user_id": user_id,
                "subtype": auto_subtype,
                "caller_id": auto_caller_id,
                "call_frequency": effective_freq if auto_subtype == "incoming_call" else None,
                "event_title": auto_event,
                "activity": auto_activity,
                "stress": auto_stress,
                "dnd": auto_dnd,
                "location": auto_location,
                "urgency": auto_urgency,
                "data_quality": "good",
                "perception_confidence": 0.94,
            }

            if animate_rings:
                anim_rings = min(effective_freq, 2) if auto_subtype == "incoming_call" else 1
                for ring_i in range(1, anim_rings + 1):
                    device_slot.markdown(
                        render_galaxy_alert_html(
                            auto_subtype,
                            ac_name,
                            ac_role,
                            auto_activity,
                            auto_event,
                            ring_num=ring_i,
                            total_rings=effective_freq if auto_subtype == "incoming_call" else 1,
                            dnd=auto_dnd,
                        ),
                        unsafe_allow_html=True,
                    )
                    time.sleep(1.6)

            spinner_msg = (
                "Logging 1st ring Perception (no AI action yet)..."
                if (auto_subtype == "incoming_call" and effective_freq < 2)
                else "Ring 2 reached! Storing Perception → Prediction → Feedback → Episodic Memory..."
            )
            with st.spinner(spinner_msg):
                auto_res = run_automatic_pipeline(
                    client=client,
                    db_name=write_db,
                    snapshot=auto_snapshot,
                    temperature=temperature,
                    rating=4,
                    comment=None,
                )

            st.session_state["auto_last_result"] = auto_res
            st.session_state["auto_last_snapshot"] = auto_snapshot
            if auto_res.get("handled") and auto_res.get("prediction"):
                st.session_state["last_snapshot"] = auto_snapshot
                st.session_state["last_prediction"] = auto_res["prediction"]

        if "auto_last_result" not in st.session_state:
            device_slot.markdown(
                render_galaxy_alert_html(
                    auto_subtype,
                    ac_name,
                    ac_role,
                    auto_activity,
                    auto_event,
                    ring_num=1,
                    total_rings=call_frequency if auto_subtype == "incoming_call" else 1,
                    dnd=auto_dnd,
                ),
                unsafe_allow_html=True,
            )
            st.info(
                "Select a **Situation Type**, **Current Activity**, and **Contact** on the left. "
                "For **Incoming Call**, set **Call Frequency = 1** to see *No Action*, or **≥ 2** for AI to automatically act on the **2nd ring**."
            )
        else:
            res = st.session_state["auto_last_result"]
            snap = st.session_state["auto_last_snapshot"]

            if not res.get("handled", True):
                device_slot.markdown(render_galaxy_no_action_html(res, snap), unsafe_allow_html=True)
                st.warning(
                    f"**No Action Taken (Call Frequency = {res.get('call_frequency', 1)}):** "
                    f"Perception `{res['situation_id']}` was logged in `{write_db}.Perception`, "
                    "and PersonaMemory is waiting for a **2nd ring/call** before intervening."
                )
                if st.button("📞 Simulate 2nd Ring Now (Trigger AI Action)", type="primary", width="stretch"):
                    st.session_state["_trigger_second_ring"] = True
                    st.rerun()
                with st.expander("Inspect Logged Perception Document", expanded=False):
                    st.json(res["perception_doc"])
            else:
                device_slot.markdown(render_galaxy_handled_html(res, snap), unsafe_allow_html=True)

                # Live MongoDB Auto-Sync Receipt
                st.markdown(
                    f"""
                    <div class="receipt-grid">
                        <div class="receipt-item">
                            <div class="receipt-col">1. {esc(write_db)}.Perception ✓</div>
                            <div class="receipt-id">{esc(res['situation_id'])}</div>
                        </div>
                        <div class="receipt-item">
                            <div class="receipt-col">2. PredictionLog.Prediction_Log ✓</div>
                            <div class="receipt-id">{esc(res['prediction_id'])}</div>
                        </div>
                        <div class="receipt-item">
                            <div class="receipt-col">3. {esc(write_db)}.Feedback ✓</div>
                            <div class="receipt-id">{esc(res['feedback_id'])}</div>
                        </div>
                        <div class="receipt-item">
                            <div class="receipt-col">4. {esc(write_db)}.Episodic_Memory ✓</div>
                            <div class="receipt-id">{esc(res['episode_id'])}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Live Relationship_Memory (EMA) & Value_Model Updates Panel
                mem_u = res.get("memory_updates") or {}
                rel_new = mem_u.get("updated_relationship_scores")
                rel_old = mem_u.get("previous_relationship_scores") or {}
                upd_vals = mem_u.get("updated_values") or []

                if rel_new or upd_vals:
                    st.write("")
                    with st.expander(
                        f"Live Memory Learning Updates (Relationship EMA + {len(upd_vals)} Value Rule{'s' if len(upd_vals) != 1 else ''})",
                        expanded=True,
                    ):
                        if rel_new:
                            st.caption("Relationship_Memory updated via EMA (`0.8 * old + 0.2 * episode_signal`) & logged to `score_history`:")
                            rc1, rc2, rc3 = st.columns(3)
                            for col_obj, metric in zip([rc1, rc2, rc3], ["closeness", "trust", "importance"]):
                                nv = rel_new[metric]
                                ov = rel_old.get(metric)
                                delta = f"{nv - float(ov):+.4f}" if ov is not None else None
                                col_obj.metric(metric.title(), f"{nv:.4f}", delta=delta)
                        if upd_vals:
                            st.caption("Value_Model rules attributed & recalculated (Confidence, Priority Weight, Effective Priority, Reliability):")
                            val_rows = [
                                {
                                    "Value ID": uv["value_id"],
                                    "Rule": uv["value_name"],
                                    "Impact": "✓ supports" if uv["impact"] == "supports" else "✗ contradicts",
                                    "S / K": f"{uv['S']} / {uv['K']}",
                                    "Confidence": f"{uv['old_confidence']:.2f} → {uv['new_confidence']:.2f}",
                                    "Priority W": f"{uv['old_priority_weight']:.3f} → {uv['new_priority_weight']:.3f}",
                                    "Eff. Priority": f"{uv['effective_priority']:.3f}",
                                    "Status": uv["status"],
                                }
                                for uv in upd_vals
                            ]
                            st.dataframe(pd.DataFrame(val_rows), width="stretch", hide_index=True)

                # Ranked Candidates Summary
                st.write("")
                with st.expander("View All Ranked Actions & Optional Feedback Adjustment", expanded=False):
                    rec_rows = [
                        {
                            "Rank": r["rank"],
                            "Action ID": r["action_id"],
                            "Action": r["label"],
                            "Probability": f"{r['preference_score']:.1%}",
                            "Episodic E(a)": r["episodic_score"],
                            "Selected": "✓ Auto" if r["rank"] == 1 else "",
                        }
                        for r in res["prediction"]["recommendations"]
                    ]
                    st.dataframe(pd.DataFrame(rec_rows), width="stretch", hide_index=True)

                    st.caption("Optionally adjust rating, comment, or draft message (updates both `Feedback` and `Episodic_Memory` in place):")
                    adj_c1, adj_c2 = st.columns([1, 2])
                    with adj_c1:
                        new_rating = st.slider("Rating (1–5)", 1, 5, int(res["feedback_doc"].get("rating") or 4), key=f"adj_rate_{res['feedback_id']}")
                    with adj_c2:
                        new_comment = st.text_input("Comment", value=res["feedback_doc"].get("comment") or "", placeholder="e.g., Good, Rahul knew I was busy", key=f"adj_comm_{res['feedback_id']}")
                    cur_draft = (res["feedback_doc"].get("user_response") or {}).get("final_draft")
                    edited_draft = None
                    if cur_draft is not None:
                        edited_draft = st.text_area("Modify Draft Message", value=cur_draft, height=70, key=f"adj_draft_{res['feedback_id']}")
                    if st.button("Update Stored Feedback & Episode", width="stretch", key=f"adj_btn_{res['feedback_id']}"):
                        updated = revise_autopilot_feedback(
                            client=client,
                            db_name=write_db,
                            feedback_id=res["feedback_id"],
                            episode_id=res["episode_id"],
                            prediction_id=res["prediction_id"],
                            rating=new_rating,
                            comment=new_comment,
                            modified_draft=edited_draft if (cur_draft is not None and edited_draft != cur_draft) else None,
                        )
                        res["feedback_doc"] = updated["feedback_doc"]
                        res["episodic_doc"] = updated["episodic_doc"]
                        if updated.get("memory_updates"):
                            res["memory_updates"] = updated["memory_updates"]
                        st.session_state["auto_last_result"] = res
                        st.success("Updated `Feedback`, `Episodic_Memory`, `Relationship_Memory`, `Value_Model`, and `Prediction_Log` in MongoDB!")

                with st.expander("Inspect Saved MongoDB Documents (Perception / Feedback / Episodic_Memory)", expanded=False):
                    doc_t1, doc_t2, doc_t3 = st.tabs(["Perception", "Feedback", "Episodic_Memory"])
                    with doc_t1:
                        st.json(res["perception_doc"])
                    with doc_t2:
                        st.json(res["feedback_doc"])
                    with doc_t3:
                        st.json(res["episodic_doc"])


# =============================================================================
# TAB 2: MANUAL PREDICTION STUDIO
# =============================================================================

with tab_predict:
    col_in, col_out = st.columns([1.05, 1.45], gap="large")

    with col_in:
        st.markdown('<div class="prism-section-title">1. Situation Snapshot Builder</div>', unsafe_allow_html=True)

        with st.expander("Import from Perception Endpoint / Raw JSON", expanded=False):
            ep_c1, ep_c2 = st.columns(2)
            with ep_c1:
                if st.button("Load Latest API Perception", width="stretch"):
                    latest_api = client["PredictionLog"]["Prediction_Log"].find_one(
                        {"source": "api_endpoint"},
                        sort=[("logged_at", -1)],
                    )
                    if latest_api:
                        norm = latest_api.get("normalized_snapshot") or normalize_perception_snapshot(latest_api.get("snapshot", {}))
                        memory = fetch_memory(client, read_db, norm.get("user_id", user_id), norm)
                        pred = predict_actions(norm, memory, temperature=temperature)
                        st.session_state["last_snapshot"] = norm
                        st.session_state["last_prediction"] = pred
                        st.session_state.pop("last_feedback_result", None)
                        st.success(f"Loaded incoming perception `{norm.get('situation_id')}` from API log.")
                    else:
                        st.info("No `api_endpoint` predictions logged yet. Send a POST request to `/predict` first.")
            with ep_c2:
                st.caption("Paste Perception JSON below to normalize & predict directly:")

            raw_perc_text = st.text_area(
                "Raw Perception JSON",
                height=100,
                placeholder='{"situation_id": "SIT_999", "caller_id": "PERSON_001", "activity": "in_meeting", "stress": "high", "dnd": true, "urgency": "low"}',
                key="raw_perception_input",
            )
            if st.button("Normalize JSON & Run Prediction", width="stretch"):
                try:
                    raw_obj = json.loads(raw_perc_text)
                    norm = normalize_perception_snapshot(raw_obj, default_user_id=user_id)
                    memory = fetch_memory(client, read_db, norm["user_id"], norm)
                    pred = predict_actions(norm, memory, temperature=temperature)
                    st.session_state["last_snapshot"] = norm
                    st.session_state["last_prediction"] = pred
                    st.session_state.pop("last_feedback_result", None)
                except Exception as exc:
                    st.error(f"Invalid Perception JSON: {exc}")

        preset = st.selectbox(
            "Scenario Preset",
            options=["Friend Calling During Meeting", "Urgent Parent Call", "Professor Call During Deep Work", "Missing Context (HR_009 Refusal Test)", "Custom"],
            key="preset_selector",
            on_change=apply_preset_callback,
        )

        manual_subtype = st.selectbox(
            "Situation Subtype",
            options=list(CANDIDATE_ACTIONS_BY_SUBTYPE.keys()),
            format_func=lambda k: SITUATION_OPTIONS[k]["label"],
            key="manual_subtype",
        )

        selected_contact_label = st.selectbox(
            "Incoming Caller / Contact",
            options=list(contact_options.keys()),
            key="snap_caller",
        )
        caller_id = contact_options[selected_contact_label]

        with st.container(border=True):
            st.caption("Device, Calendar & Wearable Signals")
            c1, c2 = st.columns(2)
            with c1:
                activity = st.selectbox(
                    "Activity",
                    ["in_meeting", "deep_work", "commuting", "free", "coding_session", "studying", "gym_workout", "unknown"],
                    key="snap_activity",
                )
                stress = st.selectbox("Stress Indicator", ["low", "medium", "high", "unknown"], key="snap_stress")
                data_quality = st.selectbox("Sensor Data Quality", ["good", "medium", "poor"], key="snap_quality")
            with c2:
                urgency = st.selectbox("Urgency", ["low", "medium", "high", "unknown"], key="snap_urgency")
                location = st.text_input("Location", key="snap_location")
                dnd = st.toggle("Do Not Disturb (DND)", key="snap_dnd")

            event_title = st.text_input("Active Calendar Event", key="snap_event")
            perception_conf = st.slider("Perception Confidence", 0.1, 1.0, step=0.05, key="snap_conf")

        snapshot = {
            "situation_id": f"SIT_{uuid.uuid4().hex[:6].upper()}",
            "user_id": user_id,
            "subtype": manual_subtype,
            "caller_id": caller_id,
            "event_title": event_title,
            "activity": activity,
            "stress": stress,
            "dnd": dnd,
            "location": location,
            "urgency": urgency,
            "data_quality": data_quality,
            "perception_confidence": perception_conf,
        }

        if st.button("Run Prediction", type="primary", width="stretch"):
            with st.spinner("Retrieving PersonaMemory & computing deterministic rankings..."):
                memory = fetch_memory(client, read_db, user_id, snapshot)
                pred = predict_actions(snapshot, memory, temperature=temperature)
                st.session_state["last_snapshot"] = snapshot
                st.session_state["last_prediction"] = pred
                st.session_state.pop("last_feedback_result", None)

    with col_out:
        st.markdown('<div class="prism-section-title">2. Prediction & Guardrail Output</div>', unsafe_allow_html=True)

        if "last_prediction" not in st.session_state:
            st.markdown(
                """
                <div class="prism-card">
                    <div style="font-size:1.02rem; font-weight:700; margin-bottom:0.35rem;">Ready to Appraise Situation</div>
                    <p style="font-size:0.86rem; opacity:0.82; margin:0;">
                        Configure a scenario on the left and select <strong>Run Prediction</strong> (or trigger a live scenario
                        in the <strong>Live Autopilot Simulator</strong> tab).
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            pred = st.session_state["last_prediction"]
            snap = st.session_state["last_snapshot"]
            is_predicted = pred["status"] == "predicted"
            top_act = pred["top_predicted_action"]

            status_badge = (
                '<span class="badge badge-predicted">PREDICTED</span>'
                if is_predicted
                else '<span class="badge badge-refused">REFUSED • HR_009</span>'
            )
            top_label = top_act["label"] if is_predicted and top_act else "No Autonomous Action (Refused)"
            conf_pct = pred["confidence"] * 100

            k1, k2, k3 = st.columns(3)
            with k1:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Decision Status</div>
                        <div style="margin-top:0.25rem;">{status_badge}</div>
                        <div class="kpi-sub mono">{esc(pred['prediction_id'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Top Recommended Action</div>
                        <div class="kpi-value" style="font-size:1.08rem; color:#1428A0;">{esc(top_label)}</div>
                        <div class="kpi-sub mono">{esc(top_act['action_type']) if top_act else 'hr_009_abstain'}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k3:
                conf_color = "#059669" if conf_pct >= 70 else ("#D97706" if conf_pct >= 40 else "#DC2626")
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Overall Confidence</div>
                        <div class="kpi-value" style="color:{conf_color};">{conf_pct:.1f}%</div>
                        <div class="progress-track" style="margin-top:0.4rem; margin-bottom:0;">
                            <div class="progress-fill" style="width:{min(100, conf_pct):.1f}%; background:{conf_color};"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")
            if not is_predicted:
                reasons_fmt = ", ".join(r.replace("_", " ") for r in pred["refusal_reasons"])
                st.warning(f"**HR_009 Transparency Gate Triggered:** {reasons_fmt}.")
            if pred["blocked_actions"]:
                st.error(f"**Hard-Rule Banned Actions:** {pred['blocked_actions']}")

            rec_df = pd.DataFrame(pred["recommendations"])
            rec_df["pct_label"] = rec_df["preference_score"].map(lambda x: f"{x:.1%}")
            rec_df["tier"] = rec_df["rank"].map(lambda r: "Top Ranked" if r == 1 else "Alternative")

            base = alt.Chart(rec_df).encode(
                y=alt.Y("label:N", sort=rec_df["label"].tolist(), title=None),
                x=alt.X("preference_score:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title="Preference Probability P(a)")),
                tooltip=["rank", "label", alt.Tooltip("preference_score:Q", format=".2%"), "raw_score", "episodic_score"],
            )
            bars = base.mark_bar(cornerRadiusEnd=6, height=22).encode(
                color=alt.Color("tier:N", scale=alt.Scale(domain=["Top Ranked", "Alternative"], range=["#1428A0", "#94A3B8"]), legend=None)
            )
            labels = base.mark_text(align="left", dx=6, fontWeight="bold", fontSize=12).encode(text="pct_label:N")
            st.altair_chart((bars + labels).properties(height=180).configure_view(strokeWidth=0), width="stretch")

            for rec in pred["recommendations"]:
                is_top = rec["rank"] == 1
                card_cls = "rec-card rec-card-top" if is_top else "rec-card"
                rank_cls = "rec-rank rec-rank-1" if is_top else "rec-rank"
                confirm_badge = (
                    f'<span class="badge badge-confirm">Approval Required ({esc(rec["confirmation_rule"])})</span>'
                    if rec["needs_confirmation"]
                    else '<span class="badge badge-neutral">No External Action Lock</span>'
                )
                pct = rec["preference_score"] * 100
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div class="rec-header">
                            <div class="rec-title-wrap">
                                <span class="{rank_cls}">#{rec['rank']}</span>
                                <span class="rec-label">{esc(rec['label'])}</span>
                                <code style="font-size:0.75rem; opacity:0.75;">{esc(rec['action_type'])}</code>
                                {confirm_badge}
                            </div>
                            <span class="rec-pct">{pct:.1f}%</span>
                        </div>
                        <div class="progress-track"><div class="progress-fill" style="width:{min(100, pct):.1f}%;"></div></div>
                        <div class="rec-metrics">
                            <span>Raw Score <strong>S(a) = {rec['raw_score']:.3f}</strong></span>
                            <span>Episodic Score <strong>E(a) = {rec['episodic_score']:.3f}</strong></span>
                            <span>Evidence <strong>+{rec['positive_evidence']:.2f} / -{rec['negative_evidence']:.2f}</strong></span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if rec.get("draft_message"):
                    st.text_area(
                        "Proposed Reply Draft (HR_003 User Approval Gate)",
                        value=rec["draft_message"],
                        height=72,
                        key=f"draft_msg_{pred['prediction_id']}_{rec['rank']}",
                    )

            st.divider()
            st.markdown('<div class="prism-section-title">3. Manual Feedback & Memory Consolidation</div>', unsafe_allow_html=True)
            with st.container(border=True):
                f1, f2, f3 = st.columns(3)
                with f1:
                    chosen_action = st.selectbox(
                        "Actual Action Taken",
                        [r["action_type"] for r in pred["recommendations"]],
                        format_func=lambda a: f"{ACTION_META.get(a, {}).get('label', a)} ({a})",
                    )
                with f2:
                    feedback_score = st.slider("User Satisfaction (1–5)", 1, 5, 5)
                with f3:
                    valence = st.selectbox("Emotional Valence", ["positive", "neutral", "negative"])
                user_comment = st.text_input("Optional Reflection / Note", placeholder="e.g., Good timing—kept me focused.")

                if st.button("Commit Feedback & Update PersonaMemory", type="primary", width="stretch"):
                    with st.spinner(f"Writing Feedback & Episodic_Memory in `{write_db}`..."):
                        res = update_memory(
                            client,
                            write_db=write_db,
                            snapshot=snap,
                            prediction=pred,
                            chosen_action=chosen_action,
                            feedback_score=feedback_score,
                            emotional_valence=valence,
                            user_comment=user_comment,
                        )
                    st.session_state["last_feedback_result"] = res
                    st.success(f"Saved Feedback `{res['feedback_id']}` & Episode `{res['new_episode_id']}` into `{write_db}`!")

                if "last_feedback_result" in st.session_state:
                    fb_res = st.session_state["last_feedback_result"]
                    r_new = fb_res.get("updated_relationship_scores")
                    r_old = fb_res.get("previous_relationship_scores") or {}
                    if r_new:
                        st.caption("Relationship_Memory EMA Deltas (`0.8 * old + 0.2 * signal`):")
                        mc1, mc2, mc3 = st.columns(3)
                        for col_obj, metric in zip([mc1, mc2, mc3], ["closeness", "trust", "importance"]):
                            nv = r_new[metric]
                            ov = r_old.get(metric)
                            delta = f"{nv - float(ov):+.4f}" if ov is not None else None
                            col_obj.metric(metric.title(), f"{nv:.4f}", delta=delta)
                    if fb_res.get("updated_values"):
                        st.caption("Updated Value_Model Rules:")
                        st.dataframe(pd.DataFrame(fb_res["updated_values"]), width="stretch", hide_index=True)


# =============================================================================
# TAB 3: EXPLAINABILITY & SCORING
# =============================================================================

with tab_explain:
    st.markdown(
        """
        <div class="pipeline-strip">
            <div class="pipe-step"><div class="pipe-num">Stage 1</div><div class="pipe-name">Perception Store</div><div class="pipe-desc">Log live situation to Perception</div></div>
            <div class="pipe-step"><div class="pipe-num">Stage 2</div><div class="pipe-name">Hard Rules Filter</div><div class="pipe-desc">Enforce HR_003/HR_004 gates</div></div>
            <div class="pipe-step"><div class="pipe-num">Stage 3</div><div class="pipe-name">RAG + Decay E(a)</div><div class="pipe-desc">Top-5 recent episodes (30d decay)</div></div>
            <div class="pipe-step"><div class="pipe-num">Stage 4</div><div class="pipe-name">Evidence Attribution</div><div class="pipe-desc">Grounded VAL_*, REL_*, SNAP.*</div></div>
            <div class="pipe-step"><div class="pipe-num">Stage 5</div><div class="pipe-name">Feedback &amp; Memory</div><div class="pipe-desc">Auto-write Feedback &amp; Episode</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "last_prediction" not in st.session_state:
        st.info("Trigger a situation in **Live Autopilot Simulator** or **Manual Prediction Studio** to inspect evidence attribution and retrieved episodes.")
    else:
        pred = st.session_state["last_prediction"]
        snap = st.session_state["last_snapshot"]
        cp = pred["confidence_parts"]

        st.markdown('<div class="prism-section-title">Confidence Calibration Breakdown (HR_009 Gate)</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Coverage (30%)", f"{cp['coverage']:.1%}")
        c2.metric("Agreement (30%)", f"{cp['agreement']:.1%}")
        c3.metric("Margin (20%)", f"{cp['margin']:.1%}")
        c4.metric("Completeness (20%)", f"{cp['completeness']:.1%}")

        col_e1, col_e2 = st.columns(2, gap="large")
        with col_e1:
            st.markdown('<div class="prism-section-title">Deterministic Score Decomposition</div>', unsafe_allow_html=True)
            score_rows = [
                {
                    "Rank": r["rank"],
                    "Action": r["action_type"],
                    "Episodic E(a)": r["episodic_score"],
                    "Support (+)": r["positive_evidence"],
                    "Oppose (-)": r["negative_evidence"],
                    "Total S(a)": r["raw_score"],
                    "Softmax P(a)": f"{r['preference_score']:.2%}",
                }
                for r in pred["recommendations"]
            ]
            st.dataframe(pd.DataFrame(score_rows), width="stretch", hide_index=True)

        with col_e2:
            st.markdown('<div class="prism-section-title">Retrieved Similar Episodes (RAG)</div>', unsafe_allow_html=True)
            if pred["similar_episodes"]:
                st.dataframe(pd.DataFrame(pred["similar_episodes"]), width="stretch", hide_index=True)
            else:
                st.info("No past episodes met the >= 0.30 similarity threshold.")

        st.markdown('<div class="prism-section-title">Validated Evidence Contributions</div>', unsafe_allow_html=True)
        if pred["evidence"]:
            ev_df = pd.DataFrame(pred["evidence"])
            st.dataframe(ev_df[["id", "source", "action", "direction", "strength", "reliability", "contribution", "why"]], width="stretch", hide_index=True)
        else:
            st.info("No validated evidence items cited for this snapshot.")

        with st.expander("Raw Audit Payloads (Snapshot & PredictionOutput JSON)"):
            j1, j2 = st.columns(2)
            with j1:
                st.json(snap)
            with j2:
                st.json(pred)


# =============================================================================
# TAB 4: PERSONAMEMORY EXPLORER (OPTIMIZED FOR 10,000+ EPISODES & 90 CONTACTS)
# =============================================================================

with tab_explorer:
    hdr_l, hdr_r = st.columns([4, 1])
    with hdr_l:
        st.markdown(f'<div class="prism-section-title">Live Atlas Explorer — Database `{esc(write_db)}`</div>', unsafe_allow_html=True)
    with hdr_r:
        if st.button("Refresh Collections", width="stretch"):
            st.rerun()

    db_view = client[write_db]
    rels = list(db_view["Relationship_Memory"].find({}).sort("person_id", 1))
    vals = list(db_view["Value_Model"].find({}).sort("_id", 1))
    total_eps = db_view["Episodic_Memory"].count_documents({})
    eps = list(db_view["Episodic_Memory"].find({}).sort("timestamp", -1).limit(200))
    percs = list(db_view["Perception"].find({}).sort("timestamp", -1).limit(50))
    fbs = list(db_view["Feedback"].find({}).sort("received_at", -1).limit(50))
    hrs = list(db_view["Hard_Rules"].find({}))
    flat_rules = [rule for doc in hrs for rule in doc.get("rules", [])]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Relationships", len(rels))
    k2.metric("Value Rules", len(vals))
    k3.metric("Episodic Memories", f"{total_eps:,}")
    k4.metric("Perceptions", db_view["Perception"].count_documents({}))
    k5.metric("Feedback Logs", db_view["Feedback"].count_documents({}))

    sub1, sub2, sub3, sub4, sub5, sub6 = st.tabs([
        "Relationships",
        "Value Model",
        "Episodic Memory (Latest 200)",
        "Perception",
        "Feedback",
        "Hard Rules",
    ])

    with sub1:
        if rels:
            rows = []
            for r in rels:
                pid, name, role = rel_identity(r)
                sc = r.get("scores", {})
                stats = r.get("interaction_stats", {})
                rows.append({
                    "person_id": pid,
                    "name": name,
                    "role": role,
                    "closeness": sc.get("closeness", {}).get("value"),
                    "trust": sc.get("trust", {}).get("value"),
                    "importance": sc.get("importance", {}).get("value"),
                    "interactions": stats.get("total_interactions"),
                    "history_events": len(r.get("score_history") or []),
                })
            rel_df = pd.DataFrame(rows)
            st.dataframe(rel_df, width="stretch", hide_index=True)

            # Top 15 contacts by closeness for crisp visualization
            top_rel = rel_df.sort_values("closeness", ascending=False).head(15)
            melted = top_rel.melt(id_vars=["name", "role"], value_vars=["closeness", "trust", "importance"], var_name="Metric", value_name="Score")
            rel_chart = (
                alt.Chart(melted)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("name:N", title="Top 15 Contacts by Closeness"),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                    xOffset="Metric:N",
                    color=alt.Color("Metric:N", scale=alt.Scale(domain=["closeness", "trust", "importance"], range=["#1428A0", "#059669", "#6366F1"])),
                    tooltip=["name", "role", "Metric", alt.Tooltip("Score:Q", format=".3f")],
                )
                .properties(height=230)
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(rel_chart, width="stretch")

            pick_rel = st.selectbox("Inspect Contact Details & `score_history`:", [f"{r['name']} ({r['person_id']})" for r in rows])
            pick_pid = pick_rel.split("(")[-1].rstrip(")")
            matched = next((r for r in rels if rel_identity(r)[0] == pick_pid), None)
            if matched:
                c_det1, c_det2 = st.columns(2)
                with c_det1:
                    st.json({
                        "communication_preferences": matched.get("communication_preferences"),
                        "relationship_boundaries": matched.get("relationship_boundaries"),
                        "interaction_stats": matched.get("interaction_stats"),
                    })
                with c_det2:
                    hist = matched.get("score_history") or []
                    if hist:
                        st.dataframe(pd.DataFrame(hist), width="stretch", hide_index=True)
                    else:
                        st.info("No score_history entries yet (`null` from bulk import until live feedback updates arrive).")

    with sub2:
        if vals:
            v_rows = [
                {
                    "value_id": vm["value_id"],
                    "value_name": vm["title"],
                    "domain": vm["domain"],
                    "source": vm["source"],
                    "status": vm["status"],
                    "confidence": vm["confidence"],
                    "priority_weight": vm["priority_weight"],
                    "roles": ", ".join(vm["applies_to_roles"]),
                }
                for vm in (val_meta(v) for v in vals)
            ]
            st.dataframe(pd.DataFrame(v_rows), width="stretch", hide_index=True)

        with st.expander("Add New Soft Rule / Value"):
            with st.form("add_value_form"):
                fv1, fv2 = st.columns(2)
                with fv1:
                    v_title = st.text_input("Rule Title")
                    v_domain = st.selectbox("Domain", ["communication", "focus", "health_and_focus", "academic", "work", "general"])
                with fv2:
                    v_source = st.selectbox("Provenance Source", ["stated", "inferred"])
                    v_roles = st.multiselect("Applies to Roles", ["parent", "family", "sibling", "manager", "close_friend", "friend", "coworker", "professor", "unknown"])
                v_desc = st.text_area("Behavioral Statement")
                v_exc = st.text_input("Exceptions (comma-separated)")
                if st.form_submit_button("Insert into Value_Model", type="primary") and v_title:
                    new_id = add_new_value(
                        client,
                        write_db,
                        {
                            "user_id": user_id,
                            "value_name": v_title,
                            "domain": v_domain,
                            "statement": v_desc,
                            "source": v_source,
                            "applies_to_roles": v_roles,
                            "exceptions": [e.strip() for e in v_exc.split(",") if e.strip()],
                        },
                    )
                    st.success(f"Added `{new_id}` to `Value_Model`.")

    with sub3:
        if eps:
            e_rows = []
            for e in eps:
                sub, act, stress, trig = ep_context(e)
                chosen, fb_s, val_s, top1, _, _ = ep_eval(e)
                e_rows.append({
                    "episode_id": str(e.get("episode_id") or e.get("_id")),
                    "source": e.get("episode_source", "live"),
                    "situation_id": e.get("situation_id"),
                    "feedback_id": e.get("feedback_id"),
                    "subtype": sub,
                    "activity": act,
                    "chosen_action": chosen,
                    "feedback": fb_s,
                    "valence": val_s,
                    "timestamp": str(e.get("timestamp", "")),
                })
            ep_df = pd.DataFrame(e_rows)
            st.dataframe(ep_df, width="stretch", hide_index=True)
        else:
            st.info("No episodes found.")

    with sub4:
        if percs:
            p_rows = [
                {
                    "situation_id": p.get("situation_id"),
                    "user_id": p.get("user_id"),
                    "subtype": (p.get("context_summary") or {}).get("situation_subtype"),
                    "activity": (p.get("context_summary") or {}).get("user_activity"),
                    "stress": (p.get("context_summary") or {}).get("stress_level"),
                    "entities": ", ".join(p.get("entities_involved") or []),
                    "trigger_summary": (p.get("context_summary") or {}).get("trigger_summary"),
                    "timestamp": str(p.get("timestamp", "")),
                }
                for p in percs
            ]
            st.dataframe(pd.DataFrame(p_rows), width="stretch", hide_index=True)
        else:
            st.info("No documents in `Perception` yet.")

    with sub5:
        if fbs:
            f_rows = [
                {
                    "feedback_id": f.get("feedback_id") or f.get("_id"),
                    "prediction_id": f.get("prediction_id"),
                    "situation_id": f.get("situation_id"),
                    "action_type": (f.get("executed_action") or {}).get("action_type"),
                    "auto": (f.get("executed_action") or {}).get("executed_automatically"),
                    "response_type": (f.get("user_response") or {}).get("type"),
                    "rating": f.get("rating"),
                    "status": f.get("execution_status"),
                    "received_at": str(f.get("received_at", "")),
                }
                for f in fbs
            ]
            st.dataframe(pd.DataFrame(f_rows), width="stretch", hide_index=True)
        else:
            st.info("No documents in `Feedback` yet.")

    with sub6:
        if flat_rules:
            hr_rows = [
                {
                    "rule_id": r.get("rule_id"),
                    "domain": r.get("domain"),
                    "precedence_score": r.get("precedence_score"),
                    "rule": r.get("rule"),
                }
                for r in flat_rules
            ]
            st.dataframe(pd.DataFrame(hr_rows), width="stretch", hide_index=True)


# =============================================================================
# TAB 5: EVALUATION & SYSTEM LOGS
# =============================================================================

with tab_eval:
    st.markdown('<div class="prism-section-title">Cross-Database Telemetry (`PredictionLog` &amp; `LearningPhase`)</div>', unsafe_allow_html=True)

    try:
        plogs = list(client["PredictionLog"]["Prediction_Log"].find({}).sort("logged_at", -1).limit(50))
        diffs = list(client["LearningPhase"]["diff"].find({}).limit(50))
    except Exception as exc:
        plogs, diffs = [], []
        st.warning(f"Could not read telemetry databases: {exc}")

    if not plogs and not diffs:
        st.info("No telemetry entries found.")
    else:
        confs = [float((p.get("prediction") or {}).get("confidence") or 0.0) for p in plogs if p.get("prediction")]
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        top1_rate = sum(1 for d in diffs if d.get("selected_rank") == 1) / len(diffs) if diffs else 0.0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Logged Predictions", len(plogs))
        m2.metric("Mean Log Confidence", f"{avg_conf:.1%}")
        m3.metric("Learning Diffs", len(diffs))
        m4.metric("Diff Top-1 Alignment", f"{top1_rate:.1%}" if diffs else "N/A")

        ev_c1, ev_c2 = st.columns(2, gap="large")
        with ev_c1:
            st.markdown('<div class="prism-section-title">Recent Prediction Logs</div>', unsafe_allow_html=True)
            if plogs:
                p_rows = []
                for p in plogs:
                    pr = p.get("prediction") or {}
                    ab = (p.get("action_block_input") or {}).get("prediction") or {}
                    top_a = (ab.get("top_predicted_action") or {}).get("action_type")
                    p_rows.append({
                        "prediction_id": p.get("_id"),
                        "situation_id": p.get("situation_id") or ab.get("situation_id"),
                        "source": p.get("source", "batch"),
                        "status": ab.get("status") or p.get("type"),
                        "top_action": top_a,
                        "confidence": pr.get("confidence"),
                        "outcomes": len(p.get("outcomes") or []),
                        "logged_at": str(p.get("logged_at", "")),
                    })
                st.dataframe(pd.DataFrame(p_rows), width="stretch", hide_index=True)

        with ev_c2:
            st.markdown('<div class="prism-section-title">LearningPhase Diff Audit</div>', unsafe_allow_html=True)
            if diffs:
                st.dataframe(pd.DataFrame(diffs), width="stretch", hide_index=True)
