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
from datetime import datetime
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
    build_action_parameters,
    create_mongo_client,
    ep_context,
    ep_eval,
    fetch_memory,
    log_prediction_event,
    next_situation_id,
    normalize_perception_snapshot,
    now_z,
    predict_actions,
    process_feedback_document,
    rel_identity,
    revise_autopilot_feedback,
    run_automatic_pipeline,
    run_prediction_phase,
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
   SAMSUNG GALAXY S25 (EXACT 9:16) LIVE RINGING & AI DISPLAY
   ============================================================ */
@keyframes ring-ripple {
    0%   { transform: scale(0.96); opacity: 0.78; }
    65%  { opacity: 0.22; }
    100% { transform: scale(1.82); opacity: 0; }
}
@keyframes phone-vibrate-smooth {
    /* Realistic 2.2s ring cadence: silky vibration burst, then calm pause */
    0%, 42%, 100% { transform: translate3d(0, 0, 0) rotate(0deg); }
    6%  { transform: translate3d(-1.5px, 0, 0) rotate(-3.5deg); }
    12% { transform: translate3d(1.5px, 0, 0) rotate(3.5deg); }
    18% { transform: translate3d(-1.5px, 0, 0) rotate(-3deg); }
    24% { transform: translate3d(1.5px, 0, 0) rotate(3deg); }
    30% { transform: translate3d(-1px, 0, 0) rotate(-2deg); }
    36% { transform: translate3d(1px, 0, 0) rotate(1.5deg); }
}
@keyframes ambient-aurora {
    0%   { transform: translate3d(-8%, -6%, 0) scale(1); opacity: 0.55; }
    50%  { transform: translate3d(8%, 6%, 0) scale(1.12); opacity: 0.85; }
    100% { transform: translate3d(-8%, -6%, 0) scale(1); opacity: 0.55; }
}
@keyframes accept-glow {
    0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55), 0 8px 20px rgba(16, 185, 129, 0.42); transform: scale(1); }
    50%      { box-shadow: 0 0 0 10px rgba(16, 185, 129, 0), 0 10px 26px rgba(16, 185, 129, 0.6); transform: scale(1.045); }
}
@keyframes heartbeat-smooth {
    0%, 100% { transform: scale(1); }
    14%      { transform: scale(1.13); }
    28%      { transform: scale(1); }
    42%      { transform: scale(1.09); }
    62%      { transform: scale(1); }
}
@keyframes screen-fade-up {
    0%   { opacity: 0; transform: translate3d(0, 12px, 0); }
    100% { opacity: 1; transform: translate3d(0, 0, 0); }
}
@keyframes ring-bar-sweep {
    0%   { transform: scaleX(0); }
    100% { transform: scaleX(1); }
}
@keyframes wait-beacon {
    0%, 100% { opacity: 0.45; transform: scale(0.92); }
    50%      { opacity: 1; transform: scale(1.15); }
}

.galaxy-hardware-wrap {
    position: relative;
    width: 342px;
    height: 608px;
    max-width: 100%;
    aspect-ratio: 9 / 16;
    margin: 0.15rem auto 1.05rem auto;
}
/* Hardware volume rocker & power button accents */
.galaxy-hardware-wrap::before {
    content: "";
    position: absolute;
    right: -4px;
    top: 122px;
    width: 3px;
    height: 62px;
    border-radius: 0 3px 3px 0;
    background: linear-gradient(180deg, #475569, #1E293B);
}
.galaxy-hardware-wrap::after {
    content: "";
    position: absolute;
    right: -4px;
    top: 204px;
    width: 3px;
    height: 36px;
    border-radius: 0 3px 3px 0;
    background: linear-gradient(180deg, #475569, #1E293B);
}

.galaxy-shell {
    width: 100%;
    height: 100%;
    box-sizing: border-box;
    background: linear-gradient(168deg, #060D24 0%, #0E1D4B 48%, #070E22 100%);
    border: 7px solid #182235;
    border-radius: 42px;
    padding: 0.85rem 1.15rem 0.72rem 1.15rem;
    color: #F8FAFC;
    box-shadow:
        0 26px 56px rgba(6, 13, 36, 0.42),
        0 0 0 1px rgba(148, 163, 184, 0.28),
        inset 0 1px 1px rgba(255, 255, 255, 0.14);
    position: relative;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.galaxy-shell.theme-stress {
    background: linear-gradient(168deg, #1B0710 0%, #3F0F24 48%, #12060D 100%);
}
.galaxy-shell.theme-waiting {
    background: linear-gradient(168deg, #061026 0%, #10285E 50%, #071127 100%);
}
.galaxy-shell.theme-handled {
    background: linear-gradient(168deg, #05181C 0%, #0B2E3B 50%, #061321 100%);
}
.galaxy-shell.theme-standby {
    background: linear-gradient(168deg, #0F1423 0%, #22233A 50%, #0C101C 100%);
}

.galaxy-ambient {
    position: absolute;
    inset: -30%;
    background: radial-gradient(circle at 50% 34%, rgba(56, 189, 248, 0.24), transparent 58%);
    pointer-events: none;
    animation: ambient-aurora 6.5s cubic-bezier(0.4, 0, 0.2, 1) infinite;
    will-change: transform, opacity;
}
.galaxy-shell.theme-stress .galaxy-ambient {
    background: radial-gradient(circle at 50% 34%, rgba(251, 113, 133, 0.28), transparent 58%);
}
.galaxy-shell.theme-handled .galaxy-ambient {
    background: radial-gradient(circle at 50% 34%, rgba(52, 211, 153, 0.22), transparent 58%);
}
.galaxy-shell.theme-standby .galaxy-ambient {
    background: radial-gradient(circle at 50% 34%, rgba(251, 191, 36, 0.18), transparent 58%);
}

.galaxy-status-bar {
    position: relative;
    z-index: 3;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    color: rgba(248, 250, 252, 0.88);
    padding: 0.05rem 0.25rem 0.35rem 0.25rem;
    flex-shrink: 0;
}
.galaxy-camera-hole {
    width: 12px;
    height: 12px;
    background: radial-gradient(circle at 38% 35%, #1E293B 0%, #020617 70%);
    border-radius: 50%;
    border: 1.5px solid rgba(148, 163, 184, 0.28);
    box-shadow: inset 0 0 3px rgba(56, 189, 248, 0.35);
}
.galaxy-status-right {
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
    font-size: 0.69rem;
    color: rgba(248, 250, 252, 0.85);
}
.galaxy-batt-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.06rem 0.34rem;
    border-radius: 5px;
    border: 1px solid rgba(248, 250, 252, 0.45);
    font-size: 0.64rem;
    font-weight: 700;
    line-height: 1.15;
}

.galaxy-body {
    position: relative;
    z-index: 2;
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    align-items: center;
    text-align: center;
    padding: 0.55rem 0.1rem 0.35rem 0.1rem;
    animation: screen-fade-up 0.42s cubic-bezier(0.16, 1, 0.3, 1) both;
    overflow-y: auto;
    scrollbar-width: none;
}
.galaxy-body::-webkit-scrollbar { display: none; }

.galaxy-top-block {
    width: 100%;
    padding-top: 0.35rem;
}
.galaxy-call-eyebrow {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #7DD3FC;
    margin-bottom: 0.35rem;
}
.galaxy-caller-name {
    font-size: 1.54rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #FFFFFF;
    line-height: 1.15;
}
.galaxy-sub-pill {
    display: inline-block;
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.16);
    backdrop-filter: blur(8px);
    padding: 0.22rem 0.72rem;
    border-radius: 999px;
    font-size: 0.71rem;
    font-weight: 600;
    color: #BAE6FD;
    margin-top: 0.42rem;
}

.ring-avatar-wrap {
    position: relative;
    width: 108px;
    height: 108px;
    margin: 0.75rem auto;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.ring-wave, .ring-wave-2, .ring-wave-3 {
    position: absolute;
    inset: 6px;
    border-radius: 50%;
    border: 2px solid rgba(56, 189, 248, 0.7);
    will-change: transform, opacity;
}
.ring-wave   { animation: ring-ripple 2.1s cubic-bezier(0.16, 1, 0.3, 1) 0s infinite; }
.ring-wave-2 { animation: ring-ripple 2.1s cubic-bezier(0.16, 1, 0.3, 1) 0.7s infinite; border-color: rgba(99, 102, 241, 0.65); }
.ring-wave-3 { animation: ring-ripple 2.1s cubic-bezier(0.16, 1, 0.3, 1) 1.4s infinite; border-color: rgba(125, 211, 252, 0.55); }

.ring-avatar {
    position: relative;
    z-index: 2;
    width: 84px;
    height: 84px;
    border-radius: 50%;
    background: linear-gradient(145deg, #1D4ED8 0%, #38BDF8 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.9rem;
    font-weight: 800;
    color: #FFFFFF;
    box-shadow: 0 12px 28px rgba(37, 99, 235, 0.48), inset 0 1px 2px rgba(255,255,255,0.35);
    will-change: transform;
}
.ring-shake { animation: phone-vibrate-smooth 2.2s ease-in-out infinite; }
.heart-pulse { animation: heartbeat-smooth 1.25s cubic-bezier(0.4, 0, 0.2, 1) infinite; }

.galaxy-context-chip {
    width: 100%;
    box-sizing: border-box;
    background: rgba(15, 23, 42, 0.56);
    border: 1px solid rgba(148, 163, 184, 0.22);
    backdrop-filter: blur(12px);
    border-radius: 16px;
    padding: 0.68rem 0.85rem;
    font-size: 0.74rem;
    line-height: 1.45;
    color: #E2E8F0;
    text-align: left;
    margin: 0.35rem 0;
}
.ring-progress-track {
    width: 100%;
    height: 4px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.22);
    overflow: hidden;
    margin-top: 0.52rem;
}
.ring-progress-fill {
    width: 100%;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #38BDF8, #60A5FA, #34D399);
    transform-origin: left center;
    will-change: transform;
}

.galaxy-call-buttons {
    width: 100%;
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.45rem 0.65rem 0.25rem 0.65rem;
    box-sizing: border-box;
}
.call-btn-col {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.3rem;
}
.call-btn-label {
    font-size: 0.65rem;
    font-weight: 600;
    color: rgba(226, 232, 240, 0.78);
}
.call-btn-red {
    width: 56px; height: 56px; border-radius: 50%;
    background: linear-gradient(145deg, #DC2626, #EF4444);
    display: flex; align-items: center; justify-content: center; font-size: 1.32rem;
    box-shadow: 0 8px 20px rgba(239, 68, 68, 0.45);
}
.call-btn-green {
    width: 56px; height: 56px; border-radius: 50%;
    background: linear-gradient(145deg, #059669, #10B981);
    display: flex; align-items: center; justify-content: center; font-size: 1.32rem;
    animation: accept-glow 2.2s ease-in-out infinite;
    will-change: transform, box-shadow;
}

.ai-takeover-banner {
    width: 100%;
    box-sizing: border-box;
    background: linear-gradient(145deg, rgba(20, 40, 160, 0.78), rgba(37, 99, 235, 0.66));
    border: 1px solid rgba(147, 197, 253, 0.38);
    backdrop-filter: blur(12px);
    border-radius: 18px;
    padding: 0.85rem 0.95rem;
    text-align: left;
    margin-top: 0.45rem;
}
.ai-action-title { font-size: 1.04rem; font-weight: 800; color: #FFFFFF; margin-top: 0.22rem; line-height: 1.25; }
.ai-action-desc { font-size: 0.74rem; color: #DBEAFE; margin-top: 0.26rem; line-height: 1.42; }
.chat-bubble {
    width: 100%;
    box-sizing: border-box;
    background: #DCFCE7;
    color: #064E3B;
    border-radius: 16px 16px 4px 16px;
    padding: 0.65rem 0.82rem;
    font-size: 0.76rem;
    line-height: 1.4;
    margin-top: 0.55rem;
    text-align: left;
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.22);
}
.wait-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #38BDF8;
    display: inline-block;
    animation: wait-beacon 1.4s ease-in-out infinite;
}
.galaxy-gesture-bar {
    position: relative;
    z-index: 3;
    width: 112px;
    height: 4px;
    border-radius: 999px;
    background: rgba(248, 250, 252, 0.38);
    margin: 0.42rem auto 0 auto;
    flex-shrink: 0;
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


def _galaxy_frame_html(inner_body_html: str, theme_class: str = "", right_status: str = "5G") -> str:
    clock_str = datetime.now().strftime("%H:%M")
    return clean_html(f"""
    <div class="galaxy-hardware-wrap">
        <div class="galaxy-shell {theme_class}">
            <div class="galaxy-ambient"></div>
            <div class="galaxy-status-bar">
                <span>{clock_str}</span>
                <div class="galaxy-camera-hole"></div>
                <span class="galaxy-status-right"><span>{esc(right_status)}</span><span class="galaxy-batt-pill">88%</span></span>
            </div>
            <div class="galaxy-body">
                {inner_body_html}
            </div>
            <div class="galaxy-gesture-bar"></div>
        </div>
    </div>
    """)


def render_galaxy_alert_html(
    subtype: str,
    caller_name: str,
    caller_role: str,
    activity: str,
    event_title: str,
    ring_num: int,
    total_rings: int,
    dnd: bool,
    ring_duration_s: float = 0.0,
    is_preview: bool = False,
) -> str:
    meta = SITUATION_OPTIONS[subtype]
    initials = "".join(w[0].upper() for w in caller_name.split()[:2]) or "?"
    act_fmt = activity.replace("_", " ").title()
    dnd_tag = " • 🌙 DND" if dnd else ""

    progress_html = ""
    if ring_duration_s > 0 and not is_preview:
        progress_html = (
            f'<div class="ring-progress-track">'
            f'<div class="ring-progress-fill" style="animation: ring-bar-sweep {ring_duration_s:.2f}s linear forwards;"></div>'
            f'</div>'
        )

    if subtype == "incoming_call":
        if is_preview:
            eyebrow = f"Ready to Simulate • Call Freq: {total_rings}"
            ring_status_text = (
                "Click Trigger to ring phone for 5+ sec (Ring 1 → AI acts at Ring 2)"
                if total_rings >= 2
                else "Click Trigger to ring phone for 5 sec (Ring 1 only — no AI action)"
            )
            ring_pill_color = "#93C5FD"
        elif ring_num < 2:
            eyebrow = f"Incoming Call • Ring 1 of {total_rings}"
            ring_status_text = (
                "⏳ Ringing (1st Ring) — Monitoring before Ring 2 takeover..."
                if total_rings >= 2
                else "⏳ Ringing (1st Ring) — Monitoring only (No AI action)..."
            )
            ring_pill_color = "#FBBF24"
        else:
            eyebrow = f"Incoming Call • Ring {ring_num} of {total_rings}"
            ring_status_text = f"⚡ Ring {ring_num} reached — PersonaMemory AI taking over!"
            ring_pill_color = "#34D399"

        shake_cls = "" if is_preview else " ring-shake"
        waves_html = (
            '<div class="ring-wave"></div><div class="ring-wave-2"></div><div class="ring-wave-3"></div>'
            if not is_preview
            else '<div class="ring-wave" style="opacity:0.35; animation-duration:3.6s;"></div>'
        )
        body_html = f"""
            <div class="galaxy-top-block">
                <div class="galaxy-call-eyebrow">{eyebrow}</div>
                <div class="galaxy-caller-name">{esc(caller_name)}</div>
                <div class="galaxy-sub-pill">{esc(caller_role.replace('_', ' ').title())} • Mobile</div>
            </div>
            <div class="ring-avatar-wrap">
                {waves_html}
                <div class="ring-avatar{shake_cls}">{esc(initials)}</div>
            </div>
            <div class="galaxy-context-chip">
                <div><strong>State:</strong> {esc(act_fmt)}{dnd_tag}</div>
                <div><strong>Event:</strong> {esc(event_title)}</div>
                <div style="color:{ring_pill_color}; margin-top:0.25rem; font-weight:600;">{ring_status_text}</div>
                {progress_html}
            </div>
            <div class="galaxy-call-buttons">
                <div class="call-btn-col">
                    <div class="call-btn-red">📵</div>
                    <div class="call-btn-label">Decline</div>
                </div>
                <div style="font-size:0.66rem; color:#94A3B8; font-weight:700; letter-spacing:0.05em; text-transform:uppercase;">
                    {"AI AT<br/>RING 2" if total_rings >= 2 else "RING 1<br/>ONLY"}
                </div>
                <div class="call-btn-col">
                    <div class="call-btn-green">📞</div>
                    <div class="call-btn-label">Answer</div>
                </div>
            </div>
        """
        return _galaxy_frame_html(body_html, theme_class="", right_status="5G")

    elif subtype == "stress_spike":
        body_html = f"""
            <div class="galaxy-top-block">
                <div class="galaxy-call-eyebrow" style="color:#FDA4AF;">Galaxy Watch • Wellness Alert</div>
                <div class="galaxy-caller-name">114 BPM</div>
                <div class="galaxy-sub-pill" style="color:#FECDD3;">High Stress • Sustained 15 mins</div>
            </div>
            <div class="ring-avatar-wrap">
                <div class="ring-wave" style="border-color:rgba(244,63,94,0.75);"></div>
                <div class="ring-wave-2" style="border-color:rgba(251,113,133,0.6);"></div>
                <div class="ring-wave-3" style="border-color:rgba(253,164,175,0.45);"></div>
                <div class="ring-avatar heart-pulse" style="background:linear-gradient(145deg,#BE123C,#FB7185);">❤️</div>
            </div>
            <div class="galaxy-context-chip">
                <div><strong>State:</strong> {esc(act_fmt)}{dnd_tag}</div>
                <div><strong>Event:</strong> {esc(event_title)}</div>
                <div style="color:#FDA4AF; margin-top:0.25rem; font-weight:600;">
                    {"Ready to simulate wearable stress spike" if is_preview else "⏳ PersonaMemory AI appraising wellness action..."}
                </div>
                {progress_html}
            </div>
            <div style="font-size:0.68rem; color:rgba(253,164,175,0.75); padding-bottom:0.25rem;">Samsung Health Telemetry • Live Sync</div>
        """
        return _galaxy_frame_html(body_html, theme_class="theme-stress", right_status="Watch")

    else:
        body_html = f"""
            <div class="galaxy-top-block">
                <div class="galaxy-call-eyebrow">{esc(meta['alert_title'])}</div>
                <div class="galaxy-caller-name">{esc(caller_name)}</div>
                <div class="galaxy-sub-pill">{esc(caller_role.replace('_', ' ').title())} • {esc(meta['label'])}</div>
            </div>
            <div class="ring-avatar-wrap">
                <div class="ring-wave" style="border-color:{meta['accent']};"></div>
                <div class="ring-wave-2" style="border-color:rgba(147,197,253,0.55);"></div>
                <div class="ring-avatar" style="background:linear-gradient(145deg,#1428A0,{meta['accent']});">{meta['icon']}</div>
            </div>
            <div class="galaxy-context-chip">
                <div><strong>State:</strong> {esc(act_fmt)}{dnd_tag}</div>
                <div><strong>Event:</strong> {esc(event_title)}</div>
                <div style="color:#93C5FD; margin-top:0.25rem; font-weight:600;">
                    {"Click Trigger to run PersonaMemory AI" if is_preview else "⏳ Analyzing memory, values &amp; guardrails..."}
                </div>
                {progress_html}
            </div>
            <div style="font-size:0.68rem; color:rgba(148,163,184,0.8); padding-bottom:0.25rem;">Galaxy S25 • PersonaMemory Engine</div>
        """
        return _galaxy_frame_html(body_html, theme_class="", right_status="5G")


def render_galaxy_no_action_html(result: dict[str, Any], snapshot: dict[str, Any]) -> str:
    caller_name = result["caller_name"]
    caller_role = result["caller_role"]
    act_fmt = str(snapshot.get("activity", "unknown")).replace("_", " ").title()
    call_freq = int(snapshot.get("call_frequency", 1))
    initials = "".join(w[0].upper() for w in caller_name.split()[:2]) or "?"
    body_html = f"""
        <div class="galaxy-top-block">
            <div style="display:inline-flex; align-items:center; gap:0.35rem; background:rgba(245,158,11,0.18); border:1px solid rgba(251,191,36,0.45); color:#FDE68A; padding:0.24rem 0.72rem; border-radius:999px; font-size:0.68rem; font-weight:700; margin-bottom:0.55rem;">
                ⏸ NO AI ACTION (1ST RING)
            </div>
            <div class="galaxy-caller-name">{esc(caller_name)}</div>
            <div class="galaxy-sub-pill" style="color:#FDE68A;">{esc(caller_role.replace('_', ' ').title())} • Call Freq: {call_freq}</div>
        </div>
        <div class="ring-avatar-wrap" style="width:86px; height:86px; margin:0.4rem auto;">
            <div class="ring-avatar" style="width:74px; height:74px; font-size:1.65rem; background:linear-gradient(145deg,#475569,#94A3B8); box-shadow:none;">{esc(initials)}</div>
        </div>
        <div class="ai-takeover-banner" style="background:linear-gradient(145deg, rgba(51,65,85,0.82), rgba(30,41,59,0.88)); border-color:rgba(251,191,36,0.4);">
            <div style="font-size:0.65rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; color:#FDE68A;">
                Frequency Policy (Threshold: 2 Rings)
            </div>
            <div class="ai-action-title">Missed 1st Ring — Standing By</div>
            <div class="ai-action-desc">
                Only <strong>1 ring</strong> detected while <strong>{esc(act_fmt)}</strong>.
                Perception logged; AI acts automatically if a <strong>2nd ring</strong> arrives.
            </div>
        </div>
        <div style="font-size:0.67rem; color:rgba(253,230,138,0.72); padding-bottom:0.2rem;">PersonaMemory Standby • {esc(result['situation_id'])}</div>
    """
    return _galaxy_frame_html(body_html, theme_class="theme-standby", right_status="Standby")


def render_galaxy_waiting_html(result: dict[str, Any], snapshot: dict[str, Any]) -> str:
    subtype = str(snapshot.get("subtype", "incoming_call"))
    meta = SITUATION_OPTIONS.get(subtype, SITUATION_OPTIONS["incoming_call"])
    pred = result["prediction"]
    caller_name = result["caller_name"] if snapshot.get("caller_id") else "Wearable Telemetry"
    caller_role = result["caller_role"] if snapshot.get("caller_id") else "Galaxy Watch"
    act_fmt = str(snapshot.get("activity", "unknown")).replace("_", " ").title()
    recs = pred.get("recommendations") or []
    rec_lines = "".join(
        f'<div style="font-size:0.72rem; color:#E2E8F0; margin-top:0.28rem; display:flex; justify-content:space-between; gap:0.4rem;">'
        f'<span><strong>#{r["rank"]}</strong> {esc(r["label"])}</span>'
        f'<span style="color:#93C5FD; font-family:JetBrains Mono,monospace;">{r["preference_score"]:.0%}</span>'
        f'</div>'
        for r in recs[:3]
    )
    body_html = f"""
        <div class="galaxy-top-block">
            <div style="display:inline-flex; align-items:center; gap:0.4rem; background:rgba(56,189,248,0.16); border:1px solid rgba(56,189,248,0.48); color:#BAE6FD; padding:0.24rem 0.72rem; border-radius:999px; font-size:0.66rem; font-weight:700; margin-bottom:0.55rem;">
                <span class="wait-dot"></span> WAITING FOR ACTION BLOCK
            </div>
            <div class="galaxy-caller-name" style="font-size:1.34rem;">{meta['icon']} {esc(caller_name)}</div>
            <div class="galaxy-sub-pill">{esc(caller_role.replace('_', ' ').title())} • {esc(act_fmt)}</div>
        </div>
        <div class="ring-avatar-wrap" style="width:86px; height:86px; margin:0.35rem auto;">
            <div class="ring-wave" style="border-color:rgba(56,189,248,0.6);"></div>
            <div class="ring-wave-2" style="border-color:rgba(99,102,241,0.5);"></div>
            <div class="ring-avatar" style="width:66px; height:66px; font-size:1.45rem; background:linear-gradient(145deg,#1E3A8A,#0284C7);">⏳</div>
        </div>
        <div class="ai-takeover-banner" style="background:linear-gradient(145deg, rgba(15,23,42,0.86), rgba(30,58,138,0.78)); border-color:rgba(96,165,250,0.45);">
            <div style="font-size:0.64rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; color:#93C5FD; margin-bottom:0.2rem;">
                Ranked Suggestions Sent to Prediction_Log
            </div>
            {rec_lines}
            <div style="font-size:0.69rem; color:#BAE6FD; margin-top:0.55rem; padding-top:0.4rem; border-top:1px solid rgba(148,163,184,0.2);">
                Listening on <code>Feedback</code> for <strong>{esc(result['situation_id'])}</strong>...
            </div>
        </div>
        <div style="font-size:0.66rem; color:rgba(147,197,253,0.78); padding-bottom:0.2rem;">Change Stream Ready • Live Auto-Sync</div>
    """
    return _galaxy_frame_html(body_html, theme_class="theme-waiting", right_status="Sync")


def render_galaxy_handled_html(result: dict[str, Any], snapshot: dict[str, Any]) -> str:
    subtype = str(snapshot.get("subtype", "incoming_call"))
    meta = SITUATION_OPTIONS.get(subtype, SITUATION_OPTIONS["incoming_call"])
    fb = result["feedback_doc"] or {}
    pred = result.get("prediction") or {}
    exec_act = fb.get("executed_action") or {}
    actual_type = result.get("actual_action_type") or exec_act.get("action_type") or (result.get("top_action") or {}).get("action_type", "unknown")
    actual_id = result.get("actual_action_id") or exec_act.get("action_id") or (result.get("top_action") or {}).get("action_id", "ACT_001")
    act_info = ACTION_META.get(actual_type, {"label": actual_type, "description": "Action executed."})
    selected_rank = result.get("selected_rank")
    top1 = result.get("top_1_matched")

    prob_pct = None
    for r in pred.get("recommendations") or []:
        if r.get("action_type") == actual_type:
            prob_pct = r["preference_score"] * 100
            if selected_rank is None:
                selected_rank = r["rank"]
            break
    if prob_pct is None and result.get("top_action"):
        prob_pct = result["top_action"]["preference_score"] * 100
    if selected_rank is None:
        selected_rank = 1

    caller_name = result["caller_name"] if snapshot.get("caller_id") else "Wearable Telemetry"
    caller_role = result["caller_role"] if snapshot.get("caller_id") else "Galaxy Watch"
    act_fmt = str(snapshot.get("activity", "unknown")).replace("_", " ").title()
    final_draft = (fb.get("user_response") or {}).get("final_draft")
    conf_pct = float(pred.get("confidence", 0.0)) * 100

    draft_html = ""
    if final_draft:
        resp_label = str((fb.get("user_response") or {}).get("type", "accepted")).title()
        draft_html = f"""
        <div class="chat-bubble">
            <div style="font-size:0.64rem; font-weight:700; text-transform:uppercase; color:#047857; margin-bottom:0.18rem;">
                WhatsApp Message • {esc(resp_label)}
            </div>
            "{esc(final_draft)}"
        </div>
        """

    rank_tag = f"Rank #{selected_rank}" + (" • Top-1" if top1 is not False and selected_rank == 1 else " • Action Block")
    prob_tag = f" • {prob_pct:.0f}%" if prob_pct is not None else ""
    header_badge = "✓ ACTION BLOCK HANDLED" if result.get("from_action_block") else "✓ AI HANDLED AUTOMATICALLY"

    body_html = f"""
        <div class="galaxy-top-block">
            <div style="display:inline-flex; align-items:center; gap:0.35rem; background:rgba(16,185,129,0.18); border:1px solid rgba(52,211,153,0.48); color:#6EE7B7; padding:0.24rem 0.72rem; border-radius:999px; font-size:0.67rem; font-weight:700; margin-bottom:0.5rem;">
                {header_badge}
            </div>
            <div class="galaxy-caller-name" style="font-size:1.34rem;">{meta['icon']} {esc(caller_name)}</div>
            <div class="galaxy-sub-pill" style="color:#A7F3D0;">{esc(caller_role.replace('_', ' ').title())} • {esc(act_fmt)}</div>
        </div>
        <div style="width:100%;">
            <div class="ai-takeover-banner">
                <div style="font-size:0.64rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; color:#93C5FD;">
                    Executed Action ({esc(rank_tag)}{prob_tag})
                </div>
                <div class="ai-action-title">{esc(act_info['label'])}</div>
                <div class="ai-action-desc">{esc(act_info['description'])}</div>
                <div style="font-size:0.68rem; color:#BFDBFE; margin-top:0.38rem;">
                    <code>{esc(actual_id)}</code> • <code>{esc(actual_type)}</code> • Conf: <strong>{conf_pct:.0f}%</strong>
                </div>
            </div>
            {draft_html}
        </div>
        <div style="font-size:0.66rem; color:rgba(110,231,183,0.78); padding-bottom:0.2rem;">Saved to Episodic Memory • {esc(result['situation_id'])}</div>
    """
    return _galaxy_frame_html(body_html, theme_class="theme-handled", right_status="✓ Done")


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
            action_block_mode = st.radio(
                "Action Block Mode",
                options=[
                    "External Action Block (Wait for Feedback)",
                    "Self-Contained Demo (Auto-Pick #1)",
                ],
                index=0,
                help="External mode writes Perception + Prediction_Log and waits for Action Block to insert the actual decision into Feedback. Run `feedback_listener.py` for real-time Change Stream interrupts.",
                key="auto_ab_mode",
            )

        is_external_ab = action_block_mode.startswith("External")
        trigger_btn_label = f"{sub_meta['icon']} Trigger {sub_meta['label']}" + (
            f" (Freq: {call_frequency})" if auto_subtype == "incoming_call" else (" (Send to Action Block)" if is_external_ab else " (Auto-Handle)")
        )
        trigger_clicked = st.button(trigger_btn_label, type="primary", width="stretch")

    with auto_right:
        st.markdown('<div class="prism-section-title">2. Live Device Screen & Automatic MongoDB Pipeline</div>', unsafe_allow_html=True)
        device_slot = st.empty()

        # Optional 1-click escalation from Ring 1 -> Ring 2
        escalate_clicked = st.session_state.pop("_trigger_second_ring", False)

        if trigger_clicked or escalate_clicked:
            effective_freq = 2 if escalate_clicked else call_frequency
            sit_id = next_situation_id(client, write_db)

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
                if auto_subtype == "incoming_call":
                    anim_rings = min(effective_freq, 2)
                    # Realistic >= 5s total ringing: 5.2s for 1 ring, or 2.8s x 2 (5.6s total) for 2+ rings
                    per_ring_sec = 5.2 if anim_rings == 1 else 2.8
                else:
                    anim_rings = 1
                    per_ring_sec = 2.4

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
                            ring_duration_s=per_ring_sec,
                            is_preview=False,
                        ),
                        unsafe_allow_html=True,
                    )
                    time.sleep(per_ring_sec)

            if is_external_ab:
                spinner_msg = (
                    "Logging 1st ring Perception (no AI action yet)..."
                    if (auto_subtype == "incoming_call" and effective_freq < 2)
                    else "Storing Perception & Prediction_Log → Handing off to Action Block..."
                )
                with st.spinner(spinner_msg):
                    auto_res = run_prediction_phase(
                        client=client,
                        db_name=write_db,
                        snapshot=auto_snapshot,
                        temperature=temperature,
                    )
            else:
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
            if auto_res.get("prediction"):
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
                    ring_duration_s=0.0,
                    is_preview=True,
                ),
                unsafe_allow_html=True,
            )
            st.info(
                "Select a **Situation Type**, **Current Activity**, and **Contact** on the left. "
                "In **External Action Block** mode, suggestions are saved to `Prediction_Log` and the phone waits live for Action Block to insert into `Feedback`."
            )
        else:
            res = st.session_state["auto_last_result"]
            snap = st.session_state["auto_last_snapshot"]

            if res.get("phase") == "awaiting_feedback" or res.get("awaiting_feedback"):
                # Live 2-second fragment that detects Action Block's insert into Feedback (matched by situation_id)
                @st.fragment(run_every="2s")
                def _watch_external_feedback() -> None:
                    cur_res = st.session_state.get("auto_last_result") or res
                    cur_snap = st.session_state.get("auto_last_snapshot") or snap
                    target_sit = cur_res["situation_id"]

                    fb_found = client[write_db]["Feedback"].find_one(
                        {"situation_id": target_sit},
                        sort=[("received_at", -1)],
                    )
                    if fb_found is not None:
                        if fb_found.get("processed") is True and fb_found.get("episode_id"):
                            # Already processed by background feedback_listener.py Change Stream worker!
                            ep_doc = client[write_db]["Episodic_Memory"].find_one({"_id": fb_found["episode_id"]})
                            plog_doc = client[write_db]["Prediction_Log"].find_one({"_id": cur_res.get("prediction_id")})
                            exec_a = fb_found.get("executed_action") or {}
                            ev = ((ep_doc or {}).get("decision_and_outcome") or {}).get("evaluation") or {}
                            completed_res = {
                                **cur_res,
                                "phase": "completed",
                                "handled": True,
                                "awaiting_feedback": False,
                                "from_action_block": True,
                                "feedback_id": fb_found.get("feedback_id") or str(fb_found.get("_id")),
                                "episode_id": fb_found.get("episode_id"),
                                "actual_action_type": exec_a.get("action_type"),
                                "actual_action_id": exec_a.get("action_id"),
                                "selected_rank": ev.get("selected_rank"),
                                "top_1_matched": ev.get("top_1_matched"),
                                "feedback_doc": fb_found,
                                "episodic_doc": ep_doc,
                                "prediction_log_doc": plog_doc or cur_res.get("prediction_log_doc"),
                            }
                        else:
                            # Process atomically here (idempotent lock prevents race with feedback_listener.py)
                            proc = process_feedback_document(client, write_db, fb_found)
                            if proc.get("status") == "already_processed":
                                ep_doc = proc.get("episodic_doc")
                                exec_a = (proc.get("feedback_doc") or {}).get("executed_action") or {}
                                ev = ((ep_doc or {}).get("decision_and_outcome") or {}).get("evaluation") or {}
                                completed_res = {
                                    **cur_res,
                                    "phase": "completed",
                                    "handled": True,
                                    "awaiting_feedback": False,
                                    "from_action_block": True,
                                    "feedback_id": proc.get("feedback_id"),
                                    "episode_id": proc.get("episode_id"),
                                    "actual_action_type": exec_a.get("action_type"),
                                    "actual_action_id": exec_a.get("action_id"),
                                    "selected_rank": ev.get("selected_rank"),
                                    "top_1_matched": ev.get("top_1_matched"),
                                    "feedback_doc": proc.get("feedback_doc"),
                                    "episodic_doc": ep_doc,
                                }
                            else:
                                completed_res = {
                                    **cur_res,
                                    **proc,
                                    "from_action_block": True,
                                    "prediction": cur_res.get("prediction"),
                                }
                        st.session_state["auto_last_result"] = completed_res
                        st.rerun()

                    # Still waiting -> show live waiting Galaxy screen + receipt of Phase A
                    st.markdown(render_galaxy_waiting_html(cur_res, cur_snap), unsafe_allow_html=True)
                    st.markdown(
                        f"""
                        <div class="receipt-grid">
                            <div class="receipt-item">
                                <div class="receipt-col">1. {esc(write_db)}.Perception ✓</div>
                                <div class="receipt-id">{esc(cur_res['situation_id'])}</div>
                            </div>
                            <div class="receipt-item">
                                <div class="receipt-col">2. {esc(write_db)}.Prediction_Log ✓</div>
                                <div class="receipt-id">{esc(cur_res['prediction_id'])}</div>
                            </div>
                            <div class="receipt-item" style="border-left-color:#38BDF8;">
                                <div class="receipt-col" style="color:#0284C7;">3. {esc(write_db)}.Feedback ⏳</div>
                                <div class="receipt-id">Waiting for Action Block...</div>
                            </div>
                            <div class="receipt-item" style="border-left-color:#94A3B8;">
                                <div class="receipt-col" style="color:#64748B;">4. {esc(write_db)}.Episodic_Memory ⏸</div>
                                <div class="receipt-id">Triggers on Feedback insert</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.info(
                        f"Polling `{write_db}.Feedback` every 2s for `situation_id: {target_sit}` "
                        f"(and if `feedback_listener.py` is running, MongoDB Change Streams will process it in <200ms automatically)."
                    )

                _watch_external_feedback()

                # Handy solo test tool to simulate what the external Action Block team will insert into Feedback
                with st.expander("Simulate Action Block Insert into `Feedback` (Solo Test)", expanded=False):
                    recs = (res.get("prediction") or {}).get("recommendations") or []
                    sim_act = st.selectbox(
                        "Action Executed by Action Block",
                        options=[r["action_type"] for r in recs],
                        format_func=lambda a: f"#{next((r['rank'] for r in recs if r['action_type']==a), '?')} {ACTION_META.get(a, {}).get('label', a)} ({a})",
                        key=f"sim_ab_act_{res['situation_id']}",
                    )
                    sb1, sb2 = st.columns(2)
                    with sb1:
                        sim_rating = st.slider("User Rating (1–5)", 1, 5, 4, key=f"sim_ab_rate_{res['situation_id']}")
                    with sb2:
                        sim_resp_type = st.selectbox("User Response Type", ["accepted", "modified", "chose_other"], key=f"sim_ab_rt_{res['situation_id']}")
                    sim_comment = st.text_input("User Comment", placeholder="e.g., Good, Rahul knew I was busy", key=f"sim_ab_comm_{res['situation_id']}")
                    if st.button("Insert Action Block Feedback into MongoDB", width="stretch", key=f"sim_ab_btn_{res['situation_id']}"):
                        matched_rec = next((r for r in recs if r["action_type"] == sim_act), recs[0])
                        sim_fb_id = f"FB_{uuid.uuid4().hex[:10]}_{uuid.uuid4().hex[:6]}"
                        sim_params = build_action_parameters(sim_act, snap, res["caller_name"], matched_rec.get("draft_message"))
                        ab_fb_doc = {
                            "_id": sim_fb_id,
                            "schema_version": "1.0",
                            "feedback_id": sim_fb_id,
                            "prediction_id": res["prediction_id"],
                            "situation_id": res["situation_id"],
                            "user_id": user_id,
                            "received_at": now_z(),
                            "executed_action": {
                                "action_id": matched_rec["action_id"],
                                "action_type": sim_act,
                                "parameters": sim_params,
                                "executed_automatically": False,
                            },
                            "user_response": {
                                "type": sim_resp_type,
                                "final_draft": sim_params.get("message") if sim_act in {"send_message", "draft_reply"} else None,
                            },
                            "rating": sim_rating,
                            "comment": sim_comment.strip() or None,
                            "execution_status": "success",
                            "failure_reason": None,
                        }
                        client[write_db]["Feedback"].insert_one(ab_fb_doc)
                        st.rerun()

                with st.expander("Inspect Phase A Saved Documents (Perception / Prediction_Log)", expanded=False):
                    pt1, pt2 = st.tabs(["Perception", "Prediction_Log"])
                    with pt1:
                        st.json(res["perception_doc"])
                    with pt2:
                        st.json(res.get("prediction_log_doc") or res["prediction"])

            elif not res.get("handled", True):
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
                            <div class="receipt-col">2. {esc(write_db)}.Prediction_Log ✓</div>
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

                with st.expander("Inspect Saved MongoDB Documents (Perception / Prediction_Log / Feedback / Episodic_Memory)", expanded=False):
                    doc_t1, doc_t2, doc_t3, doc_t4 = st.tabs(["Perception", "Prediction_Log", "Feedback", "Episodic_Memory"])
                    with doc_t1:
                        st.json(res["perception_doc"])
                    with doc_t2:
                        st.json(res.get("prediction_log_doc") or res["prediction"])
                    with doc_t3:
                        st.json(res["feedback_doc"])
                    with doc_t4:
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
                    latest_api = client[write_db]["Prediction_Log"].find_one(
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
                placeholder='{"situation_id": "SIT_0001", "caller_id": "PERSON_001", "activity": "in_meeting", "stress": "high", "dnd": true, "urgency": "low"}',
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

        if st.button("Run Prediction", type="primary", width="stretch"):
            snapshot = {
                "situation_id": next_situation_id(client, write_db),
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
            with st.spinner("Retrieving PersonaMemory & computing deterministic rankings..."):
                memory = fetch_memory(client, read_db, user_id, snapshot)
                pred = predict_actions(snapshot, memory, temperature=temperature)
                log_prediction_event(client, snapshot, pred, source="ui_manual", db_name=write_db)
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
                    "Action ID": r.get("action_id", ""),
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
            emb_mode = pred.get("embedder_mode", "structured")
            st.markdown(f'<div class="prism-section-title">Retrieved Similar Episodes (Hybrid RAG • `{esc(emb_mode)}`)</div>', unsafe_allow_html=True)
            if pred["similar_episodes"]:
                st.dataframe(pd.DataFrame(pred["similar_episodes"]), width="stretch", hide_index=True)
            else:
                st.info("No past episodes met the >= 0.30 similarity threshold.")

        # Pre-Filtered Values, Suppressed Exceptions & Role Rules
        g1, g2, g3 = st.columns(3)
        with g1:
            st.caption("Matched Value Rules")
            st.write(", ".join(pred.get("matched_values") or []) or "None")
        with g2:
            st.caption("Suppressed by Exceptions")
            sup_v = pred.get("suppressed_values") or []
            st.write(", ".join(f"{x['value_id']} ({x['exception']})" for x in sup_v) or "None")
        with g3:
            st.caption("Applied Role Rules / Bans")
            blocked_str = ", ".join(f"{a} ({r})" for a, r in (pred.get("blocked_actions") or {}).items())
            st.write(blocked_str or "None")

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
    pred_logs = list(db_view["Prediction_Log"].find({}).sort("logged_at", -1).limit(50))
    fbs = list(db_view["Feedback"].find({}).sort("received_at", -1).limit(50))
    hrs = list(db_view["Hard_Rules"].find({}))
    flat_rules = [rule for doc in hrs for rule in doc.get("rules", [])]

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Relationships", len(rels))
    k2.metric("Value Rules", len(vals))
    k3.metric("Episodes", f"{total_eps:,}")
    k4.metric("Perceptions", db_view["Perception"].count_documents({}))
    k5.metric("Prediction_Log", db_view["Prediction_Log"].count_documents({}))
    k6.metric("Feedback", db_view["Feedback"].count_documents({}))

    sub1, sub2, sub3, sub4, sub5, sub6, sub7 = st.tabs([
        "Relationships",
        "Value Model",
        "Episodic Memory (Latest 200)",
        "Perception",
        "Prediction_Log",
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
        if pred_logs:
            pl_rows = []
            for pl in pred_logs:
                pr = pl.get("prediction") or {}
                recs = pr.get("recommendations") or (pl.get("action_block_input") or {}).get("recommended_actions") or []
                rec_summary = ", ".join(f"#{r['rank']} {r['action_type']} ({r['preference_score']:.0%})" for r in recs)
                pl_rows.append({
                    "prediction_id": pl.get("_id"),
                    "situation_id": pl.get("situation_id"),
                    "source": pl.get("source"),
                    "status": pr.get("status"),
                    "confidence": pr.get("confidence"),
                    "possible_predictions": rec_summary,
                    "logged_at": str(pl.get("logged_at", "")),
                })
            st.dataframe(pd.DataFrame(pl_rows), width="stretch", hide_index=True)
        else:
            st.info(f"No documents in `{write_db}.Prediction_Log` yet.")

    with sub6:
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

    with sub7:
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
    st.markdown(f'<div class="prism-section-title">System Telemetry (`{esc(write_db)}.Prediction_Log` &amp; `LearningPhase`)</div>', unsafe_allow_html=True)

    try:
        plogs = list(client[write_db]["Prediction_Log"].find({}).sort("logged_at", -1).limit(50))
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
