"""
Classroom AI — Hybrid Cloud & Offline Lecture Capture & Study Workspace
=======================================================================
Features:
1. Works 24/7 on Streamlit Cloud (Phone, Tablet, Laptop) via Groq Cloud API + Secrets,
   and offline on Windows laptops via Local Ollama + WASAPI Loopback.
2. Workspace Navigation (Capture & Upload, Library, Assignments) placed right at the top
   of the sidebar above AI Engine settings, styled as sleek interactive cards.
3. Permanent native Streamlit controls (Record, Pause, Stop, Process Lecture) + uninterrupted
   background live audio capture and background AI note extraction across all pages.
4. Automatic Live Rolling Batch Processing: Every ~6,000 characters of live transcript is
   automatically summarized in the background without user intervention so long 60–90+ minute
   lectures never hit Groq's per-minute token limit.
5. Permanent Storage Vault (Disk + Browser localStorage + JSON Backup) that NEVER deletes
   notes automatically — notes can only be deleted manually by you with 2-step confirmation.
6. One-Click Complete Word Document Export (.docx) per individual lecture OR all combined:
   1. Executive Summary (First)
   2. Assignments & Deadlines (Second)
   3. Detailed Study Notes, Key Takeaways & Extra Details (Last)
"""

import concurrent.futures
import datetime
import io
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import List, Optional

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from pydantic import BaseModel, Field

# Optional Word (.docx) export dependency (with clean Word-compatible HTML .doc fallback)
try:
    from docx import Document  # type: ignore
    from docx.shared import Pt, RGBColor  # type: ignore

    HAS_PYTHON_DOCX = True
except Exception:
    Document = None
    Pt = None
    RGBColor = None
    HAS_PYTHON_DOCX = False

# Optional Windows audio loopback dependency (automatically skipped on Linux/Streamlit Cloud)
try:
    import pyaudiowpatch as pyaudio  # type: ignore

    HAS_PYAUDIO_LOOPBACK = True
except Exception:
    pyaudio = None
    HAS_PYAUDIO_LOOPBACK = False


# ==============================================================================
# 1. PAGE CONFIG & MODERN AESTHETIC DESIGN SYSTEM
# ==============================================================================
st.set_page_config(
    page_title="Classroom AI — Lecture Notes & Assignments",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Sidebar Glass & Navigation Pill Styling */
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(99, 102, 241, 0.16);
    }
    .sidebar-brand {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.14), rgba(168, 85, 247, 0.10));
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 16px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.95rem;
    }
    .sidebar-brand-title {
        font-size: 1.28rem;
        font-weight: 800;
        background: linear-gradient(90deg, #6366f1, #a855f7, #0ea5e9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .sidebar-brand-sub {
        font-size: 0.78rem;
        opacity: 0.78;
        margin-top: 0.15rem;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label {
        background: rgba(128, 128, 128, 0.06);
        border: 1px solid rgba(128, 128, 128, 0.14);
        border-radius: 12px;
        padding: 0.56rem 0.85rem;
        margin-bottom: 0.42rem;
        transition: all 0.2s ease;
        cursor: pointer;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        border-color: rgba(99, 102, 241, 0.55);
        background: rgba(99, 102, 241, 0.09);
        transform: translateX(3px);
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
    [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.20), rgba(168, 85, 247, 0.15));
        border: 1px solid rgba(99, 102, 241, 0.72);
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.16);
        font-weight: 700;
    }

    /* Hero Header & Workspace KPI Banner */
    .hero-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.11) 0%, rgba(168, 85, 247, 0.08) 50%, rgba(14, 165, 233, 0.09) 100%);
        border: 1px solid rgba(99, 102, 241, 0.26);
        border-radius: 20px;
        padding: 1.55rem 1.85rem;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        background: linear-gradient(90deg, #6366f1, #a855f7, #0ea5e9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        opacity: 0.84;
        margin-bottom: 0;
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.9rem;
        margin-top: 1.1rem;
    }
    .kpi-box {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(128, 128, 128, 0.20);
        border-radius: 14px;
        padding: 0.72rem 1rem;
        backdrop-filter: blur(8px);
    }
    .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.72;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.3rem;
        font-weight: 800;
        margin-top: 0.12rem;
    }

    /* Status Pills & Live Recording Pulse */
    .status-pill-ready {
        background: rgba(16, 185, 129, 0.13);
        border: 1px solid rgba(16, 185, 129, 0.42);
        color: #10b981;
        padding: 0.55rem 0.85rem;
        border-radius: 11px;
        font-weight: 600;
        font-size: 0.84rem;
        margin-top: 0.45rem;
    }
    .status-pill-warn {
        background: rgba(245, 158, 11, 0.13);
        border: 1px solid rgba(245, 158, 11, 0.42);
        color: #f59e0b;
        padding: 0.55rem 0.85rem;
        border-radius: 11px;
        font-weight: 600;
        font-size: 0.84rem;
        margin-top: 0.45rem;
    }
    @keyframes pulseBorder {
        0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.35); }
        70% { box-shadow: 0 0 0 9px rgba(239, 68, 68, 0); }
        100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
    }
    .rec-banner-active {
        background: linear-gradient(90deg, rgba(239, 68, 68, 0.16), rgba(244, 63, 94, 0.10));
        border: 1px solid rgba(239, 68, 68, 0.58);
        padding: 0.82rem 1.15rem;
        border-radius: 14px;
        font-weight: 600;
        margin-bottom: 0.9rem;
        animation: pulseBorder 2s infinite;
    }
    .rec-banner-idle {
        background: rgba(128, 128, 128, 0.07);
        border: 1px solid rgba(128, 128, 128, 0.22);
        padding: 0.8rem 1.15rem;
        border-radius: 14px;
        font-weight: 500;
        margin-bottom: 0.9rem;
    }

    /* Buttons, Tabs & Content Cards */
    .stButton > button, .stDownloadButton > button {
        border-radius: 12px !important;
        font-weight: 600 !important;
        transition: all 0.18s ease !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 5px 15px rgba(99, 102, 241, 0.24);
    }
    .takeaway-card {
        border: 1px solid rgba(99, 102, 241, 0.26);
        border-left: 4px solid #6366f1;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.78rem;
        background: rgba(99, 102, 241, 0.05);
    }
    .topic-badge {
        display: inline-block;
        padding: 0.26rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.18), rgba(168, 85, 247, 0.16));
        border: 1px solid rgba(99, 102, 241, 0.32);
        color: #818cf8;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .section-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        opacity: 0.70;
        font-weight: 700;
        margin-bottom: 0.45rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 2. DATA SCHEMAS & PERMANENT STORAGE HELPERS
# ==============================================================================
DATA_DIR = Path("classroom_ai_data")
DATA_DIR.mkdir(exist_ok=True)
DB_FILE = DATA_DIR / "workspace.json"


class KeyTakeawayItem(BaseModel):
    concept: str = Field(default="Key Concept")
    explanation: str = Field(default="")


class AssignmentItem(BaseModel):
    title: str = Field(default="Untitled Task")
    due_date: str = Field(default="Not specified")
    priority: str = Field(default="medium")
    details: str = Field(default="")


class LectureAnalysisSchema(BaseModel):
    title: str = Field(default="Class Lecture")
    course: str = Field(default="General Course")
    summary: str = Field(default="")
    notes: str = Field(default="")
    key_takeaways: List[KeyTakeawayItem] = Field(default_factory=list)
    assignments: List[AssignmentItem] = Field(default_factory=list)
    topics: List[str] = Field(default_factory=list)


def load_workspace_data() -> dict:
    if DB_FILE.exists():
        try:
            with open(DB_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    data.setdefault("lectures", [])
                    data.setdefault("assignments", [])
                    return data
        except Exception:
            pass
    return {"lectures": [], "assignments": []}


def save_workspace_data() -> None:
    payload = {
        "lectures": st.session_state.lectures,
        "assignments": st.session_state.assignments,
    }
    try:
        with open(DB_FILE, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def sync_permanent_browser_vault() -> None:
    """
    Mirrors all lectures and assignments into browser localStorage so notes persist
    permanently across Streamlit Cloud container restarts and are NEVER auto-deleted.
    """
    try:
        raw_restore = st.query_params.get("restore_vault", "")
        if raw_restore and not st.session_state.get("vault_restored_once"):
            decoded = json.loads(urllib.parse.unquote(raw_restore))
            existing_ids = {x.get("id") for x in st.session_state.lectures}
            for lec in reversed(decoded.get("lectures", [])):
                if lec.get("id") and lec["id"] not in existing_ids:
                    st.session_state.lectures.insert(0, lec)
                    existing_ids.add(lec["id"])
            existing_tids = {t.get("id") for t in st.session_state.assignments}
            for task in reversed(decoded.get("assignments", [])):
                if task.get("id") and task["id"] not in existing_tids:
                    st.session_state.assignments.insert(0, task)
                    existing_tids.add(task["id"])
            save_workspace_data()
            st.session_state.vault_restored_once = True
            try:
                del st.query_params["restore_vault"]
            except Exception:
                pass
    except Exception:
        pass

    vault_json = json.dumps(
        {
            "lectures": st.session_state.lectures,
            "assignments": st.session_state.assignments,
        },
        ensure_ascii=False,
    )
    vault_b64 = json.dumps(vault_json)
    has_lectures = "true" if len(st.session_state.lectures) > 0 else "false"
    components.html(
        f"""
        <script>
        (function() {{
            const KEY = "classroom_ai_permanent_vault_v1";
            const currentData = {vault_b64};
            const hasLectures = {has_lectures};
            try {{
                if (hasLectures) {{
                    window.parent.localStorage.setItem(KEY, currentData);
                }} else {{
                    const saved = window.parent.localStorage.getItem(KEY);
                    if (saved && saved.length > 40) {{
                        const parsed = JSON.parse(saved);
                        if (parsed && Array.isArray(parsed.lectures) && parsed.lectures.length > 0) {{
                            const url = new URL(window.parent.location.href);
                            if (!url.searchParams.has("restore_vault")) {{
                                url.searchParams.set("restore_vault", encodeURIComponent(saved));
                                window.parent.history.replaceState(null, "", url.toString());
                            }}
                        }}
                    }}
                }}
            }} catch (e) {{}}
        }})();
        </script>
        """,
        height=0,
    )


def add_lecture_record(
    title: str,
    course: str,
    source: str,
    transcript: str,
    analysis: LectureAnalysisSchema,
) -> dict:
    now_str = datetime.datetime.now().strftime("%b %d, %Y • %I:%M %p")
    lec_id = f"lec_{uuid.uuid4().hex[:10]}"
    final_title = title.strip() if title.strip() else analysis.title
    final_course = course.strip() if course.strip() else analysis.course

    record = {
        "id": lec_id,
        "title": final_title,
        "course": final_course,
        "source": source,
        "created_at": now_str,
        "transcript": transcript,
        "summary": analysis.summary,
        "notes": analysis.notes,
        "key_takeaways": [k.model_dump() for k in analysis.key_takeaways],
        "topics": analysis.topics,
        "chat_history": [],
    }
    st.session_state.lectures.insert(0, record)

    for task in analysis.assignments:
        st.session_state.assignments.insert(
            0,
            {
                "id": f"task_{uuid.uuid4().hex[:10]}",
                "lecture_id": lec_id,
                "course": final_course,
                "title": task.title,
                "due_date": task.due_date,
                "priority": task.priority,
                "details": task.details,
                "completed": False,
            },
        )

    save_workspace_data()
    return record


def build_complete_word_document(lectures: List[dict], all_assignments: List[dict]) -> tuple:
    """
    Exports one or multiple lectures into a single unified Word document in exact order:
      1. Executive Summary
      2. Assignments & Deadlines
      3. Detailed Study Notes, Key Takeaways & Extra Details
    """
    if HAS_PYTHON_DOCX and Document is not None:
        doc = Document()
        title_p = doc.add_heading("Classroom AI — Complete Study & Lecture Report", level=0)
        if title_p.runs and RGBColor is not None:
            title_p.runs[0].font.color.rgb = RGBColor(79, 70, 229)

        meta_p = doc.add_paragraph(
            f"Generated on {datetime.datetime.now().strftime('%B %d, %Y at %I:%M %p')}  |  "
            f"Lectures Included: {len(lectures)}"
        )
        if meta_p.runs and Pt is not None:
            meta_p.runs[0].font.size = Pt(10)

        for idx, lec in enumerate(lectures, start=1):
            if idx > 1:
                doc.add_page_break()

            doc.add_heading(f"{idx}. {lec.get('title', 'Untitled Lecture')}", level=1)
            doc.add_paragraph(
                f"Course: {lec.get('course', 'General Course')}   |   Date: {lec.get('created_at', '')}"
            )

            # 1. EXECUTIVE SUMMARY (FIRST)
            doc.add_heading("1. Executive Summary", level=2)
            doc.add_paragraph(lec.get("summary", "No summary available."))

            # 2. ASSIGNMENTS & DEADLINES (SECOND)
            doc.add_heading("2. Assignments & Deadlines", level=2)
            lec_tasks = [
                a for a in all_assignments if a.get("lecture_id") == lec.get("id")
            ]
            if not lec_tasks:
                doc.add_paragraph("No assignments or deadlines were extracted from this lecture.")
            else:
                for t in lec_tasks:
                    status_tag = "[Completed]" if t.get("completed") else "[Pending]"
                    p = doc.add_paragraph(style="List Bullet")
                    run_t = p.add_run(f"{status_tag} {t.get('title', 'Task')}")
                    run_t.bold = True
                    p.add_run(
                        f" — Due: {t.get('due_date', 'Not specified')} "
                        f"(Priority: {str(t.get('priority', 'medium')).upper()})"
                    )
                    if t.get("details"):
                        doc.add_paragraph(f"Details: {t['details']}")

            # 3. DETAILED STUDY NOTES, KEY TAKEAWAYS & EXTRA DETAILS (LAST)
            doc.add_heading("3. Detailed Study Notes, Key Takeaways & Extra Details", level=2)
            takeaways = lec.get("key_takeaways", [])
            if takeaways:
                doc.add_heading("Key Concepts & Takeaways", level=3)
                for item in takeaways:
                    p = doc.add_paragraph(style="List Bullet")
                    c_run = p.add_run(f"{item.get('concept', 'Concept')}: ")
                    c_run.bold = True
                    p.add_run(item.get("explanation", ""))

            notes_text = lec.get("notes", "")
            if notes_text:
                doc.add_heading("Comprehensive Study Notes", level=3)
                for raw_line in notes_text.splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith("### "):
                        doc.add_heading(line[4:], level=4)
                    elif line.startswith("## "):
                        doc.add_heading(line[3:], level=3)
                    elif line.startswith("# "):
                        doc.add_heading(line[2:], level=3)
                    elif line.startswith(("- ", "* ")):
                        doc.add_paragraph(line[2:].replace("**", ""), style="List Bullet")
                    else:
                        doc.add_paragraph(line.replace("**", ""))

            topics = lec.get("topics", [])
            if topics:
                doc.add_paragraph(f"Topics Covered: {', '.join(topics)}")

        buf = io.BytesIO()
        doc.save(buf)
        return (
            buf.getvalue(),
            "docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )

    # Clean Word-compatible HTML (.doc) fallback if python-docx is not installed
    html_parts = [
        "<html><head><meta charset='utf-8'><style>"
        "body{font-family:Calibri,Arial,sans-serif;line-height:1.5;color:#111;}"
        "h1{color:#4f46e5;}h2{color:#1e293b;border-bottom:1px solid #cbd5e1;padding-bottom:4px;}"
        "</style></head><body>",
        "<h1>Classroom AI — Complete Study & Lecture Report</h1>",
    ]
    for idx, lec in enumerate(lectures, start=1):
        html_parts.append(f"<h1>{idx}. {lec.get('title', 'Lecture')}</h1>")
        html_parts.append(f"<p><b>Course:</b> {lec.get('course', '')} | <b>Date:</b> {lec.get('created_at', '')}</p>")
        html_parts.append(f"<h2>1. Executive Summary</h2><p>{lec.get('summary', '')}</p>")
        html_parts.append("<h2>2. Assignments & Deadlines</h2><ul>")
        lec_tasks = [a for a in all_assignments if a.get("lecture_id") == lec.get("id")]
        if not lec_tasks:
            html_parts.append("<li>No assignments extracted.</li>")
        else:
            for t in lec_tasks:
                html_parts.append(
                    f"<li><b>{t.get('title', '')}</b> — Due: {t.get('due_date', '')} ({t.get('details', '')})</li>"
                )
        html_parts.append("</ul>")
        html_parts.append("<h2>3. Detailed Study Notes, Key Takeaways & Extra Details</h2>")
        html_parts.append(f"<pre style='white-space:pre-wrap;font-family:Calibri,sans-serif;'>{lec.get('notes', '')}</pre>")
    html_parts.append("</body></html>")
    return "\n".join(html_parts).encode("utf-8"), "doc", "application/msword"


# ==============================================================================
# 3. AI ENGINE HELPERS (GROQ CLOUD + LOCAL OLLAMA + AUTO-BATCHING)
# ==============================================================================
PREFERRED_GROQ_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "qwen/qwen3-32b",
    "openai/gpt-oss-120b",
    "gemma2-9b-it",
]


def get_default_groq_key() -> str:
    try:
        if "GROQ_API_KEY" in st.secrets:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "").strip()


def fetch_active_groq_models(api_key: str) -> List[str]:
    if not api_key.strip():
        return PREFERRED_GROQ_MODELS
    try:
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/models",
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
                "User-Agent": "ClassroomAI/1.0",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            all_ids = [
                m.get("id", "")
                for m in data.get("data", [])
                if m.get("id")
                and "whisper" not in m.get("id", "").lower()
                and "guard" not in m.get("id", "").lower()
                and "tts" not in m.get("id", "").lower()
            ]
            if not all_ids:
                return PREFERRED_GROQ_MODELS
            ordered = [m for m in PREFERRED_GROQ_MODELS if m in all_ids]
            remaining = sorted([m for m in all_ids if m not in ordered])
            return ordered + remaining
    except Exception:
        return PREFERRED_GROQ_MODELS


def check_ollama_status(base_url: str) -> tuple:
    try:
        url = f"{base_url.rstrip('/')}/api/tags"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            return True, (models if models else ["llama3.2"])
    except Exception:
        return False, ["llama3.2", "mistral", "qwen2.5"]


def call_groq_chat(
    api_key: str,
    model: str,
    user_prompt: str,
    system_prompt: str = "",
    force_json: bool = True,
) -> str:
    if not api_key.strip():
        raise RuntimeError("Groq API Key is missing. Please enter it in the sidebar.")

    available = fetch_active_groq_models(api_key)
    candidates = [model] + [m for m in available if m != model]
    last_err = None

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    for candidate_model in candidates[:4]:
        payload_dict = {
            "model": candidate_model,
            "messages": messages,
            "temperature": 0.25,
            "max_tokens": 2400,
        }
        if force_json:
            payload_dict["response_format"] = {"type": "json_object"}

        body = json.dumps(payload_dict).encode("utf-8")
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
                "Content-Type": "application/json",
                "User-Agent": "ClassroomAI/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            last_err = RuntimeError(f"Groq API error ({e.code}): {err_body}")
            if e.code in (404, 429):
                continue
            raise last_err
        except Exception as e:
            last_err = e
            continue

    raise last_err or RuntimeError("Groq Cloud request failed.")


def call_local_ollama(
    base_url: str,
    model: str,
    user_prompt: str,
    system_prompt: str = "",
    force_json: bool = True,
) -> str:
    url = f"{base_url.rstrip('/')}/api/chat"
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    payload_dict = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.25},
    }
    if force_json:
        payload_dict["format"] = "json"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload_dict).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data.get("message", {}).get("content", "")


def extract_json_object(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    try:
        return json.loads(cleaned)
    except Exception:
        repaired = re.sub(r'[\x00-\x1f]+', " ", cleaned)
        try:
            return json.loads(repaired)
        except Exception:
            return {
                "title": "Processed Class Lecture",
                "course": "General Course",
                "summary": raw_text[:600],
                "notes": raw_text,
                "key_takeaways": [],
                "assignments": [],
                "topics": [],
            }


def clean_subtitle_or_transcript(raw_text: str) -> str:
    lines = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s.upper() == "WEBVTT" or s.isdigit():
            continue
        if "-->" in s:
            continue
        lines.append(s)
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def split_into_safe_batches(text: str, batch_size: int = 6000) -> List[str]:
    clean = text.strip()
    if len(clean) <= batch_size:
        return [clean] if clean else []
    batches = []
    idx = 0
    while idx < len(clean):
        end = min(idx + batch_size, len(clean))
        if end < len(clean):
            split_pos = clean.rfind(". ", idx + int(batch_size * 0.6), end)
            if split_pos != -1:
                end = split_pos + 1
        chunk = clean[idx:end].strip()
        if chunk:
            batches.append(chunk)
        idx = end
    return batches


def process_lecture_ai(
    engine_mode: str,
    groq_api_key: str,
    groq_model: str,
    ollama_url: str,
    local_model: str,
    transcript: str,
    suggested_title: str = "",
    suggested_course: str = "",
    progress_callback=None,
    precomputed_digests: Optional[List[str]] = None,
    precomputed_assignments: Optional[List[dict]] = None,
    precomputed_chars: int = 0,
) -> LectureAnalysisSchema:
    def report(pct: int, msg: str):
        if progress_callback:
            progress_callback(pct, msg)

    report(8, "Preparing lecture transcript & checking auto-processed batches...")
    digests = list(precomputed_digests or [])
    merged_assignments: List[AssignmentItem] = []
    for a in precomputed_assignments or []:
        merged_assignments.append(
            AssignmentItem(
                title=a.get("title", "Task"),
                due_date=a.get("due_date", "Not specified"),
                priority=a.get("priority", "medium"),
                details=a.get("details", ""),
            )
        )

    remaining_text = (
        transcript[precomputed_chars:].strip()
        if precomputed_chars > 0 and precomputed_chars < len(transcript)
        else ("" if precomputed_chars >= len(transcript) and digests else transcript.strip())
    )

    batches = split_into_safe_batches(remaining_text, batch_size=6000)
    total_steps = max(len(batches), 1)

    batch_sys = (
        "You are an expert academic note-taker. Extract a concise structured JSON summary, "
        "detailed bullet points, and any assignments/homework mentioned in this lecture segment. "
        'Return ONLY valid JSON: {"digest": "detailed markdown notes for this segment", '
        '"assignments": [{"title": "...", "due_date": "...", "priority": "medium", "details": "..."}]}'
    )

    for b_idx, batch in enumerate(batches, start=1):
        pct = 15 + int((b_idx / (total_steps + 1)) * 65)
        report(pct, f"Analyzing batch {b_idx}/{total_steps} within token limits...")
        prompt = f"Lecture Transcript Segment {b_idx}/{total_steps}:\n\n{batch}"
        raw = (
            call_groq_chat(groq_api_key, groq_model, prompt, system_prompt=batch_sys, force_json=True)
            if engine_mode == "cloud"
            else call_local_ollama(ollama_url, local_model, prompt, system_prompt=batch_sys, force_json=True)
        )
        parsed_b = extract_json_object(raw)
        digests.append(parsed_b.get("digest") or parsed_b.get("notes") or batch[:1200])
        for item in parsed_b.get("assignments", []):
            if isinstance(item, dict) and item.get("title"):
                merged_assignments.append(
                    AssignmentItem(
                        title=str(item.get("title", "Assignment")),
                        due_date=str(item.get("due_date", "Not specified")),
                        priority=str(item.get("priority", "medium")),
                        details=str(item.get("details", "")),
                    )
                )
        if b_idx < total_steps and engine_mode == "cloud":
            report(min(pct + 5, 82), f"Batch {b_idx}/{total_steps} complete — pacing safely...")
            time.sleep(1.5)

    report(86, "Synthesizing unified Executive Summary, Study Notes & Key Takeaways...")
    combined_digest = "\n\n---\n\n".join(digests)[:11000]
    final_sys = (
        "You are an elite university study assistant. Synthesize the lecture notes into a clean JSON object with keys: "
        '"title" (string), "course" (string), "summary" (clear 1-2 paragraph executive summary), '
        '"notes" (comprehensive well-structured Markdown study notes with headings and bullet points), '
        '"key_takeaways" (list of {"concept": "...", "explanation": "..."}), '
        '"assignments" (list of {"title": "...", "due_date": "...", "priority": "high|medium|low", "details": "..."}), '
        '"topics" (list of 3-6 short topic tags).'
    )
    final_prompt = (
        f"Suggested Title: {suggested_title or 'Auto-detect from content'}\n"
        f"Suggested Course: {suggested_course or 'Auto-detect from content'}\n\n"
        f"Synthesized Lecture Material:\n{combined_digest}"
    )
    final_raw = (
        call_groq_chat(groq_api_key, groq_model, final_prompt, system_prompt=final_sys, force_json=True)
        if engine_mode == "cloud"
        else call_local_ollama(ollama_url, local_model, final_prompt, system_prompt=final_sys, force_json=True)
    )
    data = extract_json_object(final_raw)

    takeaways = []
    for k in data.get("key_takeaways", []):
        if isinstance(k, dict):
            takeaways.append(
                KeyTakeawayItem(
                    concept=str(k.get("concept", "Concept")),
                    explanation=str(k.get("explanation", "")),
                )
            )

    seen_titles = {a.title.lower().strip() for a in merged_assignments}
    for a in data.get("assignments", []):
        if isinstance(a, dict) and a.get("title"):
            t_clean = str(a["title"]).strip()
            if t_clean.lower() not in seen_titles:
                merged_assignments.append(
                    AssignmentItem(
                        title=t_clean,
                        due_date=str(a.get("due_date", "Not specified")),
                        priority=str(a.get("priority", "medium")),
                        details=str(a.get("details", "")),
                    )
                )
                seen_titles.add(t_clean.lower())

    report(100, "Lecture processing complete!")
    return LectureAnalysisSchema(
        title=suggested_title.strip() or str(data.get("title") or "Class Lecture"),
        course=suggested_course.strip() or str(data.get("course") or "General Course"),
        summary=str(data.get("summary") or combined_digest[:400]),
        notes=str(data.get("notes") or combined_digest),
        key_takeaways=takeaways,
        assignments=merged_assignments,
        topics=[str(t) for t in data.get("topics", []) if t],
    )


def transcribe_audio_groq(api_key: str, audio_bytes: bytes, filename: str = "chunk.wav") -> str:
    if not api_key.strip():
        raise RuntimeError("Groq API Key is required for Whisper audio transcription.")
    boundary = f"----ClassroomAIBoundary{uuid.uuid4().hex}"
    parts = [
        f"--{boundary}\r\n".encode("utf-8"),
        b'Content-Disposition: form-data; name="model"\r\n\r\n',
        b"whisper-large-v3-turbo\r\n",
        f"--{boundary}\r\n".encode("utf-8"),
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode("utf-8"),
        b"Content-Type: audio/wav\r\n\r\n",
        audio_bytes,
        b"\r\n",
        f"--{boundary}--\r\n".encode("utf-8"),
    ]
    body = b"".join(parts)
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "ClassroomAI/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        return res.get("text", "").strip()


# ==============================================================================
# 4. WINDOWS LIVE AUDIO CAPTURE MANAGER (WASAPI LOOPBACK + MICROPHONE)
# ==============================================================================
def list_audio_devices(include_loopback: bool = True) -> List[str]:
    if not HAS_PYAUDIO_LOOPBACK or pyaudio is None:
        return ["Default System Audio"]
    devices = []
    p = pyaudio.PyAudio()
    try:
        for idx in range(p.get_device_count()):
            dev = p.get_device_info_by_index(idx)
            is_loop = bool(dev.get("isLoopbackDevice", False))
            if include_loopback and is_loop:
                devices.append(f"[{idx}] {dev['name']}")
            elif not include_loopback and not is_loop and dev.get("maxInputChannels", 0) > 0:
                devices.append(f"[{idx}] {dev['name']}")
    finally:
        p.terminate()
    return devices if devices else ["[0] Default Audio Device"]


class LiveAudioCaptureManager:
    def __init__(self):
        self.is_recording = False
        self.is_paused = False
        self.last_error = ""
        self._chunks: List[str] = []
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def get_transcript(self) -> str:
        with self._lock:
            return " ".join(self._chunks).strip()

    def start(self, device_label: str, groq_api_key: str):
        if self.is_recording:
            self.is_paused = False
            return
        self.is_recording = True
        self.is_paused = False
        self.last_error = ""
        self._thread = threading.Thread(
            target=self._capture_loop, args=(device_label, groq_api_key), daemon=True
        )
        self._thread.start()

    def pause(self):
        self.is_paused = True

    def stop(self):
        self.is_recording = False
        self.is_paused = False

    def _capture_loop(self, device_label: str, groq_api_key: str):
        if not HAS_PYAUDIO_LOOPBACK or pyaudio is None:
            self.last_error = "PyAudioWPatch not available on this OS."
            self.is_recording = False
            return
        m = re.match(r"\[(\d+)\]", device_label)
        dev_idx = int(m.group(1)) if m else 0
        p = pyaudio.PyAudio()
        try:
            dev = p.get_device_info_by_index(dev_idx)
            rate = int(dev.get("defaultSampleRate", 16000))
            channels = max(1, min(2, int(dev.get("maxInputChannels", 1))))
            stream = p.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=rate,
                input=True,
                input_device_index=dev_idx,
                frames_per_buffer=1024,
            )
            while self.is_recording:
                if self.is_paused:
                    time.sleep(0.2)
                    continue
                frames = []
                for _ in range(int(rate / 1024 * 6)):
                    if not self.is_recording or self.is_paused:
                        break
                    frames.append(stream.read(1024, exception_on_overflow=False))
                if not frames:
                    continue
                wav_buf = io.BytesIO()
                with wave.open(wav_buf, "wb") as wf:
                    wf.setnchannels(channels)
                    wf.setsampwidth(2)
                    wf.setframerate(rate)
                    wf.writeframes(b"".join(frames))
                try:
                    txt = transcribe_audio_groq(groq_api_key, wav_buf.getvalue(), "live.wav")
                    if txt:
                        with self._lock:
                            self._chunks.append(txt)
                except Exception as err:
                    self.last_error = str(err)
            stream.stop_stream()
            stream.close()
        except Exception as err:
            self.last_error = str(err)
        finally:
            p.terminate()
            self.is_recording = False


# ==============================================================================
# 5. SESSION INITIALIZATION & GLOBAL BACKGROUND SERVICES (UNINTERRUPTED)
# ==============================================================================
if "workspace_loaded" not in st.session_state:
    loaded = load_workspace_data()
    st.session_state.lectures = loaded["lectures"]
    st.session_state.assignments = loaded["assignments"]
    st.session_state.workspace_loaded = True

st.session_state.setdefault("selected_lecture_id", None)
st.session_state.setdefault("live_transcript_draft", "")
st.session_state.setdefault("cloud_rec_state", "stopped")
st.session_state.setdefault("confirm_delete_id", None)
st.session_state.setdefault("live_batch_digests", [])
st.session_state.setdefault("live_batch_assignments", [])
st.session_state.setdefault("live_batch_processed_chars", 0)
st.session_state.setdefault("live_batch_running", False)
st.session_state.setdefault("live_engine_status", "⚪ Audio Engine Standby")
if "live_recorder" not in st.session_state:
    st.session_state.live_recorder = LiveAudioCaptureManager()

# Sync permanent vault from browser localStorage if container restarted
sync_permanent_browser_vault()


def pull_live_transcript_from_query_params() -> None:
    """Reads any newly transcribed live chunks pushed by the browser audio engine."""
    try:
        incoming_delta = st.query_params.get("live_delta", "")
        incoming_seq = st.query_params.get("live_seq", "")
        incoming_stat = st.query_params.get("live_stat", "")
        if incoming_stat:
            st.session_state.live_engine_status = urllib.parse.unquote(incoming_stat)
        if incoming_delta and incoming_seq != st.session_state.get("last_live_seq", ""):
            decoded_delta = urllib.parse.unquote(incoming_delta).strip()
            if decoded_delta:
                current_draft = st.session_state.live_transcript_draft.strip()
                st.session_state.live_transcript_draft = (
                    f"{current_draft} {decoded_delta}".strip() if current_draft else decoded_delta
                )
                st.session_state.last_live_seq = incoming_seq
            for qp_key in ("live_delta", "live_seq"):
                if qp_key in st.query_params:
                    del st.query_params[qp_key]
    except Exception:
        pass

    # Also sync Windows live recorder buffer if running on Windows desktop
    if os.name == "nt" and HAS_PYAUDIO_LOOPBACK:
        win_txt = st.session_state.live_recorder.get_transcript()
        if win_txt and len(win_txt) > len(st.session_state.live_transcript_draft):
            st.session_state.live_transcript_draft = win_txt


pull_live_transcript_from_query_params()


def render_invisible_browser_audio_engine(rec_state: str, source_mode: str, api_key: str):
    """
    Runs invisibly (height=0) across all pages so recording never stops when switching tabs.
    Streams every transcribed batch directly into the 'Live Class Transcript' box via URL query
    params + parent textarea injection so it works inside sandboxed Streamlit iframes.
    """
    safe_key_js = json.dumps(api_key.strip())
    components.html(
        f"""
        <script>
        (function() {{
            const STATE = "{rec_state}";
            const MODE = "{source_mode}";
            const API_KEY = {safe_key_js};
            const STORE_KEY = "classroom_ai_live_transcript_buffer";
            const w = window.parent || window;

            function setNativeTextareaValue(ta, value) {{
                const lastVal = ta.value;
                try {{
                    const proto = Object.getPrototypeOf(ta);
                    const desc = Object.getOwnPropertyDescriptor(proto, "value");
                    if (desc && desc.set) {{
                        desc.set.call(ta, value);
                    }} else {{
                        ta.value = value;
                    }}
                }} catch (e) {{
                    ta.value = value;
                }}
                if (ta._valueTracker) {{
                    ta._valueTracker.setValue(lastVal);
                }}
                ta.dispatchEvent(new Event("input", {{ bubbles: true }}));
                ta.dispatchEvent(new Event("change", {{ bubbles: true }}));
                ta.scrollTop = ta.scrollHeight;
            }}

            function pushTranscriptToLiveBox(fullText, newDelta, seqId, statusMsg) {{
                const cleanFull = (fullText || "").trim();
                try {{
                    if (cleanFull) w.sessionStorage.setItem(STORE_KEY, cleanFull);
                }} catch (e) {{}}
                try {{
                    const url = new URL(w.location.href);
                    let changed = false;
                    if (newDelta && seqId) {{
                        url.searchParams.set("live_delta", encodeURIComponent(newDelta.slice(0, 1400)));
                        url.searchParams.set("live_seq", String(seqId));
                        changed = true;
                    }}
                    if (statusMsg) {{
                        url.searchParams.set("live_stat", encodeURIComponent(statusMsg.slice(0, 140)));
                        changed = true;
                    }}
                    if (changed) {{
                        w.history.replaceState(null, "", url.toString());
                    }}
                }} catch (e) {{}}
                if (!cleanFull) return;
                try {{
                    const textareas = w.document.querySelectorAll("textarea");
                    for (const ta of textareas) {{
                        const aria = (ta.getAttribute("aria-label") || "").toLowerCase();
                        const ph = (ta.placeholder || "").toLowerCase();
                        if (aria.includes("live class transcript") || ph.includes("click 'record'")) {{
                            if (ta.value !== cleanFull) {{
                                setNativeTextareaValue(ta, cleanFull);
                            }}
                            break;
                        }}
                    }}
                }} catch (e) {{}}
            }}

            function encodeWav16k(samples, sampleRate) {{
                const ratio = sampleRate / 16000;
                const newLen = Math.round(samples.length / ratio);
                const down = new Float32Array(newLen);
                for (let i = 0; i < newLen; i++) {{
                    down[i] = samples[Math.min(Math.floor(i * ratio), samples.length - 1)];
                }}
                const buf = new ArrayBuffer(44 + down.length * 2);
                const view = new DataView(buf);
                function writeStr(off, s) {{
                    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
                }}
                writeStr(0, "RIFF");
                view.setUint32(4, 36 + down.length * 2, true);
                writeStr(8, "WAVE");
                writeStr(12, "fmt ");
                view.setUint32(16, 16, true);
                view.setUint16(20, 1, true);
                view.setUint16(22, 1, true);
                view.setUint32(24, 16000, true);
                view.setUint32(28, 32000, true);
                view.setUint16(32, 2, true);
                view.setUint16(34, 16, true);
                writeStr(36, "data");
                view.setUint32(40, down.length * 2, true);
                let offset = 44;
                for (let i = 0; i < down.length; i++, offset += 2) {{
                    const s = Math.max(-1, Math.min(1, down[i]));
                    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
                }}
                return new Blob([buf], {{ type: "audio/wav" }});
            }}

            if (!w.__classroomAudioEngine) {{
                w.__classroomAudioEngine = {{
                    active: false,
                    paused: false,
                    stream: null,
                    audioCtx: null,
                    processor: null,
                    speechRec: null,
                    buffers: [],
                    pendingBlobs: [],
                    inFlight: false,
                    backoffUntil: 0,
                    seqCounter: 0,
                    statusLabel: "⚪ Audio Engine Standby",
                    sampleRate: 48000,
                    timer: null,
                    finalText: "",
                    interimText: "",
                    mode: ""
                }};
            }}
            const eng = w.__classroomAudioEngine;
            eng.seqCounter = Number(eng.seqCounter) || 0;
            eng.pendingBlobs = Array.isArray(eng.pendingBlobs) ? eng.pendingBlobs : [];
            eng.buffers = Array.isArray(eng.buffers) ? eng.buffers : [];
            try {{
                if (!eng.finalText) eng.finalText = w.sessionStorage.getItem(STORE_KEY) || "";
            }} catch (e) {{}}

            if (w.__classroomSyncInterval) clearInterval(w.__classroomSyncInterval);
            w.__classroomSyncInterval = setInterval(() => {{
                let stored = "";
                try {{ stored = w.sessionStorage.getItem(STORE_KEY) || ""; }} catch (e) {{}}
                const base = stored.length > eng.finalText.length ? stored : eng.finalText;
                const combined = (base + (eng.interimText ? " " + eng.interimText : "")).trim();
                if (combined) {{
                    pushTranscriptToLiveBox(combined, "", 0, "");
                }}
            }}, 700);

            async function transcribeBlobWithFallback(wavBlob) {{
                const models = ["whisper-large-v3-turbo", "whisper-large-v3"];
                let lastErrMsg = "Rate limited";
                for (const mdl of models) {{
                    try {{
                        const fd = new FormData();
                        fd.append("model", mdl);
                        fd.append("file", wavBlob, "live_batch.wav");
                        const resp = await fetch("https://api.groq.com/openai/v1/audio/transcriptions", {{
                            method: "POST",
                            headers: {{ "Authorization": "Bearer " + API_KEY }},
                            body: fd
                        }});
                        if (resp.ok) {{
                            const data = await resp.json();
                            return {{ ok: true, text: (data.text || "").trim(), retryAfter: 0, errorMsg: "" }};
                        }}
                        const errTxt = await resp.text().catch(() => "");
                        if (resp.status === 401) {{
                            return {{ ok: false, text: "", retryAfter: 30, errorMsg: "Invalid Groq API Key (401)" }};
                        }}
                        if (resp.status === 429) {{
                            lastErrMsg = "Whisper rate limit (429)";
                            continue;
                        }}
                        lastErrMsg = "HTTP " + resp.status + ": " + errTxt.slice(0, 70);
                    }} catch (netErr) {{
                        return {{
                            ok: false,
                            text: "",
                            retryAfter: 8,
                            errorMsg: "Brave Shields / Network blocked Groq API — turn off Brave Shields for this site"
                        }};
                    }}
                }}
                return {{ ok: false, text: "", retryAfter: 5, errorMsg: lastErrMsg }};
            }}

            async function processPendingQueue() {{
                if (eng.inFlight || eng.pendingBlobs.length === 0) return;
                if (Date.now() < eng.backoffUntil) return;
                if (!API_KEY) {{
                    eng.statusLabel = "🟠 Enter Groq API Key in sidebar to transcribe live audio";
                    pushTranscriptToLiveBox(eng.finalText, "", 0, eng.statusLabel);
                    eng.pendingBlobs = [];
                    return;
                }}

                eng.inFlight = true;
                try {{
                    while (eng.pendingBlobs.length > 0 && Date.now() >= eng.backoffUntil) {{
                        const blob = eng.pendingBlobs[0];
                        const nextBatch = (Number(eng.seqCounter) || 0) + 1;
                        eng.statusLabel = "⏳ Transcribing live batch #" + nextBatch + "...";
                        pushTranscriptToLiveBox(eng.finalText, "", 0, eng.statusLabel);
                        const res = await transcribeBlobWithFallback(blob);
                        if (res.ok) {{
                            eng.pendingBlobs.shift();
                            eng.seqCounter = nextBatch;
                            if (res.text) {{
                                eng.finalText = (eng.finalText + " " + res.text).trim();
                            }}
                            eng.statusLabel = eng.active
                                ? "🔴 Live Capturing — Batch #" + (eng.seqCounter + 1) + " streaming..."
                                : "✅ Batch #" + eng.seqCounter + " transcribed";
                            pushTranscriptToLiveBox(eng.finalText, res.text || "", eng.seqCounter, eng.statusLabel);
                        }} else {{
                            eng.backoffUntil = Date.now() + (res.retryAfter * 1000);
                            eng.statusLabel = "⚠️ " + (res.errorMsg || "Paused") + " (retrying in " + res.retryAfter + "s)";
                            pushTranscriptToLiveBox(eng.finalText, "", 0, eng.statusLabel);
                            break;
                        }}
                    }}
                }} catch (err) {{
                    eng.backoffUntil = Date.now() + 4000;
                }} finally {{
                    eng.inFlight = false;
                }}
            }}

            async function flushChunkToWhisper() {{
                if (eng.buffers.length > 0) {{
                    const chunks = eng.buffers.splice(0, eng.buffers.length);
                    let totalLen = 0;
                    for (const c of chunks) totalLen += c.length;
                    if (totalLen >= eng.sampleRate * 0.4) {{
                        const merged = new Float32Array(totalLen);
                        let pos = 0;
                        let maxAmp = 0;
                        for (const c of chunks) {{
                            merged.set(c, pos);
                            for (let i = 0; i < c.length; i += 16) {{
                                const a = Math.abs(c[i]);
                                if (a > maxAmp) maxAmp = a;
                            }}
                            pos += c.length;
                        }}
                        if (maxAmp >= 0.0004) {{
                            const wavBlob = encodeWav16k(merged, eng.sampleRate);
                            eng.pendingBlobs.push(wavBlob);
                            if (eng.pendingBlobs.length > 24) eng.pendingBlobs.shift();
                        }} else {{
                            eng.statusLabel = "🔴 Listening (waiting for speech audio)...";
                            pushTranscriptToLiveBox(eng.finalText, "", 0, eng.statusLabel);
                        }}
                    }}
                }}
                await processPendingQueue();
            }}

            function startInstantMicSpeechPreview() {{
                const SR = w.SpeechRecognition || w.webkitSpeechRecognition || window.SpeechRecognition || window.webkitSpeechRecognition;
                if (!SR || MODE !== "mic") return;
                try {{
                    const rec = new SR();
                    rec.continuous = true;
                    rec.interimResults = true;
                    rec.lang = "en-US";
                    rec.onresult = function(ev) {{
                        let interim = "";
                        let finalSeg = "";
                        for (let i = ev.resultIndex; i < ev.results.length; i++) {{
                            const t = ev.results[i][0].transcript;
                            if (ev.results[i].isFinal) {{
                                finalSeg += " " + t;
                            }} else {{
                                interim += t;
                            }}
                        }}
                        if (finalSeg.trim()) {{
                            eng.seqCounter = (Number(eng.seqCounter) || 0) + 1;
                            eng.finalText = (eng.finalText + " " + finalSeg.trim()).trim();
                            pushTranscriptToLiveBox(eng.finalText, finalSeg.trim(), eng.seqCounter, "🔴 Live Mic Streaming...");
                        }}
                        eng.interimText = interim.trim();
                        const liveView = (eng.finalText + (eng.interimText ? " " + eng.interimText : "")).trim();
                        if (liveView) pushTranscriptToLiveBox(liveView, "", 0, "");
                    }};
                    rec.onend = function() {{
                        if (eng.active && !eng.paused && MODE === "mic") {{
                            try {{ rec.start(); }} catch (e) {{}}
                        }}
                    }};
                    rec.start();
                    eng.speechRec = rec;
                }} catch (e) {{}}
            }}

            async function startCapture() {{
                if (eng.active && eng.mode === MODE) {{
                    eng.paused = false;
                    return;
                }}
                await stopCapture(false);
                try {{
                    let stream;
                    const navDevices = (w.navigator && w.navigator.mediaDevices) ? w.navigator.mediaDevices : navigator.mediaDevices;
                    if (MODE === "tab") {{
                        stream = await navDevices.getDisplayMedia({{
                            video: true,
                            audio: true
                        }});
                        stream.getVideoTracks().forEach(t => t.stop());
                        if (stream.getAudioTracks().length === 0) {{
                            eng.statusLabel = "⚠️ No tab audio shared — click Stop, then Record and turn ON 'Share tab audio'";
                            pushTranscriptToLiveBox(eng.finalText, "", 0, eng.statusLabel);
                            return;
                        }}
                    }} else {{
                        stream = await navDevices.getUserMedia({{ audio: true }});
                    }}

                    const AudioCtx = w.AudioContext || w.webkitAudioContext || window.AudioContext || window.webkitAudioContext;
                    const ctx = new AudioCtx();
                    if (ctx.state === "suspended") await ctx.resume();
                    const src = ctx.createMediaStreamSource(stream);
                    const proc = ctx.createScriptProcessor(4096, 1, 1);

                    eng.stream = stream;
                    eng.audioCtx = ctx;
                    eng.processor = proc;
                    eng.sampleRate = ctx.sampleRate || 48000;
                    eng.buffers = [];
                    eng.active = true;
                    eng.paused = false;
                    eng.mode = MODE;

                    const keepAlive = setInterval(() => {{
                        if (!eng.active) {{
                            clearInterval(keepAlive);
                            return;
                        }}
                        if (eng.audioCtx && eng.audioCtx.state === "suspended") {{
                            eng.audioCtx.resume().catch(() => {{}});
                        }}
                    }}, 2000);

                    proc.onaudioprocess = function(e) {{
                        if (!eng.active || eng.paused) return;
                        const input = e.inputBuffer.getChannelData(0);
                        eng.buffers.push(new Float32Array(input));
                    }};

                    src.connect(proc);
                    proc.connect(ctx.destination);

                    if (MODE === "mic") startInstantMicSpeechPreview();

                    eng.statusLabel = "🔴 Live Capturing — Batch #1 streaming...";
                    pushTranscriptToLiveBox(eng.finalText, "", 0, eng.statusLabel);

                    eng.timer = setInterval(flushChunkToWhisper, 5000);
                }} catch (err) {{
                    eng.statusLabel = "⚠️ Audio permission blocked — click Stop, then Record and allow audio";
                    pushTranscriptToLiveBox(eng.finalText, "", 0, eng.statusLabel);
                }}
            }}

            async function stopCapture(clearBuffer) {{
                if (eng.timer) {{
                    clearInterval(eng.timer);
                    eng.timer = null;
                }}
                if (eng.speechRec) {{
                    try {{ eng.speechRec.stop(); }} catch (e) {{}}
                    eng.speechRec = null;
                }}
                eng.interimText = "";
                if (eng.active) {{
                    await flushChunkToWhisper();
                }}
                eng.active = false;
                eng.paused = false;
                try {{ if (eng.processor) eng.processor.disconnect(); }} catch (e) {{}}
                try {{ if (eng.audioCtx) eng.audioCtx.close(); }} catch (e) {{}}
                try {{ if (eng.stream) eng.stream.getTracks().forEach(t => t.stop()); }} catch (e) {{}}
                eng.processor = null;
                eng.audioCtx = null;
                eng.stream = null;
                if (clearBuffer) {{
                    pushTranscriptToLiveBox(eng.finalText, "", 0, "⚪ Audio Engine Standby");
                    eng.finalText = "";
                    eng.pendingBlobs = [];
                    try {{ w.sessionStorage.removeItem(STORE_KEY); }} catch (e) {{}}
                }}
            }}

            if (STATE === "recording") {{
                if (eng.finalText) {{
                    pushTranscriptToLiveBox(eng.finalText, "", 0, "");
                }}
                startCapture();
            }} else if (STATE === "paused") {{
                eng.paused = true;
                flushChunkToWhisper();
            }} else if (STATE === "stopped") {{
                stopCapture(true);
            }}
        }})();
        </script>
        """,
        height=0,
    )


def start_background_lecture_processing(
    engine_mode: str,
    groq_api_key: str,
    groq_model: str,
    ollama_url: str,
    local_model: str,
    transcript: str,
    suggested_title: str,
    suggested_course: str,
    source: str,
    precomputed_digests: Optional[List[str]] = None,
    precomputed_assignments: Optional[List[dict]] = None,
    precomputed_chars: int = 0,
):
    job = {
        "status": "running",
        "progress": 5,
        "message": "Starting background lecture extraction...",
        "error": "",
        "result": None,
        "title": suggested_title,
        "course": suggested_course,
        "source": source,
        "transcript": transcript,
    }
    st.session_state.bg_job = job

    def worker():
        try:
            def on_prog(pct: int, msg: str):
                job["progress"] = pct
                job["message"] = msg

            analysis = process_lecture_ai(
                engine_mode=engine_mode,
                groq_api_key=groq_api_key,
                groq_model=groq_model,
                ollama_url=ollama_url,
                local_model=local_model,
                transcript=transcript,
                suggested_title=suggested_title,
                suggested_course=suggested_course,
                progress_callback=on_prog,
                precomputed_digests=precomputed_digests,
                precomputed_assignments=precomputed_assignments,
                precomputed_chars=precomputed_chars,
            )
            job["result"] = analysis
            job["progress"] = 100
            job["status"] = "done"
        except Exception as err:
            job["error"] = str(err)
            job["status"] = "error"

    threading.Thread(target=worker, daemon=True).start()


# ==============================================================================
# 6. SIDEBAR: WORKSPACE NAVIGATION (TOP) + HYBRID AI ENGINE + BACKUP
# ==============================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">🎓 Classroom AI</div>
            <div class="sidebar-brand-sub">Smart Lecture Capture & Study Vault</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    lecture_count = len(st.session_state.lectures)
    pending_tasks = sum(1 for a in st.session_state.assignments if not a.get("completed"))

    # WORKSPACE NAVIGATION SECTION AT THE VERY TOP (ABOVE AI ENGINE)
    st.markdown('<div class="section-label">🧭 Workspace</div>', unsafe_allow_html=True)
    nav_choice = st.radio(
        "Workspace",
        options=[
            "🏠 Capture & Upload",
            f"📚 Library ({lecture_count})",
            f"✅ Assignments ({pending_tasks})",
        ],
        label_visibility="collapsed",
        key="main_workspace_nav",
    )

    st.divider()

    # AI ENGINE SECTION BELOW WORKSPACE NAVIGATION
    st.markdown('<div class="section-label">⚡ AI Engine</div>', unsafe_allow_html=True)
    mode_label = st.radio(
        "Processing Mode",
        options=[
            "☁️ Cloud AI (Groq — 24/7 Phone & Tab)",
            "🖥️ Local Ollama (Laptop Offline)",
        ],
        index=0,
        key="ai_engine_mode_radio",
    )
    engine_mode = "cloud" if mode_label.startswith("☁️") else "local"

    default_key = get_default_groq_key()
    groq_api_key = default_key
    groq_model = "llama-3.1-8b-instant"
    ollama_url = "http://localhost:11434"
    local_model = "llama3.2"

    if engine_mode == "cloud":
        groq_api_key = st.text_input(
            "Groq API Key",
            value=default_key,
            type="password",
            help="Stored automatically if configured in Streamlit Secrets.",
        )
        active_models = fetch_active_groq_models(groq_api_key)
        groq_model = st.selectbox("Groq Cloud Model", options=active_models, index=0)

        if groq_api_key.strip():
            st.markdown(
                '<div class="status-pill-ready">🟢 Groq Cloud Ready (24/7 Active)</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-pill-warn">🟠 Enter Groq API Key to enable Cloud AI</div>',
                unsafe_allow_html=True,
            )
    else:
        ollama_url = st.text_input("Ollama Server URL", value="http://localhost:11434")
        ollama_ok, ollama_models = check_ollama_status(ollama_url)
        local_model = st.selectbox("Local Ollama Model", options=ollama_models, index=0)
        if ollama_ok:
            st.markdown(
                '<div class="status-pill-ready">🟢 Local Ollama Connected</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-pill-warn">🟠 Ollama Offline (Run `ollama serve`)</div>',
                unsafe_allow_html=True,
            )

    st.divider()
    with st.expander("💾 Permanent Vault Backup"):
        st.caption("All notes are saved permanently and can only be deleted by you.")
        backup_blob = json.dumps(
            {
                "lectures": st.session_state.lectures,
                "assignments": st.session_state.assignments,
            },
            indent=2,
        )
        st.download_button(
            "⬇️ Export All Notes (.json)",
            data=backup_blob,
            file_name="classroom_ai_backup.json",
            mime="application/json",
            use_container_width=True,
        )
        restore_file = st.file_uploader(
            "Restore Backup (.json)",
            type=["json"],
            key="sidebar_vault_restore",
        )
        if restore_file is not None:
            if st.button("📥 Import & Merge Notes", use_container_width=True):
                try:
                    imported = json.loads(restore_file.getvalue().decode("utf-8"))
                    existing_ids = {x["id"] for x in st.session_state.lectures}
                    added = 0
                    for lec in reversed(imported.get("lectures", [])):
                        if lec.get("id") and lec["id"] not in existing_ids:
                            st.session_state.lectures.insert(0, lec)
                            existing_ids.add(lec["id"])
                            added += 1
                    existing_tids = {t["id"] for t in st.session_state.assignments}
                    for task in reversed(imported.get("assignments", [])):
                        if task.get("id") and task["id"] not in existing_tids:
                            st.session_state.assignments.insert(0, task)
                            existing_tids.add(task["id"])
                    save_workspace_data()
                    st.success(f"Restored {added} lecture(s)!")
                    st.rerun()
                except Exception as err:
                    st.error(f"Invalid backup file: {err}")


# ==============================================================================
# 7. GLOBAL BACKGROUND AUDIO ENGINE, AUTO-BATCHER & LIVE PROGRESS BANNER
# ==============================================================================
# Keep browser speech/tab listener running globally even when user switches tabs!
if not (os.name == "nt" and HAS_PYAUDIO_LOOPBACK):
    render_invisible_browser_audio_engine(
        st.session_state.cloud_rec_state,
        st.session_state.get("cloud_source_code", "tab"),
        groq_api_key,
    )

# Automatic Live Rolling Batch Processing while recording (every ~6,000 new chars)
unprocessed_len = len(st.session_state.live_transcript_draft) - st.session_state.live_batch_processed_chars
if (
    unprocessed_len >= 6000
    and not st.session_state.live_batch_running
    and (engine_mode == "local" or groq_api_key.strip())
):
    st.session_state.live_batch_running = True
    slice_start = st.session_state.live_batch_processed_chars
    slice_end = slice_start + 6000
    batch_chunk = st.session_state.live_transcript_draft[slice_start:slice_end]
    try:
        b_sys = (
            "Summarize this live lecture batch concisely in Markdown and extract any assignments. "
            'Return ONLY JSON: {"digest": "...", "assignments": [{"title": "...", "due_date": "...", "priority": "medium", "details": "..."}]}'
        )
        raw_b = (
            call_groq_chat(groq_api_key, groq_model, batch_chunk, system_prompt=b_sys, force_json=True)
            if engine_mode == "cloud"
            else call_local_ollama(ollama_url, local_model, batch_chunk, system_prompt=b_sys, force_json=True)
        )
        parsed_b = extract_json_object(raw_b)
        st.session_state.live_batch_digests.append(parsed_b.get("digest", batch_chunk[:1000]))
        for item in parsed_b.get("assignments", []):
            if isinstance(item, dict) and item.get("title"):
                st.session_state.live_batch_assignments.append(item)
        st.session_state.live_batch_processed_chars = slice_end
    except Exception:
        pass
    finally:
        st.session_state.live_batch_running = False

# Global Background AI Processing Progress Banner (visible across all pages!)
bg_job = st.session_state.get("bg_job")
if bg_job is not None:
    if bg_job["status"] == "running":
        with st.container(border=True):
            st.markdown(f"**⚡ Background Lecture Processing:** {bg_job['message']} (`{bg_job['progress']}%`)")
            st.progress(int(bg_job["progress"]))
        time.sleep(0.8)
        st.rerun()
    elif bg_job["status"] == "done" and bg_job.get("result") is not None:
        rec = add_lecture_record(
            title=bg_job["title"],
            course=bg_job["course"],
            source=bg_job["source"],
            transcript=bg_job["transcript"],
            analysis=bg_job["result"],
        )
        if bg_job["source"] == "recording":
            st.session_state.live_transcript_draft = ""
            st.session_state.live_batch_digests = []
            st.session_state.live_batch_assignments = []
            st.session_state.live_batch_processed_chars = 0
        st.session_state.bg_job = None
        st.session_state.selected_lecture_id = rec["id"]
        st.rerun()
    elif bg_job["status"] == "error":
        st.error(f"Processing failed: {bg_job['error']}")
        if st.button("Dismiss Error"):
            st.session_state.bg_job = None
            st.rerun()


# ==============================================================================
# 8. LECTURE DETAIL VIEW (WHEN A LECTURE IS OPENED FROM LIBRARY OR PROCESSED)
# ==============================================================================
selected_lecture = next(
    (
        lec
        for lec in st.session_state.lectures
        if lec["id"] == st.session_state.selected_lecture_id
    ),
    None,
)

if selected_lecture is not None:
    if st.button("← Back to Workspace"):
        st.session_state.selected_lecture_id = None
        st.rerun()

    topics_html = ""
    if selected_lecture.get("topics"):
        badges_html = "".join(
            f'<span class="topic-badge">#{t}</span>' for t in selected_lecture["topics"]
        )
        topics_html = f'<div style="margin-top:0.65rem;">{badges_html}</div>'

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">{selected_lecture["title"]}</div>
            <p class="hero-subtitle">📘 {selected_lecture['course']} &nbsp;•&nbsp; 🕒 {selected_lecture['created_at']} &nbsp;•&nbsp; 📝 {len(selected_lecture['transcript'].split()):,} words</p>
            {topics_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    word_bytes, word_ext, word_mime = build_complete_word_document(
        [selected_lecture], st.session_state.assignments
    )
    safe_doc_name = re.sub(
        r"[^a-zA-Z0-9_-]+", "_", selected_lecture["title"]
    ).strip("_") or "Lecture_Notes"
    st.download_button(
        f"📄 Export Complete Word Document (.{word_ext}) — Summary + Assignments + Notes",
        data=word_bytes,
        file_name=f"{safe_doc_name}_Complete.{word_ext}",
        mime=word_mime,
        type="primary",
        use_container_width=True,
        key=f"export_full_word_{selected_lecture['id']}",
    )

    tab_sum, tab_notes, tab_tasks, tab_trans, tab_qa = st.tabs(
        [
            "📋 Summary & Takeaways",
            "📖 Detailed Study Notes",
            "✅ Extracted Assignments",
            "🎙️ Full Transcript",
            "💬 Ask Lecture AI",
        ]
    )

    with tab_sum:
        st.subheader("Executive Summary")
        st.write(selected_lecture.get("summary", ""))

        st.subheader("Key Concepts & Takeaways")
        for item in selected_lecture.get("key_takeaways", []):
            st.markdown(
                f'<div class="takeaway-card"><strong>{item.get("concept", "")}</strong><br/>{item.get("explanation", "")}</div>',
                unsafe_allow_html=True,
            )

    with tab_notes:
        st.markdown(selected_lecture.get("notes", ""))
        st.download_button(
            "⬇️ Download Study Notes (.md)",
            data=f"# {selected_lecture['title']}\n\n## Summary\n{selected_lecture['summary']}\n\n## Study Notes\n{selected_lecture['notes']}",
            file_name=f"{selected_lecture['title'].replace(' ', '_')}_notes.md",
            mime="text/markdown",
        )

    with tab_tasks:
        lec_tasks = [
            a
            for a in st.session_state.assignments
            if a.get("lecture_id") == selected_lecture["id"]
        ]
        if not lec_tasks:
            st.info("No assignments or homework deadlines were stated in this lecture.")
        else:
            for task in lec_tasks:
                checked = st.checkbox(
                    f"**{task['title']}** — Due: `{task['due_date']}` ({task['priority'].upper()})",
                    value=task["completed"],
                    key=f"detail_task_{task['id']}",
                )
                if checked != task["completed"]:
                    task["completed"] = checked
                    save_workspace_data()
                    st.rerun()
                if task.get("details"):
                    st.caption(task["details"])

    with tab_trans:
        st.text_area(
            "Full Captured Lecture Transcript",
            value=selected_lecture.get("transcript", ""),
            height=340,
            disabled=True,
        )

    with tab_qa:
        st.caption("Ask any question grounded strictly in this lecture's transcript and notes.")
        for msg in selected_lecture.get("chat_history", []):
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        user_q = st.chat_input("Ask a question about this lecture...")
        if user_q:
            selected_lecture.setdefault("chat_history", []).append(
                {"role": "user", "content": user_q}
            )
            with st.chat_message("user"):
                st.write(user_q)

            with st.chat_message("assistant"):
                with st.spinner("Searching lecture notes..."):
                    try:
                        sys_prompt = (
                            "You are a helpful academic study assistant. Answer the student's question "
                            "using ONLY the provided lecture notes and transcript.\n\n"
                            f"Lecture Title: {selected_lecture['title']}\n"
                            f"Summary: {selected_lecture['summary']}\n"
                            f"Notes:\n{selected_lecture['notes']}\n\n"
                            f"Transcript Excerpt:\n{selected_lecture['transcript'][:6000]}"
                        )
                        answer = (
                            call_groq_chat(
                                groq_api_key,
                                groq_model,
                                user_q,
                                system_prompt=sys_prompt,
                                force_json=False,
                            )
                            if engine_mode == "cloud"
                            else call_local_ollama(
                                ollama_url,
                                local_model,
                                user_q,
                                system_prompt=sys_prompt,
                                force_json=False,
                            )
                        )
                    except Exception as err:
                        answer = f"Could not answer question: {err}"
                st.write(answer)
                selected_lecture["chat_history"].append(
                    {"role": "assistant", "content": answer}
                )
                save_workspace_data()


# ==============================================================================
# 9. MAIN WORKSPACE VIEWS (CAPTURE & UPLOAD, LIBRARY, ASSIGNMENTS)
# ==============================================================================
elif nav_choice.startswith("🏠"):
    total_words = sum(
        len(l.get("transcript", "").split()) for l in st.session_state.lectures
    )
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">Capture Your Class, Keep Every Insight</div>
            <p class="hero-subtitle">Record online class audio (Speakers, Wired Headphones & Bluetooth Earbuds), capture microphone speech, or upload transcripts.</p>
            <div class="kpi-grid">
                <div class="kpi-box">
                    <div class="kpi-label">Saved Lectures</div>
                    <div class="kpi-value">📚 {lecture_count}</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Pending Tasks</div>
                    <div class="kpi-value">✅ {pending_tasks}</div>
                </div>
                <div class="kpi-box">
                    <div class="kpi-label">Words Captured</div>
                    <div class="kpi-value">📝 {total_words:,}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    is_windows = os.name == "nt" and HAS_PYAUDIO_LOOPBACK
    recorder: LiveAudioCaptureManager = st.session_state.live_recorder

    mode_tab1, mode_tab2 = st.tabs(
        ["🎙️ Record & Audio Upload", "📄 Paste Transcript & Subtitle File"]
    )

    with mode_tab1:
        meta_col1, meta_col2 = st.columns(2)
        with meta_col1:
            rec_title = st.text_input(
                "Lecture Title (Optional)",
                placeholder="e.g., Operating Systems — Deadlocks",
                key="rec_lecture_title",
            )
        with meta_col2:
            rec_course = st.text_input(
                "Course Name (Optional)",
                placeholder="e.g., CS-301 Operating Systems",
                key="rec_course_name",
            )

        if is_windows:
            src_choice = st.radio(
                "Audio Capture Source",
                options=[
                    "🔊 Online Class Audio (Zoom / Meet / Teams — Works with Bluetooth & Headphones)",
                    "🎙️ Microphone (In-Person Class / Voice)",
                ],
                horizontal=True,
                key="win_audio_source",
            )
            is_loopback_mode = src_choice.startswith("🔊")
            dev_list = list_audio_devices(include_loopback=is_loopback_mode)
            selected_device = st.selectbox("Audio Input Device", options=dev_list)
        else:
            cloud_src_choice = st.radio(
                "Audio Capture Source",
                options=[
                    "🔊 Online Class Tab Audio (Zoom / Meet / Teams — Works with Bluetooth & Headphones)",
                    "🎙️ Microphone (In-Person Class / Phone / Tablet)",
                ],
                horizontal=True,
                key="cloud_audio_source",
            )
            st.session_state.cloud_source_code = (
                "tab" if cloud_src_choice.startswith("🔊") else "mic"
            )

        active_now = (
            recorder.is_recording
            if is_windows
            else (st.session_state.cloud_rec_state == "recording")
        )
        paused_now = (
            recorder.is_paused
            if is_windows
            else (st.session_state.cloud_rec_state == "paused")
        )

        if active_now:
            st.markdown(
                '<div class="rec-banner-active">🔴 <strong>LIVE RECORDING IN PROGRESS</strong> — Listening & transcribing continuously (even while browsing Library)...</div>',
                unsafe_allow_html=True,
            )
        elif paused_now:
            st.markdown(
                '<div class="rec-banner-idle">⏸️ <strong>RECORDING PAUSED</strong> — Click Record to resume or Process Lecture to generate notes.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="rec-banner-idle">⚪ <strong>READY TO RECORD</strong> — Click <strong>Record</strong> to start capturing live class audio.</div>',
                unsafe_allow_html=True,
            )

        btn_col1, btn_col2, btn_col3, btn_col4 = st.columns(4)
        trigger_process_from_top = False

        with btn_col1:
            if st.button(
                "🔴 Record",
                type="primary",
                use_container_width=True,
                disabled=active_now,
                key="btn_live_record",
            ):
                if is_windows:
                    recorder.start(selected_device, groq_api_key)
                else:
                    st.session_state.cloud_rec_state = "recording"
                st.rerun()

        with btn_col2:
            if st.button(
                "⏸️ Pause",
                use_container_width=True,
                disabled=not active_now,
                key="btn_live_pause",
            ):
                if is_windows:
                    recorder.pause()
                else:
                    st.session_state.cloud_rec_state = "paused"
                st.rerun()

        with btn_col3:
            if st.button(
                "⏹️ Stop",
                use_container_width=True,
                disabled=not (active_now or paused_now),
                key="btn_live_stop",
            ):
                if is_windows:
                    recorder.stop()
                    latest = recorder.get_transcript()
                    if latest:
                        st.session_state.live_transcript_draft = latest
                else:
                    st.session_state.cloud_rec_state = "stopped"
                st.rerun()

        with btn_col4:
            if st.button(
                "✨ Process Lecture",
                type="primary",
                use_container_width=True,
                key="btn_live_process_top",
            ):
                if is_windows and recorder.is_recording:
                    recorder.stop()
                    latest = recorder.get_transcript()
                    if latest:
                        st.session_state.live_transcript_draft = latest
                elif not is_windows and st.session_state.cloud_rec_state != "stopped":
                    st.session_state.cloud_rec_state = "stopped"
                trigger_process_from_top = True

        if recorder.last_error:
            st.warning(f"Audio notice: {recorder.last_error}")

        if st.session_state.live_batch_digests:
            st.info(
                f"⚡ **Auto-Batch Active:** `{len(st.session_state.live_batch_digests)}` live batch(es) "
                f"(`{st.session_state.live_batch_processed_chars:,}` chars) already summarized automatically while recording!"
            )

        @st.fragment(run_every=3 if active_now else None)
        def render_live_transcript_box():
            pull_live_transcript_from_query_params()
            if active_now:
                st.caption(f"Live Stream Status: {st.session_state.live_engine_status}")
            updated_val = st.text_area(
                "Live Class Transcript (Updates automatically while listening)",
                value=st.session_state.live_transcript_draft,
                height=240,
                placeholder="Click 'Record' to capture class audio, then 'Stop' and 'Process Lecture'...",
                key="live_transcript_widget_box",
            )
            if updated_val != st.session_state.live_transcript_draft:
                st.session_state.live_transcript_draft = updated_val

        render_live_transcript_box()

        with st.expander("🎧 Or Upload Recorded Class Audio File (.mp3, .wav, .m4a, .webm, .ogg)"):
            audio_upload = st.file_uploader(
                "Upload Audio Recording to Transcribe & Process Automatically",
                type=["mp3", "wav", "m4a", "webm", "ogg", "mp4"],
                key="direct_audio_file_uploader",
            )
            if audio_upload is not None:
                if st.button("🎙️ Transcribe Uploaded Audio into Transcript", type="primary", use_container_width=True):
                    if not groq_api_key.strip():
                        st.error("Please enter your Groq API Key in the sidebar first.")
                    else:
                        with st.spinner("Transcribing audio via Groq Whisper..."):
                            try:
                                raw_audio_bytes = audio_upload.getvalue()
                                # Split large audio files into ~4MB chunks so Whisper never exceeds size limits
                                chunk_bytes = 4 * 1024 * 1024
                                transcribed_parts = []
                                total_parts = max(1, math.ceil(len(raw_audio_bytes) / chunk_bytes))
                                prog_a = st.progress(0, text="Transcribing audio...")
                                for idx_p in range(total_parts):
                                    part_slice = raw_audio_bytes[idx_p * chunk_bytes : (idx_p + 1) * chunk_bytes]
                                    part_txt = transcribe_audio_groq(
                                        groq_api_key, part_slice, filename=audio_upload.name
                                    )
                                    if part_txt:
                                        transcribed_parts.append(part_txt)
                                    prog_a.progress(int(((idx_p + 1) / total_parts) * 100))
                                full_audio_txt = " ".join(transcribed_parts).strip()
                                if full_audio_txt:
                                    st.session_state.live_transcript_draft = (
                                        f"{st.session_state.live_transcript_draft} {full_audio_txt}".strip()
                                    )
                                    st.success("Audio transcribed! Click 'Process Lecture & Extract Notes' below.")
                                    st.rerun()
                                else:
                                    st.warning("No speech detected in the uploaded audio file.")
                            except Exception as err:
                                st.error(f"Audio transcription failed: {err}")

        save_col1, save_col2 = st.columns(2)

        with save_col1:
            if st.button(
                "💾 Save Transcript Only",
                use_container_width=True,
                disabled=not st.session_state.live_transcript_draft.strip(),
                key="btn_save_transcript_only",
            ):
                draft_text = st.session_state.live_transcript_draft.strip()
                quick_analysis = LectureAnalysisSchema(
                    title=rec_title.strip() or "Saved Class Transcript",
                    course=rec_course.strip() or "General Course",
                    summary=draft_text[:300] + ("..." if len(draft_text) > 300 else ""),
                    notes=draft_text,
                )
                rec = add_lecture_record(
                    title=rec_title,
                    course=rec_course,
                    source="transcript",
                    transcript=draft_text,
                    analysis=quick_analysis,
                )
                st.session_state.live_transcript_draft = ""
                st.session_state.live_batch_digests = []
                st.session_state.live_batch_assignments = []
                st.session_state.live_batch_processed_chars = 0
                st.session_state.selected_lecture_id = rec["id"]
                st.rerun()

        with save_col2:
            trigger_process_bottom = st.button(
                "✨ Process Lecture & Extract Notes",
                type="primary",
                use_container_width=True,
                disabled=not st.session_state.live_transcript_draft.strip(),
                key="btn_process_lecture_bottom",
            )

        if trigger_process_from_top or trigger_process_bottom:
            draft_text = st.session_state.live_transcript_draft.strip()
            if not draft_text:
                st.warning("Transcript is empty. Record or paste lecture text first.")
            else:
                start_background_lecture_processing(
                    engine_mode=engine_mode,
                    groq_api_key=groq_api_key,
                    groq_model=groq_model,
                    ollama_url=ollama_url,
                    local_model=local_model,
                    transcript=draft_text,
                    suggested_title=rec_title,
                    suggested_course=rec_course,
                    source="recording",
                    precomputed_digests=st.session_state.live_batch_digests,
                    precomputed_assignments=st.session_state.live_batch_assignments,
                    precomputed_chars=st.session_state.live_batch_processed_chars,
                )
                st.rerun()

    with mode_tab2:
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            paste_title = st.text_input(
                "Lecture Title (Optional)",
                placeholder="e.g., Data Structures — Binary Search Trees",
                key="paste_title_input",
            )
        with p_col2:
            paste_course = st.text_input(
                "Course Name (Optional)",
                placeholder="e.g., CS-201 Algorithms",
                key="paste_course_input",
            )

        sub_file = st.file_uploader(
            "Upload Transcript or Zoom/Teams Caption File (.txt, .vtt, .srt, .md)",
            type=["txt", "vtt", "srt", "md"],
        )
        uploaded_text = ""
        if sub_file is not None:
            raw_bytes = sub_file.getvalue().decode("utf-8", errors="ignore")
            uploaded_text = clean_subtitle_or_transcript(raw_bytes)

        pasted_transcript = st.text_area(
            "Paste Full Lecture Transcript",
            value=uploaded_text,
            height=240,
            placeholder="Paste your Zoom/Meet transcript or lecture notes here...",
        )

        if st.button(
            "✨ Process Lecture & Extract Notes",
            type="primary",
            use_container_width=True,
            disabled=not pasted_transcript.strip(),
            key="paste_process_lecture_btn",
        ):
            clean_txt = clean_subtitle_or_transcript(pasted_transcript)
            start_background_lecture_processing(
                engine_mode=engine_mode,
                groq_api_key=groq_api_key,
                groq_model=groq_model,
                ollama_url=ollama_url,
                local_model=local_model,
                transcript=clean_txt,
                suggested_title=paste_title,
                suggested_course=paste_course,
                source="upload",
            )
            st.rerun()


# ==============================================================================
# 10. LIBRARY VIEW (SEPARATE LECTURE EXPORTS + COMBINED STUDY BOOK)
# ==============================================================================
elif nav_choice.startswith("📚"):
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">📚 Lecture Library</div>
            <p class="hero-subtitle">All {lecture_count} permanently saved lectures — export each lecture separately or combine into one complete study book.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.lectures:
        st.info("No lectures saved yet. Go to **Capture & Upload** to record or paste your first class!")
    else:
        all_word_bytes, all_word_ext, all_word_mime = build_complete_word_document(
            st.session_state.lectures, st.session_state.assignments
        )
        st.download_button(
            f"📚 Export ALL Lectures Combined (.{all_word_ext}) — Summary + Assignments + Notes",
            data=all_word_bytes,
            file_name=f"Classroom_AI_All_Lectures.{all_word_ext}",
            mime=all_word_mime,
            type="primary",
            use_container_width=True,
            key="export_all_lectures_word_btn",
        )
        st.divider()

        search_q = st.text_input("🔍 Search lectures by title, course, or topic", placeholder="Type a keyword to filter...")
        for lec_idx, lec in enumerate(st.session_state.lectures, start=1):
            haystack = f"{lec['title']} {lec['course']} {' '.join(lec.get('topics', []))}".lower()
            if search_q.strip() and search_q.lower() not in haystack:
                continue

            with st.container(border=True):
                c1, c2 = st.columns([3.6, 1.4])
                with c1:
                    st.subheader(f"{lec_idx}. {lec['title']}")
                    st.caption(f"📘 {lec['course']}  •  🕒 {lec['created_at']}  •  📝 {len(lec.get('transcript', '').split()):,} words")
                    st.write(lec.get("summary", "")[:240] + ("..." if len(lec.get("summary", "")) > 240 else ""))
                    if lec.get("topics"):
                        st.markdown(
                            "".join(f'<span class="topic-badge">#{t}</span>' for t in lec["topics"][:5]),
                            unsafe_allow_html=True,
                        )
                with c2:
                    if st.button("📖 Open Notes →", key=f"open_{lec['id']}", type="primary", use_container_width=True):
                        st.session_state.confirm_delete_id = None
                        st.session_state.selected_lecture_id = lec["id"]
                        st.rerun()

                    lec_word_bytes, lec_word_ext, lec_word_mime = build_complete_word_document(
                        [lec], st.session_state.assignments
                    )
                    lec_safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", lec["title"]).strip("_") or f"Lecture_{lec_idx}"
                    st.download_button(
                        f"📄 Export Lecture {lec_idx} (.{lec_word_ext})",
                        data=lec_word_bytes,
                        file_name=f"Lecture_{lec_idx}_{lec_safe_name}.{lec_word_ext}",
                        mime=lec_word_mime,
                        use_container_width=True,
                        key=f"lib_export_single_{lec['id']}",
                    )

                    if st.session_state.get("confirm_delete_id") == lec["id"]:
                        st.warning("Delete permanently?")
                        d_yes, d_no = st.columns(2)
                        with d_yes:
                            if st.button("Yes", key=f"yes_del_{lec['id']}", type="primary", use_container_width=True):
                                st.session_state.lectures = [
                                    x for x in st.session_state.lectures if x["id"] != lec["id"]
                                ]
                                st.session_state.assignments = [
                                    a for a in st.session_state.assignments if a.get("lecture_id") != lec["id"]
                                ]
                                st.session_state.confirm_delete_id = None
                                save_workspace_data()
                                st.rerun()
                        with d_no:
                            if st.button("No", key=f"no_del_{lec['id']}", use_container_width=True):
                                st.session_state.confirm_delete_id = None
                                st.rerun()
                    else:
                        if st.button("🗑️ Delete", key=f"del_{lec['id']}", use_container_width=True):
                            st.session_state.confirm_delete_id = lec["id"]
                            st.rerun()


# ==============================================================================
# 11. ASSIGNMENTS & DEADLINES VIEW
# ==============================================================================
elif nav_choice.startswith("✅"):
    completed_count = sum(1 for a in st.session_state.assignments if a.get("completed"))
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">✅ Assignments & Deadlines</div>
            <p class="hero-subtitle">{pending_tasks} pending task(s) &nbsp;•&nbsp; {completed_count} completed — detected automatically from your classes.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.assignments:
        st.info("No assignments extracted yet. Process a lecture to detect tasks automatically.")
    else:
        for task in st.session_state.assignments:
            with st.container(border=True):
                checked = st.checkbox(
                    f"**{task['title']}**  •  📘 {task['course']}  •  📅 Due: `{task['due_date']}`",
                    value=task["completed"],
                    key=f"all_task_{task['id']}",
                )
                if checked != task["completed"]:
                    task["completed"] = checked
                    save_workspace_data()
                    st.rerun()
                if task.get("details"):
                    st.caption(task["details"])
