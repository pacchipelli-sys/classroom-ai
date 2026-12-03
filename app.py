"""
Classroom AI — Hybrid Cloud & Offline Lecture Capture & Study Workspace
=======================================================================
Features:
1. Works 24/7 on Streamlit Cloud (Phone, Tablet, Laptop) via Groq Cloud API + Secrets,
   and offline on Windows laptops via Local Ollama + WASAPI Loopback.
2. Permanent native Streamlit controls (Record, Pause, Stop, Process Lecture) that never
   disappear or unmount during reruns.
3. Real-time live transcript streaming while capturing Zoom / Meet / Teams tab audio
   (including Bluetooth earbuds & wired headphones) or Microphone speech.
4. Automatic Live Rolling Batch Processing: As live transcript grows during class, every
   ~6,000 characters is automatically summarized in the background without user intervention
   so long 60–90+ minute lectures never hit Groq's per-minute token limit.
5. Live percentage progress bar (0% -> 100%) during lecture analysis.
6. Structured JSON extraction: Executive Summary, Key Takeaways, Markdown Study Notes,
   Topics, Actionable Assignments/Deadlines, Library, and Interactive Lecture Q&A.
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
# 1. PAGE CONFIG & DESIGN TOKENS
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
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin-bottom: 0.2rem;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        opacity: 0.78;
        margin-bottom: 1.25rem;
    }
    .status-pill-ready {
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.45);
        color: #10b981;
        padding: 0.55rem 0.85rem;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.88rem;
        margin-top: 0.4rem;
    }
    .status-pill-warn {
        background: rgba(245, 158, 11, 0.14);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #f59e0b;
        padding: 0.55rem 0.85rem;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.88rem;
        margin-top: 0.4rem;
    }
    .rec-banner-active {
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(239, 68, 68, 0.45);
        padding: 0.65rem 1rem;
        border-radius: 10px;
        font-weight: 600;
        margin-bottom: 0.75rem;
    }
    .rec-banner-idle {
        background: rgba(100, 116, 139, 0.10);
        border: 1px solid rgba(100, 116, 139, 0.30);
        padding: 0.65rem 1rem;
        border-radius: 10px;
        font-weight: 500;
        margin-bottom: 0.75rem;
    }
    .takeaway-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
        background: rgba(128, 128, 128, 0.04);
    }
    .topic-badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(99, 102, 241, 0.15);
        color: #818cf8;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 2. DATA MODELS & PERSISTENT WORKSPACE STORAGE
# ==============================================================================
DATA_DIR = Path("classroom_ai_data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
WORKSPACE_FILE = DATA_DIR / "workspace.json"


class KeyTakeawayItem(BaseModel):
    concept: str = Field(default="Key Concept")
    explanation: str = Field(default="")


class ExtractedAssignmentItem(BaseModel):
    title: str = Field(default="Review Lecture Material")
    details: str = Field(default="")
    due_date: Optional[str] = Field(default=None)
    priority: str = Field(default="medium")


class LectureAnalysisSchema(BaseModel):
    title: str = Field(default="Untitled Lecture")
    course: str = Field(default="General Course")
    summary: str = Field(default="")
    key_takeaways: List[KeyTakeawayItem] = Field(default_factory=list)
    notes: str = Field(default="")
    topics: List[str] = Field(default_factory=list)
    assignments: List[ExtractedAssignmentItem] = Field(default_factory=list)


def load_workspace_data() -> dict:
    """Loads saved lectures and assignments from local disk safely."""
    if WORKSPACE_FILE.exists():
        try:
            raw = json.loads(WORKSPACE_FILE.read_text(encoding="utf-8"))
            return {
                "lectures": raw.get("lectures", []),
                "assignments": raw.get("assignments", []),
            }
        except Exception:
            pass
    return {"lectures": [], "assignments": []}


def save_workspace_data() -> None:
    """Persists current session lectures and assignments to disk and triggers browser vault sync."""
    try:
        payload = {
            "lectures": st.session_state.get("lectures", []),
            "assignments": st.session_state.get("assignments", []),
        }
        WORKSPACE_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass
    st.session_state.workspace_dirty = True


def sync_permanent_browser_vault() -> None:
    """
    Synchronizes all lectures & assignments with the browser's permanent `localStorage`
    so notes survive Streamlit Cloud container restarts/sleep and NEVER auto-delete.
    """
    if "browser_vault_hydrated" not in st.session_state:
        st.session_state.browser_vault_hydrated = False

    # Step 1: On initial page load, recover saved vault from browser localStorage via query param if disk was reset
    if not st.session_state.browser_vault_hydrated:
        st.session_state.browser_vault_hydrated = True
        qp_vault = st.query_params.get("restore_vault", "")
        if qp_vault:
            try:
                decoded = json.loads(urllib.parse.unquote(qp_vault))
                if isinstance(decoded, dict):
                    existing_ids = {x["id"] for x in st.session_state.lectures}
                    for lec in reversed(decoded.get("lectures", [])):
                        if lec.get("id") and lec["id"] not in existing_ids:
                            st.session_state.lectures.insert(0, lec)
                            existing_ids.add(lec["id"])
                    existing_task_ids = {t["id"] for t in st.session_state.assignments}
                    for task in reversed(decoded.get("assignments", [])):
                        if task.get("id") and task["id"] not in existing_task_ids:
                            st.session_state.assignments.insert(0, task)
                            existing_task_ids.add(task["id"])
                    save_workspace_data()
    return record


def build_complete_word_document(
    lectures: List[dict], all_assignments: List[dict]
) -> tuple[bytes, str, str]:
    """
    Generates ONE unified Word document containing for each lecture:
      1. Executive Summary (First)
      2. Assignments & Deadlines (Second)
      3. Detailed Study Notes, Key Takeaways & Extra Details (Last)
    Uses native `.docx` via `python-docx` if installed, or a clean Word-compatible `.doc` fallback.
    """
    if HAS_PYTHON_DOCX and Document is not None:
        doc = Document()

        for idx, lec in enumerate(lectures):
            if idx > 0:
                doc.add_page_break()

            title_p = doc.add_heading(lec.get("title", "Untitled Lecture"), level=0)
            meta_p = doc.add_paragraph(
                f"Course: {lec.get('course', 'General Course')}   |   Date: {lec.get('created_at', '')}"
            )
            if meta_p.runs:
                meta_p.runs[0].font.color.rgb = RGBColor(100, 116, 139)
                meta_p.runs[0].font.size = Pt(10)

            # ------------------------------------------------------------------
            # 1. FIRST: EXECUTIVE SUMMARY
            # ------------------------------------------------------------------
            doc.add_heading("1. Executive Summary", level=1)
            doc.add_paragraph(
                lec.get("summary", "").strip() or "No summary recorded."
            )

            # ------------------------------------------------------------------
            # 2. SECOND: ASSIGNMENTS & DEADLINES
            # ------------------------------------------------------------------
            doc.add_heading("2. Assignments & Deadlines", level=1)
            lec_tasks = [
                a
                for a in all_assignments
                if a.get("lecture_id") == lec.get("id")
            ]
            if not lec_tasks:
                doc.add_paragraph(
                    "No assignments or deadlines were stated in this lecture."
                )
            else:
                for task in lec_tasks:
                    status_box = "[Completed]" if task.get("completed") else "[Pending]"
                    p = doc.add_paragraph(style="List Bullet")
                    run_title = p.add_run(
                        f"{status_box} {task.get('title', 'Assignment')} "
                    )
                    run_title.bold = True
                    p.add_run(
                        f"(Due: {task.get('due_date', 'No deadline stated')} | Priority: {str(task.get('priority', 'medium')).upper()})"
                    )
                    if task.get("details"):
                        det_p = doc.add_paragraph(f"   Details: {task['details']}")
                        if det_p.runs:
                            det_p.runs[0].font.size = Pt(10)

            # ------------------------------------------------------------------
            # 3. LAST: DETAILED STUDY NOTES & EXTRA DETAILS
            # ------------------------------------------------------------------
            doc.add_heading("3. Detailed Study Notes & Extra Details", level=1)

            notes_text = lec.get("notes", "").strip()
            if notes_text:
                for raw_line in notes_text.splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith("### "):
                        doc.add_heading(line[4:].strip(), level=3)
                    elif line.startswith("## "):
                        doc.add_heading(line[3:].strip(), level=2)
                    elif line.startswith("# "):
                        doc.add_heading(line[2:].strip(), level=2)
                    elif line.startswith(("- ", "* ", "• ")):
                        clean_bullet = re.sub(r"\*\*(.*?)\*\*", r"\1", line[2:].strip())
                        doc.add_paragraph(clean_bullet, style="List Bullet")
                    else:
                        clean_para = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
                        doc.add_paragraph(clean_para)

            takeaways = lec.get("key_takeaways", [])
            if takeaways:
                doc.add_heading("Key Concepts & Takeaways", level=2)
                for item in takeaways:
                    p = doc.add_paragraph(style="List Bullet")
                    r1 = p.add_run(f"{item.get('concept', 'Concept')}: ")
                    r1.bold = True
                    p.add_run(item.get("explanation", ""))

            topics = lec.get("topics", [])
            if topics:
                doc.add_heading("Topics Covered", level=2)
                doc.add_paragraph(", ".join(f"#{t}" for t in topics))

        buf = io.BytesIO()
        doc.save(buf)
        return (
            buf.getvalue(),
            "docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )

    # Fallback: Rich HTML-based Word Document (.doc) opens natively in Microsoft Word & Google Docs
    html_parts = [
        "<html><head><meta charset='utf-8'><style>"
        "body{font-family:Calibri,Arial,sans-serif;line-height:1.5;color:#111827;}"
        "h1{color:#1e3a8a;border-bottom:2px solid #cbd5e1;padding-bottom:4px;}"
        "h2{color:#0f172a;margin-top:18px;}"
        ".meta{color:#64748b;font-size:11pt;margin-bottom:16px;}"
        "</style></head><body>"
    ]
    for idx, lec in enumerate(lectures):
        if idx > 0:
            html_parts.append("<br style='page-break-before:always;' />")
        html_parts.append(f"<h1>{lec.get('title', 'Untitled Lecture')}</h1>")
        html_parts.append(
            f"<div class='meta'>Course: {lec.get('course', 'General Course')} | Date: {lec.get('created_at', '')}</div>"
        )
        html_parts.append("<h2>1. Executive Summary</h2>")
        html_parts.append(f"<p>{lec.get('summary', '')}</p>")

        html_parts.append("<h2>2. Assignments &amp; Deadlines</h2>")
        lec_tasks = [
            a for a in all_assignments if a.get("lecture_id") == lec.get("id")
        ]
        if not lec_tasks:
            html_parts.append("<p>No assignments or deadlines stated.</p>")
        else:
            html_parts.append("<ul>")
            for t in lec_tasks:
                html_parts.append(
                    f"<li><strong>{t.get('title', '')}</strong> — Due: {t.get('due_date', 'No deadline')} "
                    f"({str(t.get('priority', 'medium')).upper()})<br/>{t.get('details', '')}</li>"
                )
            html_parts.append("</ul>")

        html_parts.append("<h2>3. Detailed Study Notes &amp; Extra Details</h2>")
        notes_html = (
            lec.get("notes", "")
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\n", "<br/>")
        )
        html_parts.append(f"<div>{notes_html}</div>")

        if lec.get("key_takeaways"):
            html_parts.append("<h3>Key Concepts &amp; Takeaways</h3><ul>")
            for item in lec["key_takeaways"]:
                html_parts.append(
                    f"<li><strong>{item.get('concept', '')}:</strong> {item.get('explanation', '')}</li>"
                )
            html_parts.append("</ul>")

    html_parts.append("</body></html>")
    return "".join(html_parts).encode("utf-8"), "doc", "application/msword"


# ==============================================================================
# 3. TRANSCRIPT PARSING, CHUNKING & JSON EXTRACTION HELPERS
# ==============================================================================
# 7. INITIALIZE SESSION STATE
# ==============================================================================
if "initialized" not in st.session_state:
    stored = load_workspace_data()
    st.session_state.lectures = stored["lectures"]
    st.session_state.assignments = stored["assignments"]
    st.session_state.selected_lecture_id = None
    st.session_state.confirm_delete_id = None
    st.session_state.live_transcript_draft = ""
    st.session_state.live_recorder = LiveAudioCaptureManager()
    st.session_state.cloud_rec_state = "stopped"
    st.session_state.live_batch_digests = []
    st.session_state.live_batch_assignments = []
    st.session_state.live_batch_processed_chars = 0
    st.session_state.live_batch_last_ts = 0.0
    st.session_state.initialized = True

# Keep permanent browser vault synced on every run so notes never auto-delete
sync_permanent_browser_vault()


# ==============================================================================
# 8. SIDEBAR: HYBRID AI ENGINE & NAVIGATION
# ==============================================================================
with st.sidebar:
    st.markdown("## 🎓 Classroom AI")
    st.caption("Cloud & Offline Lecture Workspace")
    st.divider()

    st.markdown("### ⚡ AI Engine")
    mode_label = st.radio(
        "Processing Mode",
        options=[
            "☁️ Cloud AI (Groq — 24/7 Phone & Tab)",
            "🖥️ Local Ollama (Laptop Offline)",
        ],
        index=0,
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
                '<div class="status-pill-ready">🟢 Groq Cloud Ready (Works 24/7 anywhere)</div>',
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
    lecture_count = len(st.session_state.lectures)
    pending_tasks = sum(1 for a in st.session_state.assignments if not a.get("completed"))

    nav_choice = st.radio(
        "Workspace",
        options=[
            "🏠 Capture & Upload",
            f"📚 Library ({lecture_count})",
            f"✅ Assignments ({pending_tasks})",
        ],
        label_visibility="collapsed",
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
# 9. LECTURE DETAIL VIEW (WHEN A LECTURE IS OPENED FROM LIBRARY OR PROCESSED)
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

    st.markdown(
        f'<div class="hero-title">{selected_lecture["title"]}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"📘 {selected_lecture['course']}  •  🕒 {selected_lecture['created_at']}  •  📝 {len(selected_lecture['transcript'].split()):,} words"
    )

    if selected_lecture.get("topics"):
        badges_html = "".join(
            f'<span class="topic-badge">#{t}</span>' for t in selected_lecture["topics"]
        )
        st.markdown(badges_html, unsafe_allow_html=True)

    # One-Click Unified Word Document Export (1. Summary -> 2. Assignments -> 3. Notes & Extra Details)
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
                            )
                            if engine_mode == "cloud"
                            else call_local_ollama(
                                ollama_url,
                                local_model,
                                user_q,
                                system_prompt=sys_prompt,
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
# 10. MAIN WORKSPACE VIEWS (CAPTURE & UPLOAD, LIBRARY, ASSIGNMENTS)
# ==============================================================================
elif nav_choice.startswith("🏠"):
    st.markdown(
        '<div class="hero-title">Capture Your Class, Keep Every Insight</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-subtitle">Record online class audio (Speakers, Wired Headphones & Bluetooth Earbuds), capture microphone speech, or upload transcripts.</div>',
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

        # Audio Source Selection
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
            cloud_source_code = "tab" if cloud_src_choice.startswith("🔊") else "mic"

        # Status Indicator Banner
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
                '<div class="rec-banner-active">🔴 <strong>LIVE RECORDING IN PROGRESS</strong> — Listening & transcribing in real time...</div>',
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

        # Permanent Native Action Buttons (Record, Pause, Stop, Process Lecture)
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

        # Run invisible persistent browser Web Audio engine in Online/Cloud mode
        if not is_windows:
            render_invisible_browser_audio_engine(
                rec_state=st.session_state.cloud_rec_state,
                capture_source=cloud_source_code,
                groq_api_key=groq_api_key,
            )

        if recorder.last_error:
            st.warning(f"Audio notice: {recorder.last_error}")

        # Pull latest live Windows transcript if recording
        if is_windows and recorder.is_recording:
            live_now = recorder.get_transcript()
            if live_now:
                st.session_state.live_transcript_draft = live_now

        # ----------------------------------------------------------------------
        # AUTOMATIC LIVE ROLLING BATCH PROCESSOR
        # Whenever 6,000+ new characters accumulate during live recording, process
        # that batch automatically in the background without user intervention!
        # ----------------------------------------------------------------------
        current_draft = st.session_state.live_transcript_draft
        unprocessed_len = len(current_draft) - st.session_state.live_batch_processed_chars
        batch_threshold = 6000 if engine_mode == "cloud" else 12000

        if (
            active_now
            and unprocessed_len >= batch_threshold
            and (time.time() - st.session_state.live_batch_last_ts) >= 14.0
            and (engine_mode != "cloud" or groq_api_key.strip())
        ):
            slice_end = st.session_state.live_batch_processed_chars + batch_threshold
            snap_dot = current_draft.rfind(
                ". ", st.session_state.live_batch_processed_chars, slice_end
            )
            if snap_dot > st.session_state.live_batch_processed_chars + 2000:
                slice_end = snap_dot + 1
            batch_slice = current_draft[
                st.session_state.live_batch_processed_chars : slice_end
            ].strip()
            if batch_slice:
                part_num = len(st.session_state.live_batch_digests) + 1
                try:
                    map_prompt = (
                        f"Extract concise notes and any stated assignments from live lecture Batch {part_num}.\n"
                        "Return ONLY valid JSON:\n"
                        '{"section_summary":"2-3 sentences","section_notes":"concise bullet points with **bold terms**",'
                        '"assignments":[{"title":"task","details":"details","due_date":null,"priority":"high|medium|low"}]}\n\n'
                        f"Transcript Batch {part_num}:\n{batch_slice}"
                    )
                    part_raw = (
                        call_groq_chat(groq_api_key, groq_model, map_prompt)
                        if engine_mode == "cloud"
                        else call_local_ollama(ollama_url, local_model, map_prompt)
                    )
                    part_json = extract_json_object(part_raw)
                    st.session_state.live_batch_digests.append(
                        f"### Part {part_num}\n{part_json.get('section_summary', '')}\n{part_json.get('section_notes', '')}"
                    )
                    if isinstance(part_json.get("assignments"), list):
                        st.session_state.live_batch_assignments.extend(
                            part_json["assignments"]
                        )
                    st.session_state.live_batch_processed_chars = slice_end
                    st.session_state.live_batch_last_ts = time.time()
                except Exception:
                    st.session_state.live_batch_last_ts = time.time()

        if st.session_state.live_batch_digests:
            st.info(
                f"⚡ **Auto-Batch Active:** `{len(st.session_state.live_batch_digests)}` live batch(es) "
                f"(`{st.session_state.live_batch_processed_chars:,}` chars) already summarized automatically while recording!"
            )

        # Live Transcript Box
        st.session_state.live_transcript_draft = st.text_area(
            "Live Class Transcript (Updates automatically while listening)",
            value=st.session_state.live_transcript_draft,
            height=220,
            placeholder="Click 'Record' to capture class audio, then 'Stop' and 'Process Lecture'...",
        )

        # Optional Audio File Upload Expander
        with st.expander("📁 Upload Recorded Class Audio File (.wav, .mp3, .m4a, .ogg)"):
            audio_upload = st.file_uploader(
                "Upload audio recording",
                type=["wav", "mp3", "m4a", "ogg", "webm"],
                label_visibility="collapsed",
            )
            if audio_upload is not None:
                if st.button("🎙️ Transcribe Uploaded Audio", use_container_width=True):
                    with st.spinner("Transcribing audio via Groq Whisper..."):
                        try:
                            transcribed = transcribe_audio_groq(
                                groq_api_key, audio_upload.getvalue(), audio_upload.name
                            )
                            if transcribed:
                                prev = st.session_state.live_transcript_draft.strip()
                                st.session_state.live_transcript_draft = (
                                    f"{prev} {transcribed}".strip() if prev else transcribed
                                )
                                st.rerun()
                        except Exception as err:
                            st.error(f"Transcription error: {err}")

        # Bottom Save / Process Row + Live Progress Bar Container
        live_progress_box = st.empty()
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
                try:
                    analysis = process_lecture_ai(
                        engine_mode=engine_mode,
                        groq_api_key=groq_api_key,
                        groq_model=groq_model,
                        ollama_url=ollama_url,
                        ollama_model=local_model,
                        transcript=draft_text,
                        suggested_title=rec_title,
                        suggested_course=rec_course,
                        progress_placeholder=live_progress_box,
                        precomputed_digests=st.session_state.live_batch_digests,
                        precomputed_assignments=st.session_state.live_batch_assignments,
                        precomputed_chars=st.session_state.live_batch_processed_chars,
                    )
                    rec = add_lecture_record(
                        title=rec_title,
                        course=rec_course,
                        source="recording",
                        transcript=draft_text,
                        analysis=analysis,
                    )
                    recorder.transcript_chunks = []
                    st.session_state.live_transcript_draft = ""
                    st.session_state.live_batch_digests = []
                    st.session_state.live_batch_assignments = []
                    st.session_state.live_batch_processed_chars = 0
                    st.session_state.selected_lecture_id = rec["id"]
                    st.rerun()
                except Exception as err:
                    st.error(f"Processing failed: {err}")

        # Auto-refresh every 3 seconds while actively listening so live words stream smoothly
        if active_now:
            time.sleep(3.0)
            st.rerun()

    # --------------------------------------------------------------------------
    # TAB 2: PASTE TRANSCRIPT OR UPLOAD .TXT / .VTT / .SRT FILE
    # --------------------------------------------------------------------------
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

        paste_progress_box = st.empty()
        if st.button(
            "✨ Process Lecture & Extract Notes",
            type="primary",
            use_container_width=True,
            disabled=not pasted_transcript.strip(),
            key="paste_process_lecture_btn",
        ):
            try:
                clean_txt = clean_subtitle_or_transcript(pasted_transcript)
                analysis = process_lecture_ai(
                    engine_mode=engine_mode,
                    groq_api_key=groq_api_key,
                    groq_model=groq_model,
                    ollama_url=ollama_url,
                    ollama_model=local_model,
                    transcript=clean_txt,
                    suggested_title=paste_title,
                    suggested_course=paste_course,
                    progress_placeholder=paste_progress_box,
                )
                rec = add_lecture_record(
                    title=paste_title,
                    course=paste_course,
                    source="upload",
                    transcript=clean_txt,
                    analysis=analysis,
                )
                st.session_state.selected_lecture_id = rec["id"]
                st.rerun()
            except Exception as err:
                st.error(f"Processing failed: {err}")


# ==============================================================================
# 11. LIBRARY VIEW
# ==============================================================================
elif nav_choice.startswith("📚"):
    st.markdown('<div class="hero-title">📚 Lecture Library</div>', unsafe_allow_html=True)
    st.caption("All captured lectures, structured study notes, and Q&A sessions.")

    if not st.session_state.lectures:
        st.info("No lectures saved yet. Go to **Capture & Upload** to record or paste your first class!")
    else:
        all_word_bytes, all_word_ext, all_word_mime = build_complete_word_document(
            st.session_state.lectures, st.session_state.assignments
        )
        st.download_button(
            f"📄 Export ALL Lectures into One Word Document (.{all_word_ext}) — Summary + Assignments + Notes",
            data=all_word_bytes,
            file_name=f"Classroom_AI_All_Lectures.{all_word_ext}",
            mime=all_word_mime,
            type="primary",
            use_container_width=True,
            key="export_all_lectures_word_btn",
        )
        st.divider()

        search_q = st.text_input("Search lectures by title, course, or topic", placeholder="Search...")
        for lec in st.session_state.lectures:
            haystack = f"{lec['title']} {lec['course']} {' '.join(lec.get('topics', []))}".lower()
            if search_q.strip() and search_q.lower() not in haystack:
                continue

            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.subheader(lec["title"])
                    st.caption(f"📘 {lec['course']}  •  🕒 {lec['created_at']}")
                    st.write(lec.get("summary", "")[:220] + "...")
                with c2:
                    if st.button("Open Notes →", key=f"open_{lec['id']}", use_container_width=True):
                        st.session_state.confirm_delete_id = None
                        st.session_state.selected_lecture_id = lec["id"]
                        st.rerun()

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
# 12. ASSIGNMENTS & DEADLINES VIEW
# ==============================================================================
elif nav_choice.startswith("✅"):
    st.markdown(
        '<div class="hero-title">✅ Extracted Assignments & Deadlines</div>',
        unsafe_allow_html=True,
    )
    st.caption("Actionable homework, labs, and exam dates detected automatically from your classes.")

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
