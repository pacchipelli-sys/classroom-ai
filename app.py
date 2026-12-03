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
6. Permanent Storage Vault (Disk + Browser localStorage + JSON Backup) that NEVER deletes
   notes automatically — notes can only be deleted manually by you with 2-step confirmation.
7. One-Click Complete Word Document Export (.docx):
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
# 2. DATA MODELS, PERMANENT STORAGE & UNIFIED WORD DOCUMENT EXPORT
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
            except Exception:
                pass
            if "restore_vault" in st.query_params:
                del st.query_params["restore_vault"]

    # Step 2: Keep browser localStorage permanently updated whenever lectures/assignments change
    vault_payload_json = json.dumps(
        {
            "lectures": st.session_state.get("lectures", []),
            "assignments": st.session_state.get("assignments", []),
        }
    )
    escaped_vault = json.dumps(vault_payload_json)
    has_python_items = "true" if len(st.session_state.get("lectures", [])) > 0 else "false"

    components.html(
        f"""
        <script>
        (function() {{
            const VAULT_KEY = "classroom_ai_permanent_vault_v1";
            const pythonHasItems = {has_python_items};
            const currentVaultStr = {escaped_vault};
            try {{
                const pWin = window.parent;
                const savedRaw = pWin.localStorage.getItem(VAULT_KEY);
                if (!pythonHasItems && savedRaw) {{
                    const parsed = JSON.parse(savedRaw);
                    if (parsed && Array.isArray(parsed.lectures) && parsed.lectures.length > 0) {{
                        const url = new URL(pWin.location.href);
                        if (!url.searchParams.has("restore_vault")) {{
                            url.searchParams.set("restore_vault", encodeURIComponent(savedRaw));
                            pWin.location.replace(url.toString());
                            return;
                        }}
                    }}
                }}
                pWin.localStorage.setItem(VAULT_KEY, currentVaultStr);
            }} catch (e) {{}}
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


def add_lecture_record(
    title: str,
    course: str,
    source: str,
    transcript: str,
    analysis: LectureAnalysisSchema,
) -> dict:
    """Creates and persists a structured lecture record and its extracted assignments."""
    lec_id = str(uuid.uuid4())[:8]
    now_str = datetime.datetime.now().strftime("%b %d, %Y • %I:%M %p")
    final_title = title.strip() or analysis.title or "Untitled Lecture"
    final_course = course.strip() or analysis.course or "General Course"

    record = {
        "id": lec_id,
        "title": final_title,
        "course": final_course,
        "source": source,
        "created_at": now_str,
        "transcript": transcript,
        "summary": analysis.summary,
        "key_takeaways": [item.model_dump() for item in analysis.key_takeaways],
        "notes": analysis.notes,
        "topics": analysis.topics,
        "chat_history": [],
    }
    st.session_state.lectures.insert(0, record)

    for task in analysis.assignments:
        st.session_state.assignments.insert(
            0,
            {
                "id": str(uuid.uuid4())[:8],
                "lecture_id": lec_id,
                "lecture_title": final_title,
                "course": final_course,
                "title": task.title,
                "details": task.details,
                "due_date": task.due_date or "No deadline stated",
                "priority": task.priority or "medium",
                "completed": False,
            },
        )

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

            doc.add_heading(lec.get("title", "Untitled Lecture"), level=0)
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
def clean_subtitle_or_transcript(raw_text: str) -> str:
    """Strips WEBVTT/SRT timestamps and sequence numbers into clean prose."""
    lines = raw_text.splitlines()
    cleaned: List[str] = []
    ts_pattern = re.compile(
        r"^\d{1,2}:\d{2}(:\d{2})?[.,]\d{3}\s*-->\s*\d{1,2}:\d{2}(:\d{2})?[.,]\d{3}"
    )
    for line in lines:
        s = line.strip()
        if not s or s.upper() == "WEBVTT" or s.isdigit() or ts_pattern.match(s):
            continue
        s = re.sub(r"<[^>]+>", "", s)
        cleaned.append(s)
    return re.sub(r"\s+", " ", " ".join(cleaned)).strip()


def split_transcript_chunks(text: str, max_chars: int = 6000) -> List[str]:
    """Splits long transcripts into safe chunks at sentence boundaries."""
    clean = text.strip()
    if len(clean) <= max_chars:
        return [clean]
    chunks: List[str] = []
    start = 0
    while start < len(clean):
        end = min(start + max_chars, len(clean))
        if end < len(clean):
            period_idx = clean.rfind(". ", start + int(max_chars * 0.5), end)
            if period_idx != -1:
                end = period_idx + 1
        chunks.append(clean[start:end].strip())
        start = end
    return [c for c in chunks if c]


def extract_json_object(raw_response: str) -> dict:
    """Extracts and repairs JSON from an LLM response safely."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_response, flags=re.DOTALL).strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else cleaned

    first_brace = candidate.find("{")
    last_brace = candidate.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidate = candidate[first_brace : last_brace + 1]

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # Repair unescaped control newlines inside JSON string values
    repaired_chars: List[str] = []
    in_string = False
    escape_next = False
    for ch in candidate:
        if escape_next:
            repaired_chars.append(ch)
            escape_next = False
            continue
        if ch == "\\":
            repaired_chars.append(ch)
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            repaired_chars.append(ch)
            continue
        if in_string and ch == "\n":
            repaired_chars.append("\\n")
            continue
        if in_string and ch == "\r":
            continue
        if in_string and ch == "\t":
            repaired_chars.append("\\t")
            continue
        repaired_chars.append(ch)

    repaired_str = "".join(repaired_chars)
    repaired_str = re.sub(r",\s*([}\]])", r"\1", repaired_str)
    try:
        return json.loads(repaired_str)
    except Exception:
        # Regex fallback if model still produced malformed JSON
        summary_m = re.search(r'"summary"\s*:\s*"(.*?)"\s*,', candidate, flags=re.DOTALL)
        notes_m = re.search(r'"notes"\s*:\s*"(.*?)"\s*(?:,|\})', candidate, flags=re.DOTALL)
        return {
            "title": "Processed Class Lecture",
            "course": "General Course",
            "summary": summary_m.group(1).replace("\\n", "\n") if summary_m else cleaned[:600],
            "notes": notes_m.group(1).replace("\\n", "\n") if notes_m else cleaned,
            "key_takeaways": [],
            "topics": [],
            "assignments": [],
        }


# ==============================================================================
# 4. GROQ CLOUD & LOCAL OLLAMA INFERENCE CLIENTS
# ==============================================================================
def get_default_groq_key() -> str:
    """Reads GROQ_API_KEY from Streamlit Secrets or environment variables."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "").strip()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_active_groq_models(api_key: str) -> List[str]:
    """Queries Groq /openai/v1/models so only active chat models appear in the dropdown."""
    fallback_models = [
        "llama-3.1-8b-instant",
        "qwen/qwen3-32b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ]
    if not api_key.strip():
        return fallback_models

    try:
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/models",
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
                "User-Agent": "ClassroomAI/2.0",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [
                m["id"]
                for m in data.get("data", [])
                if isinstance(m, dict)
                and m.get("id")
                and not any(
                    skip in m["id"].lower()
                    for skip in ("whisper", "guard", "tts", "playai", "embed")
                )
            ]
            if models:
                preferred = [
                    "llama-3.1-8b-instant",
                    "qwen/qwen3-32b",
                    "openai/gpt-oss-120b",
                ]
                ordered = [m for m in preferred if m in models] + [
                    m for m in sorted(models) if m not in preferred
                ]
                return ordered
    except Exception:
        pass
    return fallback_models


def call_groq_chat(
    api_key: str,
    model: str,
    prompt: str,
    system_prompt: str = "",
    force_json: bool = True,
) -> str:
    """Calls Groq Chat Completions with strict JSON mode & automatic fallback on 404/429."""
    if not api_key.strip():
        raise RuntimeError("Please enter your Groq API Key in the sidebar.")

    active_models = fetch_active_groq_models(api_key)
    candidates = [model] + [m for m in active_models if m != model]

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    last_error = ""
    for candidate_model in candidates[:4]:
        payload_dict: dict = {
            "model": candidate_model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 2200,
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
                "User-Agent": "ClassroomAI/2.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                return parsed["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as err:
            err_text = err.read().decode("utf-8", errors="ignore")
            last_error = f"Groq API error ({err.code}): {err_text}"
            if err.code in (404, 429, 503):
                continue
            raise RuntimeError(last_error) from err
        except Exception as err:
            last_error = str(err)
            continue

    raise RuntimeError(last_error or "All Groq models are temporarily busy.")


def transcribe_audio_groq(api_key: str, wav_bytes: bytes, filename: str = "audio.wav") -> str:
    """Transcribes WAV/MP3 audio via Groq Whisper (`whisper-large-v3-turbo`)."""
    if not api_key.strip():
        raise RuntimeError("Groq API Key is required for audio transcription.")

    boundary = f"----WebKitFormBoundary{uuid.uuid4().hex}"
    parts: List[bytes] = []

    parts.append(f"--{boundary}\r\n".encode("utf-8"))
    parts.append(
        b'Content-Disposition: form-data; name="model"\r\n\r\nwhisper-large-v3-turbo\r\n'
    )

    parts.append(f"--{boundary}\r\n".encode("utf-8"))
    parts.append(b'Content-Disposition: form-data; name="response_format"\r\n\r\njson\r\n')

    parts.append(f"--{boundary}\r\n".encode("utf-8"))
    parts.append(
        (
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
    )
    parts.append(wav_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    body = b"".join(parts)
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "ClassroomAI/2.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data.get("text", "").strip()


def check_ollama_status(base_url: str) -> tuple[bool, List[str]]:
    """Checks local Ollama availability and lists installed models."""
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            names = [m["name"] for m in data.get("models", []) if m.get("name")]
            return True, names or ["llama3.2"]
    except Exception:
        return False, ["llama3.2", "mistral", "qwen2.5"]


def call_local_ollama(
    base_url: str,
    model: str,
    prompt: str,
    system_prompt: str = "",
    force_json: bool = True,
) -> str:
    """Calls local Ollama `/api/generate` endpoint."""
    full_prompt = f"{system_prompt}\n\n{prompt}".strip() if system_prompt else prompt
    payload: dict = {
        "model": model,
        "prompt": full_prompt,
        "stream": False,
        "options": {"temperature": 0.2},
    }
    if force_json:
        payload["format"] = "json"

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data.get("response", "")


def run_with_live_progress(
    fn,
    progress_placeholder,
    start_pct: int,
    end_pct: int,
    status_label: str,
):
    """Runs an AI call in a worker thread while smoothly updating a live percentage progress bar."""
    bar = progress_placeholder.progress(
        start_pct, text=f"{status_label} ({start_pct}%)"
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(fn)
        current_pct = float(start_pct)
        while not future.done():
            time.sleep(0.25)
            remaining = max(0.0, float(end_pct - 1) - current_pct)
            current_pct += max(0.25, remaining * 0.08)
            pct_int = min(end_pct - 1, int(current_pct))
            bar.progress(pct_int, text=f"{status_label} ({pct_int}%)")
        result = future.result()
        bar.progress(end_pct, text=f"{status_label} ({end_pct}%)")
        return result


# ==============================================================================
# 5. BATCHED LECTURE ANALYSIS PIPELINE (LIVE PROGRESS + AUTO-BATCH MERGE)
# ==============================================================================
def process_lecture_ai(
    engine_mode: str,
    groq_api_key: str,
    groq_model: str,
    ollama_url: str,
    ollama_model: str,
    transcript: str,
    suggested_title: str = "",
    suggested_course: str = "",
    progress_placeholder=None,
    precomputed_digests: Optional[List[str]] = None,
    precomputed_assignments: Optional[List[dict]] = None,
    precomputed_chars: int = 0,
) -> LectureAnalysisSchema:
    """
    Processes short or long transcripts safely within Groq's free per-minute token limits
    by merging any live rolling auto-batches with the final remaining transcript slice.
    """
    if progress_placeholder is None:
        progress_placeholder = st.empty()

    def _call_llm(prompt: str, sys_msg: str = "") -> str:
        if engine_mode == "cloud":
            return call_groq_chat(
                groq_api_key, groq_model, prompt, system_prompt=sys_msg, force_json=True
            )
        return call_local_ollama(
            ollama_url, ollama_model, prompt, system_prompt=sys_msg, force_json=True
        )

    digests: List[str] = list(precomputed_digests or [])
    collected_assignments: List[dict] = list(precomputed_assignments or [])

    remaining_text = (
        transcript[precomputed_chars:].strip()
        if precomputed_chars > 0 and precomputed_chars < len(transcript)
        else ("" if precomputed_chars >= len(transcript) and digests else transcript.strip())
    )

    chunk_limit = 6000 if engine_mode == "cloud" else 12000
    chunks = split_transcript_chunks(remaining_text, max_chars=chunk_limit) if remaining_text else []

    total_steps = len(chunks) + 1
    step_idx = 0

    for idx, chunk in enumerate(chunks, start=1):
        step_idx += 1
        start_p = int(((step_idx - 1) / total_steps) * 85) + 5
        end_p = int((step_idx / total_steps) * 85) + 5
        batch_num = len(digests) + 1

        if idx > 1 and engine_mode == "cloud":
            progress_placeholder.progress(
                start_p,
                text=f"⏳ Pacing batch {batch_num} to stay within free token limits ({start_p}%)...",
            )
            time.sleep(8.0)

        map_prompt = (
            f"Analyze lecture segment {batch_num}. Extract concise study notes and any stated homework/assignments.\n"
            "Return ONLY valid JSON:\n"
            '{"section_summary":"2-3 sentences","section_notes":"detailed bullet points with **bold terms**",'
            '"assignments":[{"title":"task","details":"details","due_date":null,"priority":"high|medium|low"}]}\n\n'
            f"Transcript Segment {batch_num}:\n{chunk}"
        )
        raw_part = run_with_live_progress(
            lambda p=map_prompt: _call_llm(p),
            progress_placeholder,
            start_p,
            end_p,
            f"⚡ Analyzing lecture batch {batch_num}",
        )
        part_data = extract_json_object(raw_part)
        digests.append(
            f"### Segment {batch_num}\n{part_data.get('section_summary', '')}\n{part_data.get('section_notes', '')}"
        )
        if isinstance(part_data.get("assignments"), list):
            collected_assignments.extend(part_data["assignments"])

    combined_source = "\n\n".join(digests) if digests else transcript[:6000]
    if len(combined_source) > 7500 and engine_mode == "cloud":
        combined_source = combined_source[:7500]

    reduce_prompt = (
        "Synthesize these lecture notes into one complete, well-structured academic study record.\n"
        f"Suggested Title: {suggested_title or 'Infer clear academic title'}\n"
        f"Suggested Course: {suggested_course or 'Infer course name'}\n"
        f"Already Detected Assignments: {json.dumps(collected_assignments[:12])}\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "title": "Clear Lecture Title",\n'
        '  "course": "Course Name",\n'
        '  "summary": "4-6 sentence executive summary of the entire class",\n'
        '  "key_takeaways": [{"concept": "Concept Name", "explanation": "Clear explanation"}],\n'
        '  "notes": "Comprehensive Markdown study notes with ## headings, bullet points, and **bold key terms**",\n'
        '  "topics": ["Topic1", "Topic2"],\n'
        '  "assignments": [{"title": "Assignment title", "details": "Instructions", "due_date": "Deadline or null", "priority": "high|medium|low"}]\n'
        "}\n\n"
        f"Lecture Content:\n{combined_source}"
    )

    final_raw = run_with_live_progress(
        lambda: _call_llm(reduce_prompt),
        progress_placeholder,
        85,
        100,
        "✨ Finalizing Summary, Study Notes & Assignments",
    )
    final_dict = extract_json_object(final_raw)

    # Merge any assignments found during rolling batches if final synthesis missed them
    final_assignments = final_dict.get("assignments") or []
    if not final_assignments and collected_assignments:
        final_dict["assignments"] = collected_assignments

    return LectureAnalysisSchema.model_validate(final_dict)


# ==============================================================================
# 6. AUDIO CAPTURE MANAGERS (WINDOWS WASAPI LOOPBACK + CLOUD WEB AUDIO ENGINE)
# ==============================================================================
def list_audio_devices(include_loopback: bool = True) -> List[str]:
    """Lists Windows WASAPI loopback devices (for Zoom/Teams/Bluetooth) or microphones."""
    if not HAS_PYAUDIO_LOOPBACK or pyaudio is None:
        return ["Default System Audio"]

    p = pyaudio.PyAudio()
    devices: List[str] = []
    try:
        for idx in range(p.get_device_count()):
            dev = p.get_device_info_by_index(idx)
            if dev.get("maxInputChannels", 0) <= 0:
                continue
            is_loop = bool(dev.get("isLoopbackDevice", False))
            if include_loopback and is_loop:
                devices.append(f"[{idx}] {dev['name']}")
            elif not include_loopback and not is_loop:
                devices.append(f"[{idx}] {dev['name']}")
    except Exception:
        pass
    finally:
        p.terminate()

    return devices or ["Default Audio Device"]


class LiveAudioCaptureManager:
    """Captures Windows system/Bluetooth loopback or mic audio in background 6s chunks."""

    def __init__(self) -> None:
        self.is_recording = False
        self.is_paused = False
        self.transcript_chunks: List[str] = []
        self.last_error: str = ""
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def start(self, device_label: str, groq_api_key: str) -> None:
        if self.is_paused:
            self.is_paused = False
            self.is_recording = True
            return
        if self.is_recording:
            return
        self.is_recording = True
        self.is_paused = False
        self.last_error = ""
        self._thread = threading.Thread(
            target=self._capture_loop,
            args=(device_label, groq_api_key),
            daemon=True,
        )
        self._thread.start()

    def pause(self) -> None:
        if self.is_recording:
            self.is_paused = True
            self.is_recording = False

    def stop(self) -> None:
        self.is_recording = False
        self.is_paused = False

    def get_transcript(self) -> str:
        with self._lock:
            return " ".join(self.transcript_chunks).strip()

    def _capture_loop(self, device_label: str, groq_api_key: str) -> None:
        if not HAS_PYAUDIO_LOOPBACK or pyaudio is None:
            self.last_error = "PyAudioWPatch not installed on this machine."
            self.is_recording = False
            return

        m = re.match(r"^\[(\d+)\]", device_label)
        dev_idx = int(m.group(1)) if m else None
        p = pyaudio.PyAudio()
        try:
            dev_info = (
                p.get_device_info_by_index(dev_idx)
                if dev_idx is not None
                else p.get_default_wasapi_loopback()
            )
            rate = int(dev_info.get("defaultSampleRate", 16000))
            channels = max(1, int(dev_info.get("maxInputChannels", 1)))
            stream = p.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=rate,
                input=True,
                input_device_index=dev_info["index"],
                frames_per_buffer=1024,
            )

            while self.is_recording or self.is_paused:
                if self.is_paused:
                    time.sleep(0.2)
                    continue
                frames = []
                num_reads = int((rate / 1024) * 6)
                for _ in range(num_reads):
                    if not self.is_recording:
                        break
                    frames.append(stream.read(1024, exception_on_overflow=False))

                if not frames:
                    continue

                raw_pcm = b"".join(frames)
                samples = np.frombuffer(raw_pcm, dtype=np.int16)
                if channels > 1:
                    samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)

                rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
                if rms < 80.0:
                    continue

                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(rate)
                    wf.writeframes(samples.tobytes())

                try:
                    text = transcribe_audio_groq(groq_api_key, buf.getvalue(), "chunk.wav")
                    if text:
                        with self._lock:
                            self.transcript_chunks.append(text)
                except Exception as err:
                    self.last_error = str(err)

            stream.stop_stream()
            stream.close()
        except Exception as err:
            self.last_error = str(err)
        finally:
            p.terminate()
            self.is_recording = False


def render_invisible_browser_audio_engine(
    rec_state: str, capture_source: str, groq_api_key: str
) -> None:
    """
    Runs a persistent browser Web Audio recorder in a hidden 0x0 iframe so native
    Streamlit Record/Pause/Stop buttons never disappear or unmount while streaming
    5-second WAV chunks to Groq Whisper and updating the Live Class Transcript box.
    """
    safe_key = json.dumps(groq_api_key.strip())
    safe_state = json.dumps(rec_state)
    safe_source = json.dumps(capture_source)

    components.html(
        f"""
        <script>
        (function() {{
            const STATE = {safe_state};
            const SOURCE = {safe_source};
            const API_KEY = {safe_key};
            const pWin = window.parent;

            if (!pWin.__classroomAudioEngine) {{
                pWin.__classroomAudioEngine = {{
                    stream: null,
                    ctx: null,
                    processor: null,
                    buffers: [],
                    sampleRate: 16000,
                    activeState: "stopped",
                    sourceMode: "tab",
                    apiKey: "",
                    timer: null
                }};
            }}
            const eng = pWin.__classroomAudioEngine;
            eng.apiKey = API_KEY;

            function syncTranscriptToParent(newText) {{
                if (!newText) return;
                const doc = pWin.document;
                const areas = doc.querySelectorAll("textarea");
                for (const ta of areas) {{
                    const ph = (ta.getAttribute("placeholder") || "").toLowerCase();
                    if (ph.includes("capture class audio") || ph.includes("live class")) {{
                        const prev = ta.value || "";
                        const combined = prev ? (prev.trim() + " " + newText.trim()) : newText.trim();
                        const setter = Object.getOwnPropertyDescriptor(
                            pWin.HTMLTextAreaElement.prototype, "value"
                        ).set;
                        setter.call(ta, combined);
                        if (ta._valueTracker) {{
                            ta._valueTracker.setValue("");
                        }}
                        ta.dispatchEvent(new Event("input", {{ bubbles: true }}));
                        ta.dispatchEvent(new Event("change", {{ bubbles: true }}));
                        break;
                    }}
                }}
            }}

            function encodeWav(chunks, inputRate) {{
                let totalLen = 0;
                for (const c of chunks) totalLen += c.length;
                if (totalLen < inputRate * 0.5) return null;

                const merged = new Float32Array(totalLen);
                let offset = 0;
                for (const c of chunks) {{
                    merged.set(c, offset);
                    offset += c.length;
                }}

                const targetRate = 16000;
                const ratio = inputRate / targetRate;
                const outLen = Math.floor(merged.length / ratio);
                const downsampled = new Int16Array(outLen);
                let sumSq = 0;
                for (let i = 0; i < outLen; i++) {{
                    const s = Math.max(-1, Math.min(1, merged[Math.floor(i * ratio)] || 0));
                    downsampled[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
                    sumSq += downsampled[i] * downsampled[i];
                }}
                const rms = Math.sqrt(sumSq / Math.max(1, outLen));
                if (rms < 90) return null;

                const buffer = new ArrayBuffer(44 + downsampled.length * 2);
                const view = new DataView(buffer);
                const writeStr = (off, str) => {{
                    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
                }};
                writeStr(0, "RIFF");
                view.setUint32(4, 36 + downsampled.length * 2, true);
                writeStr(8, "WAVE");
                writeStr(12, "fmt ");
                view.setUint32(16, 16, true);
                view.setUint16(20, 1, true);
                view.setUint16(22, 1, true);
                view.setUint32(24, targetRate, true);
                view.setUint32(28, targetRate * 2, true);
                view.setUint16(32, 2, true);
                view.setUint16(34, 16, true);
                writeStr(36, "data");
                view.setUint32(40, downsampled.length * 2, true);
                for (let i = 0; i < downsampled.length; i++) {{
                    view.setInt16(44 + i * 2, downsampled[i], true);
                }}
                return new Blob([buffer], {{ type: "audio/wav" }});
            }}

            async function flushAudioChunk() {{
                if (!eng.buffers.length || !eng.apiKey) return;
                const copy = eng.buffers.splice(0, eng.buffers.length);
                const wavBlob = encodeWav(copy, eng.sampleRate);
                if (!wavBlob) return;

                try {{
                    const fd = new FormData();
                    fd.append("file", wavBlob, "live_chunk.wav");
                    fd.append("model", "whisper-large-v3-turbo");
                    fd.append("response_format", "json");
                    const resp = await fetch("https://api.groq.com/openai/v1/audio/transcriptions", {{
                        method: "POST",
                        headers: {{ "Authorization": "Bearer " + eng.apiKey }},
                        body: fd
                    }});
                    if (resp.ok) {{
                        const data = await resp.json();
                        if (data && data.text) {{
                            syncTranscriptToParent(data.text);
                        }}
                    }}
                }} catch (e) {{}}
            }}

            async function startCapture() {{
                if (eng.stream) return;
                try {{
                    if (SOURCE === "tab") {{
                        eng.stream = await pWin.navigator.mediaDevices.getDisplayMedia({{
                            video: true,
                            audio: true
                        }});
                    }} else {{
                        eng.stream = await pWin.navigator.mediaDevices.getUserMedia({{
                            audio: true
                        }});
                    }}
                    const AudioCtx = pWin.AudioContext || pWin.webkitAudioContext;
                    eng.ctx = new AudioCtx();
                    eng.sampleRate = eng.ctx.sampleRate;
                    const src = eng.ctx.createMediaStreamSource(eng.stream);
                    eng.processor = eng.ctx.createScriptProcessor(4096, 1, 1);
                    eng.processor.onaudioprocess = (e) => {{
                        if (eng.activeState === "recording") {{
                            eng.buffers.push(new Float32Array(e.inputBuffer.getChannelData(0)));
                        }}
                    }};
                    src.connect(eng.processor);
                    eng.processor.connect(eng.ctx.destination);
                    eng.timer = pWin.setInterval(flushAudioChunk, 5000);
                }} catch (err) {{
                    console.warn("Audio capture permission notice:", err);
                }}
            }}

            async function stopCapture() {{
                if (eng.timer) {{
                    pWin.clearInterval(eng.timer);
                    eng.timer = null;
                }}
                await flushAudioChunk();
                if (eng.processor) {{
                    try {{ eng.processor.disconnect(); }} catch (e) {{}}
                    eng.processor = null;
                }}
                if (eng.ctx) {{
                    try {{ await eng.ctx.close(); }} catch (e) {{}}
                    eng.ctx = null;
                }}
                if (eng.stream) {{
                    eng.stream.getTracks().forEach(t => t.stop());
                    eng.stream = null;
                }}
                eng.buffers = [];
            }}

            if (STATE === "recording") {{
                eng.activeState = "recording";
                startCapture();
            }} else if (STATE === "paused") {{
                eng.activeState = "paused";
                flushAudioChunk();
            }} else {{
                eng.activeState = "stopped";
                stopCapture();
            }}
        }})();
        </script>
        """,
        height=0,
        width=0,
    )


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
