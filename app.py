"""
Classroom AI — 24/7 Cloud + Offline Lecture Capture, Study Notes & Assignment Extractor
=========================================================================================
Single-file Streamlit application designed for both Streamlit Community Cloud (accessible
24/7 from any phone, tablet, or laptop browser) and local Windows desktop offline use.

Key Capabilities:
  1. Uninterrupted Background Audio Capture & AI Processing:
       - Capture online class tab audio (Zoom, Google Meet, Microsoft Teams, YouTube)
         with wired headphones or Bluetooth earbuds, OR capture microphone speech, OR use
         the native mobile/Brave voice recorder (`st.audio_input`), OR upload audio/video
         recordings (`.mp3`, `.wav`, `.m4a`, `.webm`, `.ogg`, `.mp4`) or `.txt`/`.vtt`/`.srt`.
       - Real-time live transcription streams directly into the 'Live Class Transcript' box.
       - Moving to Library, Assignments, or opening a lecture never interrupts recording
         or AI extraction.
  2. Automatic Rolling Batch Processing (Safe for Groq Free Tier):
       - Automatically splits long 60–90+ minute lectures into safe ~6,000-character
         batches, paces requests, retries with automatic model fallback on 429 rate limits,
         and merges every batch into one cohesive study guide.
  3. Permanent Storage Vault + Manual-Only 2-Step Delete:
       - Syncs lectures and assignments to both disk (`classroom_ai_data/workspace.json`) and
         your browser's permanent `localStorage` vault so notes survive cloud restarts and
         can only be deleted when you explicitly click Delete and confirm.
  4. Single-Document Word Export (`.docx`):
       - Export any individual lecture (`Lecture 1`, `Lecture 2`, ...) or your entire library
         into one clean Word document ordered strictly as:
           1. Executive Summary
           2. Assignments & Deadlines
           3. Detailed Study Notes, Key Takeaways & Extra Details
"""

import os
import re
import io
import json
import time
import uuid
import queue
import base64
import threading
import urllib.parse
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

# Optional Word (.docx) export support
try:
    from docx import Document as DocxDocument
    from docx.shared import Pt, RGBColor
    HAS_DOCX = True
except Exception:
    HAS_DOCX = False

# Optional Windows WASAPI loopback audio capture (for local Windows offline desktop mode)
HAS_PYAUDIO_LOOPBACK = False
if os.name == "nt":
    try:
        import pyaudiowpatch as pyaudio  # type: ignore
        HAS_PYAUDIO_LOOPBACK = True
    except Exception:
        HAS_PYAUDIO_LOOPBACK = False


# ==============================================================================
# 1. PAGE CONFIG & GLOBAL CONSTANTS
# ==============================================================================
st.set_page_config(
    page_title="Classroom AI — Lecture Notes & Assignments",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path("classroom_ai_data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
WORKSPACE_FILE = DATA_DIR / "workspace.json"

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_AUDIO_URL = "https://api.groq.com/openai/v1/audio/transcriptions"

# Ordered with highest free-tier TPM/RPM models first + automatic fallback on 429
GROQ_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "qwen/qwen3-32b",
    "openai/gpt-oss-120b",
]

SAFE_BATCH_CHARS = 6000  # ~1,400–1,500 tokens per batch (safe for Groq free tier)


# ==============================================================================
# 2. PERMANENT STORAGE VAULT (DISK + BROWSER LOCALSTORAGE)
# ==============================================================================
def default_workspace() -> Dict[str, Any]:
    """Returns a fresh workspace dictionary."""
    return {
        "version": 2,
        "updated_at": datetime.now().isoformat(),
        "lectures": [],
        "assignments": [],
    }


def load_workspace_from_disk() -> Dict[str, Any]:
    """Loads saved lectures and assignments from disk safely."""
    if not WORKSPACE_FILE.exists():
        return default_workspace()
    try:
        raw = WORKSPACE_FILE.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            return default_workspace()
        data.setdefault("version", 2)
        data.setdefault("updated_at", datetime.now().isoformat())
        data.setdefault("lectures", [])
        data.setdefault("assignments", [])
        return data
    except Exception:
        return default_workspace()


def save_workspace_to_disk(ws: Dict[str, Any]) -> None:
    """Persists workspace JSON atomically to disk."""
    try:
        ws["updated_at"] = datetime.now().isoformat()
        tmp_file = WORKSPACE_FILE.with_suffix(".tmp")
        tmp_file.write_text(json.dumps(ws, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_file.replace(WORKSPACE_FILE)
    except Exception:
        pass


def init_session_state() -> None:
    """Initializes all Streamlit session state keys safely."""
    if "workspace" not in st.session_state:
        st.session_state.workspace = load_workspace_from_disk()
    if "nav_page" not in st.session_state:
        st.session_state.nav_page = "Capture & Upload"
    if "selected_lecture_id" not in st.session_state:
        st.session_state.selected_lecture_id = None
    if "confirm_delete_id" not in st.session_state:
        st.session_state.confirm_delete_id = None

    # Live recording & transcription state
    if "rec_state" not in st.session_state:
        st.session_state.rec_state = "idle"  # idle | recording | paused | stopped
    if "audio_source_mode" not in st.session_state:
        st.session_state.audio_source_mode = "tab"  # tab | mic
    if "live_transcript_draft" not in st.session_state:
        st.session_state.live_transcript_draft = ""
    if "live_transcript_widget_box" not in st.session_state:
        st.session_state.live_transcript_widget_box = ""
    if "live_engine_status" not in st.session_state:
        st.session_state.live_engine_status = "Ready to capture audio."
    if "last_live_seq" not in st.session_state:
        st.session_state.last_live_seq = ""

    # Rolling live batch digests (auto-processed while recording so long classes never hit limits)
    if "live_batch_digests" not in st.session_state:
        st.session_state.live_batch_digests = []
    if "live_batch_char_cursor" not in st.session_state:
        st.session_state.live_batch_char_cursor = 0

    # Background AI processing job state (runs uninterrupted across all pages)
    if "bg_job" not in st.session_state or not isinstance(st.session_state.bg_job, dict):
        st.session_state.bg_job = {
            "active": False,
            "progress": 0,
            "status": "",
            "error": "",
            "result_record": None,
            "result_assignments": [],
        }

    # Lecture Q&A chat history per lecture_id
    if "lecture_chats" not in st.session_state:
        st.session_state.lecture_chats = {}

    # Browser localStorage restore check flag
    if "vault_restored_checked" not in st.session_state:
        st.session_state.vault_restored_checked = False


init_session_state()


def sync_permanent_browser_vault() -> None:
    """
    Mirrors the workspace into browser `localStorage` so notes are NEVER lost if
    Streamlit Cloud sleeps or restarts, and restores from `localStorage` if disk is empty.
    """
    try:
        # Check if browser sent restored vault JSON via query parameter
        restored_b64 = st.query_params.get("restore_vault", "")
        if restored_b64 and not st.session_state.vault_restored_checked:
            st.session_state.vault_restored_checked = True
            try:
                decoded_json = base64.b64decode(restored_b64.encode("utf-8")).decode("utf-8")
                restored_ws = json.loads(decoded_json)
                if isinstance(restored_ws, dict) and restored_ws.get("lectures"):
                    existing_ids = {lec.get("id") for lec in st.session_state.workspace.get("lectures", [])}
                    merged = False
                    for lec in restored_ws.get("lectures", []):
                        if lec.get("id") and lec["id"] not in existing_ids:
                            st.session_state.workspace["lectures"].append(lec)
                            merged = True
                    existing_asgn_ids = {a.get("id") for a in st.session_state.workspace.get("assignments", [])}
                    for asgn in restored_ws.get("assignments", []):
                        if asgn.get("id") and asgn["id"] not in existing_asgn_ids:
                            st.session_state.workspace["assignments"].append(asgn)
                            merged = True
                    if merged:
                        save_workspace_to_disk(st.session_state.workspace)
            except Exception:
                pass
            if "restore_vault" in st.query_params:
                del st.query_params["restore_vault"]

        ws_json_str = json.dumps(st.session_state.workspace, ensure_ascii=False)
        ws_b64 = base64.b64encode(ws_json_str.encode("utf-8")).decode("utf-8")
        has_lectures = "true" if len(st.session_state.workspace.get("lectures", [])) > 0 else "false"
        checked_flag = "true" if st.session_state.vault_restored_checked else "false"

        components.html(
            f"""
            <script>
            (function() {{
                const VAULT_KEY = "classroom_ai_permanent_vault_v1";
                const HAS_SERVER_DATA = {has_lectures};
                const ALREADY_CHECKED = {checked_flag};
                const SERVER_B64 = "{ws_b64}";
                const w = window.parent || window;
                try {{
                    if (HAS_SERVER_DATA) {{
                        w.localStorage.setItem(VAULT_KEY, SERVER_B64);
                    }} else if (!ALREADY_CHECKED) {{
                        const saved = w.localStorage.getItem(VAULT_KEY);
                        if (saved && saved.length > 20) {{
                            const url = new URL(w.location.href);
                            url.searchParams.set("restore_vault", saved);
                            w.location.replace(url.toString());
                        }}
                    }}
                }} catch (e) {{}}
            }})();
            </script>
            """,
            height=0,
        )
    except Exception:
        pass


def add_lecture_record(
    title: str,
    course: str,
    transcript: str,
    summary: str,
    notes: str,
    key_takeaways: List[str],
    assignments: List[Dict[str, Any]],
    source_type: str = "Live Capture",
) -> Dict[str, Any]:
    """Saves a newly processed lecture and its extracted assignments permanently."""
    lec_id = f"lec_{uuid.uuid4().hex[:10]}"
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    clean_title = title.strip() or f"Lecture — {datetime.now().strftime('%b %d, %I:%M %p')}"
    clean_course = course.strip() or "General Course"

    record = {
        "id": lec_id,
        "title": clean_title,
        "course": clean_course,
        "created_at": now_str,
        "source_type": source_type,
        "word_count": len(transcript.split()),
        "transcript": transcript.strip(),
        "summary": summary.strip(),
        "notes": notes.strip(),
        "key_takeaways": [str(t).strip() for t in key_takeaways if str(t).strip()],
        "assignments": [],
    }

    new_assignments: List[Dict[str, Any]] = []
    for item in assignments:
        if not isinstance(item, dict):
            continue
        task_text = str(item.get("task", "")).strip()
        if not task_text:
            continue
        asgn_obj = {
            "id": f"asgn_{uuid.uuid4().hex[:8]}",
            "lecture_id": lec_id,
            "lecture_title": clean_title,
            "course": clean_course,
            "task": task_text,
            "due_date": str(item.get("due_date", "Not specified")).strip() or "Not specified",
            "priority": str(item.get("priority", "Medium")).strip() or "Medium",
            "completed": False,
            "created_at": now_str,
        }
        record["assignments"].append(asgn_obj)
        new_assignments.append(asgn_obj)

    st.session_state.workspace["lectures"].insert(0, record)
    st.session_state.workspace["assignments"] = new_assignments + st.session_state.workspace["assignments"]
    save_workspace_to_disk(st.session_state.workspace)
    return record


def delete_lecture_manually(lecture_id: str) -> None:
    """Deletes a lecture ONLY when explicitly triggered and confirmed by the user."""
    ws = st.session_state.workspace
    ws["lectures"] = [lec for lec in ws.get("lectures", []) if lec.get("id") != lecture_id]
    ws["assignments"] = [a for a in ws.get("assignments", []) if a.get("lecture_id") != lecture_id]
    save_workspace_to_disk(ws)
    if st.session_state.selected_lecture_id == lecture_id:
        st.session_state.selected_lecture_id = None
    st.session_state.confirm_delete_id = None


# ==============================================================================
# 3. WORD (.DOCX) DOCUMENT BUILDER (SINGLE LECTURE OR FULL COURSE BOOK)
# ==============================================================================
def _append_lecture_sections_to_doc(doc: Any, lec: Dict[str, Any], index_num: Optional[int] = None) -> None:
    """
    Appends one lecture into a python-docx Document in strict order:
      1. Executive Summary
      2. Assignments & Deadlines
      3. Detailed Study Notes, Key Takeaways & Extra Details
    """
    prefix = f"Lecture {index_num}: " if index_num is not None else ""
    heading = doc.add_heading(f"{prefix}{lec.get('title', 'Untitled Lecture')}", level=1)
    if heading.runs:
        heading.runs[0].font.color.rgb = RGBColor(67, 56, 202)

    meta = doc.add_paragraph(
        f"Course: {lec.get('course', 'General')}   |   "
        f"Date: {lec.get('created_at', '')}   |   "
        f"Words: {lec.get('word_count', 0):,}"
    )
    if meta.runs:
        meta.runs[0].font.size = Pt(10)
        meta.runs[0].font.color.rgb = RGBColor(100, 116, 139)

    # --- SECTION 1: EXECUTIVE SUMMARY ---
    doc.add_heading("1. Executive Summary", level=2)
    doc.add_paragraph(lec.get("summary") or "No summary generated.")

    # --- SECTION 2: ASSIGNMENTS & DEADLINES ---
    doc.add_heading("2. Assignments & Deadlines", level=2)
    assignments = lec.get("assignments", [])
    if assignments:
        for idx, a in enumerate(assignments, start=1):
            status_tag = "[Completed]" if a.get("completed") else "[Pending]"
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(f"{idx}. {a.get('task', '')} ").bold = True
            p.add_run(f"— Due: {a.get('due_date', 'Not specified')} | Priority: {a.get('priority', 'Medium')} {status_tag}")
    else:
        doc.add_paragraph("No assignments or homework deadlines mentioned in this lecture.")

    # --- SECTION 3: DETAILED STUDY NOTES, KEY TAKEAWAYS & EXTRA DETAILS ---
    doc.add_heading("3. Detailed Study Notes & Extra Details", level=2)
    takeaways = lec.get("key_takeaways", [])
    if takeaways:
        sub_h = doc.add_heading("Key Takeaways", level=3)
        if sub_h.runs:
            sub_h.runs[0].font.size = Pt(12)
        for tk in takeaways:
            doc.add_paragraph(str(tk), style="List Bullet")

    notes_body = lec.get("notes", "")
    if notes_body:
        sub_n = doc.add_heading("Comprehensive Study Notes", level=3)
        if sub_n.runs:
            sub_n.runs[0].font.size = Pt(12)
        for line in notes_body.splitlines():
            clean_line = line.strip()
            if not clean_line:
                continue
            if clean_line.startswith("### "):
                doc.add_heading(clean_line[4:], level=4)
            elif clean_line.startswith("## "):
                doc.add_heading(clean_line[3:], level=3)
            elif clean_line.startswith("# "):
                doc.add_heading(clean_line[2:], level=2)
            elif clean_line.startswith(("- ", "* ")):
                doc.add_paragraph(clean_line[2:], style="List Bullet")
            else:
                doc.add_paragraph(clean_line)


def build_complete_word_document(lectures: List[Dict[str, Any]], book_title: str = "Classroom AI Study Notes") -> bytes:
    """
    Generates a single `.docx` file containing either one lecture or all lectures,
    strictly ordered as: 1. Summary -> 2. Assignments -> 3. Detailed Notes & Extra Details.
    """
    if not HAS_DOCX:
        # Plain text fallback if python-docx is unavailable
        lines = [book_title.upper(), "=" * 60, ""]
        for i, lec in enumerate(lectures, start=1):
            lines.append(f"LECTURE {i}: {lec.get('title', 'Untitled')} ({lec.get('course', '')})")
            lines.append("-" * 60)
            lines.append("1. EXECUTIVE SUMMARY")
            lines.append(lec.get("summary", ""))
            lines.append("\n2. ASSIGNMENTS & DEADLINES")
            for a in lec.get("assignments", []):
                lines.append(f" - {a.get('task')} (Due: {a.get('due_date')}, Priority: {a.get('priority')})")
            if not lec.get("assignments"):
                lines.append(" - None")
            lines.append("\n3. DETAILED STUDY NOTES & EXTRA DETAILS")
            lines.append(lec.get("notes", ""))
            lines.append("\n" + "=" * 60 + "\n")
        return "\n".join(lines).encode("utf-8")

    doc = DocxDocument()
    cover = doc.add_heading(book_title, level=0)
    if cover.runs:
        cover.runs[0].font.color.rgb = RGBColor(30, 27, 75)
    sub = doc.add_paragraph(
        f"Generated by Classroom AI on {datetime.now().strftime('%B %d, %Y at %I:%M %p')}  •  "
        f"Structure: 1. Summary → 2. Assignments → 3. Study Notes & Extra Details"
    )
    if sub.runs:
        sub.runs[0].font.size = Pt(10)
        sub.runs[0].font.color.rgb = RGBColor(100, 116, 139)

    for idx, lec in enumerate(lectures, start=1):
        if idx > 1:
            doc.add_page_break()
        _append_lecture_sections_to_doc(
            doc,
            lec,
            index_num=idx if len(lectures) > 1 else None,
        )

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ==============================================================================
# 4. GROQ & OLLAMA AI ENGINE (BATCHED + AUTO-FALLBACK + STRICT JSON REPAIR)
# ==============================================================================
def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Safely extracts and repairs a JSON dictionary from LLM output."""
    text = (raw_text or "").strip()
    if not text:
        return {}

    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    start_idx = text.find("{")
    end_idx = text.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        candidate = text[start_idx : end_idx + 1]
    else:
        candidate = text

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    # Repair unescaped control characters inside JSON strings
    repaired = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", candidate)
    try:
        parsed = json.loads(repaired)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    # Regex fallback extraction if model output had malformed quotes
    summary_m = re.search(r'"summary"\s*:\s*"(.*?)"\s*,\s*"(?:notes|key_takeaways|assignments)"', repaired, re.DOTALL)
    notes_m = re.search(r'"notes"\s*:\s*"(.*?)"\s*(?:,\s*"(?:key_takeaways|assignments)"|\})', repaired, re.DOTALL)
    return {
        "summary": summary_m.group(1).replace('\\"', '"') if summary_m else repaired[:1200],
        "notes": notes_m.group(1).replace('\\"', '"') if notes_m else repaired,
        "key_takeaways": [],
        "assignments": [],
    }


def call_groq_chat(
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    expect_json: bool = True,
    max_tokens: int = 2400,
) -> str:
    """
    Calls Groq Chat Completions with strict JSON mode, automatic 429 rate-limit
    backoff, and automatic model fallback across GROQ_MODELS.
    """
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise RuntimeError("Groq API Key is missing. Please enter your gsk_... key in the sidebar.")

    candidate_models = [model] + [m for m in GROQ_MODELS if m != model]
    last_error = "Unknown Groq error"

    for attempt_model in candidate_models:
        payload: Dict[str, Any] = {
            "model": attempt_model,
            "messages": messages,
            "temperature": 0.25,
            "max_tokens": max_tokens,
        }
        if expect_json:
            payload["response_format"] = {"type": "json_object"}

        req = urllib.request.Request(
            GROQ_CHAT_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {clean_key}",
                "Content-Type": "application/json",
                "User-Agent": "ClassroomAI/2.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")
            except Exception:
                pass
            last_error = f"Groq API error ({e.code}) on {attempt_model}: {err_body[:240]}"
            if e.code == 429:
                # Rate limit hit on this model: sleep briefly and try next model
                time.sleep(2.0)
                continue
            if e.code == 400 and expect_json:
                # Retry once without response_format if model rejected json_object
                payload.pop("response_format", None)
                try:
                    req2 = urllib.request.Request(
                        GROQ_CHAT_URL,
                        data=json.dumps(payload).encode("utf-8"),
                        headers={
                            "Authorization": f"Bearer {clean_key}",
                            "Content-Type": "application/json",
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(req2, timeout=60) as resp2:
                        data2 = json.loads(resp2.read().decode("utf-8"))
                        return data2["choices"][0]["message"]["content"]
                except Exception:
                    continue
            if e.code in (401, 403):
                raise RuntimeError("Invalid Groq API Key (401/403). Please verify your gsk_... key.")
            continue
        except Exception as e:
            last_error = f"Network error calling Groq ({attempt_model}): {e}"
            time.sleep(1.0)
            continue

    raise RuntimeError(last_error)


def call_ollama_chat(
    ollama_url: str,
    model: str,
    messages: List[Dict[str, str]],
    expect_json: bool = True,
) -> str:
    """Calls local Ollama server for 100% offline laptop processing."""
    endpoint = f"{ollama_url.rstrip('/')}/api/chat"
    payload: Dict[str, Any] = {
        "model": model.strip() or "llama3.2",
        "messages": messages,
        "stream": False,
    }
    if expect_json:
        payload["format"] = "json"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("message", {}).get("content", "")
    except Exception as e:
        raise RuntimeError(f"Ollama connection failed at {endpoint}: {e}")


def transcribe_audio_groq(api_key: str, audio_bytes: bytes, filename: str = "lecture.wav") -> str:
    """Transcribes an audio file or recorded clip using Groq Whisper (`whisper-large-v3-turbo`)."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise RuntimeError("Groq API Key is required for audio transcription.")

    boundary = f"----ClassroomAIBoundary{uuid.uuid4().hex}"
    ext = Path(filename).suffix.lower()
    mime_map = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".webm": "audio/webm",
        ".ogg": "audio/ogg",
        ".mp4": "video/mp4",
    }
    content_type = mime_map.get(ext, "application/octet-stream")

    body_parts: List[bytes] = []
    # model field
    body_parts.append(f"--{boundary}\r\n".encode("utf-8"))
    body_parts.append(b'Content-Disposition: form-data; name="model"\r\n\r\n')
    body_parts.append(b"whisper-large-v3-turbo\r\n")

    # response_format field
    body_parts.append(f"--{boundary}\r\n".encode("utf-8"))
    body_parts.append(b'Content-Disposition: form-data; name="response_format"\r\n\r\n')
    body_parts.append(b"json\r\n")

    # file field
    safe_fname = os.path.basename(filename) or "audio.wav"
    body_parts.append(f"--{boundary}\r\n".encode("utf-8"))
    body_parts.append(
        f'Content-Disposition: form-data; name="file"; filename="{safe_fname}"\r\n'.encode("utf-8")
    )
    body_parts.append(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
    body_parts.append(audio_bytes)
    body_parts.append(b"\r\n")
    body_parts.append(f"--{boundary}--\r\n".encode("utf-8"))

    full_body = b"".join(body_parts)
    req = urllib.request.Request(
        GROQ_AUDIO_URL,
        data=full_body,
        headers={
            "Authorization": f"Bearer {clean_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "ClassroomAI/2.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            res_data = json.loads(resp.read().decode("utf-8"))
            return str(res_data.get("text", "")).strip()
    except urllib.error.HTTPError as e:
        err_txt = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Groq Whisper error ({e.code}): {err_txt[:250]}")


def split_into_safe_batches(text: str, batch_size: int = SAFE_BATCH_CHARS) -> List[str]:
    """Splits a long lecture transcript cleanly along sentence boundaries."""
    clean = (text or "").strip()
    if not clean:
        return []
    if len(clean) <= batch_size:
        return [clean]

    batches: List[str] = []
    cursor = 0
    total = len(clean)
    while cursor < total:
        end = min(cursor + batch_size, total)
        if end < total:
            split_pos = max(
                clean.rfind(". ", cursor + int(batch_size * 0.6), end),
                clean.rfind("\n", cursor + int(batch_size * 0.6), end),
            )
            if split_pos != -1:
                end = split_pos + 1
        chunk = clean[cursor:end].strip()
        if chunk:
            batches.append(chunk)
        cursor = end
    return batches


def parse_subtitle_or_text_file(uploaded_file: Any) -> str:
    """Extracts clean lecture text from `.txt`, `.md`, `.vtt`, or `.srt` files."""
    raw = uploaded_file.getvalue().decode("utf-8", errors="ignore")
    name = uploaded_file.name.lower()
    if name.endswith((".vtt", ".srt")):
        cleaned_lines = []
        for line in raw.splitlines():
            s = line.strip()
            if not s or s == "WEBVTT" or s.isdigit() or "-->" in s:
                continue
            s = re.sub(r"<[^>]+>", "", s)
            cleaned_lines.append(s)
        return " ".join(cleaned_lines)
    return raw.strip()


def process_lecture_batched_ai(
    transcript: str,
    engine_mode: str,
    groq_key: str,
    groq_model: str,
    ollama_url: str,
    ollama_model: str,
    precomputed_digests: Optional[List[Dict[str, Any]]] = None,
    progress_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Processes any short or 90-minute lecture in safe ~6,000-character batches so it
    never exceeds Groq free-tier token-per-minute limits, then merges all batches
    into one executive summary, structured notes, key takeaways, and assignments list.
    """
    batches = split_into_safe_batches(transcript, batch_size=SAFE_BATCH_CHARS)
    if not batches:
        raise RuntimeError("Transcript is empty.")

    batch_results: List[Dict[str, Any]] = list(precomputed_digests or [])
    start_batch_idx = len(batch_results)

    system_prompt = (
        "You are an expert academic study assistant. Analyze the provided classroom lecture "
        "segment and return ONLY a valid JSON object with these exact keys:\n"
        '{\n'
        '  "summary": "Clear, concise paragraph summarizing this lecture segment",\n'
        '  "notes": "Detailed well-organized Markdown study notes with headings and bullet points",\n'
        '  "key_takeaways": ["Key concept 1", "Key concept 2"],\n'
        '  "assignments": [{"task": "Assignment or exam detail", "due_date": "Mentioned deadline or Not specified", "priority": "High|Medium|Low"}]\n'
        '}'
    )

    total_batches = len(batches)
    for idx in range(start_batch_idx, total_batches):
        batch_text = batches[idx]
        pct = int(15 + (idx / max(total_batches, 1)) * 70)
        if progress_cb:
            progress_cb(pct, f"Processing Batch {idx + 1} of {total_batches} ({len(batch_text):,} chars)...")

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Lecture Segment {idx + 1}/{total_batches}:\n\n{batch_text}",
            },
        ]

        if engine_mode == "cloud":
            raw_reply = call_groq_chat(groq_key, groq_model, messages, expect_json=True, max_tokens=2200)
        else:
            raw_reply = call_ollama_chat(ollama_url, ollama_model, messages, expect_json=True)

        parsed = extract_json_object(raw_reply)
        batch_results.append(parsed)

        # Gentle pacing between batches to stay safely inside free TPM limits
        if idx + 1 < total_batches and engine_mode == "cloud":
            if progress_cb:
                progress_cb(pct + 5, f"Batch {idx + 1}/{total_batches} complete — pacing before Batch {idx + 2}...")
            time.sleep(1.5)

    # Single batch requires no merge step
    if len(batch_results) == 1:
        res = batch_results[0]
        return {
            "summary": str(res.get("summary", "")).strip(),
            "notes": str(res.get("notes", "")).strip(),
            "key_takeaways": res.get("key_takeaways", []) if isinstance(res.get("key_takeaways"), list) else [],
            "assignments": res.get("assignments", []) if isinstance(res.get("assignments"), list) else [],
        }

    # Merge multiple batches cleanly
    if progress_cb:
        progress_cb(90, f"Merging all {len(batch_results)} batches into one complete study document...")

    combined_summaries = "\n\n".join(
        f"Part {i + 1}: {b.get('summary', '')}" for i, b in enumerate(batch_results) if b.get("summary")
    )
    combined_notes = "\n\n---\n\n".join(
        f"### Part {i + 1}\n{b.get('notes', '')}" for i, b in enumerate(batch_results) if b.get("notes")
    )
    all_takeaways: List[str] = []
    all_assignments: List[Dict[str, Any]] = []
    for b in batch_results:
        for tk in b.get("key_takeaways", []) or []:
            if str(tk).strip() and str(tk).strip() not in all_takeaways:
                all_takeaways.append(str(tk).strip())
        for asgn in b.get("assignments", []) or []:
            if isinstance(asgn, dict) and asgn.get("task"):
                all_assignments.append(asgn)

    # Synthesize one cohesive executive summary across all batches
    try:
        merge_messages = [
            {
                "role": "system",
                "content": 'Combine these lecture part summaries into one unified 1–2 paragraph Executive Summary. Return JSON: {"summary": "..."}',
            },
            {"role": "user", "content": combined_summaries[:6000]},
        ]
        if engine_mode == "cloud":
            merged_raw = call_groq_chat(groq_key, groq_model, merge_messages, expect_json=True, max_tokens=800)
        else:
            merged_raw = call_ollama_chat(ollama_url, ollama_model, merge_messages, expect_json=True)
        final_summary = str(extract_json_object(merged_raw).get("summary", "")).strip() or combined_summaries
    except Exception:
        final_summary = combined_summaries

    return {
        "summary": final_summary,
        "notes": combined_notes,
        "key_takeaways": all_takeaways[:15],
        "assignments": all_assignments,
    }


def start_background_ai_job(
    title: str,
    course: str,
    transcript: str,
    source_type: str,
    engine_mode: str,
    groq_key: str,
    groq_model: str,
    ollama_url: str,
    ollama_model: str,
    precomputed_digests: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """
    Launches lecture AI processing in a background daemon thread so navigating to
    Library, Assignments, or reading another lecture NEVER interrupts processing.
    """
    job_state = st.session_state.bg_job
    if job_state.get("active"):
        return

    job_state["active"] = True
    job_state["progress"] = 8
    job_state["status"] = "Starting batch AI analysis..."
    job_state["error"] = ""
    job_state["result_record"] = None
    job_state["result_assignments"] = []

    def _worker():
        try:
            def _on_progress(pct: int, msg: str):
                job_state["progress"] = min(max(pct, 5), 98)
                job_state["status"] = msg

            result = process_lecture_batched_ai(
                transcript=transcript,
                engine_mode=engine_mode,
                groq_key=groq_key,
                groq_model=groq_model,
                ollama_url=ollama_url,
                ollama_model=ollama_model,
                precomputed_digests=precomputed_digests,
                progress_cb=_on_progress,
            )

            lec_id = f"lec_{uuid.uuid4().hex[:10]}"
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
            clean_title = title.strip() or f"Lecture — {datetime.now().strftime('%b %d, %I:%M %p')}"
            clean_course = course.strip() or "General Course"

            record = {
                "id": lec_id,
                "title": clean_title,
                "course": clean_course,
                "created_at": now_str,
                "source_type": source_type,
                "word_count": len(transcript.split()),
                "transcript": transcript.strip(),
                "summary": result.get("summary", ""),
                "notes": result.get("notes", ""),
                "key_takeaways": result.get("key_takeaways", []),
                "assignments": [],
            }
            new_assignments: List[Dict[str, Any]] = []
            for item in result.get("assignments", []):
                if not isinstance(item, dict) or not str(item.get("task", "")).strip():
                    continue
                asgn_obj = {
                    "id": f"asgn_{uuid.uuid4().hex[:8]}",
                    "lecture_id": lec_id,
                    "lecture_title": clean_title,
                    "course": clean_course,
                    "task": str(item.get("task", "")).strip(),
                    "due_date": str(item.get("due_date", "Not specified")).strip() or "Not specified",
                    "priority": str(item.get("priority", "Medium")).strip() or "Medium",
                    "completed": False,
                    "created_at": now_str,
                }
                record["assignments"].append(asgn_obj)
                new_assignments.append(asgn_obj)

            job_state["result_record"] = record
            job_state["result_assignments"] = new_assignments
            job_state["progress"] = 100
            job_state["status"] = "Completed!"
        except Exception as exc:
            job_state["error"] = str(exc)
        finally:
            job_state["active"] = False

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()


def finalize_completed_background_job() -> None:
    """Commits completed background job results into the permanent workspace."""
    job = st.session_state.get("bg_job")
    if not isinstance(job, dict):
        st.session_state.bg_job = {
            "active": False,
            "progress": 0,
            "status": "",
            "error": "",
            "result_record": None,
            "result_assignments": [],
        }
        return
    if not job.get("active") and job.get("result_record") is not None:
        rec = job["result_record"]
        asgns = job.get("result_assignments", [])
        st.session_state.workspace["lectures"].insert(0, rec)
        st.session_state.workspace["assignments"] = asgns + st.session_state.workspace["assignments"]
        save_workspace_to_disk(st.session_state.workspace)

        st.session_state.selected_lecture_id = rec["id"]
        st.session_state.live_batch_digests = []
        st.session_state.live_batch_char_cursor = 0
        job["result_record"] = None
        job["result_assignments"] = []
        job["progress"] = 0
        job["status"] = ""


# ==============================================================================
# 5. WINDOWS LOOPBACK RECORDER (OPTIONAL LOCAL DESKTOP SUPPORT)
# ==============================================================================
class LiveAudioCaptureManager:
    """Optional local Windows WASAPI loopback audio manager."""

    def __init__(self) -> None:
        self.running = False
        self.paused = False
        self._chunks: List[str] = []
        self._lock = threading.Lock()

    def get_transcript(self) -> str:
        with self._lock:
            return " ".join(self._chunks).strip()


if "live_recorder" not in st.session_state:
    st.session_state.live_recorder = LiveAudioCaptureManager()


# ==============================================================================
# 6. LIVE BROWSER AUDIO & REAL-TIME TRANSCRIPT STREAMING ENGINE
# ==============================================================================
def pull_live_transcript_from_query_params() -> None:
    """
    Reads any newly transcribed live batches pushed by the browser audio engine
    and appends them directly into `st.session_state.live_transcript_draft` and
    `st.session_state.live_transcript_widget_box`.
    """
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
                st.session_state["live_transcript_widget_box"] = st.session_state.live_transcript_draft
                st.session_state.last_live_seq = incoming_seq

            for qp_key in ("live_delta", "live_seq"):
                if qp_key in st.query_params:
                    del st.query_params[qp_key]
    except Exception:
        pass

    if os.name == "nt" and HAS_PYAUDIO_LOOPBACK:
        win_txt = st.session_state.live_recorder.get_transcript()
        if win_txt and len(win_txt) > len(st.session_state.live_transcript_draft):
            st.session_state.live_transcript_draft = win_txt
            st.session_state["live_transcript_widget_box"] = win_txt


pull_live_transcript_from_query_params()


def render_invisible_browser_audio_engine(rec_state: str, source_mode: str, api_key: str) -> None:
    """
    Global background browser audio capture + live transcription engine (`height=0`).
    - Runs across ALL pages so navigating to Library or Assignments never stops recording.
    - Supports both Online Class Tab Audio (`getDisplayMedia`) and Microphone (`getUserMedia`
      + instant WebSpeech preview), batching 10-second 16kHz WAV segments to Groq Whisper
      (`whisper-large-v3-turbo` with `whisper-large-v3` fallback) and streaming every
      transcribed sentence directly into the 'Live Class Transcript' box.
    """
    safe_key_js = json.dumps((api_key or "").strip())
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
                    if (cleanFull) {{
                        w.sessionStorage.setItem(STORE_KEY, cleanFull);
                        window.sessionStorage.setItem(STORE_KEY, cleanFull);
                    }}
                }} catch (e) {{}}

                // Sync delta into parent query params so Python fragment reads it cleanly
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

                // Direct DOM update on 'Live Class Transcript' textarea when same-origin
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

            function encodeWav16k(float32Samples, inputSampleRate) {{
                const targetRate = 16000;
                const ratio = inputSampleRate / targetRate;
                const outLen = Math.max(1, Math.floor(float32Samples.length / ratio));
                const pcm16 = new Int16Array(outLen);
                for (let i = 0; i < outLen; i++) {{
                    const srcIdx = Math.min(float32Samples.length - 1, Math.floor(i * ratio));
                    const s = Math.max(-1, Math.min(1, float32Samples[srcIdx]));
                    pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
                }}

                const byteLength = pcm16.length * 2;
                const buffer = new ArrayBuffer(44 + byteLength);
                const view = new DataView(buffer);
                function writeStr(offset, str) {{
                    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
                }}
                writeStr(0, "RIFF");
                view.setUint32(4, 36 + byteLength, true);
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
                view.setUint32(40, byteLength, true);

                let offset = 44;
                for (let i = 0; i < pcm16.length; i++, offset += 2) {{
                    view.setInt16(offset, pcm16[i], true);
                }}
                return new Blob([buffer], {{ type: "audio/wav" }});
            }}

            // Persistent global engine attached to parent window
            if (!w.__classroomAudioEngine) {{
                w.__classroomAudioEngine = {{
                    active: false,
                    paused: false,
                    mode: MODE,
                    stream: null,
                    audioCtx: null,
                    processor: null,
                    samples: [],
                    sampleRate: 48000,
                    finalText: "",
                    interimText: "",
                    seqCounter: 0,
                    batchCount: 0,
                    pendingBlobs: [],
                    uploading: false,
                    flushTimer: null,
                    recognition: null,
                }};
            }}
            const eng = w.__classroomAudioEngine;
            eng.seqCounter = Number(eng.seqCounter) || 0;
            eng.batchCount = Number(eng.batchCount) || 0;
            eng.pendingBlobs = eng.pendingBlobs || [];

            async function processPendingQueue() {{
                if (eng.uploading || eng.pendingBlobs.length === 0) return;
                if (!API_KEY) {{
                    pushTranscriptToLiveBox(eng.finalText, "", 0, "Enter Groq API Key in sidebar to transcribe live audio.");
                    return;
                }}
                eng.uploading = true;
                const item = eng.pendingBlobs[0];
                const models = ["whisper-large-v3-turbo", "whisper-large-v3"];
                let transcribed = "";
                let lastErr = "";

                for (const mName of models) {{
                    try {{
                        const fd = new FormData();
                        fd.append("file", item.blob, "batch_" + item.id + ".wav");
                        fd.append("model", mName);
                        fd.append("response_format", "json");

                        const resp = await fetch("https://api.groq.com/openai/v1/audio/transcriptions", {{
                            method: "POST",
                            headers: {{ "Authorization": "Bearer " + API_KEY }},
                            body: fd
                        }});
                        if (resp.ok) {{
                            const data = await resp.json();
                            transcribed = (data.text || "").trim();
                            lastErr = "";
                            break;
                        }} else {{
                            const errTxt = await resp.text();
                            lastErr = "HTTP " + resp.status + ": " + errTxt.slice(0, 90);
                            if (resp.status === 429) {{
                                await new Promise(r => setTimeout(r, 2500));
                            }}
                        }}
                    }} catch (e) {{
                        lastErr = "Blocked/Network (" + (e.message || "check Brave Shields") + ")";
                    }}
                }}

                if (!lastErr) {{
                    eng.pendingBlobs.shift();
                    eng.batchCount += 1;
                    if (transcribed) {{
                        eng.finalText = (eng.finalText ? eng.finalText + " " : "") + transcribed;
                        eng.seqCounter += 1;
                        pushTranscriptToLiveBox(
                            eng.finalText,
                            transcribed,
                            eng.seqCounter,
                            "Live Batch #" + eng.batchCount + " transcribed (" + eng.finalText.split(/\\s+/).length + " words)"
                        );
                    }} else {{
                        pushTranscriptToLiveBox(
                            eng.finalText,
                            "",
                            0,
                            "Listening... (Batch #" + eng.batchCount + " silence skipped)"
                        );
                    }}
                }} else {{
                    pushTranscriptToLiveBox(
                        eng.finalText,
                        "",
                        0,
                        "Retrying batch (" + lastErr + ")..."
                    );
                }}
                eng.uploading = false;
                if (eng.pendingBlobs.length > 0) {{
                    setTimeout(processPendingQueue, 400);
                }}
            }}

            function flushAudioSamples() {{
                if (!eng.active || eng.paused || eng.samples.length === 0) return;
                const totalLen = eng.samples.reduce((acc, arr) => acc + arr.length, 0);
                if (totalLen < eng.sampleRate * 1.5) return;

                const merged = new Float32Array(totalLen);
                let offset = 0;
                for (const chunk of eng.samples) {{
                    merged.set(chunk, offset);
                    offset += chunk.length;
                }}
                eng.samples = [];

                // Skip near-silent chunks to save free-tier Whisper quota
                let sumSq = 0;
                for (let i = 0; i < merged.length; i += 8) {{
                    sumSq += merged[i] * merged[i];
                }}
                const rms = Math.sqrt(sumSq / Math.max(1, merged.length / 8));
                if (rms < 0.002) {{
                    pushTranscriptToLiveBox(eng.finalText, "", 0, "Listening for speech...");
                    return;
                }}

                const wavBlob = encodeWav16k(merged, eng.sampleRate);
                eng.pendingBlobs.push({{ id: Date.now(), blob: wavBlob }});
                processPendingQueue();
            }}

            function stopCapture(resetBuffer) {{
                flushAudioSamples();
                eng.active = false;
                eng.paused = false;
                if (eng.flushTimer) {{
                    clearInterval(eng.flushTimer);
                    eng.flushTimer = null;
                }}
                if (eng.recognition) {{
                    try {{ eng.recognition.stop(); }} catch (e) {{}}
                    eng.recognition = null;
                }}
                if (eng.processor) {{
                    try {{ eng.processor.disconnect(); }} catch (e) {{}}
                    eng.processor = null;
                }}
                if (eng.audioCtx) {{
                    try {{ eng.audioCtx.close(); }} catch (e) {{}}
                    eng.audioCtx = null;
                }}
                if (eng.stream) {{
                    try {{ eng.stream.getTracks().forEach(t => t.stop()); }} catch (e) {{}}
                    eng.stream = null;
                }}
                if (resetBuffer) {{
                    eng.finalText = "";
                    eng.interimText = "";
                    eng.samples = [];
                    eng.pendingBlobs = [];
                    eng.batchCount = 0;
                    try {{
                        w.sessionStorage.removeItem(STORE_KEY);
                        window.sessionStorage.removeItem(STORE_KEY);
                    }} catch (e) {{}}
                }}
            }}

            async function startCapture() {{
                if (eng.active && eng.mode === MODE) {{
                    eng.paused = false;
                    if (eng.audioCtx && eng.audioCtx.state === "suspended") {{
                        try {{ await eng.audioCtx.resume(); }} catch (e) {{}}
                    }}
                    return;
                }}
                stopCapture(false);
                eng.mode = MODE;
                eng.active = true;
                eng.paused = false;

                // Restore any existing transcript buffer from sessionStorage
                try {{
                    const prev = w.sessionStorage.getItem(STORE_KEY) || "";
                    if (prev && !eng.finalText) eng.finalText = prev;
                }} catch (e) {{}}

                try {{
                    let stream = null;
                    if (MODE === "tab") {{
                        const nav = (w.navigator && w.navigator.mediaDevices) ? w.navigator.mediaDevices : navigator.mediaDevices;
                        stream = await nav.getDisplayMedia({{
                            video: true,
                            audio: {{
                                echoCancellation: false,
                                noiseSuppression: false,
                                autoGainControl: false
                            }}
                        }});
                        const audioTracks = stream.getAudioTracks();
                        if (!audioTracks || audioTracks.length === 0) {{
                            stream.getTracks().forEach(t => t.stop());
                            eng.active = false;
                            pushTranscriptToLiveBox(
                                eng.finalText,
                                "",
                                0,
                                "No tab audio detected! Re-click Record and turn ON 'Also share tab audio'."
                            );
                            return;
                        }}
                    }} else {{
                        const nav = (w.navigator && w.navigator.mediaDevices) ? w.navigator.mediaDevices : navigator.mediaDevices;
                        stream = await nav.getUserMedia({{ audio: true }});

                        // Instant WebSpeech preview alongside Whisper in Mic mode
                        const SpeechRec = w.SpeechRecognition || w.webkitSpeechRecognition || window.SpeechRecognition || window.webkitSpeechRecognition;
                        if (SpeechRec) {{
                            try {{
                                const rec = new SpeechRec();
                                rec.continuous = true;
                                rec.interimResults = true;
                                rec.lang = "en-US";
                                rec.onresult = function(ev) {{
                                    if (!eng.active || eng.paused) return;
                                    let interim = "";
                                    for (let i = ev.resultIndex; i < ev.results.length; i++) {{
                                        const txt = ev.results[i][0].transcript;
                                        if (ev.results[i].isFinal) {{
                                            eng.finalText = (eng.finalText ? eng.finalText + " " : "") + txt.trim();
                                            eng.seqCounter += 1;
                                            pushTranscriptToLiveBox(eng.finalText, txt.trim(), eng.seqCounter, "Live speech streaming...");
                                        }} else {{
                                            interim += txt;
                                        }}
                                    }}
                                    if (interim) {{
                                        const preview = (eng.finalText ? eng.finalText + " " : "") + interim;
                                        pushTranscriptToLiveBox(preview, "", 0, "Listening (live preview)...");
                                    }}
                                }};
                                rec.onend = function() {{
                                    if (eng.active && !eng.paused && eng.recognition) {{
                                        try {{ eng.recognition.start(); }} catch (e) {{}}
                                    }}
                                }};
                                rec.start();
                                eng.recognition = rec;
                            }} catch (e) {{}}
                        }}
                    }}

                    eng.stream = stream;
                    const AudioCtx = w.AudioContext || w.webkitAudioContext || window.AudioContext || window.webkitAudioContext;
                    const ctx = new AudioCtx();
                    eng.audioCtx = ctx;
                    eng.sampleRate = ctx.sampleRate || 48000;

                    const source = ctx.createMediaStreamSource(stream);
                    const processor = ctx.createScriptProcessor(4096, 1, 1);
                    eng.processor = processor;
                    eng.samples = [];

                    processor.onaudioprocess = function(e) {{
                        if (!eng.active || eng.paused) return;
                        const input = e.inputBuffer.getChannelData(0);
                        eng.samples.push(new Float32Array(input));
                    }};

                    source.connect(processor);
                    processor.connect(ctx.destination);

                    // Flush 8-second audio batches continuously to Groq Whisper
                    eng.flushTimer = setInterval(flushAudioSamples, 8000);
                    pushTranscriptToLiveBox(eng.finalText, "", 0, "Live capture active — streaming every 8s batch...");

                    stream.getTracks().forEach(track => {{
                        track.onended = function() {{
                            flushAudioSamples();
                            eng.active = false;
                        }};
                    }});
                }} catch (err) {{
                    eng.active = false;
                    pushTranscriptToLiveBox(
                        eng.finalText,
                        "",
                        0,
                        "Audio permission error: " + (err && err.message ? err.message : "Permission denied")
                    );
                }}
            }}

            if (STATE === "recording") {{
                startCapture();
            }} else if (STATE === "paused") {{
                flushAudioSamples();
                eng.paused = true;
            }} else if (STATE === "stopped") {{
                stopCapture(false);
            }} else if (STATE === "idle") {{
                stopCapture(true);
            }}
        }})();
        </script>
        """,
        height=0,
    )


# ==============================================================================
# 7. MODERN GLASSMORPHIC CSS & MOBILE-RESPONSIVE STYLING
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Sidebar brand & navigation cards */
    .sidebar-brand-box {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.14), rgba(168, 85, 247, 0.12));
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 16px;
        padding: 16px 16px 14px 16px;
        margin-bottom: 14px;
    }
    .sidebar-brand-title {
        font-size: 1.25rem;
        font-weight: 800;
        background: linear-gradient(90deg, #4f46e5, #9333ea);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2px;
    }
    .sidebar-brand-sub {
        font-size: 0.78rem;
        opacity: 0.78;
    }
    .sidebar-section-label {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        opacity: 0.65;
        margin: 10px 0 6px 2px;
    }

    /* Hero header card */
    .hero-banner {
        background: linear-gradient(135deg, rgba(79, 70, 229, 0.12) 0%, rgba(147, 51, 234, 0.09) 55%, rgba(14, 165, 233, 0.10) 100%);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 20px;
        padding: 24px 28px;
        margin-bottom: 20px;
        box-shadow: 0 10px 28px -12px rgba(79, 70, 229, 0.22);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #4f46e5, #7c3aed, #2563eb);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 6px 0;
    }
    .hero-sub {
        font-size: 0.95rem;
        opacity: 0.82;
        margin: 0 0 16px 0;
    }

    /* KPI metric cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
    }
    .kpi-card {
        background: rgba(255, 255, 255, 0.55);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 14px;
        padding: 12px 16px;
    }
    @media (prefers-color-scheme: dark) {
        .kpi-card {
            background: rgba(30, 41, 59, 0.55);
            border-color: rgba(148, 163, 184, 0.18);
        }
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.68;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 800;
        margin-top: 2px;
    }

    /* Pulsing live recording banner */
    @keyframes pulseBorder {
        0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.35); }
        70% { box-shadow: 0 0 0 10px rgba(239, 68, 68, 0); }
        100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
    }
    .live-rec-banner {
        background: linear-gradient(90deg, rgba(239, 68, 68, 0.14), rgba(249, 115, 22, 0.10));
        border: 1.5px solid rgba(239, 68, 68, 0.55);
        border-radius: 14px;
        padding: 12px 18px;
        margin: 10px 0 14px 0;
        font-weight: 700;
        color: #dc2626;
        animation: pulseBorder 2s infinite;
    }

    /* Library & Takeaway Cards */
    .lecture-card {
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 16px;
        padding: 16px 20px;
        margin-bottom: 10px;
        background: rgba(255, 255, 255, 0.45);
    }
    @media (prefers-color-scheme: dark) {
        .lecture-card {
            background: rgba(30, 41, 59, 0.45);
        }
    }
    .takeaway-item {
        border-left: 4px solid #6366f1;
        background: rgba(99, 102, 241, 0.08);
        padding: 10px 14px;
        border-radius: 0 10px 10px 0;
        margin-bottom: 8px;
        font-size: 0.94rem;
    }

    /* Mobile responsive adjustments */
    @media (max-width: 768px) {
        .hero-banner { padding: 16px 16px; border-radius: 14px; }
        .hero-title { font-size: 1.35rem; }
        .kpi-grid { grid-template-columns: 1fr; gap: 8px; }
        .stButton > button { min-height: 44px; font-size: 0.95rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 8. SIDEBAR: WORKSPACE NAVIGATION (TOP) -> AI ENGINE -> PERMANENT VAULT BACKUP
# ==============================================================================
sync_permanent_browser_vault()
finalize_completed_background_job()

lectures_list = st.session_state.workspace.get("lectures", [])
assignments_list = st.session_state.workspace.get("assignments", [])
pending_asgn_count = sum(1 for a in assignments_list if not a.get("completed"))
total_words_captured = sum(int(lec.get("word_count", 0)) for lec in lectures_list)

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand-box">
            <div class="sidebar-brand-title">🎓 Classroom AI</div>
            <div class="sidebar-brand-sub">24/7 Smart Lecture Capture & Study Vault</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- SECTION 1: WORKSPACE NAVIGATION (ABOVE AI ENGINE) ---
    st.markdown('<div class="sidebar-section-label">🧭 Workspace</div>', unsafe_allow_html=True)
    nav_options = [
        "🏠 Capture & Upload",
        f"📚 Library ({len(lectures_list)})",
        f"✅ Assignments ({pending_asgn_count})",
    ]
    current_idx = 0
    if st.session_state.nav_page == "Library":
        current_idx = 1
    elif st.session_state.nav_page == "Assignments":
        current_idx = 2

    chosen_nav = st.radio(
        "Workspace Navigation",
        options=nav_options,
        index=current_idx,
        label_visibility="collapsed",
    )
    if chosen_nav.startswith("🏠"):
        st.session_state.nav_page = "Capture & Upload"
    elif chosen_nav.startswith("📚"):
        st.session_state.nav_page = "Library"
    else:
        st.session_state.nav_page = "Assignments"

    st.divider()

    # --- SECTION 2: AI ENGINE SETTINGS ---
    st.markdown('<div class="sidebar-section-label">⚡ AI Engine</div>', unsafe_allow_html=True)
    engine_choice = st.radio(
        "Processing Mode",
        options=[
            "☁️ Cloud AI (Groq — 24/7 Phone & Tab)",
            "💻 Local Ollama (Laptop Offline)",
        ],
        index=0,
    )
    engine_mode = "cloud" if engine_choice.startswith("☁️") else "ollama"

    default_secret_key = ""
    try:
        default_secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        default_secret_key = os.environ.get("GROQ_API_KEY", "")

    if engine_mode == "cloud":
        groq_api_key = st.text_input(
            "Groq API Key",
            value=st.session_state.get("groq_api_key_saved", default_secret_key),
            type="password",
            placeholder="gsk_...",
            help="Get a free API key at console.groq.com",
        )
        st.session_state["groq_api_key_saved"] = groq_api_key
        groq_model = st.selectbox("Groq Cloud Model", options=GROQ_MODELS, index=0)
        ollama_url = "http://localhost:11434"
        ollama_model = "llama3.2"
        if groq_api_key.strip():
            st.success("Groq Cloud Ready (24/7 Active)")
        else:
            st.warning("Enter your Groq API Key above")
    else:
        groq_api_key = st.session_state.get("groq_api_key_saved", default_secret_key)
        groq_model = GROQ_MODELS[0]
        ollama_url = st.text_input("Ollama Server URL", value="http://localhost:11434")
        ollama_model = st.text_input("Ollama Model", value="llama3.2")

    st.divider()

    # --- SECTION 3: PERMANENT VAULT BACKUP & RESTORE ---
    with st.expander("💾 Permanent Vault Backup", expanded=False):
        st.caption("All notes are saved permanently and can only be deleted manually by you.")
        vault_json_bytes = json.dumps(st.session_state.workspace, indent=2, ensure_ascii=False).encode("utf-8")
        st.download_button(
            "⬇️ Export All Notes (.json)",
            data=vault_json_bytes,
            file_name=f"classroom_ai_vault_{datetime.now().strftime('%Y%m%d')}.json",
            mime="application/json",
            use_container_width=True,
        )
        restore_file = st.file_uploader("Restore Backup (.json)", type=["json"], key="vault_restore_uploader")
        if restore_file is not None:
            try:
                loaded_vault = json.loads(restore_file.getvalue().decode("utf-8"))
                if isinstance(loaded_vault, dict) and "lectures" in loaded_vault:
                    st.session_state.workspace = loaded_vault
                    save_workspace_to_disk(st.session_state.workspace)
                    st.success("Vault restored successfully!")
                    st.rerun()
            except Exception as err:
                st.error(f"Invalid backup file: {err}")


# ==============================================================================
# 9. GLOBAL AUDIO ENGINE & GLOBAL BACKGROUND JOB STATUS BAR (ALL PAGES)
# ==============================================================================
render_invisible_browser_audio_engine(
    rec_state=st.session_state.rec_state,
    source_mode=st.session_state.audio_source_mode,
    api_key=groq_api_key,
)

# Global background AI job progress banner (visible on EVERY tab while running)
bg_job = st.session_state.bg_job
if bg_job.get("active"):
    with st.container():
        st.info(f"⏳ **Background AI Processing ({bg_job.get('progress', 10)}%):** {bg_job.get('status', 'Processing...')}")
        st.progress(min(max(int(bg_job.get("progress", 10)), 1), 100))
        time.sleep(1.5)
        st.rerun()
elif bg_job.get("error"):
    st.error(f"Processing failed: {bg_job['error']}")
    if st.button("Dismiss Error"):
        bg_job["error"] = ""
        st.rerun()

# Global compact live recording indicator when user switches to Library or Assignments
if st.session_state.rec_state == "recording" and st.session_state.nav_page != "Capture & Upload":
    st.markdown(
        '<div class="live-rec-banner">🔴 LIVE RECORDING ACTIVE IN BACKGROUND — '
        'Listening & transcribing continuously while you browse!</div>',
        unsafe_allow_html=True,
    )


# ==============================================================================
# 10. PAGE 1: CAPTURE & UPLOAD (LIVE TRANSCRIPTION + BATCH AI EXTRACTION)
# ==============================================================================
if st.session_state.nav_page == "Capture & Upload":
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">Capture Your Class, Keep Every Insight</div>
            <div class="hero-sub">
                Record online class audio (Speakers, Wired Headphones & Bluetooth Earbuds), capture microphone speech,
                or upload audio/transcript files — processed automatically in safe token batches.
            </div>
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">📚 Saved Lectures</div>
                    <div class="kpi-value">{len(lectures_list)}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">✅ Pending Tasks</div>
                    <div class="kpi-value">{pending_asgn_count}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">📝 Words Captured</div>
                    <div class="kpi-value">{total_words_captured:,}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_record, tab_paste = st.tabs(["🎙️ Record & Audio Upload", "📄 Paste Transcript & Subtitle File"])

    with tab_record:
        col_meta1, col_meta2 = st.columns(2)
        with col_meta1:
            lec_title_input = st.text_input(
                "Lecture Title (Optional)",
                placeholder="e.g., Operating Systems — Deadlocks",
                key="cap_lec_title",
            )
        with col_meta2:
            lec_course_input = st.text_input(
                "Course Name (Optional)",
                placeholder="e.g., CS-301 Operating Systems",
                key="cap_lec_course",
            )

        src_choice = st.radio(
            "Audio Capture Source",
            options=[
                "🔊 Online Class Tab Audio (Zoom / Meet / Teams — Works with Bluetooth & Headphones)",
                "🎙️ Microphone (In-Person Class / Phone / Tablet)",
            ],
            index=0 if st.session_state.audio_source_mode == "tab" else 1,
            horizontal=True,
        )
        st.session_state.audio_source_mode = "tab" if src_choice.startswith("🔊") else "mic"

        if st.session_state.rec_state == "recording":
            st.markdown(
                '<div class="live-rec-banner">🔴 LIVE RECORDING IN PROGRESS — '
                'Listening & transcribing continuously (even while browsing Library)...</div>',
                unsafe_allow_html=True,
            )
        elif st.session_state.rec_state == "paused":
            st.warning("⏸️ Recording Paused — Click Record to resume or Stop / Process Lecture.")

        # Native permanent control bar (never disappears during reruns)
        b_col1, b_col2, b_col3, b_col4 = st.columns(4)
        with b_col1:
            if st.button(
                "🔴 Record",
                use_container_width=True,
                disabled=(st.session_state.rec_state == "recording"),
            ):
                if engine_mode == "cloud" and not groq_api_key.strip():
                    st.error("Please enter your Groq API Key in the left sidebar before recording.")
                else:
                    st.session_state.rec_state = "recording"
                    st.rerun()
        with b_col2:
            if st.button(
                "⏸️ Pause",
                use_container_width=True,
                disabled=(st.session_state.rec_state != "recording"),
            ):
                st.session_state.rec_state = "paused"
                st.rerun()
        with b_col3:
            if st.button(
                "⏹️ Stop",
                use_container_width=True,
                disabled=(st.session_state.rec_state in ("idle", "stopped")),
            ):
                st.session_state.rec_state = "stopped"
                st.rerun()
        with b_col4:
            if st.button(
                "✨ Process Lecture",
                type="primary",
                use_container_width=True,
            ):
                pull_live_transcript_from_query_params()
                final_txt = st.session_state.live_transcript_draft.strip()
                if not final_txt:
                    st.warning("Transcript is empty. Record, speak, or upload audio/text first.")
                else:
                    st.session_state.rec_state = "stopped"
                    start_background_ai_job(
                        title=lec_title_input,
                        course=lec_course_input,
                        transcript=final_txt,
                        source_type="Live Class Capture",
                        engine_mode=engine_mode,
                        groq_key=groq_api_key,
                        groq_model=groq_model,
                        ollama_url=ollama_url,
                        ollama_model=ollama_model,
                        precomputed_digests=st.session_state.live_batch_digests,
                    )
                    st.rerun()

        # Auto-refreshing Live Class Transcript box (streams words directly inside this box)
        active_now = st.session_state.rec_state == "recording"

        @st.fragment(run_every=2 if active_now else None)
        def render_live_transcript_box():
            pull_live_transcript_from_query_params()
            st.session_state["live_transcript_widget_box"] = st.session_state.live_transcript_draft

            # Automatic rolling batch summarization while recording long classes
            draft_len = len(st.session_state.live_transcript_draft)
            unprocessed_chars = draft_len - st.session_state.live_batch_char_cursor
            if active_now and unprocessed_chars >= SAFE_BATCH_CHARS and engine_mode == "cloud" and groq_api_key.strip():
                batch_slice = st.session_state.live_transcript_draft[
                    st.session_state.live_batch_char_cursor : st.session_state.live_batch_char_cursor + SAFE_BATCH_CHARS
                ]
                try:
                    mini_res = process_lecture_batched_ai(
                        transcript=batch_slice,
                        engine_mode="cloud",
                        groq_key=groq_api_key,
                        groq_model=groq_model,
                        ollama_url=ollama_url,
                        ollama_model=ollama_model,
                    )
                    st.session_state.live_batch_digests.append(mini_res)
                    st.session_state.live_batch_char_cursor += len(batch_slice)
                except Exception:
                    pass

            if active_now:
                st.caption(f"📡 {st.session_state.live_engine_status}")
            if st.session_state.live_batch_digests:
                st.success(
                    f"⚡ Auto-Batch Active: {len(st.session_state.live_batch_digests)} live batch(es) "
                    "already summarized automatically while recording!"
                )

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

        # Native Streamlit Microphone Audio Recorder (100% Mobile & Brave Compatible)
        if hasattr(st, "audio_input"):
            with st.expander("📱 Quick Native Voice Recorder (100% Mobile & Brave Compatible)"):
                native_mic_clip = st.audio_input("Record voice / lecture segment directly into Live Transcript")
                if native_mic_clip is not None:
                    clip_bytes = native_mic_clip.getvalue()
                    clip_sig = f"{len(clip_bytes)}_{hash(clip_bytes[:64])}"
                    if st.session_state.get("last_native_clip_sig") != clip_sig:
                        if not groq_api_key.strip():
                            st.error("Enter your Groq API Key in the sidebar first.")
                        else:
                            with st.spinner("Transcribing recorded segment into Live Class Transcript..."):
                                try:
                                    clip_txt = transcribe_audio_groq(groq_api_key, clip_bytes, "mic_clip.wav")
                                    if clip_txt:
                                        st.session_state.live_transcript_draft = (
                                            f"{st.session_state.live_transcript_draft} {clip_txt}".strip()
                                        )
                                        st.session_state["live_transcript_widget_box"] = st.session_state.live_transcript_draft
                                        st.session_state.last_native_clip_sig = clip_sig
                                        st.rerun()
                                except Exception as err:
                                    st.error(f"Transcription error: {err}")

        # Direct Audio/Video File Uploader (bypasses browser tab sharing completely)
        with st.expander("🎧 Or Upload Recorded Class Audio / Video File (.mp3, .wav, .m4a, .webm, .ogg, .mp4)"):
            audio_upload = st.file_uploader(
                "Upload lecture recording",
                type=["mp3", "wav", "m4a", "webm", "ogg", "mp4"],
                key="direct_audio_file_uploader",
            )
            if audio_upload is not None:
                if st.button("🎙️ Transcribe Uploaded Audio into Live Transcript", use_container_width=True):
                    if not groq_api_key.strip():
                        st.error("Please enter your Groq API Key in the sidebar first.")
                    else:
                        with st.spinner(f"Transcribing {audio_upload.name} via Groq Whisper..."):
                            try:
                                raw_audio_bytes = audio_upload.getvalue()
                                # Split large files into ~8MB chunks for Whisper API
                                chunk_bytes_limit = 8 * 1024 * 1024
                                parts_txt: List[str] = []
                                for offset in range(0, len(raw_audio_bytes), chunk_bytes_limit):
                                    part_data = raw_audio_bytes[offset : offset + chunk_bytes_limit]
                                    part_text = transcribe_audio_groq(groq_api_key, part_data, audio_upload.name)
                                    if part_text:
                                        parts_txt.append(part_text)
                                full_audio_txt = " ".join(parts_txt).strip()
                                if full_audio_txt:
                                    st.session_state.live_transcript_draft = (
                                        f"{st.session_state.live_transcript_draft} {full_audio_txt}".strip()
                                    )
                                    st.session_state["live_transcript_widget_box"] = st.session_state.live_transcript_draft
                                    st.success("Audio transcribed into Live Class Transcript!")
                                    st.rerun()
                            except Exception as err:
                                st.error(f"Audio transcription failed: {err}")

        # Bottom action buttons
        act_c1, act_c2, act_c3 = st.columns([1, 1, 0.7])
        with act_c1:
            if st.button("💾 Save Transcript Only", use_container_width=True):
                txt_now = st.session_state.live_transcript_draft.strip()
                if not txt_now:
                    st.warning("Transcript is empty. Record or paste lecture text first.")
                else:
                    saved = add_lecture_record(
                        title=lec_title_input,
                        course=lec_course_input,
                        transcript=txt_now,
                        summary="Saved raw transcript (not yet summarized with AI).",
                        notes=txt_now,
                        key_takeaways=[],
                        assignments=[],
                        source_type="Raw Transcript",
                    )
                    st.success(f"Saved '{saved['title']}' permanently to your Library!")
        with act_c2:
            if st.button("✨ Process Lecture & Extract Notes", type="primary", use_container_width=True):
                txt_now = st.session_state.live_transcript_draft.strip()
                if not txt_now:
                    st.warning("Transcript is empty. Record or paste lecture text first.")
                else:
                    st.session_state.rec_state = "stopped"
                    start_background_ai_job(
                        title=lec_title_input,
                        course=lec_course_input,
                        transcript=txt_now,
                        source_type="Live Class Capture",
                        engine_mode=engine_mode,
                        groq_key=groq_api_key,
                        groq_model=groq_model,
                        ollama_url=ollama_url,
                        ollama_model=ollama_model,
                        precomputed_digests=st.session_state.live_batch_digests,
                    )
                    st.rerun()
        with act_c3:
            if st.button("🧹 Clear Draft", use_container_width=True):
                st.session_state.rec_state = "idle"
                st.session_state.live_transcript_draft = ""
                st.session_state["live_transcript_widget_box"] = ""
                st.session_state.live_batch_digests = []
                st.session_state.live_batch_char_cursor = 0
                st.rerun()

    with tab_paste:
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            paste_title = st.text_input("Lecture Title", placeholder="e.g., Week 4 — Neural Networks", key="paste_title")
        with p_col2:
            paste_course = st.text_input("Course Name", placeholder="e.g., CS-410 Machine Learning", key="paste_course")

        sub_file = st.file_uploader(
            "Upload Transcript or Subtitle File (.txt, .md, .vtt, .srt)",
            type=["txt", "md", "vtt", "srt"],
        )
        pasted_text = st.text_area(
            "Or Paste Full Class Transcript Here",
            value=parse_subtitle_or_text_file(sub_file) if sub_file is not None else "",
            height=240,
            placeholder="Paste your Zoom / Teams / YouTube class transcript here...",
        )

        if st.button("✨ Generate Study Notes & Extract Assignments", type="primary", use_container_width=True):
            if not pasted_text.strip():
                st.warning("Please paste a transcript or upload a subtitle file first.")
            else:
                start_background_ai_job(
                    title=paste_title,
                    course=paste_course,
                    transcript=pasted_text.strip(),
                    source_type="Transcript / Subtitle Upload",
                    engine_mode=engine_mode,
                    groq_key=groq_api_key,
                    groq_model=groq_model,
                    ollama_url=ollama_url,
                    ollama_model=ollama_model,
                )
                st.rerun()


# ==============================================================================
# 11. PAGE 2: LECTURE LIBRARY (INDIVIDUAL WORD EXPORTS + MANUAL DELETE + Q&A)
# ==============================================================================
elif st.session_state.nav_page == "Library":
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">📚 Lecture Library & Study Vault</div>
            <div class="hero-sub">
                Every lecture is saved permanently on your device. Export individual lectures separately
                (Lecture 1, Lecture 2...) or download your entire study book in one Word document.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not lectures_list:
        st.info("No saved lectures yet. Go to **🏠 Capture & Upload** to record or process your first class!")
    else:
        # Top bar: search filter + full library combined Word export
        top_c1, top_c2 = st.columns([2, 1])
        with top_c1:
            search_query = st.text_input("🔍 Search lectures by title, course, or keyword", placeholder="Type to filter...")
        with top_c2:
            st.write("")
            all_doc_bytes = build_complete_word_document(lectures_list, book_title="Complete Classroom AI Study Book")
            st.download_button(
                "📘 Export All Lectures Combined (.docx)",
                data=all_doc_bytes,
                file_name=f"All_Lectures_Study_Book_{datetime.now().strftime('%Y%m%d')}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
            )

        filtered_lectures = [
            lec
            for lec in lectures_list
            if not search_query.strip()
            or search_query.lower() in lec.get("title", "").lower()
            or search_query.lower() in lec.get("course", "").lower()
            or search_query.lower() in lec.get("summary", "").lower()
        ]

        # If a specific lecture is opened in full reader view
        selected_lec = next(
            (lec for lec in lectures_list if lec.get("id") == st.session_state.selected_lecture_id),
            None,
        )
        if selected_lec is not None:
            r_top1, r_top2 = st.columns([1, 1.4])
            with r_top1:
                if st.button("← Back to All Lectures", use_container_width=True):
                    st.session_state.selected_lecture_id = None
                    st.rerun()
            with r_top2:
                single_doc = build_complete_word_document(
                    [selected_lec],
                    book_title=selected_lec.get("title", "Lecture Notes"),
                )
                safe_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", selected_lec.get("title", "Lecture"))[:40]
                st.download_button(
                    "📄 Export This Lecture (.docx — Summary → Assignments → Notes)",
                    data=single_doc,
                    file_name=f"{safe_slug}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    type="primary",
                    use_container_width=True,
                )

            st.subheader(f"📖 {selected_lec.get('title', 'Untitled Lecture')}")
            st.caption(
                f"Course: **{selected_lec.get('course', 'General')}**  •  "
                f"Date: {selected_lec.get('created_at', '')}  •  "
                f"Words: {selected_lec.get('word_count', 0):,}"
            )

            d_tab1, d_tab2, d_tab3, d_tab4 = st.tabs(
                ["1️⃣ Executive Summary", "2️⃣ Assignments", "3️⃣ Study Notes & Transcript", "💬 Ask Lecture Q&A"]
            )
            with d_tab1:
                st.markdown(selected_lec.get("summary") or "No summary available.")
                if selected_lec.get("key_takeaways"):
                    st.markdown("#### Key Takeaways")
                    for tk in selected_lec["key_takeaways"]:
                        st.markdown(f'<div class="takeaway-item">💡 {tk}</div>', unsafe_allow_html=True)

            with d_tab2:
                lec_asgns = selected_lec.get("assignments", [])
                if not lec_asgns:
                    st.info("No assignments were extracted from this lecture.")
                else:
                    for a in lec_asgns:
                        st.markdown(
                            f"- **{a.get('task')}** — Due: `{a.get('due_date', 'Not specified')}` | "
                            f"Priority: **{a.get('priority', 'Medium')}**"
                        )

            with d_tab3:
                st.markdown(selected_lec.get("notes") or "No detailed notes available.")
                with st.expander("📜 View Full Raw Lecture Transcript"):
                    st.text_area(
                        "Transcript",
                        value=selected_lec.get("transcript", ""),
                        height=280,
                        disabled=True,
                        label_visibility="collapsed",
                    )

            with d_tab4:
                st.caption("Ask any question about this lecture—answers are grounded in your lecture notes & transcript.")
                chat_key = selected_lec["id"]
                st.session_state.lecture_chats.setdefault(chat_key, [])
                for msg in st.session_state.lecture_chats[chat_key]:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

                q_prompt = st.chat_input("Ask a question about this lecture...")
                if q_prompt:
                    st.session_state.lecture_chats[chat_key].append({"role": "user", "content": q_prompt})
                    context_snippet = (
                        f"Summary:\n{selected_lec.get('summary', '')}\n\n"
                        f"Notes:\n{selected_lec.get('notes', '')[:5000]}\n\n"
                        f"Transcript excerpt:\n{selected_lec.get('transcript', '')[:5000]}"
                    )
                    qa_messages = [
                        {
                            "role": "system",
                            "content": "You are a helpful tutor. Answer the student's question clearly based on the provided lecture content.",
                        },
                        {"role": "user", "content": f"Lecture Material:\n{context_snippet}\n\nQuestion: {q_prompt}"},
                    ]
                    try:
                        if engine_mode == "cloud":
                            ans = call_groq_chat(groq_api_key, groq_model, qa_messages, expect_json=False, max_tokens=1000)
                        else:
                            ans = call_ollama_chat(ollama_url, ollama_model, qa_messages, expect_json=False)
                    except Exception as err:
                        ans = f"Could not answer right now: {err}"
                    st.session_state.lecture_chats[chat_key].append({"role": "assistant", "content": ans})
                    st.rerun()

        else:
            # List all saved lectures with individual separate Word export buttons
            for idx, lec in enumerate(filtered_lectures, start=1):
                lec_id = lec.get("id", f"idx_{idx}")
                st.markdown(
                    f"""
                    <div class="lecture-card">
                        <div style="font-size:1.1rem;font-weight:700;">Lecture {idx}: {lec.get('title', 'Untitled')}</div>
                        <div style="font-size:0.82rem;opacity:0.72;margin:3px 0 8px 0;">
                            📘 {lec.get('course', 'General')} &nbsp;•&nbsp;
                            🕒 {lec.get('created_at', '')} &nbsp;•&nbsp;
                            📝 {lec.get('word_count', 0):,} words &nbsp;•&nbsp;
                            ✅ {len(lec.get('assignments', []))} assignment(s)
                        </div>
                        <div style="font-size:0.92rem;opacity:0.9;">{lec.get('summary', '')[:260]}...</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                c_open, c_export, c_del = st.columns([1, 1.3, 0.8])
                with c_open:
                    if st.button(f"📖 Open Lecture {idx}", key=f"open_{lec_id}", use_container_width=True):
                        st.session_state.selected_lecture_id = lec_id
                        st.rerun()
                with c_export:
                    lec_doc_bytes = build_complete_word_document(
                        [lec],
                        book_title=f"Lecture {idx}: {lec.get('title', 'Lecture Notes')}",
                    )
                    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", lec.get("title", f"Lecture_{idx}"))[:35]
                    st.download_button(
                        f"📄 Export Lecture {idx} (.docx)",
                        data=lec_doc_bytes,
                        file_name=f"Lecture_{idx}_{safe_name}.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        key=f"dl_{lec_id}",
                        use_container_width=True,
                    )
                with c_del:
                    if st.session_state.confirm_delete_id == lec_id:
                        conf_c1, conf_c2 = st.columns(2)
                        with conf_c1:
                            if st.button("⚠️ Yes", key=f"yes_del_{lec_id}", use_container_width=True):
                                delete_lecture_manually(lec_id)
                                st.rerun()
                        with conf_c2:
                            if st.button("Cancel", key=f"no_del_{lec_id}", use_container_width=True):
                                st.session_state.confirm_delete_id = None
                                st.rerun()
                    else:
                        if st.button("🗑️ Delete", key=f"ask_del_{lec_id}", use_container_width=True):
                            st.session_state.confirm_delete_id = lec_id
                            st.rerun()


# ==============================================================================
# 12. PAGE 3: ASSIGNMENTS & DEADLINES TRACKER
# ==============================================================================
elif st.session_state.nav_page == "Assignments":
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">✅ Extracted Assignments & Deadlines</div>
            <div class="hero-sub">
                All homework tasks, project milestones, and exam dates automatically detected across your classes.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not assignments_list:
        st.info("No assignments extracted yet. Process a lecture transcript to automatically capture homework and deadlines!")
    else:
        filter_mode = st.radio(
            "Filter Tasks",
            options=["All Tasks", "Pending Only", "Completed Only"],
            horizontal=True,
        )
        changed = False
        for idx, asgn in enumerate(assignments_list):
            is_done = bool(asgn.get("completed", False))
            if filter_mode == "Pending Only" and is_done:
                continue
            if filter_mode == "Completed Only" and not is_done:
                continue

            col_chk, col_info = st.columns([0.1, 0.9])
            with col_chk:
                new_done = st.checkbox(
                    "Done",
                    value=is_done,
                    key=f"asgn_chk_{asgn.get('id', idx)}",
                    label_visibility="collapsed",
                )
                if new_done != is_done:
                    asgn["completed"] = new_done
                    changed = True
            with col_info:
                title_style = "text-decoration: line-through; opacity: 0.6;" if new_done else "font-weight: 700;"
                st.markdown(
                    f"<div style='{title_style}'>{asgn.get('task', '')}</div>"
                    f"<div style='font-size:0.82rem;opacity:0.75;'>"
                    f"📘 {asgn.get('course', 'General')} ({asgn.get('lecture_title', '')})  •  "
                    f"📅 Due: <b>{asgn.get('due_date', 'Not specified')}</b>  •  "
                    f"⚡ Priority: <b>{asgn.get('priority', 'Medium')}</b>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            st.divider()

        if changed:
            save_workspace_to_disk(st.session_state.workspace)
            st.rerun()
