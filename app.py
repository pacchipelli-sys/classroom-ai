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
    """Persists current session lectures and assignments to disk."""
    try:
        payload = {
            "lectures": st.session_state.get("lectures", []),
            "assignments": st.session_state.get("assignments", []),
        }
        WORKSPACE_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def add_lecture_record(
    title: str,
    course: str,
    source: str,
    transcript: str,
    analysis: LectureAnalysisSchema,
) -> dict:
    """Creates a new lecture entry and appends its extracted assignments."""
    lecture_id = str(uuid.uuid4())[:8]
    now_str = datetime.datetime.now().strftime("%b %d, %Y • %I:%M %p")

    final_title = title.strip() if title.strip() else analysis.title
    final_course = course.strip() if course.strip() else analysis.course

    record = {
        "id": lecture_id,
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
                "lecture_id": lecture_id,
                "lecture_title": final_title,
                "course": final_course,
                "title": task.title,
                "details": task.details,
                "due_date": task.due_date or "No deadline stated",
                "priority": (task.priority or "medium").lower(),
                "completed": False,
            },
        )

    save_workspace_data()
    return record


# ==============================================================================
# 3. TRANSCRIPT PARSING, CHUNKING & JSON EXTRACTION HELPERS
# ==============================================================================
def clean_subtitle_or_transcript(raw_text: str) -> str:
    """Strips VTT/SRT timestamps and sequence numbers into clean prose."""
    lines = raw_text.splitlines()
    cleaned_lines = []
    ts_pattern = re.compile(
        r"^\s*(\d+\s*$|WEBVTT|\d{1,2}:\d{2}:\d{2}[.,]\d{3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[.,]\d{3}.*)$"
    )
    for line in lines:
        if ts_pattern.match(line.strip()):
            continue
        stripped = re.sub(r"<[^>]+>", "", line).strip()
        if stripped:
            cleaned_lines.append(stripped)
    return " ".join(cleaned_lines)


def split_transcript_chunks(text: str, max_chars: int = 6000) -> List[str]:
    """Splits long transcripts along sentence boundaries within safe token limits."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            split_idx = text.rfind(". ", start + int(max_chars * 0.5), end)
            if split_idx == -1:
                split_idx = text.rfind(" ", start + int(max_chars * 0.5), end)
            if split_idx != -1:
                end = split_idx + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        start = end
    return chunks


def extract_json_object(raw_response: str) -> dict:
    """Safely extracts, repairs, and parses JSON even if wrapped in Markdown or containing unescaped newlines."""
    cleaned = raw_response.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Attempt lightweight repair: remove trailing commas and escape raw control chars inside strings
        repaired = re.sub(r",\s*([}\]])", r"\1", cleaned)
        repaired = repaired.replace("\r\n", "\\n").replace("\n", "\\n").replace("\t", "\\t")
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            # Final regex field extraction fallback so processing never crashes
            def _grab_str(key: str, default: str = "") -> str:
                m = re.search(rf'"{key}"\s*:\s*"(.*?)"(?=\s*,\s*"[a-zA-Z_]+"\s*:|\s*\}})', cleaned, re.DOTALL)
                return m.group(1).replace('\\"', '"').replace("\\n", "\n") if m else default

            return {
                "title": _grab_str("title", "Captured Lecture"),
                "course": _grab_str("course", "General Course"),
                "summary": _grab_str("summary", cleaned[:400]),
                "key_takeaways": [],
                "notes": _grab_str("notes", cleaned),
                "topics": [],
                "assignments": [],
            }


# ==============================================================================
# 4. GROQ CLOUD & LOCAL OLLAMA AI CLIENTS (WITH AUTO-FALLBACK & RETRY)
# ==============================================================================
def get_default_groq_key() -> str:
    """Reads GROQ_API_KEY from Streamlit Secrets or environment variables."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "").strip()


@st.cache_data(ttl=300, show_spinner=False)
def fetch_active_groq_models(api_key: str) -> List[str]:
    """Fetches active chat models directly from Groq's /openai/v1/models endpoint."""
    fallback_models = [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "qwen/qwen3-32b",
        "openai/gpt-oss-120b",
    ]
    if not api_key.strip():
        return fallback_models

    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/models",
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "User-Agent": "ClassroomAI/1.0",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = []
            for item in data.get("data", []):
                mid = item.get("id", "")
                if not mid:
                    continue
                lower = mid.lower()
                if any(
                    skip in lower
                    for skip in ("whisper", "guard", "tts", "playai", "embed", "vision")
                ):
                    continue
                models.append(mid)

            preferred_order = [
                "llama-3.1-8b-instant",
                "qwen/qwen3-32b",
                "llama-3.3-70b-versatile",
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
            ]
            ordered = [m for m in preferred_order if m in models]
            for m in sorted(models):
                if m not in ordered:
                    ordered.append(m)
            return ordered if ordered else fallback_models
    except Exception:
        return fallback_models


def call_groq_chat(
    api_key: str,
    model: str,
    user_prompt: str,
    messages_override: Optional[List[dict]] = None,
    system_prompt: str = "",
    json_mode: bool = False,
) -> str:
    """Calls Groq Chat Completions with automatic rate-limit wait, JSON enforcement, and model fallback."""
    if not api_key.strip():
        raise ValueError("Groq API key is missing.")

    available_models = fetch_active_groq_models(api_key)
    candidate_models = [model] + [m for m in available_models if m != model]

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if messages_override:
        messages.extend(messages_override)
    else:
        messages.append({"role": "user", "content": user_prompt})

    last_error = "Unknown Groq error"

    for candidate in candidate_models[:4]:
        for attempt in range(2):
            body_dict = {
                "model": candidate,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": 2048,
            }
            if json_mode or "Return ONLY JSON" in user_prompt or "Return ONLY valid JSON" in user_prompt:
                body_dict["response_format"] = {"type": "json_object"}

            payload = json.dumps(body_dict).encode("utf-8")

            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                data=payload,
                headers={
                    "Authorization": f"Bearer {api_key.strip()}",
                    "Content-Type": "application/json",
                    "User-Agent": "ClassroomAI/1.0",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    return body["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                err_text = e.read().decode("utf-8", errors="ignore")
                last_error = f"Groq API error ({e.code}): {err_text}"
                if e.code == 400 and "response_format" in err_text:
                    # Retry same model without response_format if model doesn't support strict JSON mode
                    body_dict.pop("response_format", None)
                    payload = json.dumps(body_dict).encode("utf-8")
                    continue
                if e.code == 404:
                    # Model not enabled on account -> immediately try next candidate model
                    break
                if e.code == 429:
                    # Parse wait time if provided, or switch to another model with separate quota
                    wait_match = re.search(r"try again in ([0-9.]+)s", err_text)
                    wait_secs = float(wait_match.group(1)) if wait_match else 8.0
                    if wait_secs <= 12.0 and attempt == 0:
                        time.sleep(wait_secs + 0.5)
                        continue
                    break
                raise RuntimeError(last_error) from e
            except Exception as e:
                last_error = str(e)
                break

    raise RuntimeError(last_error)


def transcribe_audio_groq(api_key: str, audio_bytes: bytes, filename: str = "audio.wav") -> str:
    """Transcribes an audio file/chunk using Groq Whisper (whisper-large-v3-turbo)."""
    if not api_key.strip():
        raise ValueError("Please enter your Groq API key to transcribe audio.")

    boundary = f"----ClassroomAIBoundary{uuid.uuid4().hex}"
    parts = [
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="model"\r\n\r\n'
        f"whisper-large-v3-turbo\r\n".encode("utf-8"),
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="response_format"\r\n\r\n'
        f"json\r\n".encode("utf-8"),
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8"),
        audio_bytes,
        f"\r\n--{boundary}--\r\n".encode("utf-8"),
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
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
            return parsed.get("text", "").strip()
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Groq Whisper transcription failed ({e.code}): {err_body}") from e


def check_ollama_status(base_url: str) -> tuple[bool, List[str]]:
    """Checks if local Ollama server is reachable and lists installed models."""
    url = base_url.rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m["name"] for m in data.get("models", []) if "name" in m]
            return True, (models or ["llama3.2", "mistral"])
    except Exception:
        return False, ["llama3.2", "mistral"]


def call_local_ollama(
    base_url: str,
    model: str,
    user_prompt: str,
    messages_override: Optional[List[dict]] = None,
    system_prompt: str = "",
) -> str:
    """Calls local Ollama Chat API for 100% offline laptop processing."""
    url = base_url.rstrip("/") + "/api/chat"
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if messages_override:
        messages.extend(messages_override)
    else:
        messages.append({"role": "user", "content": user_prompt})

    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.2},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return body.get("message", {}).get("content", "")
    except Exception as e:
        raise RuntimeError(
            f"Local Ollama error ({e}). Ensure Ollama is running (`ollama serve`) or switch to Cloud AI in the sidebar."
        ) from e


# ==============================================================================
# 5. LECTURE ANALYSIS PIPELINE (ROLLING BATCHES + LIVE PROGRESS BAR)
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
    """Processes short or 20–90+ minute lectures with rolling live batches and a live progress bar."""
    if not transcript.strip():
        raise ValueError("Transcript is empty.")

    use_cloud = engine_mode == "cloud"
    if use_cloud and not groq_api_key.strip():
        raise ValueError("Please enter your Groq API key in the sidebar (or Streamlit Secrets).")

    progress_bar = None
    if progress_placeholder is not None:
        progress_bar = progress_placeholder.progress(5, text="5% — Preparing lecture transcript...")

    def _set_progress(pct: int, text: str):
        if progress_bar is not None:
            clamped = max(0, min(100, int(pct)))
            progress_bar.progress(clamped, text=f"{clamped}% — {text}")

    def _run_llm_live(
        prompt_text: str, start_pct: int, end_pct: int, step_label: str
    ) -> str:
        """Runs the LLM call in a background worker while smoothly advancing the live progress bar."""
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                call_groq_chat if use_cloud else call_local_ollama,
                groq_api_key if use_cloud else ollama_url,
                groq_model if use_cloud else ollama_model,
                prompt_text,
                None,
                "",
            )
            current_pct = float(start_pct)
            while not fut.done():
                _set_progress(int(current_pct), step_label)
                time.sleep(0.25)
                remaining = end_pct - current_pct
                if remaining > 0.5:
                    current_pct += max(0.6, remaining * 0.08)
            return fut.result()

    section_digests: List[str] = list(precomputed_digests or [])
    extracted_assignments: List[dict] = list(precomputed_assignments or [])
    remaining_transcript = (
        transcript[precomputed_chars:].strip()
        if (precomputed_digests and 0 < precomputed_chars <= len(transcript))
        else transcript.strip()
    )

    batch_limit = 6000 if use_cloud else 14000
    chunks = (
        split_transcript_chunks(remaining_transcript, max_chars=batch_limit)
        if remaining_transcript
        else []
    )

    if not section_digests and len(chunks) == 1:
        _set_progress(15, f"Analyzing lecture ({len(transcript.split()):,} words)...")
        prompt = (
            "Summarize this lecture into compact valid JSON.\n"
            f"Title hint: '{suggested_title}'. Course hint: '{suggested_course}'.\n"
            "Return ONLY JSON:\n"
            '{"title":"short title","course":"subject","summary":"100-160 word executive summary",'
            '"key_takeaways":[{"concept":"term","explanation":"1 clear sentence"}],'
            '"notes":"well-structured Markdown notes with headings, bullet points, **bold terms**, and formulas",'
            '"topics":["3-5 tags"],'
            '"assignments":[{"title":"task","details":"brief details","due_date":null,"priority":"high|medium|low"}]}\n'
            "Rules: Provide 4-6 key takeaways. Never invent assignments or deadlines not stated in the transcript.\n\n"
            f"Transcript:\n{chunks[0]}"
        )
        raw_text = _run_llm_live(
            prompt,
            start_pct=18,
            end_pct=86,
            step_label="Generating executive summary, study notes & assignments...",
        )
        _set_progress(92, "Validating structured study notes...")
    else:
        already_done = len(section_digests)
        total_batches = already_done + len(chunks)
        _set_progress(
            12,
            f"{already_done} live batches already processed — finishing remaining {len(chunks)} batch(es)...",
        )

        for offset_idx, chunk in enumerate(chunks, start=1):
            idx = already_done + offset_idx
            batch_start = 12 + int(((offset_idx - 1) / max(1, len(chunks))) * 64)
            batch_end = 12 + int((offset_idx / max(1, len(chunks))) * 64)
            map_prompt = (
                f"Extract concise notes and any stated assignments from Part {idx}/{total_batches} of this lecture.\n"
                "Return ONLY valid JSON:\n"
                '{"section_summary":"2-3 sentences","section_notes":"concise bullet points with **bold terms** & formulas",'
                '"assignments":[{"title":"task","details":"details","due_date":null,"priority":"high|medium|low"}]}\n'
                "Rules: Never invent assignments not explicitly mentioned.\n\n"
                f"Transcript Part {idx}:\n{chunk}"
            )
            part_raw = _run_llm_live(
                map_prompt,
                start_pct=batch_start,
                end_pct=batch_end,
                step_label=f"Processing Batch {idx} of {total_batches} (within Groq token limit)...",
            )
            try:
                part_json = extract_json_object(part_raw)
                sec_sum = part_json.get("section_summary", "")
                sec_notes = part_json.get("section_notes", "")
                if isinstance(part_json.get("assignments"), list):
                    extracted_assignments.extend(part_json["assignments"])
                section_digests.append(f"### Part {idx}\n{sec_sum}\n{sec_notes}")
            except Exception:
                section_digests.append(f"### Part {idx}\n{part_raw[:1800]}")

            if use_cloud and offset_idx < len(chunks):
                for step_num in range(1, 11):
                    pct_now = batch_end + int((step_num / 10) * 3)
                    _set_progress(
                        min(77, pct_now),
                        f"Batch {idx}/{total_batches} complete — pacing next batch for Groq limit...",
                    )
                    time.sleep(0.8)

        combined_digest = "\n\n".join(section_digests)
        reduce_prompt = (
            "Combine these sequential lecture section notes into one unified, well-structured JSON lecture record.\n"
            f"Title hint: '{suggested_title}'. Course hint: '{suggested_course}'.\n"
            f"Previously extracted assignments: {json.dumps(extracted_assignments)}\n"
            "Return ONLY JSON:\n"
            '{"title":"short title","course":"subject","summary":"120-170 word comprehensive executive summary",'
            '"key_takeaways":[{"concept":"term","explanation":"1 clear sentence"}],'
            '"notes":"complete organized Markdown study notes covering all parts with headings, bullets, **bold terms**, and formulas",'
            '"topics":["4-6 tags"],'
            '"assignments":[{"title":"task","details":"brief details","due_date":null,"priority":"high|medium|low"}]}\n'
            "Rules: Deduplicate assignments. Never invent deadlines.\n\n"
            f"Section Notes:\n{combined_digest[:7500]}"
        )
        raw_text = _run_llm_live(
            reduce_prompt,
            start_pct=78,
            end_pct=95,
            step_label="Merging all batches into final study notes & assignments...",
        )

    if not raw_text:
        raise RuntimeError("AI model returned an empty response.")

    parsed_dict = extract_json_object(raw_text)
    if suggested_title.strip() and not parsed_dict.get("title"):
        parsed_dict["title"] = suggested_title.strip()
    if suggested_course.strip() and not parsed_dict.get("course"):
        parsed_dict["course"] = suggested_course.strip()

    result = LectureAnalysisSchema.model_validate(parsed_dict)
    _set_progress(100, "Lecture processing complete! Opening study notes...")
    time.sleep(0.3)
    return result


# ==============================================================================
# 6. LIVE AUDIO CAPTURE (WINDOWS WASAPI LOOPBACK + CLOUD BROWSER AUDIO ENGINE)
# ==============================================================================
def list_audio_devices(include_loopback: bool = True) -> List[str]:
    """Lists Windows audio output loopback devices and microphones."""
    if not HAS_PYAUDIO_LOOPBACK or pyaudio is None:
        return ["Default System Audio / Microphone"]
    devices: List[str] = []
    p = pyaudio.PyAudio()
    try:
        for idx in range(p.get_device_count()):
            dev = p.get_device_info_by_index(idx)
            name = dev.get("name", f"Device {idx}")
            is_lb = dev.get("isLoopbackDevice", False)
            max_in = dev.get("maxInputChannels", 0)
            if include_loopback and is_lb:
                devices.append(f"[{idx}] 🔊 {name} (System / Bluetooth / Wired)")
            elif not include_loopback and max_in > 0 and not is_lb:
                devices.append(f"[{idx}] 🎙️ {name}")
    finally:
        p.terminate()
    return devices or ["Default Audio Device"]


class LiveAudioCaptureManager:
    """Manages Windows WASAPI loopback / mic capture and streams 5-second chunks to Groq Whisper."""

    def __init__(self):
        self.is_recording = False
        self.is_paused = False
        self.transcript_chunks: List[str] = []
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.last_error: str = ""

    def start(self, device_label: str, groq_api_key: str):
        if self.is_recording:
            self.is_paused = False
            return
        self.is_recording = True
        self.is_paused = False
        self.last_error = ""
        self._stop_event.clear()

        if not HAS_PYAUDIO_LOOPBACK or pyaudio is None:
            return

        dev_idx = None
        m = re.match(r"^\[(\d+)\]", device_label.strip())
        if m:
            dev_idx = int(m.group(1))

        def _worker():
            p = pyaudio.PyAudio()
            try:
                if dev_idx is not None:
                    dev_info = p.get_device_info_by_index(dev_idx)
                else:
                    wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
                    default_out = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
                    dev_info = default_out
                    for lb in p.get_loopback_device_info_generator():
                        if default_out["name"] in lb["name"]:
                            dev_info = lb
                            break

                rate = int(dev_info.get("defaultSampleRate", 44100))
                channels = max(1, int(dev_info.get("maxInputChannels", 2)))
                stream = p.open(
                    format=pyaudio.paInt16,
                    channels=channels,
                    rate=rate,
                    input=True,
                    input_device_index=dev_info["index"],
                    frames_per_buffer=2048,
                )
                frames = []
                chunk_target_frames = int((rate / 2048) * 5.0)
                while not self._stop_event.is_set():
                    if self.is_paused:
                        time.sleep(0.1)
                        continue
                    data = stream.read(2048, exception_on_overflow=False)
                    frames.append(data)
                    if len(frames) >= chunk_target_frames:
                        pcm = b"".join(frames)
                        frames = []
                        arr = np.frombuffer(pcm, dtype=np.int16)
                        if np.abs(arr).mean() > 90:
                            buf = io.BytesIO()
                            with wave.open(buf, "wb") as wf:
                                wf.setnchannels(channels)
                                wf.setsampwidth(2)
                                wf.setframerate(rate)
                                wf.writeframes(pcm)
                            try:
                                text = transcribe_audio_groq(
                                    groq_api_key, buf.getvalue(), "live_chunk.wav"
                                )
                                if text:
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

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def pause(self):
        if self.is_recording:
            self.is_paused = True

    def stop(self):
        self._stop_event.set()
        self.is_recording = False
        self.is_paused = False

    def get_transcript(self) -> str:
        return " ".join(self.transcript_chunks).strip()


def render_invisible_browser_audio_engine(
    rec_state: str, capture_source: str, groq_api_key: str
):
    """
    Runs a persistent, zero-height browser Web Audio engine in `window.parent` so:
    1. Native Streamlit buttons (Record, Pause, Stop, Process Lecture) NEVER disappear.
    2. Browser tab audio (Zoom/Meet/Teams on Bluetooth/wired headphones) or Microphone
       is captured in 5-second 16kHz WAV slices and transcribed live via Groq Whisper.
    3. Transcribed text is synced directly into Streamlit's Live Class Transcript textarea.
    """
    safe_key = json.dumps(groq_api_key.strip())
    safe_state = json.dumps(rec_state)
    safe_source = json.dumps(capture_source)

    components.html(
        f"""
        <script>
        (function() {{
            const pw = window.parent;
            if (!pw) return;

            const desiredState = {safe_state};
            const desiredSource = {safe_source};
            const apiKey = {safe_key};

            function encodeWav16k(floatSamples, inputRate) {{
                const targetRate = 16000;
                const ratio = inputRate / targetRate;
                const outLen = Math.floor(floatSamples.length / ratio);
                const buffer = new ArrayBuffer(44 + outLen * 2);
                const view = new DataView(buffer);
                const writeStr = (off, s) => {{
                    for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
                }};
                writeStr(0, 'RIFF');
                view.setUint32(4, 36 + outLen * 2, true);
                writeStr(8, 'WAVE');
                writeStr(12, 'fmt ');
                view.setUint32(16, 16, true);
                view.setUint16(20, 1, true);
                view.setUint16(22, 1, true);
                view.setUint32(24, targetRate, true);
                view.setUint32(28, targetRate * 2, true);
                view.setUint16(32, 2, true);
                view.setUint16(34, 16, true);
                writeStr(36, 'data');
                view.setUint32(40, outLen * 2, true);

                let offset = 44;
                for (let i = 0; i < outLen; i++) {{
                    const idx = Math.min(floatSamples.length - 1, Math.floor(i * ratio));
                    const s = Math.max(-1, Math.min(1, floatSamples[idx]));
                    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
                    offset += 2;
                }}
                return new Blob([buffer], {{ type: 'audio/wav' }});
            }}

            function syncTranscriptToParent(newText) {{
                if (!newText) return;
                const prev = pw.sessionStorage.getItem('classroom_ai_live_txt') || '';
                const combined = (prev ? prev + ' ' + newText : newText).trim();
                pw.sessionStorage.setItem('classroom_ai_live_txt', combined);

                const tas = pw.document.querySelectorAll('textarea');
                for (const ta of tas) {{
                    const lbl = (ta.getAttribute('aria-label') || '').toLowerCase();
                    if (lbl.includes('live class transcript')) {{
                        const nativeSetter = Object.getOwnPropertyDescriptor(
                            pw.HTMLTextAreaElement.prototype, 'value'
                        ).set;
                        nativeSetter.call(ta, combined);
                        if (ta._valueTracker) {{
                            ta._valueTracker.setValue('');
                        }}
                        ta.dispatchEvent(new Event('input', {{ bubbles: true }}));
                        ta.dispatchEvent(new Event('change', {{ bubbles: true }}));
                        break;
                    }}
                }}
            }}

            if (!pw.__classroomAudioEngine) {{
                pw.__classroomAudioEngine = {{
                    state: 'stopped',
                    stream: null,
                    ctx: null,
                    proc: null,
                    samples: [],
                    sampleRate: 48000,
                    timer: null
                }};
            }}
            const eng = pw.__classroomAudioEngine;

            async function flushChunk() {{
                if (eng.state !== 'recording' || eng.samples.length === 0 || !apiKey) return;
                const chunks = eng.samples.splice(0, eng.samples.length);
                let totalLen = 0;
                for (const c of chunks) totalLen += c.length;
                if (totalLen < eng.sampleRate * 0.8) return;

                const merged = new Float32Array(totalLen);
                let pos = 0;
                let energy = 0;
                for (const c of chunks) {{
                    merged.set(c, pos);
                    for (let i = 0; i < c.length; i += 16) energy += Math.abs(c[i]);
                    pos += c.length;
                }}
                if ((energy / (totalLen / 16)) < 0.002) return;

                const wavBlob = encodeWav16k(merged, eng.sampleRate);
                const fd = new FormData();
                fd.append('file', wavBlob, 'live_browser.wav');
                fd.append('model', 'whisper-large-v3-turbo');
                fd.append('response_format', 'json');

                try {{
                    const res = await fetch('https://api.groq.com/openai/v1/audio/transcriptions', {{
                        method: 'POST',
                        headers: {{ 'Authorization': 'Bearer ' + apiKey }},
                        body: fd
                    }});
                    if (res.ok) {{
                        const json = await res.json();
                        if (json.text && json.text.trim()) {{
                            syncTranscriptToParent(json.text.trim());
                        }}
                    }}
                }} catch (e) {{}}
            }}

            async function startCapture() {{
                if (eng.state === 'recording') return;
                if (eng.state === 'paused' && eng.stream) {{
                    eng.state = 'recording';
                    return;
                }}
                try {{
                    let stream;
                    if (desiredSource === 'tab') {{
                        stream = await pw.navigator.mediaDevices.getDisplayMedia({{
                            video: true,
                            audio: true
                        }});
                        const audioTracks = stream.getAudioTracks();
                        if (!audioTracks || audioTracks.length === 0) {{
                            stream.getTracks().forEach(t => t.stop());
                            return;
                        }}
                    }} else {{
                        stream = await pw.navigator.mediaDevices.getUserMedia({{ audio: true }});
                    }}

                    const AudioCtx = pw.AudioContext || pw.webkitAudioContext;
                    const ctx = new AudioCtx();
                    const src = ctx.createMediaStreamSource(stream);
                    const proc = ctx.createScriptProcessor(4096, 1, 1);
                    eng.sampleRate = ctx.sampleRate || 48000;
                    eng.samples = [];

                    proc.onaudioprocess = (ev) => {{
                        if (eng.state !== 'recording') return;
                        const ch = ev.inputBuffer.getChannelData(0);
                        eng.samples.push(new Float32Array(ch));
                    }};

                    src.connect(proc);
                    proc.connect(ctx.destination);

                    eng.stream = stream;
                    eng.ctx = ctx;
                    eng.proc = proc;
                    eng.state = 'recording';
                    if (eng.timer) clearInterval(eng.timer);
                    eng.timer = setInterval(flushChunk, 5000);
                }} catch (err) {{
                    eng.state = 'stopped';
                }}
            }}

            async function stopCapture() {{
                if (eng.state === 'recording') {{
                    await flushChunk();
                }}
                eng.state = 'stopped';
                if (eng.timer) {{
                    clearInterval(eng.timer);
                    eng.timer = null;
                }}
                try {{ if (eng.proc) eng.proc.disconnect(); }} catch (e) {{}}
                try {{ if (eng.ctx) eng.ctx.close(); }} catch (e) {{}}
                try {{
                    if (eng.stream) eng.stream.getTracks().forEach(t => t.stop());
                }} catch (e) {{}}
                eng.stream = null;
                eng.ctx = null;
                eng.proc = null;
            }}

            if (desiredState === 'recording') {{
                startCapture();
            }} else if (desiredState === 'paused') {{
                if (eng.state === 'recording') eng.state = 'paused';
            }} else {{
                if (eng.state !== 'stopped') stopCapture();
            }}
        }})();
        </script>
        """,
        height=0,
    )


# ==============================================================================
# 7. INITIALIZE SESSION STATE
# ==============================================================================
if "initialized" not in st.session_state:
    stored = load_workspace_data()
    st.session_state.lectures = stored["lectures"]
    st.session_state.assignments = stored["assignments"]
    st.session_state.selected_lecture_id = None
    st.session_state.live_transcript_draft = ""
    st.session_state.live_recorder = LiveAudioCaptureManager()
    st.session_state.cloud_rec_state = "stopped"
    st.session_state.live_batch_digests = []
    st.session_state.live_batch_assignments = []
    st.session_state.live_batch_processed_chars = 0
    st.session_state.live_batch_last_ts = 0.0
    st.session_state.initialized = True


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
                        st.session_state.selected_lecture_id = lec["id"]
                        st.rerun()
                    if st.button("🗑️ Delete", key=f"del_{lec['id']}", use_container_width=True):
                        st.session_state.lectures = [
                            x for x in st.session_state.lectures if x["id"] != lec["id"]
                        ]
                        st.session_state.assignments = [
                            a for a in st.session_state.assignments if a.get("lecture_id") != lec["id"]
                        ]
                        save_workspace_data()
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
