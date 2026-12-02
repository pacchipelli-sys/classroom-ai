import concurrent.futures
import ctypes
import io
import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from typing import List, Optional

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from pydantic import BaseModel, Field

# ==============================================================================
# PAGE CONFIGURATION & STYLING
# ==============================================================================

st.set_page_config(
    page_title="Classroom AI — Lecture & Study Workspace",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1100px; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 18px;
        font-weight: 500;
    }
    .takeaway-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
        background-color: rgba(21, 128, 61, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# PYDANTIC SCHEMAS FOR STRUCTURED AI OUTPUT
# ==============================================================================


class KeyTakeawaySchema(BaseModel):
    concept: str = Field(default="")
    explanation: str = Field(default="")


class AssignmentSchema(BaseModel):
    title: str = Field(default="")
    details: str = Field(default="")
    due_date: Optional[str] = Field(default=None)
    priority: str = Field(default="medium")


class LectureAnalysisSchema(BaseModel):
    title: str = Field(default="Untitled Lecture")
    course: str = Field(default="General Studies")
    summary: str = Field(default="")
    key_takeaways: List[KeyTakeawaySchema] = Field(default_factory=list)
    notes: str = Field(default="")
    topics: List[str] = Field(default_factory=list)
    assignments: List[AssignmentSchema] = Field(default_factory=list)


# ==============================================================================
# STORAGE & TEXT PROCESSING HELPERS
# ==============================================================================

DATA_FILE = "classroom_ai_data.json"


def load_workspace_data() -> dict:
    """Loads saved lectures and assignments from local JSON storage."""
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return {
                        "lectures": data.get("lectures", []),
                        "assignments": data.get("assignments", []),
                    }
        except Exception:
            pass
    return {"lectures": [], "assignments": []}


def save_workspace_data(lectures: list, assignments: list) -> None:
    """Persists lectures and assignments to local JSON storage."""
    try:
        with open(DATA_FILE, "w", encoding="utf-8") as f:
            json.dump(
                {"lectures": lectures, "assignments": assignments},
                f,
                indent=2,
                ensure_ascii=False,
            )
    except Exception:
        pass


def clean_subtitle_or_transcript(raw_text: str) -> str:
    """Strips SRT/VTT timestamps, sequence numbers, and metadata headers."""
    lines = raw_text.replace("\r\n", "\n").split("\n")
    cleaned = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.upper().startswith(("WEBVTT", "NOTE", "STYLE")):
            continue
        if re.fullmatch(r"\d+", s):
            continue
        if re.search(r"\d{1,2}:\d{2}:\d{2}[.,]\d{3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[.,]\d{3}", s):
            continue
        s = re.sub(r"<[^>]+>", "", s)
        s = re.sub(r"^\[\d{1,2}:\d{2}(?::\d{2})?\]\s*", "", s).strip()
        if s:
            cleaned.append(s)
    return re.sub(r"\s+", " ", " ".join(cleaned)).strip()


def split_transcript_chunks(transcript: str, max_chars: int = 14000) -> List[str]:
    """Splits long 20–90+ minute transcripts cleanly along sentence boundaries."""
    text = transcript.strip()
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: List[str] = []
    current_chunk: List[str] = []
    current_len = 0

    for sent in sentences:
        if len(sent) > max_chars:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_len = 0
            for i in range(0, len(sent), max_chars):
                chunks.append(sent[i : i + max_chars])
            continue

        if current_len + len(sent) + 1 > max_chars and current_chunk:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sent]
            current_len = len(sent)
        else:
            current_chunk.append(sent)
            current_len += len(sent) + 1

    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def extract_json_object(raw_text: str) -> dict:
    """Extracts and parses a JSON object even if wrapped in markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def normalize_priority(val: str) -> str:
    v = str(val or "").strip().lower()
    return v if v in ("high", "medium", "low") else "medium"


def resample_to_16k_mono(audio_data: np.ndarray, src_rate: int) -> np.ndarray:
    """Converts stereo/multichannel float32 audio to 16kHz mono float32."""
    if audio_data.ndim > 1:
        mono = np.mean(audio_data, axis=1).astype(np.float32)
    else:
        mono = audio_data.astype(np.float32)
    if src_rate == 16000 or len(mono) == 0:
        return mono
    duration_sec = len(mono) / float(src_rate)
    target_len = int(round(duration_sec * 16000))
    if target_len <= 0:
        return mono
    x_old = np.linspace(0.0, 1.0, num=len(mono), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, mono).astype(np.float32)


# ==============================================================================
# SPEECH-TO-TEXT & AI ENGINE (GROQ CLOUD + LOCAL OLLAMA)
# ==============================================================================

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_AUDIO_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"


def get_available_groq_models(api_key: str) -> List[str]:
    """Fetches active chat models available on the user's Groq API key."""
    fallback = [
        "llama-3.1-8b-instant",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3-32b",
    ]
    if not api_key.strip():
        return fallback
    try:
        req = urllib.request.Request(
            GROQ_MODELS_URL,
            headers={
                "Authorization": f"Bearer {api_key.strip()}",
                "User-Agent": "ClassroomAI/1.0",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [
                m["id"]
                for m in data.get("data", [])
                if "id" in m
                and not any(
                    skip in m["id"].lower()
                    for skip in ("whisper", "guard", "tts", "playai", "embed")
                )
            ]
            if models:
                # Prioritize fast, reliable general-purpose models at top
                preferred = [
                    "openai/gpt-oss-120b",
                    "llama-3.1-8b-instant",
                    "qwen/qwen3-32b",
                    "openai/gpt-oss-20b",
                    "llama-3.3-70b-versatile",
                ]
                ordered = [m for m in preferred if m in models] + [
                    m for m in sorted(models) if m not in preferred
                ]
                return ordered
    except Exception:
        pass
    return fallback


def get_default_groq_key() -> str:
    """Reads GROQ_API_KEY from Streamlit Secrets or environment variables if configured."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "").strip()


def transcribe_audio_groq(audio_bytes: bytes, filename: str, api_key: str) -> str:
    """Transcribes audio in seconds using Groq Whisper Large v3 Turbo."""
    boundary = f"----WebKitFormBoundary{uuid.uuid4().hex}"
    body = io.BytesIO()

    def _add_field(name: str, value: str):
        body.write(f"--{boundary}\r\n".encode("utf-8"))
        body.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        body.write(f"{value}\r\n".encode("utf-8"))

    _add_field("model", "whisper-large-v3-turbo")
    _add_field("response_format", "json")

    body.write(f"--{boundary}\r\n".encode("utf-8"))
    body.write(
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode("utf-8")
    )
    body.write(b"Content-Type: application/octet-stream\r\n\r\n")
    body.write(audio_bytes)
    body.write(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    req = urllib.request.Request(
        GROQ_AUDIO_URL,
        data=body.getvalue(),
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "ClassroomAI/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return str(data.get("text", "")).strip()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Groq Whisper API error ({e.code}): {detail}") from e


def call_groq_chat(
    api_key: str,
    model_name: str,
    prompt: str,
    progress_placeholder=None,
    label: str = "",
) -> str:
    """Calls Groq Cloud Chat Completions API with JSON output mode."""
    if progress_placeholder is not None:
        prefix = f"**{label}** — " if label else ""
        progress_placeholder.info(f"⚡ {prefix}Analyzing with Groq Cloud (`{model_name}`)...")

    payload = json.dumps(
        {
            "model": model_name,
            "messages": [
                {
                    "role": "system",
                    "content": "You are Classroom AI, an academic study assistant. Always output strictly valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.15,
            "max_tokens": 3000,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        GROQ_CHAT_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json",
            "User-Agent": "ClassroomAI/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Groq API error ({e.code}): {detail}") from e


@st.cache_resource(show_spinner=False)
def get_cached_whisper_model(model_size: str = "base.en"):
    """Loads faster-whisper once into memory with int8 quantization for fast offline STT."""
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device="cpu", compute_type="int8")


def transcribe_audio_locally(
    audio_bytes: bytes, file_suffix: str = ".wav", model_size: str = "base.en"
) -> str:
    """Fast offline speech-to-text using cached faster-whisper with Voice Activity Detection."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        model = get_cached_whisper_model(model_size)
        segments, _ = model.transcribe(
            tmp_path,
            beam_size=1,
            best_of=1,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 600},
            condition_on_previous_text=False,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def get_installed_ollama_models(base_url: str = "http://localhost:11434") -> List[str]:
    """Queries local Ollama /api/tags to list installed models."""
    try:
        endpoint = f"{base_url.rstrip('/')}/api/tags"
        req = urllib.request.Request(endpoint, method="GET")
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return [m["name"] for m in data.get("models", []) if "name" in m]
    except Exception:
        return []


def call_local_ollama(
    base_url: str,
    model_name: str,
    prompt: str,
    progress_placeholder=None,
    label: str = "",
) -> str:
    """Calls local Ollama API with think=False and keep_alive=15m for fast offline generation."""
    if progress_placeholder is not None:
        prefix = f"**{label}** — " if label else ""
        progress_placeholder.info(
            f"⚡ {prefix}Running offline model `{model_name}` locally..."
        )

    endpoint = f"{base_url.rstrip('/')}/api/generate"
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "think": False,
            "keep_alive": "15m",
            "options": {
                "temperature": 0.1,
                "num_ctx": 8192,
                "num_predict": 1400,
            },
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", "")
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Cannot connect to local Ollama at {base_url}. Make sure Ollama is running (`ollama serve`). Details: {e}"
        ) from e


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
) -> LectureAnalysisSchema:
    """Processes short or 20–90+ minute lectures with a smooth, live-updating progress bar."""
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
                # Smoothly ease toward end_pct without stalling at 0%
                remaining = end_pct - current_pct
                if remaining > 0.5:
                    current_pct += max(0.6, remaining * 0.08)
            return fut.result()

    chunks = split_transcript_chunks(transcript, max_chars=24000 if use_cloud else 14000)

    if len(chunks) == 1:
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
        _set_progress(
            10,
            f"Splitting lecture into {len(chunks)} parts ({len(transcript.split()):,} words)...",
        )

        def _process_part(idx_and_chunk: tuple) -> tuple:
            idx, chunk = idx_and_chunk
            map_prompt = (
                f"Extract concise notes and any stated assignments from Part {idx}/{len(chunks)} of this lecture.\n"
                "Return ONLY valid JSON:\n"
                '{"section_summary":"2-3 sentences","section_notes":"concise bullet points with **bold terms** & formulas",'
                '"assignments":[{"title":"task","details":"details","due_date":null,"priority":"high|medium|low"}]}\n'
                "Rules: Never invent assignments not explicitly mentioned.\n\n"
                f"Transcript Part {idx}:\n{chunk}"
            )
            if use_cloud:
                part_raw = call_groq_chat(groq_api_key, groq_model, map_prompt, None, "")
            else:
                part_raw = call_local_ollama(ollama_url, ollama_model, map_prompt, None, "")
            try:
                part_json = extract_json_object(part_raw)
                sec_sum = part_json.get("section_summary", "")
                sec_notes = part_json.get("section_notes", "")
                part_assignments = (
                    part_json["assignments"]
                    if isinstance(part_json.get("assignments"), list)
                    else []
                )
                return idx, f"### Part {idx}\n{sec_sum}\n{sec_notes}", part_assignments
            except Exception:
                return idx, f"### Part {idx}\n{part_raw[:2500]}", []

        section_results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            futures = {
                executor.submit(_process_part, (idx, chunk)): idx
                for idx, chunk in enumerate(chunks, start=1)
            }
            done_count = 0
            while done_count < len(chunks):
                newly_done = [f for f in list(futures.keys()) if f.done()]
                for f in newly_done:
                    futures.pop(f)
                    done_count += 1
                    section_results.append(f.result())
                pct = 12 + int((done_count / len(chunks)) * 62)
                _set_progress(
                    pct,
                    f"Extracting notes from part {min(done_count + 1, len(chunks))} of {len(chunks)}...",
                )
                if done_count < len(chunks):
                    time.sleep(0.25)

        section_results.sort(key=lambda x: x[0])
        section_digests = [r[1] for r in section_results]
        extracted_assignments = [a for r in section_results for a in r[2]]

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
            f"Section Notes:\n{combined_digest[:24000]}"
        )
        raw_text = _run_llm_live(
            reduce_prompt,
            start_pct=76,
            end_pct=94,
            step_label="Merging all lecture sections into unified study notes...",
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


def list_audio_devices(include_loopback: bool = True) -> List[str]:
    """Lists Windows WASAPI loopback or microphone devices if PyAudioWPatch is installed."""
    devices: List[str] = []
    if os.name != "nt":
        return devices
    try:
        import pyaudiowpatch as pyaudio

        p = pyaudio.PyAudio()
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            if include_loopback:
                default_speakers = p.get_device_info_by_index(
                    wasapi_info["defaultOutputDevice"]
                )
                devices.append(f"⭐ Default Output ({default_speakers['name']})")
            for idx in range(p.get_device_count()):
                dev = p.get_device_info_by_index(idx)
                if dev.get("hostApi") != wasapi_info["index"]:
                    continue
                if include_loopback and dev.get("isLoopbackDevice", False):
                    devices.append(dev["name"])
                elif (
                    not include_loopback
                    and not dev.get("isLoopbackDevice", False)
                    and dev.get("maxInputChannels", 0) > 0
                ):
                    devices.append(dev["name"])
        finally:
            p.terminate()
    except Exception:
        pass
    return devices


class LiveAudioCaptureManager:
    """Captures Windows system loopback or microphone audio in a background thread."""

    def __init__(self):
        self.is_recording = False
        self.is_paused = False
        self.status = "Ready"
        self.error_msg: Optional[str] = None
        self.start_time: Optional[float] = None
        self.paused_accumulated: float = 0.0
        self.pause_started: Optional[float] = None
        self.transcript_chunks: List[str] = []
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    def get_elapsed_seconds(self) -> int:
        if not self.start_time:
            return 0
        now = self.pause_started if (self.is_paused and self.pause_started) else time.time()
        return max(0, int(now - self.start_time - self.paused_accumulated))

    def get_transcript(self) -> str:
        with self._lock:
            return " ".join(self.transcript_chunks).strip()

    def toggle_pause(self):
        if not self.is_recording:
            return
        if not self.is_paused:
            self.is_paused = True
            self.pause_started = time.time()
            self.status = "Paused"
        else:
            if self.pause_started:
                self.paused_accumulated += time.time() - self.pause_started
            self.pause_started = None
            self.is_paused = False
            self.status = "Recording"

    def start(
        self,
        mode: str = "system",
        device_name: Optional[str] = None,
        whisper_size: str = "base.en",
    ):
        if self.is_recording:
            return
        self.error_msg = None
        self.is_recording = True
        self.is_paused = False
        self.status = "Recording"
        self.start_time = time.time()
        self.paused_accumulated = 0.0
        self.pause_started = None
        self._stop_event.clear()

        self._thread = threading.Thread(
            target=self._capture_loop,
            args=(mode, device_name, whisper_size),
            daemon=True,
        )
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        self.is_recording = False
        self.is_paused = False
        self.status = "Completed"
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _capture_loop(
        self, mode: str, device_name: Optional[str], whisper_size: str
    ):
        try:
            ctypes.windll.ole32.CoInitialize(None)
        except Exception:
            pass

        try:
            import pyaudiowpatch as pyaudio
        except ImportError:
            self.error_msg = (
                "Install `pyaudiowpatch` on Windows (`pip install pyaudiowpatch`) for live system audio capture."
            )
            self.status = "Error"
            self.is_recording = False
            return

        p = pyaudio.PyAudio()
        stream = None
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            target_dev = None

            if mode == "system":
                default_speakers = p.get_device_info_by_index(
                    wasapi_info["defaultOutputDevice"]
                )
                for idx in range(p.get_device_count()):
                    dev = p.get_device_info_by_index(idx)
                    if dev.get("isLoopbackDevice", False):
                        if (
                            device_name
                            and not device_name.startswith("⭐")
                            and device_name in dev["name"]
                        ):
                            target_dev = dev
                            break
                        if default_speakers["name"] in dev["name"]:
                            target_dev = dev
                if target_dev is None:
                    for idx in range(p.get_device_count()):
                        dev = p.get_device_info_by_index(idx)
                        if dev.get("isLoopbackDevice", False):
                            target_dev = dev
                            break
            else:
                default_mic_idx = wasapi_info["defaultInputDevice"]
                target_dev = p.get_device_info_by_index(default_mic_idx)
                if device_name:
                    for idx in range(p.get_device_count()):
                        dev = p.get_device_info_by_index(idx)
                        if (
                            not dev.get("isLoopbackDevice", False)
                            and dev.get("maxInputChannels", 0) > 0
                            and device_name in dev["name"]
                        ):
                            target_dev = dev
                            break

            if target_dev is None:
                raise RuntimeError("No active Windows audio device found.")

            src_rate = int(target_dev["defaultSampleRate"])
            channels = max(1, int(target_dev["maxInputChannels"]))
            chunk_frames = 1024

            stream = p.open(
                format=pyaudio.paFloat32,
                channels=channels,
                rate=src_rate,
                input=True,
                input_device_index=target_dev["index"],
                frames_per_buffer=chunk_frames,
            )

            model = get_cached_whisper_model(whisper_size)
            window_frames: List[np.ndarray] = []
            frames_needed = int(src_rate * 6)
            collected_samples = 0

            while not self._stop_event.is_set():
                if self.is_paused:
                    time.sleep(0.15)
                    continue

                raw = stream.read(chunk_frames, exception_on_overflow=False)
                arr = np.frombuffer(raw, dtype=np.float32)
                if channels > 1:
                    arr = arr.reshape(-1, channels)
                window_frames.append(arr)
                collected_samples += len(arr)

                if collected_samples >= frames_needed:
                    block = np.concatenate(window_frames, axis=0)
                    window_frames = []
                    collected_samples = 0

                    mono_16k = resample_to_16k_mono(block, src_rate)
                    if np.max(np.abs(mono_16k)) < 0.003:
                        continue

                    segments, _ = model.transcribe(
                        mono_16k,
                        beam_size=1,
                        best_of=1,
                        vad_filter=True,
                        condition_on_previous_text=False,
                    )
                    text_piece = " ".join(
                        seg.text.strip() for seg in segments if seg.text.strip()
                    ).strip()
                    if text_piece:
                        with self._lock:
                            self.transcript_chunks.append(text_piece)

        except Exception as exc:
            self.error_msg = f"Audio capture stopped: {exc}"
            self.status = "Error"
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            try:
                p.terminate()
            except Exception:
                pass
            self.is_recording = False


# ==============================================================================
# SESSION STATE INITIALIZATION
# ==============================================================================

if "initialized" not in st.session_state:
    stored = load_workspace_data()
    st.session_state.lectures = stored["lectures"]
    st.session_state.assignments = stored["assignments"]
    st.session_state.selected_lecture_id = None
    st.session_state.live_transcript_draft = ""
    st.session_state.live_recorder = LiveAudioCaptureManager()
    st.session_state.initialized = True

# Pick up transcript synced from browser recorder query param if present
if "captured_txt" in st.query_params:
    incoming_txt = str(st.query_params["captured_txt"]).strip()
    if incoming_txt:
        st.session_state.live_transcript_draft = incoming_txt
    try:
        del st.query_params["captured_txt"]
    except Exception:
        pass

def add_lecture_record(
    title: str,
    course: str,
    source: str,
    transcript: str,
    analysis: Optional[LectureAnalysisSchema] = None,
) -> dict:
    """Creates and saves a new lecture record and any extracted assignments."""
    lec_id = f"lec-{int(time.time() * 1000)}"
    created_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    word_count = len(transcript.split())

    if analysis is not None:
        new_asgs = []
        for idx, item in enumerate(analysis.assignments):
            if not item.title.strip():
                continue
            new_asgs.append(
                {
                    "id": f"asg-{int(time.time() * 1000)}-{idx}",
                    "title": item.title.strip(),
                    "details": item.details.strip() or item.title.strip(),
                    "course": analysis.course or course.strip() or "General Studies",
                    "lecture_id": lec_id,
                    "lecture_title": analysis.title or title.strip() or "Untitled Lecture",
                    "due_date": item.due_date,
                    "priority": normalize_priority(item.priority),
                    "done": False,
                }
            )
        st.session_state.assignments = new_asgs + st.session_state.assignments

        record = {
            "id": lec_id,
            "title": analysis.title or title.strip() or "Untitled Lecture",
            "course": analysis.course or course.strip() or "General Studies",
            "source": source,
            "transcript": transcript,
            "summary": analysis.summary,
            "key_takeaways": [k.model_dump() for k in analysis.key_takeaways],
            "notes": analysis.notes,
            "topics": analysis.topics,
            "word_count": word_count,
            "assignment_count": len(new_asgs),
            "created_at": created_str,
            "is_processed": True,
        }
    else:
        record = {
            "id": lec_id,
            "title": title.strip() or "Saved Class Transcript",
            "course": course.strip() or "General Studies",
            "source": source,
            "transcript": transcript,
            "summary": "",
            "key_takeaways": [],
            "notes": "",
            "topics": [],
            "word_count": word_count,
            "assignment_count": 0,
            "created_at": created_str,
            "is_processed": False,
        }

    st.session_state.lectures.insert(0, record)
    save_workspace_data(st.session_state.lectures, st.session_state.assignments)
    return record


# ==============================================================================
# SIDEBAR: CLOUD (GROQ) & LOCAL (OLLAMA) ENGINE CONFIGURATION
# ==============================================================================

with st.sidebar:
    st.title("🎓 Classroom AI")
    st.caption("Cloud & Offline Lecture Workspace")

    st.divider()
    st.subheader("⚡ AI Engine")

    default_groq = get_default_groq_key()
    installed_models = get_installed_ollama_models("http://localhost:11434")

    default_engine_idx = 0 if (default_groq or not installed_models) else 1
    engine_choice = st.radio(
        "Processing Mode",
        options=["☁️ Cloud AI (Groq — 24/7 Phone & Tab)", "🖥️ Local Ollama (Laptop Offline)"],
        index=default_engine_idx,
    )
    engine_mode = "cloud" if engine_choice.startswith("☁️") else "local"

    groq_api_key = default_groq
    groq_model = "llama-3.3-70b-versatile"
    ollama_url = "http://localhost:11434"
    local_model = "qwen3.5:4b"
    whisper_size = "base.en"

    if engine_mode == "cloud":
        groq_api_key = st.text_input(
            "Groq API Key",
            value=default_groq,
            type="password",
            placeholder="gsk_...",
            help="Loaded automatically from Streamlit Secrets if configured.",
        )
        available_groq_models = get_available_groq_models(groq_api_key)
        groq_model = st.selectbox(
            "Groq Cloud Model",
            options=available_groq_models,
            index=0,
        )
        if groq_api_key.strip():
            st.success(f"🟢 Groq Cloud Ready ({len(available_groq_models)} models active)")
        else:
            st.warning("🟡 Paste your `gsk_...` key above")
    else:
        ollama_url = st.text_input(
            "Ollama Server URL",
            value="http://localhost:11434",
        )
        if installed_models:
            default_idx = 0
            for preferred in ("qwen3.5:4b", "qwen2.5:3b", "llama3.2:3b", "qwen2.5:7b"):
                for i, m in enumerate(installed_models):
                    if preferred in m:
                        default_idx = i
                        break
                if default_idx != 0:
                    break
            local_model = st.selectbox(
                "Local Ollama Model",
                options=installed_models,
                index=default_idx,
            )
            st.success(f"🟢 Ollama Connected ({len(installed_models)} models)")
        else:
            local_model = st.text_input("Local Ollama Model Name", value="qwen3.5:4b")
            st.warning("🟡 Local Ollama not detected (use Cloud AI mode when away).")

        whisper_size = st.selectbox(
            "Local Whisper Speech Model",
            options=["tiny.en", "base.en", "small.en"],
            index=1,
        )

    st.divider()
    open_tasks_count = sum(1 for a in st.session_state.assignments if not a.get("done"))
    nav_choice = st.radio(
        "Navigation",
        options=[
            "🏠 Capture & Upload",
            f"📚 Library ({len(st.session_state.lectures)})",
            f"✅ Assignments ({open_tasks_count})",
        ],
        label_visibility="collapsed",
    )


# ==============================================================================
# VIEW 1: LECTURE DETAILS VIEW
# ==============================================================================

selected_lecture = next(
    (
        l
        for l in st.session_state.lectures
        if l["id"] == st.session_state.selected_lecture_id
    ),
    None,
)

if selected_lecture is not None:
    if st.button("← Back to Library"):
        st.session_state.selected_lecture_id = None
        st.rerun()

    st.header(selected_lecture["title"])
    st.caption(
        f"**Course:** {selected_lecture['course']}  •  **Date:** {selected_lecture['created_at']}  •  **Words:** {selected_lecture['word_count']:,}"
    )

    if not selected_lecture.get("is_processed"):
        st.info("This transcript is saved — generate structured study notes anytime.")
        if st.button("✨ Generate Summary & Notes", type="primary"):
            prog_box = st.empty()
            try:
                analysis = process_lecture_ai(
                    engine_mode=engine_mode,
                    groq_api_key=groq_api_key,
                    groq_model=groq_model,
                    ollama_url=ollama_url,
                    ollama_model=local_model,
                    transcript=selected_lecture["transcript"],
                    suggested_title=selected_lecture["title"],
                    suggested_course=selected_lecture["course"],
                    progress_placeholder=prog_box,
                )
                new_asgs = []
                for idx, item in enumerate(analysis.assignments):
                    if not item.title.strip():
                        continue
                    new_asgs.append(
                        {
                            "id": f"asg-{int(time.time() * 1000)}-{idx}",
                            "title": item.title.strip(),
                            "details": item.details.strip() or item.title.strip(),
                            "course": analysis.course or selected_lecture["course"],
                            "lecture_id": selected_lecture["id"],
                            "lecture_title": analysis.title or selected_lecture["title"],
                            "due_date": item.due_date,
                            "priority": normalize_priority(item.priority),
                            "done": False,
                        }
                    )
                st.session_state.assignments = new_asgs + st.session_state.assignments
                selected_lecture["title"] = analysis.title or selected_lecture["title"]
                selected_lecture["course"] = analysis.course or selected_lecture["course"]
                selected_lecture["summary"] = analysis.summary
                selected_lecture["key_takeaways"] = [
                    k.model_dump() for k in analysis.key_takeaways
                ]
                selected_lecture["notes"] = analysis.notes
                selected_lecture["topics"] = analysis.topics
                selected_lecture["assignment_count"] = len(new_asgs)
                selected_lecture["is_processed"] = True
                save_workspace_data(
                    st.session_state.lectures, st.session_state.assignments
                )
                st.rerun()
            except Exception as err:
                st.error(f"Processing failed: {err}")

    tab_sum, tab_notes, tab_trans, tab_tasks = st.tabs(
        ["Summary & Takeaways", "Study Notes", "Full Transcript", "Assignments"]
    )

    with tab_sum:
        st.subheader("Executive Summary")
        if selected_lecture.get("summary"):
            st.write(selected_lecture["summary"])
        else:
            st.info("No summary generated yet.")

        if selected_lecture.get("key_takeaways"):
            st.subheader("Key Takeaways")
            for kt in selected_lecture["key_takeaways"]:
                st.markdown(
                    f"""
                    <div class="takeaway-card">
                        <strong>{kt.get('concept', '')}</strong><br/>
                        <span>{kt.get('explanation', '')}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if selected_lecture.get("topics"):
            st.subheader("Topics")
            st.write(" • ".join(f"`{t}`" for t in selected_lecture["topics"]))

    with tab_notes:
        md_export = (
            f"# {selected_lecture['title']}\n"
            f"**Course:** {selected_lecture['course']} | **Date:** {selected_lecture['created_at']}\n\n"
            f"## Summary\n{selected_lecture.get('summary', '')}\n\n"
            f"## Study Notes\n{selected_lecture.get('notes', '')}\n"
        )
        st.download_button(
            "⬇️ Export Notes (.md)",
            data=md_export,
            file_name=f"{re.sub(r'[^a-zA-Z0-9]+', '_', selected_lecture['title']).strip('_') or 'notes'}.md",
            mime="text/markdown",
        )
        if selected_lecture.get("notes"):
            st.markdown(selected_lecture["notes"])
        else:
            st.info("No structured notes generated yet.")

    with tab_trans:
        st.text_area(
            "Saved Transcript",
            value=selected_lecture["transcript"],
            height=340,
            disabled=True,
        )

    with tab_tasks:
        lec_tasks = [
            a
            for a in st.session_state.assignments
            if a.get("lecture_id") == selected_lecture["id"]
        ]
        if not lec_tasks:
            st.info("No assignments extracted for this lecture.")
        else:
            for t in lec_tasks:
                checked = st.checkbox(
                    f"**{t['title']}** ({t['priority'].upper()})",
                    value=t.get("done", False),
                    key=f"lec_task_{t['id']}",
                )
                if checked != t.get("done", False):
                    t["done"] = checked
                    save_workspace_data(
                        st.session_state.lectures, st.session_state.assignments
                    )
                    st.rerun()
                st.caption(
                    f"{t.get('details', '')}"
                    + (f" — Due: **{t['due_date']}**" if t.get("due_date") else "")
                )


# ==============================================================================
# VIEW 2: HOME — CAPTURE & UPLOAD
# ==============================================================================

elif nav_choice.startswith("🏠"):
    st.title("Capture Your Class, Keep Every Insight")
    st.caption(
        "Record online class audio (Speakers, Wired Headphones & Bluetooth Earbuds), capture microphone speech, or upload transcripts."
    )

    mode_tab1, mode_tab2 = st.tabs(
        ["🎙️ Record & Audio Upload", "📄 Paste Transcript & Subtitle File"]
    )

    with mode_tab1:
        col1, col2 = st.columns(2)
        with col1:
            rec_title = st.text_input(
                "Lecture Title (Optional)",
                placeholder="e.g., Operating Systems — Deadlocks",
            )
        with col2:
            rec_course = st.text_input(
                "Course Name (Optional)",
                placeholder="e.g., CS-301 Operating Systems",
            )

        # Audio Capture & Main Record / Stop / Process Lecture Controls (Always visible on Cloud & Laptop)
        recorder: LiveAudioCaptureManager = st.session_state.live_recorder
        is_windows = os.name == "nt"

        if is_windows:
            listen_source = st.radio(
                "Audio Capture Mode",
                options=[
                    "🖥️ Class System Audio (Speakers, Wired Headphones & Bluetooth Earbuds)",
                    "🎤 Physical Classroom Microphone",
                ],
                horizontal=True,
                disabled=recorder.is_recording,
            )
            is_system_mode = listen_source.startswith("🖥️")
            available_devices = list_audio_devices(include_loopback=is_system_mode)
            selected_device = (
                st.selectbox(
                    "Active Audio Device",
                    options=available_devices,
                    disabled=recorder.is_recording,
                )
                if available_devices
                else None
            )

            elapsed_sec = recorder.get_elapsed_seconds()
            mins_el, secs_el = divmod(elapsed_sec, 60)
            st.markdown(
                f"**Status:** `{recorder.status}`  |  **Timer:** `{mins_el:02d}:{secs_el:02d}`  |  **Mode:** `{'System Loopback' if is_system_mode else 'Microphone'}`"
            )

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                if st.button(
                    "🔴 Record",
                    type="primary" if not recorder.is_recording else "secondary",
                    use_container_width=True,
                    disabled=recorder.is_recording,
                ):
                    recorder.transcript_chunks = []
                    st.session_state.live_transcript_draft = ""
                    recorder.start(
                        mode="system" if is_system_mode else "mic",
                        device_name=selected_device,
                        whisper_size=whisper_size,
                    )
                    st.rerun()
            with c2:
                if st.button(
                    "▶️ Resume" if recorder.is_paused else "⏸️ Pause",
                    use_container_width=True,
                    disabled=not recorder.is_recording,
                ):
                    recorder.toggle_pause()
                    st.rerun()
            with c3:
                if st.button(
                    "⏹️ Stop",
                    use_container_width=True,
                    disabled=not recorder.is_recording,
                ):
                    recorder.stop()
                    captured = recorder.get_transcript()
                    if captured:
                        st.session_state.live_transcript_draft = captured
                    st.rerun()
            with c4:
                if st.button(
                    "✨ Process Lecture",
                    key="win_process_lecture_btn",
                    type="primary",
                    use_container_width=True,
                    disabled=not recorder.is_recording
                    and not st.session_state.live_transcript_draft.strip(),
                ):
                    if recorder.is_recording:
                        recorder.stop()
                    captured = recorder.get_transcript() or st.session_state.live_transcript_draft
                    if not captured.strip():
                        st.warning("No speech was captured yet to process.")
                    else:
                        prog_box = st.empty()
                        try:
                            analysis = process_lecture_ai(
                                engine_mode=engine_mode,
                                groq_api_key=groq_api_key,
                                groq_model=groq_model,
                                ollama_url=ollama_url,
                                ollama_model=local_model,
                                transcript=captured.strip(),
                                suggested_title=rec_title,
                                suggested_course=rec_course,
                                progress_placeholder=prog_box,
                            )
                            rec = add_lecture_record(
                                title=rec_title,
                                course=rec_course,
                                source="recording",
                                transcript=captured.strip(),
                                analysis=analysis,
                            )
                            recorder.transcript_chunks = []
                            st.session_state.live_transcript_draft = ""
                            st.session_state.selected_lecture_id = rec["id"]
                            st.rerun()
                        except Exception as err:
                            st.error(f"Processing failed: {err}")

            if recorder.error_msg:
                st.error(recorder.error_msg)
        else:
            # Cloud / Browser Mode: Interactive Browser Recorder with Record, Pause, Stop & Process Lecture
            listen_source_cloud = st.radio(
                "Audio Capture Mode",
                options=[
                    "🖥️ Online Class Tab Audio (Zoom / Meet / Teams — Works with Bluetooth & Headphones)",
                    "🎤 Microphone (In-Person Class / Phone / Tablet)",
                ],
                horizontal=True,
                key="cloud_listen_source",
            )
            cloud_capture_kind = "tab" if listen_source_cloud.startswith("🖥️") else "mic"

            if cloud_capture_kind == "tab":
                st.caption(
                    "💡 Click **🔴 Record**, select your **Zoom / Google Meet / Teams** browser tab (or screen), and tick **'Share tab audio'**."
                )

            # Embedded Web Audio Recorder with real-time 5s Groq Whisper live transcription + Process Lecture
            safe_groq_key = json.dumps(groq_api_key.strip())
            components.html(
                f"""
                <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                            border: 1px solid rgba(128,128,128,0.28); border-radius: 12px; padding: 14px 16px;
                            background: rgba(128,128,128,0.04);">
                  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; flex-wrap:wrap; gap:8px;">
                    <div>
                      <span style="font-weight:600; font-size:14px;">Status: </span>
                      <code id="recStatus" style="padding:2px 8px; border-radius:6px; background:rgba(128,128,128,0.15);">Ready</code>
                      <span style="margin-left:12px; font-weight:600; font-size:14px;">Timer: </span>
                      <code id="recTimer" style="padding:2px 8px; border-radius:6px; background:rgba(128,128,128,0.15);">00:00</code>
                    </div>
                    <span style="font-size:12px; opacity:0.75;">Mode: {'Tab / System Audio' if cloud_capture_kind == 'tab' else 'Microphone'}</span>
                  </div>

                  <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:8px;">
                    <button id="btnRecord" onclick="startCapture()"
                      style="padding:10px 10px; border:none; border-radius:8px; background:#dc2626; color:#fff;
                             font-weight:600; font-size:13.5px; cursor:pointer;">
                      🔴 Record
                    </button>
                    <button id="btnPause" onclick="togglePause()" disabled
                      style="padding:10px 10px; border:1px solid rgba(128,128,128,0.35); border-radius:8px;
                             background:transparent; color:inherit; font-weight:600; font-size:13.5px; cursor:pointer; opacity:0.5;">
                      ⏸️ Pause
                    </button>
                    <button id="btnStop" onclick="stopCapture(false)" disabled
                      style="padding:10px 10px; border:1px solid rgba(128,128,128,0.35); border-radius:8px;
                             background:transparent; color:inherit; font-weight:600; font-size:13.5px; cursor:pointer; opacity:0.5;">
                      ⏹️ Stop
                    </button>
                    <button id="btnProcess" onclick="stopAndProcess()" disabled
                      style="padding:10px 10px; border:none; border-radius:8px; background:#15803d; color:#fff;
                             font-weight:600; font-size:13.5px; cursor:pointer; opacity:0.5;">
                      ✨ Process Lecture
                    </button>
                  </div>

                  <div id="recHelp" style="margin-top:10px; font-size:12.5px; opacity:0.85;">
                    Press <strong>🔴 Record</strong> to capture voice and write the live transcript automatically every 5 seconds.
                  </div>
                  <div id="recProgWrap" style="display:none; margin-top:10px;">
                    <div style="display:flex; justify-content:space-between; font-size:11.5px; font-weight:600; margin-bottom:4px; color:#15803d;">
                      <span id="recProgLabel">Processing lecture...</span>
                      <span id="recProgPct">10%</span>
                    </div>
                    <div style="width:100%; height:8px; border-radius:999px; background:rgba(128,128,128,0.2); overflow:hidden;">
                      <div id="recProgFill" style="width:10%; height:100%; background:#15803d; transition:width 0.3s ease;"></div>
                    </div>
                  </div>
                </div>

                <script>
                  let mediaStream = null;
                  let audioContext = null;
                  let processorNode = null;
                  let pcmBuffer = [];
                  let sampleRateHz = 48000;
                  let timerInterval = null;
                  let chunkInterval = null;
                  let seconds = 0;
                  let isPaused = false;
                  let isRecording = false;
                  let liveFullText = "";
                  let inFlight = false;
                  const captureKind = "{cloud_capture_kind}";
                  const groqKey = {safe_groq_key};

                  function updateTimerDisplay() {{
                    const m = String(Math.floor(seconds / 60)).padStart(2, '0');
                    const s = String(seconds % 60).padStart(2, '0');
                    document.getElementById('recTimer').textContent = m + ':' + s;
                  }}

                  function syncToStreamlitTextarea(textVal) {{
                    try {{
                      const parentDoc = window.parent.document;
                      const areas = parentDoc.querySelectorAll('textarea');
                      for (const ta of areas) {{
                        const aria = (ta.getAttribute('aria-label') || '').toLowerCase();
                        if (aria.includes('live class transcript')) {{
                          const lastVal = ta.value;
                          const setter = Object.getOwnPropertyDescriptor(window.parent.HTMLTextAreaElement.prototype, 'value').set;
                          setter.call(ta, textVal);
                          const tracker = ta._valueTracker;
                          if (tracker) {{
                            tracker.setValue(lastVal);
                          }}
                          ta.dispatchEvent(new Event('input', {{ bubbles: true }}));
                          ta.dispatchEvent(new Event('change', {{ bubbles: true }}));
                          ta.scrollTop = ta.scrollHeight;
                          break;
                        }}
                      }}
                    }} catch (e) {{}}
                  }}

                  function setButtons(recording, paused, hasText) {{
                    const bRec = document.getElementById('btnRecord');
                    const bPause = document.getElementById('btnPause');
                    const bStop = document.getElementById('btnStop');
                    const bProc = document.getElementById('btnProcess');

                    bRec.disabled = recording;
                    bRec.style.opacity = recording ? '0.5' : '1';

                    bPause.disabled = !recording;
                    bPause.style.opacity = recording ? '1' : '0.5';
                    bPause.textContent = paused ? '▶️ Resume' : '⏸️ Pause';

                    bStop.disabled = !recording;
                    bStop.style.opacity = recording ? '1' : '0.5';

                    const canProcess = recording || hasText;
                    bProc.disabled = !canProcess;
                    bProc.style.opacity = canProcess ? '1' : '0.5';
                  }}

                  function encodeWav16k(chunks, srcRate) {{
                    let totalLen = 0;
                    for (const c of chunks) totalLen += c.length;
                    const merged = new Float32Array(totalLen);
                    let offset = 0;
                    for (const c of chunks) {{
                      merged.set(c, offset);
                      offset += c.length;
                    }}

                    // Check silence
                    let peak = 0;
                    for (let i = 0; i < merged.length; i++) {{
                      const a = Math.abs(merged[i]);
                      if (a > peak) peak = a;
                    }}
                    if (peak < 0.004) return null;

                    // Downsample to 16kHz mono
                    const targetRate = 16000;
                    const ratio = srcRate / targetRate;
                    const outLen = Math.floor(merged.length / ratio);
                    if (outLen < 8000) return null;

                    const pcm16 = new Int16Array(outLen);
                    for (let i = 0; i < outLen; i++) {{
                      const idx = Math.floor(i * ratio);
                      const s = Math.max(-1, Math.min(1, merged[idx]));
                      pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
                    }}

                    const wavBuf = new ArrayBuffer(44 + pcm16.length * 2);
                    const view = new DataView(wavBuf);
                    const writeStr = (off, str) => {{
                      for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
                    }};
                    writeStr(0, 'RIFF');
                    view.setUint32(4, 36 + pcm16.length * 2, true);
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
                    view.setUint32(40, pcm16.length * 2, true);
                    for (let i = 0; i < pcm16.length; i++) {{
                      view.setInt16(44 + i * 2, pcm16[i], true);
                    }}
                    return new Blob([wavBuf], {{ type: 'audio/wav' }});
                  }}

                  async function flushAudioChunk(triggerProcessAfter = false) {{
                    if (pcmBuffer.length === 0) {{
                      if (triggerProcessAfter) clickParentProcessButton();
                      return;
                    }}
                    if (!groqKey) {{
                      document.getElementById('recHelp').innerHTML =
                        '<span style="color:#dc2626;font-weight:600;">⚠️ Paste your Groq API Key in the left sidebar to enable live transcription!</span>';
                      return;
                    }}
                    if (inFlight && !triggerProcessAfter) return;

                    const chunksToSend = pcmBuffer.slice();
                    pcmBuffer = [];
                    const wavBlob = encodeWav16k(chunksToSend, sampleRateHz);
                    if (!wavBlob) {{
                      if (triggerProcessAfter) clickParentProcessButton();
                      return;
                    }}

                    inFlight = true;
                    const statusEl = document.getElementById('recStatus');
                    if (isRecording && !isPaused) statusEl.textContent = 'Listening & Transcribing...';

                    try {{
                      const fd = new FormData();
                      fd.append('file', wavBlob, 'chunk.wav');
                      fd.append('model', 'whisper-large-v3-turbo');
                      fd.append('response_format', 'json');

                      const resp = await fetch('https://api.groq.com/openai/v1/audio/transcriptions', {{
                        method: 'POST',
                        headers: {{ 'Authorization': 'Bearer ' + groqKey }},
                        body: fd
                      }});
                      if (resp.ok) {{
                        const data = await resp.json();
                        const piece = (data.text || '').trim();
                        if (piece) {{
                          liveFullText = (liveFullText + ' ' + piece).trim();
                          syncToStreamlitTextarea(liveFullText);
                          setButtons(isRecording, isPaused, liveFullText.length > 0);
                        }}
                      }}
                    }} catch (e) {{
                      console.error('Live STT chunk error:', e);
                    }} finally {{
                      inFlight = false;
                      if (isRecording && !isPaused) statusEl.textContent = 'Recording';
                      if (triggerProcessAfter) clickParentProcessButton();
                    }}
                  }}

                  function clickParentProcessButton() {{
                    syncToStreamlitTextarea(liveFullText);
                    const statusEl = document.getElementById('recStatus');
                    const helpEl = document.getElementById('recHelp');
                    const progWrap = document.getElementById('recProgWrap');
                    const progFill = document.getElementById('recProgFill');
                    const progPct = document.getElementById('recProgPct');
                    const progLabel = document.getElementById('recProgLabel');
                    if (statusEl) statusEl.textContent = 'Processing Lecture...';
                    if (helpEl) helpEl.innerHTML = '<span style="color:#15803d;font-weight:600;">⚡ Extracting summary, study notes & assignments...</span>';
                    if (progWrap && progFill) {{
                      progWrap.style.display = 'block';
                      let pct = 12;
                      const liveTicker = setInterval(() => {{
                        pct = Math.min(94, pct + Math.max(1, Math.round((95 - pct) * 0.14)));
                        progFill.style.width = pct + '%';
                        if (progPct) progPct.textContent = pct + '%';
                        if (progLabel) {{
                          progLabel.textContent = pct < 50
                            ? 'Analyzing lecture transcript...'
                            : (pct < 80 ? 'Generating study notes & key takeaways...' : 'Finalizing assignments...');
                        }}
                      }}, 300);
                    }}
                    setTimeout(() => {{
                      try {{
                        const parentDoc = window.parent.document;
                        const btns = parentDoc.querySelectorAll('button');
                        for (const b of btns) {{
                          if ((b.innerText || '').includes('Process Lecture & Extract Notes')) {{
                            b.disabled = false;
                            b.removeAttribute('disabled');
                            b.click();
                            return;
                          }}
                        }}
                      }} catch (e) {{}}
                    }}, 350);
                  }}

                  async function startCapture() {{
                    const statusEl = document.getElementById('recStatus');
                    const helpEl = document.getElementById('recHelp');
                    try {{
                      statusEl.textContent = 'Requesting permission...';
                      if (captureKind === 'tab') {{
                        mediaStream = await navigator.mediaDevices.getDisplayMedia({{ video: true, audio: true }});
                        if (!mediaStream.getAudioTracks().length) {{
                          mediaStream.getTracks().forEach(t => t.stop());
                          statusEl.textContent = 'Error';
                          helpEl.innerHTML = '<span style="color:#dc2626;font-weight:600;">No tab audio shared! Click 🔴 Record again and tick "Share tab audio".</span>';
                          return;
                        }}
                      }} else {{
                        mediaStream = await navigator.mediaDevices.getUserMedia({{ audio: true }});
                      }}

                      const AudioCtx = window.AudioContext || window.webkitAudioContext;
                      audioContext = new AudioCtx();
                      sampleRateHz = audioContext.sampleRate;
                      const source = audioContext.createMediaStreamSource(mediaStream);
                      processorNode = audioContext.createScriptProcessor(4096, 1, 1);

                      pcmBuffer = [];
                      processorNode.onaudioprocess = (e) => {{
                        if (!isRecording || isPaused) return;
                        const ch = e.inputBuffer.getChannelData(0);
                        pcmBuffer.push(new Float32Array(ch));
                      }};

                      const silent = audioContext.createGain();
                      silent.gain.value = 0;
                      source.connect(processorNode);
                      processorNode.connect(silent);
                      silent.connect(audioContext.destination);

                      mediaStream.getAudioTracks()[0].onended = () => {{
                        if (isRecording) stopCapture(false);
                      }};

                      isRecording = true;
                      isPaused = false;
                      seconds = 0;
                      updateTimerDisplay();
                      statusEl.textContent = 'Recording';
                      helpEl.innerHTML = '🎙️ <strong>Listening live...</strong> Speech is transcribed into the box below every 5 seconds.';
                      setButtons(true, false, liveFullText.length > 0);

                      timerInterval = setInterval(() => {{
                        if (!isPaused) {{
                          seconds++;
                          updateTimerDisplay();
                        }}
                      }}, 1000);

                      chunkInterval = setInterval(() => {{
                        if (!isPaused) flushAudioChunk(false);
                      }}, 5000);
                    }} catch (err) {{
                      statusEl.textContent = 'Error';
                      helpEl.innerHTML = '<span style="color:#dc2626;">Could not start recording: ' + err.message + '</span>';
                    }}
                  }}

                  function togglePause() {{
                    if (!isRecording) return;
                    isPaused = !isPaused;
                    document.getElementById('recStatus').textContent = isPaused ? 'Paused' : 'Recording';
                    setButtons(true, isPaused, liveFullText.length > 0);
                  }}

                  async function stopCapture(processAfter = false) {{
                    isRecording = false;
                    isPaused = false;
                    clearInterval(timerInterval);
                    clearInterval(chunkInterval);
                    document.getElementById('recStatus').textContent = 'Finishing transcript...';
                    setButtons(false, false, liveFullText.length > 0);

                    if (processorNode) {{ try {{ processorNode.disconnect(); }} catch(e) {{}} }}
                    if (audioContext) {{ try {{ audioContext.close(); }} catch(e) {{}} }}
                    if (mediaStream) {{ mediaStream.getTracks().forEach(t => t.stop()); }}

                    await flushAudioChunk(processAfter);
                    document.getElementById('recStatus').textContent = 'Completed';
                    document.getElementById('recHelp').innerHTML =
                      '<span style="color:#15803d;font-weight:600;">✅ Transcript captured! Click ✨ Process Lecture & Extract Notes below to generate study notes.</span>';
                  }}

                  async function stopAndProcess() {{
                    if (isRecording) {{
                      await stopCapture(true);
                    }} else {{
                      clickParentProcessButton();
                    }}
                  }}
                </script>
                """,
                height=155,
            )

        if recorder.is_recording:
            live_now = recorder.get_transcript()
            if live_now:
                st.session_state.live_transcript_draft = live_now

        st.session_state.live_transcript_draft = st.text_area(
            "Live Class Transcript (Updates automatically while listening)",
            value=st.session_state.live_transcript_draft,
            height=220,
            placeholder="Click 'Record' to capture class audio, then 'Stop' and 'Process Lecture'...",
        )

        # Audio File Upload (.wav, .mp3, .m4a, .ogg)
        with st.expander("📁 Upload Recorded Class Audio File (.wav, .mp3, .m4a, .ogg)"):
            uploaded_audio = st.file_uploader(
                "Upload a recorded class audio file (.wav, .mp3, .m4a, .ogg)",
                type=["wav", "mp3", "m4a", "ogg"],
            )
            if uploaded_audio is not None and st.button("🗣️ Transcribe Uploaded Audio File"):
                with st.spinner("Transcribing audio file..."):
                    try:
                        audio_bytes = uploaded_audio.getvalue()
                        fname = getattr(uploaded_audio, "name", "recording.wav")
                        ext = os.path.splitext(fname)[1] or ".wav"
                        if engine_mode == "cloud" and groq_api_key.strip():
                            text_out = transcribe_audio_groq(audio_bytes, fname, groq_api_key)
                        else:
                            text_out = transcribe_audio_locally(
                                audio_bytes, file_suffix=ext, model_size=whisper_size
                            )
                        if text_out:
                            st.session_state.live_transcript_draft = (
                                f"{st.session_state.live_transcript_draft} {text_out}".strip()
                            )
                            st.success("Audio file transcribed successfully!")
                            st.rerun()
                        else:
                            st.warning("No speech detected in the uploaded audio.")
                    except Exception as err:
                        st.error(f"Audio transcription error: {err}")

        save_col1, save_col2 = st.columns(2)
        with save_col1:
            if st.button(
                "💾 Save Transcript Only",
                use_container_width=True,
                disabled=recorder.is_recording
                or not st.session_state.live_transcript_draft.strip(),
            ):
                rec = add_lecture_record(
                    title=rec_title,
                    course=rec_course,
                    source="recording",
                    transcript=st.session_state.live_transcript_draft.strip(),
                    analysis=None,
                )
                recorder.transcript_chunks = []
                st.session_state.live_transcript_draft = ""
                st.session_state.selected_lecture_id = rec["id"]
                st.rerun()

        with save_col2:
            if st.button(
                "✨ Process Lecture & Extract Notes",
                type="primary",
                use_container_width=True,
                disabled=recorder.is_recording
                or not st.session_state.live_transcript_draft.strip(),
            ):
                prog_box = st.empty()
                try:
                    draft_text = st.session_state.live_transcript_draft.strip()
                    analysis = process_lecture_ai(
                        engine_mode=engine_mode,
                        groq_api_key=groq_api_key,
                        groq_model=groq_model,
                        ollama_url=ollama_url,
                        ollama_model=local_model,
                        transcript=draft_text,
                        suggested_title=rec_title,
                        suggested_course=rec_course,
                        progress_placeholder=prog_box,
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
                    st.session_state.selected_lecture_id = rec["id"]
                    st.rerun()
                except Exception as err:
                    st.error(f"Processing failed: {err}")

        if recorder.is_recording and not recorder.is_paused:
            time.sleep(2)
            st.rerun()

    with mode_tab2:
        col1, col2 = st.columns(2)
        with col1:
            paste_title = st.text_input(
                "Lecture Title (Optional)",
                placeholder="e.g., Distributed Systems — Raft Consensus",
            )
        with col2:
            paste_course = st.text_input(
                "Course Name (Optional)",
                placeholder="e.g., CS-402 Distributed Systems",
            )

        uploaded_sub = st.file_uploader(
            "Upload Transcript or Subtitle File (.txt, .srt, .vtt)",
            type=["txt", "srt", "vtt"],
        )
        initial_paste = ""
        if uploaded_sub is not None:
            raw_bytes = uploaded_sub.getvalue().decode("utf-8", errors="replace")
            initial_paste = clean_subtitle_or_transcript(raw_bytes)
            st.success(
                f"Loaded `{uploaded_sub.name}` ({len(initial_paste.split()):,} words after cleaning timestamps)."
            )

        transcript_input = st.text_area(
            "Class Transcript",
            value=initial_paste,
            height=260,
            placeholder="Paste your Zoom, Google Meet, or Teams transcript here (supports long 20–90+ minute lectures)...",
        )
        st.caption(f"Word count: **{len(transcript_input.split()):,} words**")

        btn_col1, btn_col2 = st.columns([1, 1])
        with btn_col1:
            if st.button("💾 Save Draft Transcript", use_container_width=True):
                if not transcript_input.strip():
                    st.error("Please paste or upload a transcript first.")
                else:
                    rec = add_lecture_record(
                        title=paste_title,
                        course=paste_course,
                        source="paste",
                        transcript=transcript_input.strip(),
                        analysis=None,
                    )
                    st.session_state.selected_lecture_id = rec["id"]
                    st.rerun()

        with btn_col2:
            if st.button(
                "✨ Process Lecture",
                key="paste_process_lecture_btn",
                type="primary",
                use_container_width=True,
            ):
                if not transcript_input.strip():
                    st.error("Please paste or upload a transcript first.")
                else:
                    prog_box = st.empty()
                    try:
                        analysis = process_lecture_ai(
                            engine_mode=engine_mode,
                            groq_api_key=groq_api_key,
                            groq_model=groq_model,
                            ollama_url=ollama_url,
                            ollama_model=local_model,
                            transcript=transcript_input.strip(),
                            suggested_title=paste_title,
                            suggested_course=paste_course,
                            progress_placeholder=prog_box,
                        )
                        rec = add_lecture_record(
                            title=paste_title,
                            course=paste_course,
                            source="paste",
                            transcript=transcript_input.strip(),
                            analysis=analysis,
                        )
                        st.session_state.selected_lecture_id = rec["id"]
                        st.rerun()
                    except Exception as err:
                        st.error(f"Error processing lecture: {err}")


# ==============================================================================
# VIEW 3: LECTURE LIBRARY
# ==============================================================================

elif nav_choice.startswith("📚 Library"):
    st.title("Lecture Library")

    search_q = st.text_input(
        "Search lectures",
        placeholder="Search by title, course, topic, or transcript keywords...",
    ).strip().lower()

    filtered = [
        l
        for l in st.session_state.lectures
        if not search_q
        or search_q in l.get("title", "").lower()
        or search_q in l.get("course", "").lower()
        or search_q in l.get("transcript", "").lower()
        or any(search_q in t.lower() for t in l.get("topics", []))
    ]

    if not filtered:
        st.info("No saved lectures yet. Capture or paste a lecture in Home to get started.")
    else:
        for lec in filtered:
            with st.container(border=True):
                c1, c2, c3 = st.columns([6, 1.5, 1.5])
                with c1:
                    st.markdown(f"**{lec['title']}**")
                    st.caption(
                        f"{lec['course']}  •  {lec['created_at']}  •  {lec['word_count']:,} words  •  {lec.get('assignment_count', 0)} tasks"
                    )
                with c2:
                    if st.button("Open", key=f"open_{lec['id']}", use_container_width=True):
                        st.session_state.selected_lecture_id = lec["id"]
                        st.rerun()
                with c3:
                    if st.button(
                        "Delete", key=f"del_{lec['id']}", use_container_width=True
                    ):
                        st.session_state.lectures = [
                            x for x in st.session_state.lectures if x["id"] != lec["id"]
                        ]
                        st.session_state.assignments = [
                            a
                            for a in st.session_state.assignments
                            if a.get("lecture_id") != lec["id"]
                        ]
                        save_workspace_data(
                            st.session_state.lectures, st.session_state.assignments
                        )
                        st.rerun()


# ==============================================================================
# VIEW 4: ASSIGNMENTS TRACKER
# ==============================================================================

else:
    st.title("Assignments & Deadlines")

    show_completed = st.toggle("Show completed assignments", value=False)
    tasks_to_show = [
        a
        for a in st.session_state.assignments
        if (a.get("done") if show_completed else not a.get("done"))
    ]

    if not tasks_to_show:
        st.info(
            "No completed assignments yet."
            if show_completed
            else "All caught up! No open assignments."
        )
    else:
        for task in tasks_to_show:
            with st.container(border=True):
                t1, t2 = st.columns([6, 2])
                with t1:
                    checked = st.checkbox(
                        f"**{task['title']}**  —  `{task['priority'].upper()}`",
                        value=task.get("done", False),
                        key=f"asg_chk_{task['id']}",
                    )
                    if checked != task.get("done", False):
                        task["done"] = checked
                        save_workspace_data(
                            st.session_state.lectures, st.session_state.assignments
                        )
                        st.rerun()
                    st.caption(
                        f"{task.get('details', '')}\n\n**Course:** {task.get('course', 'General')}"
                        + (
                            f"  |  **Due:** {task['due_date']}"
                            if task.get("due_date")
                            else ""
                        )
                    )
                with t2:
                    if st.button(
                        "View Lecture",
                        key=f"goto_lec_{task['id']}",
                        use_container_width=True,
                    ):
                        st.session_state.selected_lecture_id = task.get("lecture_id")
                        st.rerun()
