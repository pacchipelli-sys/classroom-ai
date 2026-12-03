# ... existing code ...
if "initialized" not in st.session_state:
    stored = load_workspace_data()
    st.session_state.lectures = stored["lectures"]
    st.session_state.assignments = stored["assignments"]
    st.session_state.selected_lecture_id = None
    st.session_state.live_transcript_draft = ""
    st.session_state.live_recorder = LiveAudioCaptureManager()
    st.session_state.live_batch_digests = []
    st.session_state.live_batch_assignments = []
    st.session_state.live_batch_processed_chars = 0
    st.session_state.live_batch_last_ts = 0.0
    st.session_state.live_batch_in_flight = False
    st.session_state.initialized = True
# ... existing code ...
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

    # Check if part of the live transcript was already processed automatically in rolling batches
    section_digests: List[str] = list(precomputed_digests or [])
    extracted_assignments: List[dict] = list(precomputed_assignments or [])
    remaining_transcript = (
        transcript[precomputed_chars:].strip()
        if (precomputed_digests and 0 < precomputed_chars <= len(transcript))
        else transcript.strip()
    )

    batch_limit = 6000 if use_cloud else 14000
    chunks = split_transcript_chunks(remaining_transcript, max_chars=batch_limit) if remaining_transcript else []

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
                for sec_left in range(10, 0, -1):
                    _set_progress(
                        batch_end,
                        f"Batch {idx}/{total_batches} done — cooling down {sec_left}s for Groq limit...",
                    )
                    time.sleep(1.0)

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
# ... existing code ...
        if recorder.is_recording:
            live_now = recorder.get_transcript()
            if live_now:
                st.session_state.live_transcript_draft = live_now

        # Automatic Live Rolling Batch Processor:
        # Whenever 6,000+ new chars accumulate during live recording, process that batch automatically!
        is_actively_listening = recorder.is_recording or (
            not is_windows and st.session_state.get("cloud_rec_state") == "recording"
        )
        current_draft = st.session_state.live_transcript_draft
        unprocessed_len = len(current_draft) - st.session_state.live_batch_processed_chars
        batch_threshold = 6000 if engine_mode == "cloud" else 12000

        if (
            is_actively_listening
            and unprocessed_len >= batch_threshold
            and (time.time() - st.session_state.live_batch_last_ts) >= 14.0
            and (engine_mode != "cloud" or groq_api_key.strip())
        ):
            slice_end = st.session_state.live_batch_processed_chars + batch_threshold
            # Snap to nearest sentence boundary
            snap_dot = current_draft.rfind(". ", st.session_state.live_batch_processed_chars, slice_end)
            if snap_dot > st.session_state.live_batch_processed_chars + 2000:
                slice_end = snap_dot + 1
            batch_slice = current_draft[st.session_state.live_batch_processed_chars : slice_end].strip()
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
                        st.session_state.live_batch_assignments.extend(part_json["assignments"])
                    st.session_state.live_batch_processed_chars = slice_end
                    st.session_state.live_batch_last_ts = time.time()
                except Exception:
                    st.session_state.live_batch_last_ts = time.time()

        if st.session_state.live_batch_digests:
            st.info(
                f"⚡ **Auto-Batch Active:** `{len(st.session_state.live_batch_digests)}` live batch(es) (`{st.session_state.live_batch_processed_chars:,}` chars) already summarized automatically while recording!"
            )

        st.session_state.live_transcript_draft = st.text_area(
            "Live Class Transcript (Updates automatically while listening)",
            value=st.session_state.live_transcript_draft,
            height=220,
            placeholder="Click 'Record' to capture class audio, then 'Stop' and 'Process Lecture'...",
        )
# ... existing code ...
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
# ... existing code ...
