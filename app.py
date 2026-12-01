import os
from html import escape
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question
from core.meeting_store import NOT_GENERATED, new_meeting, save_meeting, list_meetings, meeting_label
from utils.rich_text import markdown_to_html, markdown_to_inline_html, markdown_to_plain_text

load_dotenv()

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Clip Check - Video Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, closed on phones
)

# The choice is kept in the page address, so it survives a browser refresh.
if "light_mode" not in st.session_state:
    st.session_state.light_mode = st.query_params.get("theme") == "light"

ASSETS = Path(__file__).resolve().parent / "assets"
STYLE = (ASSETS / "style.css").read_text(encoding="utf-8")
if st.session_state.light_mode:
    STYLE += (ASSETS / "light.css").read_text(encoding="utf-8")
st.html(f"<style>{STYLE}</style>")

LANGUAGES = {"english": "English", "hinglish": "Hinglish (Hindi + English)"}

# Changing the theme reruns the page, which would cancel work in progress, so the
# toggle is switched off while an analysis or a chat answer is running.
LOCK_THEME_TOGGLE = "<style>.st-key-light_mode { pointer-events: none; opacity: 0.4; }</style>"

PIPELINE_STEPS = [
    ("audio",      "Audio processing"),
    ("transcript", "Transcription"),
    ("title",      "Title"),
    ("summary",    "Summary"),
    ("extract",    "Action items and decisions"),
    ("rag",        "Chat preparation"),
]

# ─── Session State Init ──────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "chat_history": [],
    "pipeline_steps": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── Helpers ────────────────────────────────────────────────────────────────────
def step_status(steps: dict, key: str) -> str:
    s = steps.get(key, "pending")
    if s == "active":  return "dot-active"
    if s == "done":    return "dot-done"
    return "dot-pending"

def render_pipeline_status(placeholder):
    """Draw the status panel, replacing whatever the placeholder showed before."""
    steps = st.session_state.pipeline_steps
    if not steps:
        placeholder.empty()
        return
    bars = "".join(
        f'<div class="status-bar"><div class="status-dot {step_status(steps, key)}"></div>'
        f'<span>{label}</span></div>'
        for key, label in PIPELINE_STEPS
    )
    placeholder.markdown(
        f'<div><div class="section-label">Progress</div>{bars}</div>',
        unsafe_allow_html=True,
    )

def saved_meeting_steps(meeting: dict) -> dict:
    """Mark the steps a saved meeting completed. Its search index is built on opening."""
    extracted = ("action_items", "key_decisions", "open_questions")
    finished = {
        "audio": True,
        "transcript": True,
        "title": not meeting["title"].startswith("Untitled:"),
        "summary": meeting.get("summary") != NOT_GENERATED,
        "extract": all(meeting.get(key) != NOT_GENERATED for key in extracted),
        "rag": True,
    }
    return {key: "done" for key, is_done in finished.items() if is_done}

def safe_html(value: str) -> str:
    """Escape user and model text before placing it in custom HTML."""
    return escape(str(value)).replace("\n", "<br>")

def meeting_details(meeting: dict) -> str:
    """The date, language and source shown under a meeting title, as safe HTML."""
    source = meeting["source"]
    if source.startswith(("http://", "https://")):
        link = f'<a href="{escape(source)}" target="_blank">{escape(source)}</a>'
    else:
        link = escape(os.path.basename(source))
    return f"{meeting_date_language(meeting)} · {link}"

def note_card(title: str, content: str):
    st.markdown(
        f'<div class="card"><div class="card-title">{title}</div>'
        f'<div class="card-content rich-text">{markdown_to_html(content)}</div></div>',
        unsafe_allow_html=True,
    )

def chat_log_html(history: list) -> str:
    if not history:
        return (
            '<div class="chat-log"><div class="chat-empty">'
            "Ask anything about this recording.</div></div>"
        )
    bubbles = "".join(
        f'<div class="chat-bubble user-bubble">{safe_html(message["content"])}</div>'
        if message["role"] == "user"
        else f'<div class="chat-bubble bot-bubble rich-text">{markdown_to_html(message["content"])}</div>'
        for message in history
    )
    return f'<div class="chat-log"><div class="chat-messages">{bubbles}</div></div>'

def meeting_date_language(meeting: dict) -> str:
    date = meeting["created_at"][:16].replace("T", " ")
    language = LANGUAGES.get(meeting["language"].lower(), meeting["language"])
    return escape(f"{date} · {language}")

def open_meeting(meeting: dict):
    """Show a saved meeting with its notes and chat."""
    try:
        with st.spinner("Preparing the saved transcript for questions…"):
            rag_chain = build_rag_chain(meeting["transcript"], meeting.get("summary", ""))
        st.session_state.result = {**meeting, "rag_chain": rag_chain}
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = saved_meeting_steps(meeting)
        st.rerun()
    except Exception as e:
        st.error(f"Could not open the meeting: {e}")

# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div><div class="brand">CLIP <span>CHECK</span></div>'
        '<div class="brand-sub">Video Assistant</div></div>',
        unsafe_allow_html=True,
    )
    st.toggle("Light mode", key="light_mode")
    if st.session_state.light_mode:
        st.query_params["theme"] = "light"
    else:
        st.query_params.pop("theme", None)

    # Filled after the pipeline, once it is known whether results are on screen.
    new_analysis_slot = st.empty()

    # No step can still be running when a new script run starts, so an
    # interrupted analysis must not leave a light blinking.
    st.session_state.pipeline_steps = {
        key: state for key, state in st.session_state.pipeline_steps.items() if state != "active"
    }
    status_placeholder = st.empty()
    render_pipeline_status(status_placeholder)

# ─── Main page: shown until there are results ───────────────────────────────────
run_btn = False
source = ""
language = "english"
home = st.empty()

if not st.session_state.result:
    with home.container():
        st.markdown(
            '<div class="hero">'
            '<div class="hero-title">Clip Check <span>- Video Assistant</span></div>'
            '<div class="hero-sub">Add a link or a file to get a transcript, a summary '
            'and answers about what was said.</div></div>',
            unsafe_allow_html=True,
        )

        _, centre, _ = st.columns([1, 4, 1])
        with centre:
            with st.container(key="console"):
                input_method = st.radio("Source", ["YouTube URL", "Upload file"], horizontal=True)

                if input_method == "YouTube URL":
                    source = st.text_input("YouTube URL", placeholder="https://youtube.com/watch?v=...")
                else:
                    uploaded_file = st.file_uploader("Audio or video file", type=["mp4", "mkv", "mp3", "wav", "m4a", "webm", "aac"])
                    if uploaded_file is not None:
                        os.makedirs("downloads", exist_ok=True)
                        saved_path = os.path.join("downloads", os.path.basename(uploaded_file.name))
                        with open(saved_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        source = saved_path

                language_column, button_column = st.columns([3, 2], vertical_alignment="bottom")
                with language_column:
                    language = st.selectbox(
                        "Video language",
                        list(LANGUAGES),
                        format_func=LANGUAGES.get,
                        help="The language spoken in the video. It is used to create the transcript.",
                    )
                with button_column:
                    run_btn = st.button("Analyse video", type="primary", use_container_width=True)
                input_error = st.empty()

            recent = list_meetings()[:3]
            if recent:
                st.markdown('<div class="group-title">Recent meetings</div>', unsafe_allow_html=True)
                for column, meeting in zip(st.columns(3), recent):
                    with column, st.container(key=f"card_{meeting['id']}"):
                        st.markdown(
                            f'<div><div class="recent-title">{markdown_to_inline_html(meeting["title"])}</div>'
                            f'<div class="recent-meta">{meeting_date_language(meeting)}</div></div>',
                            unsafe_allow_html=True,
                        )
                        if st.button("Open", key=f"open_{meeting['id']}", use_container_width=True):
                            open_meeting(meeting)

            st.markdown(
                '<div class="features">'
                '<div class="feature"><div class="feature-name">Transcribe</div>'
                '<div class="feature-text">English, or mixed Hindi and English.</div></div>'
                '<div class="feature"><div class="feature-name">Summarise</div>'
                '<div class="feature-text">Summary, action items, decisions and open questions.</div></div>'
                '<div class="feature"><div class="feature-name">Ask</div>'
                '<div class="feature-text">Chat now, or reopen a saved meeting later.</div></div>'
                '</div>',
                unsafe_allow_html=True,
            )

# ─── Run Pipeline ───────────────────────────────────────────────────────────────
if run_btn:
    if not source.strip():
        input_error.error("Add a YouTube link or upload a file first.")
    else:
        home.empty()
        toggle_lock = st.empty()
        toggle_lock.markdown(LOCK_THEME_TOGGLE, unsafe_allow_html=True)
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {}
        render_pipeline_status(status_placeholder)

        progress_placeholder = st.empty()
        progress_bar = st.progress(0, text="Starting analysis…")
        progress_detail = st.empty()
        progress_values = {
            "audio": 0.08,
            "transcript": 0.18,
            "title": 0.58,
            "summary": 0.66,
            "extract": 0.76,
            "rag": 0.92,
        }
        progress_labels = {
            "audio": "Preparing audio",
            "transcript": "Transcribing audio",
            "title": "Generating title",
            "summary": "Writing summary",
            "extract": "Extracting meeting details",
            "rag": "Building meeting search index",
        }

        def update_step(key, state, detail=None):
            st.session_state.pipeline_steps[key] = state
            render_pipeline_status(status_placeholder)
            value = progress_values.get(key, 0)
            if state == "done":
                value = min(value + 0.08, 1.0)
            progress_bar.progress(value, text=f"{progress_labels.get(key, 'Working')}…")
            if detail:
                progress_detail.caption(detail)

        meeting = None
        try:
            progress_placeholder.info("Analysis is running. Progress will update here.")

            update_step("audio", "active")
            update_step("audio", "active", "Preparing audio from the selected video or file…")
            chunks = process_input(source)
            update_step("audio", "done")

            update_step("transcript", "active")
            update_step("transcript", "active", f"Starting transcription of {len(chunks)} audio chunk(s)…")
            def report_transcription_progress(message):
                update_step("transcript", "active", message)

            transcript = transcribe_all(chunks, language, progress_callback=report_transcription_progress)
            update_step("transcript", "done")

            # Save now so a later failure does not lose the transcript.
            meeting = new_meeting(source, language, transcript)
            save_meeting(meeting)

            update_step("title", "active")
            update_step("title", "active", "Asking Gemini to create a concise title…")
            meeting["title"] = generate_title(transcript)
            update_step("title", "done")

            update_step("summary", "active")
            update_step("summary", "active", "Asking Gemini to summarize the transcript…")
            meeting["summary"] = summarize(transcript)
            update_step("summary", "done")

            update_step("extract", "active")
            update_step("extract", "active", "Extracting action items with Gemini…")
            meeting["action_items"] = extract_action_items(transcript)
            update_step("extract", "active", "Extracting decisions with Gemini…")
            meeting["key_decisions"] = extract_key_decisions(transcript)
            update_step("extract", "active", "Extracting open questions with Gemini…")
            meeting["open_questions"] = extract_questions(transcript)
            update_step("extract", "done")
            save_meeting(meeting)

            update_step("rag", "active")
            update_step("rag", "active", "Preparing the transcript for question answering…")
            rag_chain = build_rag_chain(transcript, meeting["summary"])
            update_step("rag", "done")

            st.session_state.result = {**meeting, "rag_chain": rag_chain}
            progress_bar.empty()
            progress_detail.empty()
            progress_placeholder.success("Analysis complete.")

        except Exception as e:
            for k, _ in PIPELINE_STEPS:
                if st.session_state.pipeline_steps.get(k) == "active":
                    st.session_state.pipeline_steps[k] = "pending"
            render_pipeline_status(status_placeholder)
            progress_bar.empty()
            progress_detail.empty()
            progress_placeholder.error(f"Error: {e}")
            if meeting:
                save_meeting(meeting)
                st.info("The transcript was saved. Open it under Saved meetings in the sidebar to ask questions.")
            # Any click reruns the page, which shows the main page again.
            st.button("Back to start")

        toggle_lock.empty()

# ─── Saved Meetings ─────────────────────────────────────────────────────────────
# Rendered after the pipeline so a meeting analysed just now is already listed.
if st.session_state.result:
    if new_analysis_slot.button("New analysis", type="primary", use_container_width=True):
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {}
        st.rerun()

with st.sidebar:
    st.markdown('<div class="section-label">Saved meetings</div>', unsafe_allow_html=True)
    saved = {m["id"]: m for m in list_meetings()}
    if saved:
        selected_id = st.selectbox(
            "Saved meetings",
            list(saved),
            format_func=lambda meeting_id: markdown_to_plain_text(meeting_label(saved[meeting_id])),
            label_visibility="collapsed",
        )
        if st.button("Open", use_container_width=True):
            open_meeting(saved[selected_id])
    else:
        st.caption("Analysed meetings will appear here.")

# ─── Results: notes on the left, chat on the right ──────────────────────────────
if st.session_state.result:
    r = st.session_state.result

    st.markdown(
        f'<div><div class="page-title">{markdown_to_inline_html(r["title"])}</div>'
        f'<div class="page-meta">{meeting_details(r)}</div></div>',
        unsafe_allow_html=True,
    )

    notes_column, chat_column = st.columns([3, 2], gap="medium")

    with notes_column:
        note_card("Summary", r["summary"])
        note_card("Action items", r["action_items"])
        note_card("Key decisions", r["key_decisions"])
        note_card("Open questions", r["open_questions"])
        with st.expander("Full transcript", expanded=False):
            st.markdown(f'<div class="transcript-box">{safe_html(r["transcript"])}</div>', unsafe_allow_html=True)

    with chat_column, st.container(key="chat_panel"):
        st.markdown('<div class="panel-title">Ask about this video</div>', unsafe_allow_html=True)
        st.markdown(chat_log_html(st.session_state.chat_history), unsafe_allow_html=True)

        # The form lets Enter send the question, like the Send button.
        with st.form("chat_form", clear_on_submit=True, border=False):
            input_column, button_column = st.columns([4, 1], gap="small")
            with input_column:
                user_input = st.text_input("Your question", placeholder="Type a question", label_visibility="collapsed")
            with button_column:
                send_btn = st.form_submit_button("Send", type="primary", use_container_width=True)

        if send_btn and user_input.strip():
            # The rerun below removes this lock.
            st.markdown(LOCK_THEME_TOGGLE, unsafe_allow_html=True)
            with st.spinner("Thinking…"):
                answer = ask_question(r["rag_chain"], user_input.strip())
            st.session_state.chat_history.append({"role": "user",      "content": user_input.strip()})
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.rerun()

        if st.session_state.chat_history:
            if st.button("Clear chat"):
                st.session_state.chat_history = []
                st.rerun()
