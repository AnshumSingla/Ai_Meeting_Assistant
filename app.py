import streamlit as st
from html import escape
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
    page_title="AI Video Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

/* ── Root Variables ── */
:root {
    --bg: #0a0a0f;
    --surface: #111118;
    --surface-2: #1a1a25;
    --border: #2a2a3a;
    --accent: #7c3aed;
    --accent-glow: #9f67ff;
    --accent-2: #06b6d4;
    --text: #e8e8f0;
    --text-muted: #7070a0;
    --success: #10b981;
    --warning: #f59e0b;
    --danger: #ef4444;
}

/* ── Global Reset ── */
html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

.stApp {
    background: var(--bg) !important;
}

/* Animated grid background */
.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    background-image:
        linear-gradient(rgba(124, 58, 237, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(124, 58, 237, 0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

/* ── Headings ── */
h1, h2, h3, h4, h5, h6 {
    font-family: 'Syne', sans-serif !important;
    color: var(--text) !important;
}

/* ── Hero Title ── */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2rem, 5vw, 3.5rem);
    font-weight: 800;
    line-height: 1.1;
    margin: 0;
    background: linear-gradient(135deg, #ffffff 0%, var(--accent-glow) 50%, var(--accent-2) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: var(--text-muted);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-top: 0.5rem;
}

/* ── Cards ── */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}

.card:hover {
    border-color: var(--accent);
}

.card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: linear-gradient(180deg, var(--accent), var(--accent-2));
}

.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.card-content {
    font-size: 0.875rem;
    line-height: 1.7;
    color: var(--text);
}

/* ── Formatted model text (cards and chat) ── */
.rich-text p { margin: 0 0 0.6rem; font-size: inherit; line-height: inherit; }
.rich-text ul, .rich-text ol { margin: 0 0 0.6rem; padding-left: 1.4rem; }
.rich-text li { font-size: inherit; line-height: inherit; margin: 0 0 0.25rem; }
.rich-text li > ul, .rich-text li > ol { margin: 0.25rem 0 0; }
.rich-text > :last-child { margin-bottom: 0; }
.rich-text strong { font-weight: 700; color: var(--text); }
.rich-text h1, .rich-text h2, .rich-text h3,
.rich-text h4, .rich-text h5, .rich-text h6 { font-size: 1rem; margin: 0.4rem 0; padding: 0; }
.rich-text table { border-collapse: collapse; margin-bottom: 0.6rem; }
.rich-text th, .rich-text td { border: 1px solid var(--border); padding: 0.3rem 0.6rem; }
.rich-text pre { white-space: pre-wrap; }

/* ── Accent Badge ── */
.badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 4px;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

.badge-purple { background: rgba(124,58,237,0.2); color: var(--accent-glow); border: 1px solid rgba(124,58,237,0.3); }
.badge-cyan   { background: rgba(6,182,212,0.15); color: var(--accent-2);    border: 1px solid rgba(6,182,212,0.3); }
.badge-green  { background: rgba(16,185,129,0.15); color: var(--success);    border: 1px solid rgba(16,185,129,0.3); }

/* ── Input & Buttons ── */
.stTextInput > div > div > input,
.stSelectbox > div > div {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'JetBrains Mono', monospace !important;
}

.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(124,58,237,0.2) !important;
}

.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(135deg, var(--accent), #5b21b6) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.875rem !important;
    letter-spacing: 0.05em !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.2s !important;
    text-transform: uppercase !important;
}

.stButton > button:hover, .stFormSubmitButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(124,58,237,0.4) !important;
}

/* Secondary button */
.stButton > button[kind="secondary"] {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
}

/* ── Progress / Status ── */
.status-bar {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.75rem 1rem;
    background: var(--surface-2);
    border-radius: 8px;
    margin: 0.4rem 0;
    border: 1px solid var(--border);
    font-size: 0.8rem;
}

.status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}

.dot-active   { background: var(--success); box-shadow: 0 0 8px var(--success); animation: blink 1s ease-in-out infinite; }
.dot-done     { background: var(--success); box-shadow: 0 0 6px var(--success); }
.dot-pending  { background: var(--border); }

@keyframes blink {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.15; }
}

/* ── Chat ── */
.chat-container {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem;
    max-height: 420px;
    overflow-y: auto;
    margin-bottom: 1rem;
}

.chat-msg {
    margin-bottom: 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
}

.chat-label {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
}

.chat-bubble {
    display: inline-block;
    padding: 0.6rem 1rem;
    border-radius: 10px;
    font-size: 0.85rem;
    line-height: 1.6;
    max-width: 90%;
}

.user-label  { color: var(--accent-glow); }
.bot-label   { color: var(--accent-2); }

.user-bubble { background: rgba(124,58,237,0.15); border: 1px solid rgba(124,58,237,0.25); align-self: flex-end; }
.bot-bubble  { background: rgba(6,182,212,0.1);  border: 1px solid rgba(6,182,212,0.2);   align-self: flex-start; }

/* ── Divider ── */
hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 1.5rem 0 !important;
}

/* ── Transcript box ── */
.transcript-box {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.25rem;
    font-size: 0.82rem;
    line-height: 1.8;
    max-height: 300px;
    overflow-y: auto;
    color: var(--text-muted);
    white-space: pre-wrap;
    word-break: break-word;
}

/* ── Stale Streamlit elements ── */
.stProgress > div > div > div { background: var(--accent) !important; }
.stSpinner > div { border-top-color: var(--accent) !important; }
[data-testid="stMarkdownContainer"] p { color: var(--text) !important; }
label { color: var(--text-muted) !important; font-size: 0.8rem !important; }

/* scrollbar */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ──────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "chat_history": [],
    "processing": False,
    "pipeline_done": False,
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

PIPELINE_STEPS = [
    ("audio",      "🔊", "Audio Processing"),
    ("transcript", "📝", "Transcription"),
    ("title",      "🏷️", "Title Generation"),
    ("summary",    "📋", "Summarisation"),
    ("extract",    "🔍", "Extraction"),
    ("rag",        "🧠", "RAG Engine"),
]

def render_pipeline_status(placeholder):
    """Draw the status panel, replacing whatever the placeholder showed before."""
    steps = st.session_state.pipeline_steps
    if not steps:
        placeholder.empty()
        return
    bars = "".join(
        f'<div class="status-bar"><div class="status-dot {step_status(steps, key)}"></div>'
        f'<span>{icon} {label}</span></div>'
        for key, icon, label in PIPELINE_STEPS
    )
    placeholder.markdown(
        f'<div><hr><span class="badge badge-green">Pipeline Status</span>{bars}</div>',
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

# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hero-title" style="font-size:1.6rem">🎬 AI<br>Video</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Meeting Intelligence</div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<span class="badge badge-purple">Input</span>', unsafe_allow_html=True)
    input_method = st.radio("Input Source", ["YouTube URL", "Upload File"], horizontal=True)

    source = ""
    if input_method == "YouTube URL":
        source = st.text_input("YouTube URL", placeholder="https://youtube.com/watch?v=...")
    else:
        uploaded_file = st.file_uploader("Upload Audio / Video", type=["mp4", "mkv", "mp3", "wav", "m4a", "webm", "aac"])
        if uploaded_file is not None:
            import os
            os.makedirs("downloads", exist_ok=True)
            saved_path = os.path.join("downloads", os.path.basename(uploaded_file.name))
            with open(saved_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            source = saved_path

    language = st.selectbox("Language", ["english", "hinglish"], index=0)

    run_btn = st.button("⚡  Analyse", use_container_width=True)

    # No step can still be running when a new script run starts, so an
    # interrupted analysis must not leave a light blinking.
    st.session_state.pipeline_steps = {
        key: state for key, state in st.session_state.pipeline_steps.items() if state != "active"
    }
    status_placeholder = st.empty()
    render_pipeline_status(status_placeholder)

# ─── Main Area ──────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">AI Video Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Transcribe · Summarise · Chat with your meetings</div>', unsafe_allow_html=True)
st.markdown("---")

# ── Run Pipeline ────────────────────────────────────────────────────────────────
if run_btn:
    if not source.strip():
        st.error("Please provide a valid YouTube URL or upload a file.")
    else:
        st.session_state.pipeline_done = False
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
            progress_placeholder.info("⚙️ Analysis is running. Progress will update here.")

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
            st.session_state.pipeline_done = True
            progress_bar.progress(1.0, text="Analysis complete")
            progress_detail.empty()
            progress_placeholder.success("✅ Analysis complete!")

        except Exception as e:
            for k in ["audio","transcript","title","summary","extract","rag"]:
                if st.session_state.pipeline_steps.get(k) == "active":
                    st.session_state.pipeline_steps[k] = "pending"
            render_pipeline_status(status_placeholder)
            progress_bar.empty()
            progress_detail.empty()
            progress_placeholder.error(f"❌ Error: {e}")
            if meeting:
                save_meeting(meeting)
                st.info("The transcript was saved. Open it under Saved meetings in the sidebar to ask questions.")

# ── Saved Meetings ──────────────────────────────────────────────────────────────
# Rendered after the pipeline so a meeting analysed just now is already listed.
with st.sidebar:
    st.markdown("---")
    st.markdown('<span class="badge badge-cyan">Saved meetings</span>', unsafe_allow_html=True)
    saved = {m["id"]: m for m in list_meetings()}
    if saved:
        selected_id = st.selectbox(
            "Saved meetings",
            list(saved),
            format_func=lambda meeting_id: markdown_to_plain_text(meeting_label(saved[meeting_id])),
            label_visibility="collapsed",
        )
        if st.button("📂  Open", use_container_width=True):
            try:
                with st.spinner("Preparing the saved transcript for questions…"):
                    chosen = saved[selected_id]
                    rag_chain = build_rag_chain(chosen["transcript"], chosen.get("summary", ""))
                st.session_state.result = {**chosen, "rag_chain": rag_chain}
                st.session_state.chat_history = []
                st.session_state.pipeline_steps = saved_meeting_steps(chosen)
                st.session_state.pipeline_done = True
                st.rerun()
            except Exception as e:
                st.error(f"❌ Could not open the meeting: {e}")
    else:
        st.caption("Analysed meetings will appear here.")

# ── Results ──────────────────────────────────────────────────────────────────────
if st.session_state.result:
    r = st.session_state.result

    # Title banner
    st.markdown(f"""
    <div class="card">
        <div class="card-title">📌 Session Title</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:700;color:var(--text)">
            {markdown_to_inline_html(r['title'])}
        </div>
    </div>""", unsafe_allow_html=True)

    # Top row: summary + transcript
    col1, col2 = st.columns([3, 2], gap="medium")

    with col1:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">📋 Summary</div>
            <div class="card-content rich-text">{markdown_to_html(r['summary'])}</div>
        </div>""", unsafe_allow_html=True)

    with col2:
        with st.expander("📝 Full Transcript", expanded=False):
            st.markdown(f'<div class="transcript-box">{safe_html(r["transcript"])}</div>', unsafe_allow_html=True)

    # Second row: action items | decisions | questions
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">✅ Action Items</div>
            <div class="card-content rich-text">{markdown_to_html(r['action_items'])}</div>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">🔑 Key Decisions</div>
            <div class="card-content rich-text">{markdown_to_html(r['key_decisions'])}</div>
        </div>""", unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">❓ Open Questions</div>
            <div class="card-content rich-text">{markdown_to_html(r['open_questions'])}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── RAG Chat ──────────────────────────────────────────────────────────────
    st.markdown('<div style="font-family:\'Syne\',sans-serif;font-size:1.2rem;font-weight:700;margin-bottom:1rem">💬 Chat with your Meeting</div>', unsafe_allow_html=True)

    # Chat history display
    if st.session_state.chat_history:
        chat_html = '<div class="chat-container">'
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                chat_html += f"""
                <div class="chat-msg" style="align-items:flex-end">
                    <span class="chat-label user-label">You</span>
                    <div class="chat-bubble user-bubble">{safe_html(msg['content'])}</div>
                </div>"""
            else:
                chat_html += f"""
                <div class="chat-msg" style="align-items:flex-start">
                    <span class="chat-label bot-label">🤖 Assistant</span>
                    <div class="chat-bubble bot-bubble rich-text">{markdown_to_html(msg['content'])}</div>
                </div>"""
        chat_html += '</div>'
        st.markdown(chat_html, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="card" style="text-align:center;padding:2rem">
            <div style="font-size:2rem;margin-bottom:0.5rem">💬</div>
            <div style="color:var(--text-muted);font-size:0.85rem">Ask anything about your meeting transcript</div>
        </div>""", unsafe_allow_html=True)

    # Chat input. The form lets Enter send the question, like the Send button.
    with st.form("chat_form", clear_on_submit=True, border=False):
        chat_col1, chat_col2 = st.columns([5, 1], gap="small")
        with chat_col1:
            user_input = st.text_input("Your question", placeholder="What were the main decisions made?", label_visibility="collapsed")
        with chat_col2:
            send_btn = st.form_submit_button("Send →", use_container_width=True)

    if send_btn and user_input.strip():
        with st.spinner("Thinking…"):
            answer = ask_question(r["rag_chain"], user_input.strip())
        st.session_state.chat_history.append({"role": "user",      "content": user_input.strip()})
        st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()

    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat", type="secondary"):
            st.session_state.chat_history = []
            st.rerun()

else:
    # Empty state
    st.markdown("""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:5rem 2rem;text-align:center">
        <div style="font-size:4rem;margin-bottom:1rem">🎬</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.5rem;font-weight:700;color:var(--text);margin-bottom:0.5rem">
            Ready to Analyse
        </div>
        <div style="color:var(--text-muted);font-size:0.85rem;max-width:380px;line-height:1.7">
            Paste a YouTube URL or local file path in the sidebar, choose your language, and hit <strong>Analyse</strong> to get started.
        </div>
        <div style="margin-top:2rem;display:flex;gap:1rem;flex-wrap:wrap;justify-content:center">
            <span class="badge badge-purple">Transcription</span>
            <span class="badge badge-cyan">Summarisation</span>
            <span class="badge badge-green">RAG Chat</span>
        </div>
    </div>""", unsafe_allow_html=True)
