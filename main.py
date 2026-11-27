from dotenv import load_dotenv
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question
from core.meeting_store import new_meeting, save_meeting, list_meetings, meeting_label


load_dotenv()

def run_pipeline(source :str, language :str = "english") -> dict:
    print("starting AI Video Assistant")

    chunks = process_input(source)

    transcript = transcribe_all(chunks,language)
    print(f"raw transcription (first 300 characters ) {transcript[:300]}")

    # Save now so a later failure does not lose the transcript.
    meeting = new_meeting(source, language, transcript)
    save_meeting(meeting)

    try:
        meeting["title"] = generate_title(transcript)

        meeting["summary"] = summarize(transcript)

        meeting["action_items"] = extract_action_items(transcript)

        meeting["key_decisions"] = extract_key_decisions(transcript)
        meeting["open_questions"] = extract_questions(transcript)
    finally:
        save_meeting(meeting)

    rag_chain = build_rag_chain(transcript, meeting["summary"])

    return {**meeting, "rag_chain": rag_chain}

def choose_saved_meeting():
    """Return a saved meeting picked by the user, or None to analyse a new one."""
    meetings = list_meetings()
    if not meetings:
        return None

    print("Saved meetings:")
    for number, meeting in enumerate(meetings, start=1):
        print(f"  {number}. {meeting_label(meeting)}")

    while True:
        choice = input("Enter a number to reopen one, or press Enter for a new video: ").strip()
        if not choice:
            return None
        if choice.isdecimal() and 1 <= int(choice) <= len(meetings):
            return meetings[int(choice) - 1]
        print("Invalid choice.")

if __name__ == "__main__":
    # CLI entry point
    saved = choose_saved_meeting()
    if saved:
        result = {**saved, "rag_chain": build_rag_chain(saved["transcript"], saved.get("summary", ""))}
    else:
        source = input("Enter YouTube URL or local file path: ").strip()
        language = input("Language (english/hinglish): ").strip() or "english"
        result = run_pipeline(source, language)

    print("\n" + "=" * 60)
    print(f"📌 Title: {result['title']}")
    print(f"\n📋 Summary:\n{result['summary']}")
    print(f"\n✅ Action Items:\n{result['action_items']}")
    print(f"\n🔑 Key Decisions:\n{result['key_decisions']}")
    print(f"\n❓ Open Questions:\n{result['open_questions']}")
    print("=" * 60)

    # Phase 2 — Chat with your meeting via RAG
    print("\n💬 Chat with your meeting (type 'exit' to quit)\n")
    rag_chain = result["rag_chain"]
    while True:
        question = input("You: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            print("👋 Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(rag_chain, question)
        print(f"\n🤖 Assistant: {answer}\n")
