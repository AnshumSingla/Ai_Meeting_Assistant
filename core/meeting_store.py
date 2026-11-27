"""Save analysed meetings as local JSON files so they can be reopened later."""

import json
import os
import uuid
from datetime import datetime
from pathlib import Path

# Anchored to the project folder, so it does not depend on where the app is started.
MEETINGS_DIR = Path(__file__).resolve().parent.parent / "meetings"

NOT_GENERATED = "Not generated: analysis stopped before this step."


def new_meeting(source: str, language: str, transcript: str) -> dict:
    """Create a record for a transcript. Analysis fields are filled in later."""
    now = datetime.now()
    return {
        "id": f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}",
        "created_at": now.isoformat(timespec="seconds"),
        "source": source,
        "language": language,
        "title": f"Untitled: {os.path.basename(source.rstrip('/'))}",
        "transcript": transcript,
        "summary": NOT_GENERATED,
        "action_items": NOT_GENERATED,
        "key_decisions": NOT_GENERATED,
        "open_questions": NOT_GENERATED,
    }


def save_meeting(meeting: dict) -> Path:
    """Write or overwrite a meeting file."""
    MEETINGS_DIR.mkdir(parents=True, exist_ok=True)
    path = MEETINGS_DIR / f"{meeting['id']}.json"
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(meeting, ensure_ascii=False, indent=2), encoding="utf-8")
    # Replace in one step so an interrupted save cannot leave a half-written file.
    os.replace(temp_path, path)
    return path


def list_meetings() -> list:
    """Return all readable saved meetings, newest first."""
    meetings = []
    for path in MEETINGS_DIR.glob("*.json"):
        try:
            meeting = json.loads(path.read_text(encoding="utf-8"))
            if meeting["transcript"] and meeting["title"] and meeting["created_at"]:
                meetings.append(meeting)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Skipping unreadable meeting file {path.name}: {error}")
    return sorted(meetings, key=lambda m: m["created_at"], reverse=True)


def meeting_label(meeting: dict) -> str:
    return f"{meeting['title']} ({meeting['created_at'][:16].replace('T', ' ')})"
