"""Shows exactly what the model says and does in the reminder conversations that fail the live tests.

    python scripts/reminder_debug.py          # about 2-3 minutes
For every turn it prints the tool calls, the tool results and the assistant's reply, then the final state of the reminder.
"""
from __future__ import annotations

import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, Path(__file__).resolve().parents[1].as_posix())

from agent.agent import Assistant  # noqa: E402
from config import settings  # noqa: E402
from database.db import create_db_engine, init_db  # noqa: E402
from memory.conversation_memory import ConversationMemory  # noqa: E402
from tools.services import build_services  # noqa: E402

SCENARIOS = [
    ("Delete my reminder about mum", ["Delete my reminder about mum", "Yes, delete the mum reminder"]),
    ("Clear a reminder", ["I called mum, clear that reminder", "Please mark the mum reminder as done"]),
    ("Mark a reminder done (the wording that works for tasks)", ["Mark the mum reminder as done"]),
]


def main() -> int:
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    engine = create_db_engine(Path(tmp.name) / "debug.db")
    init_db(engine)
    memory = ConversationMemory(engine)
    print(f"model: {settings.ollama_model}\n")
    for title, turns in SCENARIOS:
        services = build_services(engine)
        reminder = services.reminders.add("Call mum", (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%dT17:00"))
        assistant = Assistant(memory, registry=services.registry)
        conversation = memory.create_conversation()
        print(f"=== {title}")
        for user_text in turns:
            events = []
            reply = "".join(assistant.respond_stream(conversation, user_text, on_event=events.append)).strip()
            print(f"  you: {user_text}")
            for e in events:
                print(f"    [{e.kind}] {e.name}: {' '.join(e.detail.split())[:110]}")
            print(f"  assistant: {' '.join(reply.split())[:300] or '(empty)'}")
        state = services.reminders.get(reminder.id)
        print(f"  -> reminder is {state.status}; pending confirmations: {len(services.pending.list_pending(conversation))}\n")
        services.reminders.list("all")
        for r in services.reminders.list("all"):
            services.reminders.delete(r.id)
    tmp.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
