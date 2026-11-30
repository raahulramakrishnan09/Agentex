"""Which conversation the current request belongs to (per thread).

Tools do not receive the conversation id as an argument; actions that need it
(such as pending deletions) read it from here. ``Assistant`` sets it for the
duration of every request. Streamlit runs each session on its own thread, so
the value is thread-local.
"""
from __future__ import annotations

import threading


class ConversationContext:
    def __init__(self) -> None:
        self._local = threading.local()

    def set(self, conversation_id: int | None) -> None:
        self._local.conversation_id = conversation_id

    def get(self) -> int | None:
        return getattr(self._local, "conversation_id", None)


current_conversation = ConversationContext()
