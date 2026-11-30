"""Shared test doubles (no Ollama, no SQLite, no LangGraph needed to import)."""
from dataclasses import dataclass, replace

from langchain_core.messages import AIMessage

from config import load_settings as _real_load_settings
from memory.conversation_memory import Message

ENV_VARS = (
    "OLLAMA_BASE_URL", "OLLAMA_MODEL", "OLLAMA_THINK", "OLLAMA_TEMPERATURE", "OLLAMA_NUM_CTX",
    "OLLAMA_TIMEOUT_SECONDS", "OLLAMA_NO_THINK_SUFFIX", "OLLAMA_REASONING_HOLD_CHARS", "OLLAMA_NUM_PREDICT",
    "OLLAMA_NUM_THREAD", "OLLAMA_KEEP_ALIVE", "MAX_HISTORY_MESSAGES", "HISTORY_TRIM_BLOCK", "MAX_HISTORY_CHARS",
    "AGENT_ENABLED", "AGENT_WARMUP", "AGENT_DIRECT_TOOL_ANSWER", "AGENT_MAX_ITERATIONS",
    "AGENT_MAX_TOOL_CALLS_PER_TURN", "ASSISTANT_DB_PATH", "LOG_LEVEL", "ASSISTANT_LOG_FILE",
)


def unit_settings():
    """Settings with every environment-sensitive value pinned, so unit tests ignore your shell/conda variables."""
    return replace(
        _real_load_settings(),
        ollama_model="qwen3:4b", ollama_think=False, ollama_no_think_suffix=True, reasoning_hold_chars=20000,
        ollama_num_predict=0, ollama_num_thread=0, ollama_num_ctx=4096, ollama_timeout_seconds=300,
        history_trim_block=6, max_history_messages=20, max_history_chars=6000, agent_enabled=True,
        agent_warmup=True, agent_direct_tool_answer=False, agent_max_iterations=5, agent_max_tool_calls_per_turn=4,
    )


def default_settings(monkeypatch):
    """The real defaults: all configuration variables removed first. Use only to test defaults."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return _real_load_settings()


def text_reply(text: str) -> AIMessage:
    return AIMessage(content=text)


def tool_reply(name: str, args: dict, content: str = "", call_id: str = "call_1") -> AIMessage:
    return AIMessage(content=content, tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


@dataclass
class _Chunk:
    content: str


class ScriptedToolLLM:
    """Stands in for ChatOllama. ``bind_tools`` returns itself; ``invoke`` pops scripted replies.

    A reply may be an AIMessage or an Exception (raised). With ``repeat_last`` the final
    reply is returned forever (used to provoke runaway loops).
    """

    def __init__(self, replies, repeat_last: bool = False):
        self.replies = list(replies)
        self.repeat_last = repeat_last
        self.calls: list[list] = []
        self.bound: list = []

    def bind_tools(self, tools):
        self.bound = tools
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        if not self.replies:
            raise AssertionError("The LLM was called more often than scripted.")
        reply = self.replies[0] if (self.repeat_last and len(self.replies) == 1) else self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def stream(self, messages):  # used only by the AGENT_ENABLED=false path
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        yield _Chunk(reply.content)


class FakeMemory:
    """In-memory stand-in for ConversationMemory."""

    def __init__(self):
        self.rows: list[Message] = []

    def add_message(self, conversation_id, role, content):
        self.rows.append(Message(len(self.rows) + 1, conversation_id, role, content, ""))

    def get_messages(self, conversation_id):
        return [m for m in self.rows if m.conversation_id == conversation_id]

    def get_recent_messages(self, conversation_id, limit):
        rows = [m for m in self.rows if m.conversation_id == conversation_id]
        return rows[-limit:] if limit > 0 else []


def ask(assistant, text, cid=1, events=None):
    callback = events.append if events is not None else None
    return "".join(assistant.respond_stream(cid, text, on_event=callback)).strip()


def make_engine(tmp_path):
    """A fresh SQLite database with the full schema."""
    from database.db import create_db_engine, init_db

    engine = create_db_engine(tmp_path / "phase3.db")
    init_db(engine)
    return engine
