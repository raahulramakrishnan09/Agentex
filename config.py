"""Centralised configuration.

Every adjustable setting lives here and can be overridden with an environment
variable, so no machine-specific values are hard-coded anywhere else.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _get_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    ollama_base_url: str
    ollama_model: str
    ollama_think: bool          # Qwen3 "thinking" mode; slow on CPU, so off by default
    ollama_temperature: float
    ollama_num_ctx: int         # context window; keep modest for 16 GB RAM
    ollama_timeout_seconds: int
    ollama_no_think_suffix: bool  # append /no_think to Qwen3 prompts while thinking is off
    reasoning_hold_chars: int   # max chars held back to catch reasoning; default ~ a whole reply (0 = stream immediately)
    ollama_num_predict: int     # max tokens per model turn (0 = unlimited). Only safe with a model that does not reason
    ollama_num_thread: int      # CPU threads for inference (0 = Ollama default)
    ollama_keep_alive: str      # how long Ollama keeps the model in RAM after a reply
    max_history_messages: int   # how many past messages are sent to the model
    history_trim_block: int     # history window start moves in steps of this many messages (1 = exact sliding)
    max_history_chars: int      # character budget for history (keeps prompt inside the context window)
    agent_enabled: bool         # False = Phase 1 plain chat (no tools, no LangGraph)
    agent_warmup: bool          # preload the model and the fixed prompt prefix at app start
    agent_direct_tool_answer: bool  # return a successful direct-answer tool result without a 2nd model call
    agent_max_iterations: int   # max model calls per request (loop protection)
    agent_max_tool_calls_per_turn: int
    db_path: Path
    log_level: str
    log_file: Path


def load_settings() -> Settings:
    """Build settings from environment variables, falling back to defaults."""
    data_dir = BASE_DIR / "data"
    return Settings(
        ollama_base_url=_get_str("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        # ollama_model=_get_str("OLLAMA_MODEL", "qwen3:4b"),
        ollama_model=_get_str("OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M"),
        ollama_think=_get_bool("OLLAMA_THINK", False),
        ollama_temperature=_get_float("OLLAMA_TEMPERATURE", 0.5),
        ollama_num_ctx=_get_int("OLLAMA_NUM_CTX", 4096),
        ollama_timeout_seconds=_get_int("OLLAMA_TIMEOUT_SECONDS", 300),
        ollama_no_think_suffix=_get_bool("OLLAMA_NO_THINK_SUFFIX", True),
        reasoning_hold_chars=_get_int("OLLAMA_REASONING_HOLD_CHARS", 20000),
        ollama_num_predict=max(0, _get_int("OLLAMA_NUM_PREDICT", 0)),
        ollama_num_thread=max(0, _get_int("OLLAMA_NUM_THREAD", 0)),
        ollama_keep_alive=_get_str("OLLAMA_KEEP_ALIVE", "30m"),
        max_history_messages=_get_int("MAX_HISTORY_MESSAGES", 20),
        history_trim_block=max(1, _get_int("HISTORY_TRIM_BLOCK", 6)),
        max_history_chars=_get_int("MAX_HISTORY_CHARS", 6000),
        agent_enabled=_get_bool("AGENT_ENABLED", True),
        agent_warmup=_get_bool("AGENT_WARMUP", True),
        agent_direct_tool_answer=_get_bool("AGENT_DIRECT_TOOL_ANSWER", False),
        agent_max_iterations=max(1, _get_int("AGENT_MAX_ITERATIONS", 5)),
        agent_max_tool_calls_per_turn=max(1, _get_int("AGENT_MAX_TOOL_CALLS_PER_TURN", 4)),
        db_path=Path(_get_str("ASSISTANT_DB_PATH", str(data_dir / "assistant.db"))),
        log_level=_get_str("LOG_LEVEL", "INFO").upper(),
        log_file=Path(_get_str("ASSISTANT_LOG_FILE", str(data_dir / "assistant.log"))),
    )


settings = load_settings()
