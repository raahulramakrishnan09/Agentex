"""The assistant: persisted conversation + (Phase 2) a LangGraph tool-using agent.

``Assistant.respond_stream`` keeps the Phase 1 signature (it yields reply text and
saves both turns on success). With ``AGENT_ENABLED=false`` it behaves exactly like
Phase 1 (plain streaming chat, no tools, LangGraph not even imported).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from agent.prompts import LIMIT_MESSAGE, get_system_prompt
from config import Settings, settings
from llm.ollama_client import (
    OllamaUnavailableError,
    apply_no_think,
    build_chat_model,
    invoke_chat,
    may_reason,
    no_think_enabled,
    stream_chat,
)
from memory.conversation_memory import ConversationMemory, Message
from tools import ToolRegistry, default_registry
from utils.context import current_conversation
from utils.logger import get_logger
from utils.metrics import ModelCall, RunCollector, RunMetrics

logger = get_logger("agent")

WARMUP_TEXT = "Reply with the single word OK."


class AgentError(Exception):
    """Raised when the agent fails for a reason other than the model being unavailable."""


@dataclass(frozen=True)
class AgentEvent:
    """Progress notification for the UI. Never contains reasoning or prompts."""

    kind: str     # "tool_call" | "tool_result" | "tool_error" | "confirmation"
    name: str
    detail: str
    action_id: int | None = None   # for "confirmation": the pending action awaiting a human decision


def _to_langchain(messages: list[Message], cfg: Settings = settings) -> list[BaseMessage]:
    """Convert stored messages to LangChain messages.

    Earlier user turns get the same ``/no_think`` switch as the current one, so the
    whole prompt consistently asks for answer-only replies (stored text stays clean).
    """
    converted: list[BaseMessage] = []
    for msg in messages:
        if msg.role == "user":
            converted.append(HumanMessage(content=apply_no_think(msg.content, cfg)))
        elif msg.role == "assistant":
            converted.append(AIMessage(content=msg.content))
        # system/tool rows are never replayed
    return converted


def _select_history(messages: list[Message], cfg: Settings) -> list[Message]:
    """Choose which stored messages go into the prompt.

    Same ceilings as before (``max_history_messages`` and ``max_history_chars``), but the
    start of the window only moves in steps of ``history_trim_block`` messages. A sliding
    window changes the *beginning* of the prompt every turn, which forces Ollama to
    re-evaluate the whole history; a window that moves in steps keeps the prompt prefix
    identical for several turns so Ollama's prompt cache can be reused. With
    ``history_trim_block=1`` this is the exact sliding window. The result never starts
    with an assistant message.
    """
    count = len(messages)
    suffix_chars = [0] * (count + 1)
    for index in range(count - 1, -1, -1):
        suffix_chars[index] = suffix_chars[index + 1] + len(messages[index].content)
    start = 0
    while start < count and (
        count - start > cfg.max_history_messages or suffix_chars[start] > cfg.max_history_chars
    ):
        start += max(1, cfg.history_trim_block)
    kept = messages[min(start, count):]
    while kept and kept[0].role != "user":
        kept = kept[1:]
    return kept


def _summarise_args(args: Any, limit: int = 120) -> str:
    if isinstance(args, dict):
        text = ", ".join(f"{key}={value}" for key, value in args.items())
    else:
        text = str(args)
    return text if len(text) <= limit else text[: limit - 1] + "…"


class Assistant:
    """Chat assistant with per-conversation memory and optional tool use."""

    def __init__(
        self,
        memory: ConversationMemory,
        llm: Any = None,
        cfg: Settings = settings,
        registry: ToolRegistry | None = None,
    ) -> None:
        self._memory = memory
        self._cfg = cfg
        self._llm = llm if llm is not None else build_chat_model(cfg)
        self._registry = registry if registry is not None else default_registry()
        self._graph: Any = None
        self._collector = RunCollector()
        # Warm-up only needs the model loaded and the prompt prefix read, never a generated answer.
        # Same load options as the real model (num_ctx etc.), but at most one output token.
        self._warmup_llm = build_chat_model(replace(cfg, ollama_num_predict=1)) if llm is None else None

    # -- public API ----------------------------------------------------
    def respond_stream(
        self,
        conversation_id: int,
        user_text: str,
        on_event: Callable[[AgentEvent], None] | None = None,
        on_metrics: Callable[[RunMetrics], None] | None = None,
    ) -> Iterator[str]:
        """Yield the reply to ``user_text`` and persist both turns on success.

        Nothing is saved if the model fails, so history never contains a user
        message without an answer. Tool traces are not stored, only the final text.

        Args:
            on_event: optional callback for tool progress (used by the UI).
            on_metrics: optional callback with timing/call-count metrics once the reply is saved.

        Raises:
            ValueError: for empty input.
            OllamaUnavailableError: if the model cannot answer.
            AgentError: if the agent fails unexpectedly.
            DatabaseError: if history cannot be read or saved.
        """
        text = user_text.strip()
        if not text:
            raise ValueError("Please enter a message.")

        started = time.perf_counter()
        use_agent = self._cfg.agent_enabled
        history = _select_history(self._memory.get_messages(conversation_id), self._cfg)
        prompt = self._build_prompt(history, text)

        logger.info("Conversation %s: user message (%d chars, agent=%s)", conversation_id, len(text), use_agent)
        metrics = self._collector.begin()
        current_conversation.set(conversation_id)  # tools that need the conversation read it from here
        try:
            source = self._run_agent(prompt, on_event) if use_agent else stream_chat(self._llm, prompt, self._cfg)
            parts: list[str] = []
            for piece in source:
                parts.append(piece)
                yield piece
            if not use_agent:  # plain chat: one model call, timing only
                metrics.calls.append(ModelCall(seconds=time.perf_counter() - started))

            reply = "".join(parts).strip()
            if not reply:
                reply = "(The model returned an empty response.)"
            self._memory.add_message(conversation_id, "user", text)
            self._memory.add_message(conversation_id, "assistant", reply)
            metrics.total_seconds = time.perf_counter() - started
        finally:
            self._collector.end()
            current_conversation.set(None)
        logger.info("Conversation %s: reply saved (%d chars) | %s", conversation_id, len(reply), metrics.summary())
        if on_metrics is not None:
            on_metrics(metrics)

    def warm_up(self) -> bool:
        """Load the model and evaluate the fixed start of the prompt (system prompt + tools).

        Run once at app start so the first real question does not pay for loading the
        model and processing the static prompt prefix. Saves nothing and never raises.
        """
        try:
            prompt = self._build_prompt([], WARMUP_TEXT)
            base = self._warmup_llm if self._warmup_llm is not None else self._llm
            if self._cfg.agent_enabled and self._registry.names():
                model = base.bind_tools(self._registry.openai_schemas())
            else:
                model = base
            if self._cfg.agent_enabled:
                self._get_graph()  # compile the graph now, not during the first question
            started = time.perf_counter()
            invoke_chat(model, prompt, self._cfg, mark_truncation=False)
            logger.info("Model warm-up finished in %.1fs", time.perf_counter() - started)
            return True
        except Exception as exc:  # noqa: BLE001 - warm-up is best effort
            logger.warning("Model warm-up skipped: %s", exc)
            return False

    def _build_prompt(self, history: list[Message], text: str) -> list[BaseMessage]:
        use_agent = self._cfg.agent_enabled
        prompt: list[BaseMessage] = [
            SystemMessage(
                content=get_system_prompt(
                    no_think=no_think_enabled(self._cfg),
                    tool_hints=self._registry.usage_hints() if use_agent else (),
                    answer_only=may_reason(self._cfg),
                )
            )
        ]
        prompt += _to_langchain(history, self._cfg)
        # The /no_think switch goes only to the model; the saved message stays clean.
        prompt.append(HumanMessage(content=apply_no_think(text, self._cfg)))
        return prompt

    # -- agent path ----------------------------------------------------
    def _get_graph(self) -> Any:
        if self._graph is None:
            from agent.graph import build_agent_graph  # lazy: Phase 1 chat works without LangGraph

            self._graph = build_agent_graph(self._llm, self._registry, self._cfg, self._collector)
        return self._graph

    def _run_agent(
        self, prompt: list[BaseMessage], on_event: Callable[[AgentEvent], None] | None
    ) -> Iterator[str]:
        graph = self._get_graph()
        limit = self._cfg.agent_max_iterations
        config = {"recursion_limit": max(25, 4 * limit + 10)}
        try:
            for update in graph.stream({"messages": prompt, "iterations": 0}, config=config, stream_mode="updates"):
                for node, output in update.items():
                    yield from self._handle_update(node, output, on_event)
        except OllamaUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            if type(exc).__name__ == "GraphRecursionError":
                logger.warning("LangGraph recursion limit reached")
                yield LIMIT_MESSAGE.format(limit=limit)
                return
            logger.exception("Agent failed")
            raise AgentError(f"The agent failed unexpectedly: {exc}") from exc

    @staticmethod
    def _handle_update(
        node: str, output: Any, on_event: Callable[[AgentEvent], None] | None
    ) -> Iterator[str]:
        messages = output.get("messages", []) if isinstance(output, dict) else []
        if isinstance(messages, BaseMessage):
            messages = [messages]
        for message in messages:
            kind = getattr(message, "type", "")
            if kind == "ai":
                calls = getattr(message, "tool_calls", None) or []
                if calls:
                    # Any text written alongside a tool call is a preamble: dropped, never shown or saved.
                    for call in calls:
                        if on_event:
                            on_event(AgentEvent("tool_call", call["name"], _summarise_args(call.get("args"))))
                elif message.content:
                    yield message.content
            elif kind == "tool" and on_event:
                extra = getattr(message, "additional_kwargs", None) or {}
                if extra.get("pending_action_id"):
                    on_event(AgentEvent("confirmation", message.name or "tool", message.content, extra["pending_action_id"]))
                else:
                    ok = extra.get("tool_ok", True)
                    on_event(AgentEvent("tool_result" if ok else "tool_error", message.name or "tool", message.content))
