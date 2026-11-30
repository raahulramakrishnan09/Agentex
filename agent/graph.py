"""The LangGraph agent.

    START -> agent --(tool calls?)--> tools -> agent -> ... -> END
                 |                       |
                 |                       +--(optional: all results are final)--> finalize -> END
                 +--(iteration limit)--> limit -> END
                 +--(identical call repeated)--> stuck -> END

* ``agent``    : one model turn (tools bound). Either a final answer or tool calls.
* ``tools``    : runs the requested tools through the registry; errors become tool messages.
* ``finalize`` : only with AGENT_DIRECT_TOOL_ANSWER=true; skips the second model call.
* ``limit``    : fixed, safe final message when the model keeps asking for tools.
* ``stuck``    : the model asked for a call it already made; stop instead of wasting model calls.
"""
from __future__ import annotations

import json
import time
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from agent.prompts import LIMIT_MESSAGE, STUCK_MESSAGE
from agent.state import AgentState
from agent.tool_parsing import extract_fallback_tool_calls
from config import Settings
from llm.ollama_client import invoke_chat
from tools.registry import ToolRegistry
from utils.logger import get_logger
from utils.metrics import RunCollector

logger = get_logger("agent.graph")

TOO_MANY_CALLS = "Error: too many tool calls were requested in one step; this one was skipped."


def _signature(call: dict[str, Any]) -> tuple[str, str]:
    return call["name"], json.dumps(call.get("args") or {}, sort_keys=True, default=str)


def _executed_calls(messages: list[Any]) -> dict[tuple[str, str], str]:
    """Map every tool call already executed in this run to the output it produced."""
    signatures: dict[str, tuple[str, str]] = {}
    outputs: dict[tuple[str, str], str] = {}
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            signatures[call["id"]] = _signature(call)
        if getattr(message, "type", "") == "tool" and message.tool_call_id in signatures:
            outputs[signatures[message.tool_call_id]] = message.content
    return outputs


def _latest_tool_messages(messages: list[Any]) -> list[Any]:
    """The ToolMessages answering the most recent AI message."""
    results: list[Any] = []
    for message in reversed(messages):
        if getattr(message, "type", "") == "tool":
            results.append(message)
        else:
            break
    return list(reversed(results))


def build_agent_graph(llm: Any, registry: ToolRegistry, cfg: Settings, collector: RunCollector | None = None):
    """Compile the agent graph for the given model, tools and settings."""
    model = llm.bind_tools(registry.openai_schemas()) if registry.names() else llm

    def agent_node(state: AgentState) -> dict[str, Any]:
        metrics = collector.current if collector else None
        ai = invoke_chat(model, state["messages"], cfg, metrics=metrics)
        if not ai.tool_calls:
            text, calls = extract_fallback_tool_calls(ai.content, registry.names())
            if calls or text != ai.content:
                ai = AIMessage(content=text, tool_calls=calls)
        logger.info(
            "Model turn %d: %d tool call(s), %d chars of text",
            state["iterations"] + 1, len(ai.tool_calls), len(ai.content),
        )
        return {"messages": [ai], "iterations": state["iterations"] + 1}

    def tools_node(state: AgentState) -> dict[str, Any]:
        metrics = collector.current if collector else None
        last = state["messages"][-1]
        results: list[ToolMessage] = []
        for index, call in enumerate(last.tool_calls):
            if index >= cfg.agent_max_tool_calls_per_turn:
                ok, content, pending_id = False, TOO_MANY_CALLS, None
            else:
                started = time.perf_counter()
                result = registry.execute(call["name"], call.get("args"))
                if metrics is not None:
                    metrics.tool_seconds += time.perf_counter() - started
                    metrics.tool_runs += 1
                ok, content, pending_id = result.ok, result.content, result.pending_action_id
                logger.info("Tool '%s' -> %s", call["name"], "ok" if ok else "error")
            results.append(
                ToolMessage(
                    content=content,
                    tool_call_id=call["id"],
                    name=call["name"],
                    additional_kwargs={"tool_ok": ok, "pending_action_id": pending_id},
                )
            )
        return {"messages": results}

    def finalize_node(state: AgentState) -> dict[str, Any]:
        outputs = [m.content for m in _latest_tool_messages(state["messages"])]
        return {"messages": [AIMessage(content="\n".join(outputs))]}

    def limit_node(state: AgentState) -> dict[str, Any]:
        logger.warning("Iteration limit (%d) reached", cfg.agent_max_iterations)
        return {"messages": [AIMessage(content=LIMIT_MESSAGE.format(limit=cfg.agent_max_iterations))]}

    def stuck_node(state: AgentState) -> dict[str, Any]:
        done = _executed_calls(state["messages"][:-1])
        outputs = [done[_signature(call)] for call in state["messages"][-1].tool_calls]
        logger.warning("The model repeated an identical tool call; stopping early")
        return {"messages": [AIMessage(content=STUCK_MESSAGE.format(output="; ".join(dict.fromkeys(outputs))))]}

    def route_after_agent(state: AgentState) -> str:
        calls = getattr(state["messages"][-1], "tool_calls", None)
        if not calls:
            return "end"
        if state["iterations"] >= cfg.agent_max_iterations:
            return "limit"
        done = _executed_calls(state["messages"][:-1])
        if all(_signature(call) in done for call in calls):
            return "stuck"
        return "tools"

    def route_after_tools(state: AgentState) -> str:
        if not cfg.agent_direct_tool_answer:
            return "agent"
        results = _latest_tool_messages(state["messages"])
        every_result_final = bool(results) and all(
            (m.additional_kwargs or {}).get("tool_ok", False) and registry.allows_direct_answer(m.name or "")
            for m in results
        )
        return "finalize" if every_result_final else "agent"

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("finalize", finalize_node)
    builder.add_node("limit", limit_node)
    builder.add_node("stuck", stuck_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent", route_after_agent, {"tools": "tools", "limit": "limit", "stuck": "stuck", "end": END}
    )
    builder.add_conditional_edges("tools", route_after_tools, {"agent": "agent", "finalize": "finalize"})
    builder.add_edge("finalize", END)
    builder.add_edge("limit", END)
    builder.add_edge("stuck", END)
    return builder.compile()
