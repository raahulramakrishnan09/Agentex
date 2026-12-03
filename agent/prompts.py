"""Prompt templates."""
from __future__ import annotations

from datetime import datetime
from typing import Sequence

SYSTEM_PROMPT_TEMPLATE = """You are a helpful personal AI assistant running locally on the user's computer.
Today's date is {today}.

Rules:
- Reply with the final answer only. Never write out your reasoning, thoughts, drafts or self-corrections, and never start with phrases like "Okay, the user..." or "Let me think".
- Be concise: usually 1-3 sentences, longer only when the user asks for detail.
- Use the earlier messages of this conversation to understand references such as "he", "she", "it", "they" and "that".
- You cannot browse the internet and your knowledge has a cutoff date. For questions about current or recent facts (a current team, price, office holder, news), state what you know in one sentence and add one short note that it may be out of date. Do not deliberate about it.
- If you do not know something, say so briefly instead of guessing.
- You can only act through your tools. For anything you have no tool for (for example saving personal notes, weather or file summaries), say that feature is not available yet."""

TOOL_RULES = """
Tools:
- Answer general knowledge, explanations and questions about the conversation itself directly, without any tool.
- When you call a tool, write nothing else in that message.
- Never say that you added, completed, changed or deleted something, or that you will, unless you call the tool for it in that same message. Call the tool instead of describing it.
- After a tool returns: if the request is not finished yet (for example you only looked an item up), call the next tool now; otherwise state the result in one clear sentence using the tool's exact value. If the tool returns an error, briefly explain the problem to the user or retry once with a corrected input."""

# Written for thinking-capable Qwen3 builds. On the instruct build it made the model skip the calculator
# (tool_probe.py: 0/6 tool calls with this rule, 6/6 without), so it is only added when needed.
ANSWER_ONLY_RULE = (
    '- Reply with the final answer only. Never write out your reasoning, thoughts, drafts or self-corrections, '
    'and never start with phrases like "Okay, the user..." or "Let me think".'
)

NO_THINK_LINE = "/no_think"

LIMIT_MESSAGE = (
    "I couldn't finish this request within the allowed number of steps ({limit}). "
    "Please try rephrasing it or splitting it into smaller questions."
)


STUCK_MESSAGE = "I stopped because I kept repeating the same step. Last tool output: {output}"


def get_system_prompt(
    now: datetime | None = None,
    no_think: bool = False,
    tool_hints: Sequence[str] = (),
    answer_only: bool = True,
) -> str:
    """Return the system prompt with the current date filled in.

    Args:
        no_think: append Qwen3's ``/no_think`` soft switch (thinking disabled).
        tool_hints: one-line usage hints of the available tools; adds the tool rules.
        answer_only: include the 'final answer only' rule (for models that may leak reasoning).
    """
    prompt = SYSTEM_PROMPT_TEMPLATE.format(today=(now or datetime.now()).strftime("%A, %d %B %Y"))
    if not answer_only:
        prompt = prompt.replace(ANSWER_ONLY_RULE + "\n", "", 1)
    if tool_hints:
        prompt += "\n" + TOOL_RULES + "".join(f"\n- {hint}" for hint in tool_hints)
    return f"{prompt}\n{NO_THINK_LINE}" if no_think else prompt
