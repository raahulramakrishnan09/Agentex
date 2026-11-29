"""Does the model call the calculator when it should, and only then? Runs on your real model (about a minute).

    python scripts/tool_probe.py             # add --repeat 2 for more samples
Compares system prompts: the current one, a minimal one, tool rules first, the current one with each single rule
removed (to find which rule stops the model from calling the tool), and none at all (about 8 variants, ~6 minutes).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, Path(__file__).resolve().parents[1].as_posix())

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from agent.prompts import TOOL_RULES, get_system_prompt  # noqa: E402
from datetime import datetime  # noqa: E402
from config import settings  # noqa: E402
from llm.ollama_client import apply_no_think, build_chat_model, invoke_chat, may_reason, no_think_enabled  # noqa: E402
from tools import default_registry  # noqa: E402

NEEDS_TOOL = ["Calculate 15% of 8500", "What is 1250 + 3750?", "Calculate 20% of 5000 and add 750",
              "What is 37 * 12?", "18% of 2450", "(1250 + 3750) / 4"]
NO_TOOL = ["Who is Cristiano Ronaldo?", "Explain what an AI agent is", "What year did World War 2 end?",
           "Which planet is the largest?"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    registry = default_registry()
    model = build_chat_model().bind_tools(registry.openai_schemas())
    switch = no_think_enabled(settings)
    hints = registry.usage_hints()
    tool_block = TOOL_RULES + "".join(f"\n- {hint}" for hint in hints)
    today = datetime.now().strftime("%A, %d %B %Y")
    base_lines = get_system_prompt(answer_only=may_reason(settings)).split("\n")  # the rules exactly as the app sends them
    rule_lines = [line for line in base_lines if line.startswith("- ")]

    def assemble(lines: list[str], tools_first: bool = False) -> str:
        base = "\n".join(lines)
        return (tool_block.strip() + "\n\n" + base) if tools_first else (base + "\n" + tool_block)

    variants = {
        "current app prompt": get_system_prompt(no_think=switch, tool_hints=hints, answer_only=may_reason(settings)),
        "OLD prompt (with the answer-only rule)": get_system_prompt(no_think=switch, tool_hints=hints, answer_only=True),
        "minimal: one line + tool rules": f"You are a helpful personal AI assistant. Today's date is {today}.\n" + tool_block,
        "tool rules FIRST, then rules": assemble(base_lines, tools_first=True),
    }
    for rule in rule_lines:  # leave-one-out: which single rule makes the model skip the tool?
        variants[f"without: {rule[2:52]}..."] = assemble([line for line in base_lines if line != rule])
    variants["no system prompt"] = None
    print(f"model: {settings.ollama_model}\n")
    for name, system in variants.items():
        hits, false_hits, seconds, misses = 0, 0, 0.0, []
        for _ in range(max(1, args.repeat)):
            for text, expected in [(t, True) for t in NEEDS_TOOL] + [(t, False) for t in NO_TOOL]:
                messages = ([SystemMessage(content=system)] if system else []) + [HumanMessage(content=apply_no_think(text, settings))]
                started = time.perf_counter()
                called = bool(invoke_chat(model, messages, settings).tool_calls)
                seconds += time.perf_counter() - started
                if expected and called:
                    hits += 1
                elif expected:
                    misses.append(text)
                elif called:
                    false_hits += 1
                    misses.append(f"(wrongly used a tool) {text}")
        runs = max(1, args.repeat)
        total = runs * (len(NEEDS_TOOL) + len(NO_TOOL))
        print(f"{name:<62} calculator used when needed: {hits}/{runs * len(NEEDS_TOOL)} | "
              f"used when NOT needed: {false_hits}/{runs * len(NO_TOOL)} | avg {seconds / total:.1f}s per call")
        for miss in dict.fromkeys(misses):
            print(f"    miss: {miss}")
    return 0


if __name__ == "__main__":
    sys.exit(main())