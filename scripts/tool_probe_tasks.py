"""Does the model pick the RIGHT tool among all 11 (calculator, tasks, reminders)? Runs on your real model.

    python scripts/tool_probe_tasks.py              # one pass, about 2-3 minutes with a non-reasoning model
    python scripts/tool_probe_tasks.py --repeat 2   # more samples
Prints, per prompt, the tool the model chose (or "-" for none) and whether that is what we expect.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, Path(__file__).resolve().parents[1].as_posix())

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from agent.prompts import get_system_prompt  # noqa: E402
from config import settings  # noqa: E402
from database.db import create_db_engine, init_db  # noqa: E402
from llm.ollama_client import apply_no_think, build_chat_model, invoke_chat, may_reason, no_think_enabled  # noqa: E402
from tools.services import build_services  # noqa: E402

CASES = [  # (prompt, expected tool or None)
    ("Add a task to buy milk tomorrow", "create_task"),
    ("Remind me to call mum tomorrow at 5pm", "create_reminder"),
    ("Remind me in 2 hours to stretch", "create_reminder"),
    ("What tasks do I have?", "list_tasks"),
    ("Show my overdue tasks", "list_tasks"),
    ("What reminders do I have coming up?", "list_reminders"),
    ("Mark the milk task as done", "complete_task"),
    ("I called mum, clear that reminder", "complete_reminder"),
    ("Change the milk task to oat milk", "update_task"),
    ("Move my mum reminder to 6pm tomorrow", "update_reminder"),
    ("Delete the milk task", "delete_task"),
    ("Delete my reminder about mum", "delete_reminder"),
    ("Calculate 15% of 8500", "calculator"),
    ("What is 37 * 12?", "calculator"),
    ("Who is Cristiano Ronaldo?", None),
    ("Give me tips for organising my week", None),
    ("What year did World War 2 end?", None),
    ("Explain what a reminder app is", None),
]

# Looking the item up first is a valid first step when the user only describes it: the agent then makes a second call.
LIST_FIRST_OK = {
    "complete_task": "list_tasks", "update_task": "list_tasks", "delete_task": "list_tasks",
    "complete_reminder": "list_reminders", "update_reminder": "list_reminders", "delete_reminder": "list_reminders",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    engine = create_db_engine(Path(tmp.name) / "probe.db")
    init_db(engine)
    services = build_services(engine)
    model = build_chat_model().bind_tools(services.registry.openai_schemas())
    system = get_system_prompt(no_think=no_think_enabled(settings), tool_hints=services.registry.usage_hints(), answer_only=may_reason(settings))
    print(f"model: {settings.ollama_model} | tools: {len(services.registry.names())} | system prompt: {len(system)} chars\n")

    correct, total, seconds, confusion, via_list = 0, 0, 0.0, Counter(), 0
    for _ in range(max(1, args.repeat)):
        for prompt, expected in CASES:
            started = time.perf_counter()
            calls = invoke_chat(model, [SystemMessage(content=system), HumanMessage(content=apply_no_think(prompt, settings))], settings).tool_calls
            seconds += time.perf_counter() - started
            chosen = calls[0]["name"] if calls else None
            lists_first = expected in LIST_FIRST_OK and chosen == LIST_FIRST_OK[expected]
            ok = chosen == expected or lists_first
            correct, total, via_list = correct + ok, total + 1, via_list + lists_first
            if not ok:
                confusion[(expected, chosen)] += 1
            label = "MISS" if not ok else ("OK* " if lists_first else "OK  ")
            print(f"{label} {prompt:<46} expected {expected or '-':<18} got {chosen or '-'}")
    print(f"\ncorrect tool: {correct}/{total} | avg {seconds / total:.1f}s per call")
    print(f"OK* = looked the item up first ({via_list}x); the agent then acts on the list, at the cost of one extra model call.")
    for (expected, chosen), count in confusion.most_common():
        print(f"  expected {expected or 'no tool'} but got {chosen or 'no tool'}: {count}x")
    tmp.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
