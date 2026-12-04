"""Why does the model skip task/reminder tools? Compares prompt variants on the REAL model and prints what it said instead.

    python scripts/tool_probe_bisect.py          # about 8 minutes on CPU with the instruct build
Each variant removes one suspect piece of wording. A variant that scores clearly higher than "current" points at the cause.
A line starting "[edit not applied]" means the text to remove was not found (then that variant is not a real test).
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, Path(__file__).resolve().parents[1].as_posix())

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from agent.prompts import NO_THINK_LINE, TOOL_RULES, get_system_prompt  # noqa: E402
from config import settings  # noqa: E402
from database.db import create_db_engine, init_db  # noqa: E402
from llm.ollama_client import apply_no_think, build_chat_model, invoke_chat, may_reason, no_think_enabled  # noqa: E402
from tools.services import build_services  # noqa: E402

CASES = [
    ("What tasks do I have?", "list_tasks"),
    ("I called mum, clear that reminder", "complete_reminder"),
    ("Change the milk task to oat milk", "update_task"),
    ("Move my mum reminder to 6pm tomorrow", "update_reminder"),
    ("Delete the milk task", "delete_task"),
    ("Delete my reminder about mum", "delete_reminder"),
    ("Add a task to buy milk tomorrow", "create_task"),       # positive control
    ("Who is Cristiano Ronaldo?", None),                      # negative controls
    ("Explain what a reminder app is", None),
]
RULE = ("- You can only act through your tools. For anything you have no tool for (for example saving personal notes, "
        "weather or file summaries), say that feature is not available yet.\n")
CONFIRM_HINT = " Deleting needs the user to confirm in the app."
LOOKUP_HINT = " Refer to a task by its number or part of its title; do not call list_tasks first just to look up a task."
CONFIRM_DESC = " The user must confirm in the app before anything is deleted."

# name -> (edits to the system prompt, edits to the tool descriptions, prompt style)
VARIANTS = {
    "current": ([], [], "app"),
    "without the 'You can only act through your tools' rule": ([(RULE, "")], [], "app"),
    "without 'Deleting needs the user to confirm' wording": ([(CONFIRM_HINT, "")], [(CONFIRM_DESC, "")], "app"),
    "without the 'do not call list_tasks first' sentence": ([(LOOKUP_HINT, "")], [], "app"),
    "all three removed": ([(RULE, ""), (CONFIRM_HINT, ""), (LOOKUP_HINT, "")], [(CONFIRM_DESC, "")], "app"),
    "minimal prompt + current tool text": ([], [], "minimal"),
    "no system prompt (control)": ([], [], "none"),
}


def edit(text: str, edits: list[tuple[str, str]]) -> str:
    for old, new in edits:
        if old not in text:
            print(f"    [edit not applied] {old.strip()[:70]}...")
        text = text.replace(old, new)
    return text


def main() -> int:
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    engine = create_db_engine(Path(tmp.name) / "bisect.db")
    init_db(engine)
    registry = build_services(engine).registry
    hints = registry.usage_hints()
    today = datetime.now().strftime("%A, %d %B %Y")
    switch = no_think_enabled(settings)
    print(f"model: {settings.ollama_model} | {len(CASES)} prompts x {len(VARIANTS)} variants\n")

    for name, (system_edits, schema_edits, style) in VARIANTS.items():
        print(f"== {name}")
        if style == "app":
            system = get_system_prompt(no_think=switch, tool_hints=hints, answer_only=may_reason(settings))
        elif style == "minimal":
            system = f"You are a helpful personal AI assistant. Today's date is {today}.\n" + TOOL_RULES + "".join(f"\n- {h}" for h in hints)
            system += f"\n{NO_THINK_LINE}" if switch else ""
        else:
            system = None
        system = edit(system, system_edits) if system else None
        schemas = json.loads(edit(json.dumps(registry.openai_schemas()), schema_edits))
        model = build_chat_model().bind_tools(schemas)

        correct, seconds = 0, 0.0
        for prompt, expected in CASES:
            messages = ([SystemMessage(content=system)] if system else []) + [HumanMessage(content=apply_no_think(prompt, settings))]
            started = time.perf_counter()
            reply = invoke_chat(model, messages, settings)
            seconds += time.perf_counter() - started
            chosen = reply.tool_calls[0]["name"] if reply.tool_calls else None
            ok = chosen == expected
            correct += ok
            if not ok:
                said = " ".join(reply.content.split())[:150] or "(no text)"
                print(f"   MISS {prompt!r}: wanted {expected or 'no tool'}, got {chosen or 'no tool'}\n        model said: {said}")
        print(f"   -> {correct}/{len(CASES)} correct, avg {seconds / len(CASES):.1f}s per call\n")
    tmp.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
