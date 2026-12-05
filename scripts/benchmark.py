"""Benchmark Agentex on YOUR machine: model time vs tool time vs overhead, calls and tokens per request.

Typical before/after comparison (PowerShell / Anaconda Prompt, same prompts, same model):

    set AGENT_WARMUP=false & set OLLAMA_NUM_PREDICT=0 & set HISTORY_TRIM_BLOCK=1
    python scripts/benchmark.py --label before --out before.json
    set AGENT_WARMUP=true & set OLLAMA_NUM_PREDICT=512 & set HISTORY_TRIM_BLOCK=6
    python scripts/benchmark.py --label after --out after.json
    python scripts/benchmark.py --compare before.json after.json

Other options:  --repeat N (median of N runs)   --dry-run (plumbing check with a fake model; numbers are NOT real)
Restart Ollama between labelled runs if you want a cold start for each (the first request loads the model).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, Path(__file__).resolve().parents[1].as_posix())

from agent.agent import Assistant  # noqa: E402
from config import settings  # noqa: E402

GROUPS = [
    ("direct", ["Who is Cristiano Ronaldo?"]),
    ("direct (long answer)", ["Explain what an AI agent is"]),
    ("calculator", ["Calculate 15% of 8500"]),
    ("calculator", ["What is 1250 + 3750?"]),
    ("multi-step", ["Calculate 20% of 5000 and add 750"]),
    ("follow-up", ["Who is Cristiano Ronaldo?", "Which team does he currently play for?", "What was my previous question?"]),
    ("task: create", ["Add a task to buy milk tomorrow"]),
    ("task: list", ["What tasks do I have?"]),
    ("reminder: create", ["Remind me to call mum tomorrow at 5pm"]),    
]
SETTING_KEYS = (
    "ollama_model", "ollama_think", "ollama_num_ctx", "ollama_num_predict", "ollama_num_thread",
    "agent_warmup", "agent_direct_tool_answer", "agent_max_iterations", "history_trim_block",
    "max_history_messages", "max_history_chars",
)


def build_services(dry_run: bool):
    if dry_run:
        from tests.unit.helpers import FakeMemory
        memory = FakeMemory()
        return memory, Assistant(memory, llm=_DryRunLLM()), None
    from database.db import create_db_engine, init_db
    from memory.conversation_memory import ConversationMemory
    from tools.services import build_services as build_tool_services    

    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # Windows keeps SQLite files locked
    engine = create_db_engine(Path(tmp.name) / "benchmark.db")
    init_db(engine)
    memory = ConversationMemory(engine)
    registry = build_tool_services(engine).registry  # all 11 tools, exactly as the app uses them

    def cleanup() -> None:
        engine.dispose()  # release the database file before deleting it
        try:
            tmp.cleanup()
        except OSError:
            pass  # a leftover temp file must never cost a 20-minute benchmark its results

    return memory, Assistant(memory, registry=registry), cleanup


class _DryRunLLM:
    """Scripted stand-in so the script can be checked without Ollama. Its timings mean nothing."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        from langchain_core.messages import AIMessage

        last = messages[-1]
        if last.type == "tool":
            return AIMessage(content="Done.")
        wants_math = any(w in last.content for w in ("Calculate", "What is 1250"))
        if wants_math:
            return AIMessage(content="", tool_calls=[{"name": "calculator", "args": {"expression": "1+1"}, "id": "d1", "type": "tool_call"}])
        return AIMessage(content="A short direct answer.")


def run_once(assistant, memory, conversation_id: int, prompt: str, kind: str) -> dict:
    captured, events = [], []
    started = time.perf_counter()
    reply = "".join(assistant.respond_stream(conversation_id, prompt, on_event=events.append, on_metrics=captured.append))
    wall = time.perf_counter() - started
    m = captured[0]
    return {
        "kind": kind, "prompt": prompt, "llm_calls": m.llm_calls, "tool_runs": m.tool_runs,
        "model_s": m.model_seconds, "tool_s": m.tool_seconds, "overhead_s": m.overhead_seconds,
        "total_s": m.total_seconds, "wall_s": wall,
        "prompt_tokens": sum(c.prompt_tokens or 0 for c in m.calls), "output_tokens": sum(c.output_tokens or 0 for c in m.calls),
        "load_s": sum(c.load_seconds or 0 for c in m.calls),
        "done_reasons": [c.done_reason for c in m.calls], "thinking_chars": sum(c.thinking_chars for c in m.calls),
        "reply_chars": len(reply), "reasoning_chars": m.hidden_reasoning_chars,
    }


def run_suite(dry_run: bool, rows: list[dict]) -> float | None:
    """Run every prompt, appending each finished row to ``rows`` (so an interrupted run keeps its data)."""
    memory, assistant, cleanup = build_services(dry_run)
    warm = None
    if settings.agent_warmup:
        started = time.perf_counter()
        assistant.warm_up()
        warm = time.perf_counter() - started
    for kind, prompts in GROUPS:
        conversation_id = memory.create_conversation() if hasattr(memory, "create_conversation") else len(rows) + 1
        for prompt in prompts:
            row = run_once(assistant, memory, conversation_id, prompt, kind)
            rows.append(row)
            print(f"  done: {kind:<22} {row['total_s']:>7.1f}s  {prompt[:40]}", flush=True)
    if cleanup:
        cleanup()
    return warm


def median_rows(runs: list[list[dict]]) -> list[dict]:
    merged = []
    for i, first in enumerate(runs[0]):
        row = dict(first)
        for key, value in first.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                row[key] = statistics.median(run[i][key] for run in runs)
        merged.append(row)
    return merged


def print_table(rows: list[dict], label: str, warm: float | None, dry_run: bool) -> None:
    print(f"\n== {label} {'(DRY RUN - NOT REAL TIMINGS)' if dry_run else ''}")
    if warm is not None:
        print(f"warm-up (runs in the background at app start): {warm:.1f}s")
    header = f"{'type':<22}{'calls':>5}{'model s':>9}{'tool s':>8}{'ovh s':>7}{'total s':>9}{'tok in':>8}{'tok out':>8}{'hidden':>8}  prompt"
    print(header + "\n" + "-" * len(header))
    for r in rows:
        print(f"{r['kind']:<22}{r['llm_calls']:>5.0f}{r['model_s']:>9.1f}{r['tool_s']:>8.3f}{r['overhead_s']:>7.3f}"
              f"{r['total_s']:>9.1f}{r['prompt_tokens']:>8.0f}{r['output_tokens']:>8.0f}{r['reasoning_chars'] // 4:>8.0f}  {r['prompt'][:38]}")
    flags = [r for r in rows if r["thinking_chars"] or "length" in r["done_reasons"]]
    for r in flags:
        print(f"! '{r['prompt'][:30]}': thinking_chars={r['thinking_chars']:.0f} done={r['done_reasons']}")


def compare(path_a: str, path_b: str) -> None:
    a, b = (json.loads(Path(p).read_text()) for p in (path_a, path_b))
    print(f"\n== {a['label']}  ->  {b['label']}")
    header = f"{'prompt':<40}{'calls':>10}{'total s':>20}{'change':>9}"
    print(header + "\n" + "-" * len(header))
    for ra, rb in zip(a["rows"], b["rows"]):
        change = (rb["total_s"] - ra["total_s"]) / ra["total_s"] * 100 if ra["total_s"] else 0.0
        print(f"{ra['prompt'][:38]:<40}{ra['llm_calls']:>4.0f} ->{rb['llm_calls']:>3.0f}{ra['total_s']:>10.1f} ->{rb['total_s']:>6.1f}{change:>8.0f}%")
    total_a, total_b = sum(r["total_s"] for r in a["rows"]), sum(r["total_s"] for r in b["rows"])
    print(f"{'ALL PROMPTS':<40}{'':>10}{total_a:>10.1f} ->{total_b:>6.1f}{((total_b - total_a) / total_a * 100 if total_a else 0.0):>8.0f}%")
    print("settings differing:", {k: (a['settings'].get(k), b['settings'].get(k)) for k in SETTING_KEYS if a['settings'].get(k) != b['settings'].get(k)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default="run")
    parser.add_argument("--out")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE.json", "AFTER.json"))
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        return 0

    runs, warm = [], None
    try:
        for _ in range(max(1, args.repeat)):
            current: list[dict] = []
            runs.append(current)
            warm = run_suite(args.dry_run, current)
    except KeyboardInterrupt:
        print("\ninterrupted; reporting the prompts that finished")
    runs = [run for run in runs if run]
    if not runs:
        return 1
    complete = [run for run in runs if len(run) == len(runs[0])]
    rows = median_rows(complete)
    print_table(rows, args.label, warm, args.dry_run)
    if args.out:
        snapshot = {k: v for k, v in asdict(settings).items() if k in SETTING_KEYS}
        Path(args.out).write_text(json.dumps({"label": args.label, "dry_run": args.dry_run, "warmup_s": warm, "settings": snapshot, "rows": rows}, indent=1, default=str))
        print(f"\nsaved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
