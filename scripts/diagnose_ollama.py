"""Diagnose why Qwen3 leaks reasoning. Prints versions, model info and raw replies.

    python scripts/diagnose_ollama.py
    python scripts/diagnose_ollama.py --model qwen3:4b --prompt "Calculate 15% of 8500"

Needs only httpx (installed with langchain-ollama). Read-only: it never changes anything.
"""
from __future__ import annotations

import argparse
import json
import sys
from importlib import metadata

import httpx

sys.path.insert(0, __import__("pathlib").Path(__file__).resolve().parents[1].as_posix())
from config import settings  # noqa: E402


def pkg_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"


CALC_TOOL = [{
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]},
    },
}]


def raw_chat(base: str, model: str, prompt: str, think: bool, tools: bool = False) -> bool | None:
    """One raw /api/chat call. Returns True if the model reasoned although thinking was off."""
    body = {"model": model, "stream": False, "think": think,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"num_ctx": settings.ollama_num_ctx}}
    if tools:
        body["tools"] = CALC_TOOL
    label = f"think={think}{', tools' if tools else ''}"
    try:
        r = httpx.post(f"{base}/api/chat", json=body, timeout=settings.ollama_timeout_seconds)
    except httpx.HTTPError as exc:
        print(f"[{label}] request failed: {exc}")
        return None
    if r.status_code != 200:
        print(f"[{label}] HTTP {r.status_code}: {r.text[:300]}")
        return None
    data = r.json()
    msg = data.get("message", {})
    content, thinking = msg.get("content", ""), msg.get("thinking", "")
    out_tokens = data.get("eval_count", 0)
    seconds = data.get("total_duration", 0) / 1e9
    tagged = "<think>" in content or "</think>" in content
    # roughly 4 characters per token: far more tokens than visible text means hidden reasoning
    excess = out_tokens * 4 > 6 * len(content) + 300
    print(f"[{label}] {seconds:.0f}s | tokens out {out_tokens} | visible chars {len(content)} | "
          f"tags in content: {tagged} | separate 'thinking' field: {bool(thinking)} | tool calls: {len(msg.get('tool_calls') or [])}")
    print(f"[{label}] content (first 200 chars): {content[:200]!r}")
    return bool(thinking) or tagged or excess


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=settings.ollama_model)
    parser.add_argument("--prompt", default="Calculate 15% of 8500")
    args = parser.parse_args()
    base = settings.ollama_base_url.rstrip("/")

    print("== Versions ==")
    print("langchain-ollama:", pkg_version("langchain-ollama"))
    print("langchain-core  :", pkg_version("langchain-core"))
    print("ollama (python) :", pkg_version("ollama"))
    try:
        print("Ollama server   :", httpx.get(f"{base}/api/version", timeout=5).json().get("version"))
    except (httpx.HTTPError, ValueError) as exc:
        print(f"Cannot reach Ollama at {base}: {exc}")
        return 1

    print("\n== Model info ==")
    try:
        info = httpx.post(f"{base}/api/show", json={"model": args.model}, timeout=15).json()
        print("details     :", json.dumps(info.get("details", {})))
        print("capabilities:", info.get("capabilities", "not reported (older Ollama)"))
        template = info.get("template", "")
        print("template mentions '<think>':", "<think>" in template)
    except (httpx.HTTPError, ValueError) as exc:
        print(f"/api/show failed: {exc}")

    print("\n== Raw replies (bypasses LangChain; each can take a minute on CPU) ==")
    results = [
        raw_chat(base, args.model, args.prompt, think=False),
        raw_chat(base, args.model, args.prompt + " /no_think", think=False),
        raw_chat(base, args.model, args.prompt + " /no_think", think=False, tools=True),
    ]
    print("\n== Verdict ==")
    if any(results):
        print(f"'{args.model}' REASONS although thinking is switched off (reasoning appears inside the reply, with and "
              "without /no_think, with and without tools). That is the behaviour of a thinking-only build: its thinking "
              "cannot be turned off. The app removes the reasoning, but generating it is what makes replies slow "
              "(reply time is roughly proportional to the number of generated tokens).\n"
              "Next step: pull a NON-thinking build and run this script again with --model <tag>:\n"
              "  ollama pull qwen3:4b-instruct-2507-q4_K_M      (verify the tag at https://ollama.com/library/qwen3/tags)\n"
              "  python scripts/diagnose_ollama.py --model qwen3:4b-instruct-2507-q4_K_M\n"
              "A good result prints 'No hidden reasoning detected' and far fewer tokens out.")
    elif all(r is False for r in results):
        print("No hidden reasoning detected: the model honours think=false.")
    else:
        print("Inconclusive (some requests failed); see the lines above.")
    print("\nPaste this whole output back to me.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
