"""Per-request performance metrics: model time, tool time and everything else."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class ModelCall:
    """One request to the model. Token/duration fields come from Ollama and may be None."""

    seconds: float                     # wall-clock time of the call
    prompt_tokens: int | None = None   # tokens Ollama evaluated (small when its prompt cache was hit)
    output_tokens: int | None = None   # tokens generated
    load_seconds: float | None = None  # time spent loading the model into RAM
    done_reason: str | None = None     # "stop", or "length" when the output cap cut the answer
    thinking_chars: int = 0            # reasoning returned in a separate field (should be 0)
    reasoning_removed_chars: int = 0   # reasoning the app had to strip from the text (should be 0)
    tool_calls: int = 0


@dataclass
class RunMetrics:
    """Everything measured for one user request."""

    calls: list[ModelCall] = field(default_factory=list)
    tool_seconds: float = 0.0
    tool_runs: int = 0
    total_seconds: float = 0.0

    @property
    def llm_calls(self) -> int:
        return len(self.calls)

    @property
    def model_seconds(self) -> float:
        return sum(call.seconds for call in self.calls)

    @property
    def hidden_reasoning_chars(self) -> int:
        """Characters of reasoning the model generated although thinking is disabled."""
        return sum(c.thinking_chars + c.reasoning_removed_chars for c in self.calls)

    @property
    def overhead_seconds(self) -> float:
        """Time that was neither model nor tool: prompt building, filtering, database, UI hand-off."""
        return max(0.0, self.total_seconds - self.model_seconds - self.tool_seconds)

    def summary(self) -> str:
        prompt = [c.prompt_tokens for c in self.calls if c.prompt_tokens is not None]
        output = [c.output_tokens for c in self.calls if c.output_tokens is not None]
        text = (
            f"{self.llm_calls} model call(s) {self.model_seconds:.1f}s | "
            f"{self.tool_runs} tool run(s) {self.tool_seconds:.3f}s | "
            f"overhead {self.overhead_seconds:.3f}s | total {self.total_seconds:.1f}s"
        )
        if prompt or output:
            text += f" | tokens in/out {sum(prompt)}/{sum(output)}"
        if self.hidden_reasoning_chars:
            text += f" | hidden reasoning ~{self.hidden_reasoning_chars // 4} tokens"
        return text


class RunCollector:
    """Holds the RunMetrics of the request running on the *current thread*.

    Streamlit runs every browser session on its own thread, so one shared
    collector must never mix two requests together.
    """

    def __init__(self) -> None:
        self._local = threading.local()

    @property
    def current(self) -> RunMetrics | None:
        return getattr(self._local, "metrics", None)

    def begin(self) -> RunMetrics:
        self._local.metrics = RunMetrics()
        return self._local.metrics

    def end(self) -> None:
        self._local.metrics = None
