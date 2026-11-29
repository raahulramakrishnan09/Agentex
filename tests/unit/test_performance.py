"""Tests for the performance work: metrics, repeat guard, direct tool answers, stable history, warm-up."""
import threading
from dataclasses import replace
from tests.unit.helpers import default_settings, unit_settings as load_settings
from agent.agent import Assistant, _select_history
from agent.prompts import STUCK_MESSAGE
from langchain_core.messages import AIMessage
from llm.ollama_client import TRUNCATION_NOTE, build_chat_model, invoke_chat, may_reason
from memory.conversation_memory import Message
from tests.unit.helpers import FakeMemory, ScriptedToolLLM, ask, text_reply, tool_reply
from tools import ToolRegistry, ToolSpec, default_registry
from utils.metrics import RunMetrics

CFG = load_settings()


def build(replies, cfg=CFG, registry=None, repeat_last=False, llm=None):
    llm = llm or ScriptedToolLLM(replies, repeat_last=repeat_last)
    memory = FakeMemory()
    return Assistant(memory, llm=llm, cfg=cfg, registry=registry or default_registry()), llm, memory


def collect_metrics(assistant, text, cid=1):
    captured = []
    "".join(assistant.respond_stream(cid, text, on_metrics=captured.append))
    return captured[0]


# ---------------------------------------------------------------- metrics
def test_call_counts_are_reported_per_request_type():
    direct, _, _ = build([text_reply("Paris.")])
    assert collect_metrics(direct, "Capital of France?").llm_calls == 1

    calc, _, _ = build([tool_reply("calculator", {"expression": "1+1"}), text_reply("2")])
    metrics = calc and collect_metrics(calc, "1+1?")
    assert (metrics.llm_calls, metrics.tool_runs) == (2, 1)


def test_time_is_split_into_model_tool_and_overhead():
    assistant, _, _ = build([tool_reply("calculator", {"expression": "1+1"}), text_reply("2")])
    m = collect_metrics(assistant, "1+1?")
    assert m.model_seconds >= 0 and m.tool_seconds >= 0 and m.overhead_seconds >= 0
    assert m.total_seconds >= m.model_seconds + m.tool_seconds
    assert "2 model call(s)" in m.summary() and "1 tool run(s)" in m.summary()


def test_plain_chat_path_reports_one_model_call():
    assistant, _, _ = build([text_reply("Plain.")], cfg=replace(CFG, agent_enabled=False))
    assert collect_metrics(assistant, "hello").llm_calls == 1


def test_metrics_are_not_reported_when_the_model_fails():
    assistant, _, memory = build([ConnectionError("down")])
    captured = []
    try:
        "".join(assistant.respond_stream(1, "hello", on_metrics=captured.append))
    except Exception:
        pass
    assert captured == [] and memory.rows == []


def test_concurrent_requests_do_not_mix_their_metrics():
    barrier = threading.Barrier(2, timeout=10)

    class BarrierLLM(ScriptedToolLLM):
        def invoke(self, messages):
            barrier.wait()  # both requests are inside the model call at the same moment
            return super().invoke(messages)

    assistant, _, _ = build(None, llm=BarrierLLM([text_reply("a"), text_reply("b")]))
    results = []

    def worker(cid):
        results.append(collect_metrics(assistant, "hello", cid=cid))

    threads = [threading.Thread(target=worker, args=(cid,)) for cid in (1, 2)]
    [t.start() for t in threads]
    [t.join(timeout=15) for t in threads]
    assert len(results) == 2 and all(m.llm_calls == 1 for m in results)


def test_invoke_chat_records_ollama_token_counts_and_timings():
    raw = AIMessage(content="Hi")
    raw.response_metadata = {"prompt_eval_count": 812, "eval_count": 31, "load_duration": 2_500_000_000, "done_reason": "stop"}
    metrics = RunMetrics()
    invoke_chat(ScriptedToolLLM([raw]), [], CFG, metrics=metrics)
    call = metrics.calls[0]
    assert (call.prompt_tokens, call.output_tokens, call.done_reason) == (812, 31, "stop")
    assert call.load_seconds == 2.5 and call.seconds >= 0


def test_invoke_chat_works_without_ollama_metadata():
    metrics = RunMetrics()
    invoke_chat(ScriptedToolLLM([AIMessage(content="Hi")]), [], CFG, metrics=metrics)
    assert metrics.calls[0].prompt_tokens is None and metrics.calls[0].output_tokens is None


def test_hidden_reasoning_is_detected_and_never_shown():
    raw = AIMessage(content="Answer.")
    raw.additional_kwargs = {"reasoning_content": "secret chain of thought " * 10}
    metrics = RunMetrics()
    reply = invoke_chat(ScriptedToolLLM([raw]), [], CFG, metrics=metrics)
    assert metrics.calls[0].thinking_chars > 0 and "secret" not in reply.content


def test_answer_cut_by_the_token_cap_is_marked():
    raw = AIMessage(content="A long explanation that was cut")
    raw.response_metadata = {"done_reason": "length"}
    assert invoke_chat(ScriptedToolLLM([raw]), [], CFG).content.endswith(TRUNCATION_NOTE)


def test_normal_completion_gets_no_truncation_note():
    raw = AIMessage(content="Complete answer.")
    raw.response_metadata = {"done_reason": "stop"}
    assert TRUNCATION_NOTE not in invoke_chat(ScriptedToolLLM([raw]), [], CFG).content


# ------------------------------------------------- repeat guard (wasted model calls)
def test_identical_repeated_tool_call_stops_after_two_model_calls():
    assistant, llm, memory = build([tool_reply("calculator", {"expression": "1+1"})], repeat_last=True)
    events = []
    reply = ask(assistant, "loop", events=events)
    assert len(llm.calls) == 2                                   # was max_iterations (5) before the guard
    assert reply == STUCK_MESSAGE.format(output="1+1 = 2")
    assert [e.kind for e in events].count("tool_result") == 1    # the repeat was not executed again
    assert memory.rows[-1].content == reply


def test_repeated_failing_call_also_stops_early():
    assistant, llm, _ = build([tool_reply("calculator", {"expression": "2 +"})], repeat_last=True)
    reply = ask(assistant, "loop")
    assert len(llm.calls) == 2 and reply.startswith("I stopped because I kept repeating") and "Error:" in reply


def test_argument_order_does_not_hide_a_repeat():
    spec = ToolSpec(
        name="pair", description="d", func=lambda a, b: "ok",
        parameters={"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]},
    )
    assistant, llm, _ = build(
        [tool_reply("pair", {"a": 1, "b": 2}, call_id="x"), tool_reply("pair", {"b": 2, "a": 1}, call_id="y")],
        registry=ToolRegistry([spec]),
    )
    assert ask(assistant, "go").startswith("I stopped because")
    assert len(llm.calls) == 2


def test_different_calls_are_not_treated_as_repeats():
    assistant, llm, _ = build([
        tool_reply("calculator", {"expression": "1+1"}, call_id="a"),
        tool_reply("calculator", {"expression": "2+2"}, call_id="b"),
        text_reply("Done."),
    ])
    assert ask(assistant, "two steps") == "Done." and len(llm.calls) == 3


# ------------------------------------ optional direct tool answer (skips the 2nd model call)
DIRECT = replace(CFG, agent_direct_tool_answer=True)


def test_direct_answer_is_off_by_default(monkeypatch):
    assert default_settings(monkeypatch).agent_direct_tool_answer is False


def test_direct_answer_skips_the_second_model_call():
    assistant, llm, memory = build([tool_reply("calculator", {"expression": "8500 * 15%"})], cfg=DIRECT)
    events = []
    assert ask(assistant, "Calculate 15% of 8500", events=events) == "8500 * 15% = 1275"
    assert len(llm.calls) == 1
    assert [e.kind for e in events] == ["tool_call", "tool_result"]
    assert memory.rows[-1].content == "8500 * 15% = 1275"


def test_direct_answer_still_lets_the_model_handle_errors():
    assistant, llm, _ = build(
        [tool_reply("calculator", {"expression": "2 +"}), text_reply("That expression is incomplete.")], cfg=DIRECT
    )
    assert ask(assistant, "calculate 2 +") == "That expression is incomplete." and len(llm.calls) == 2


def test_direct_answer_only_applies_to_tools_marked_as_final():
    spec = ToolSpec(
        name="lookup", description="d", func=lambda q: "raw data", direct_answer=False,
        parameters={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
    )
    assistant, llm, _ = build(
        [tool_reply("lookup", {"q": "x"}), text_reply("Here is a summary.")], cfg=DIRECT, registry=ToolRegistry([spec])
    )
    assert ask(assistant, "look it up") == "Here is a summary." and len(llm.calls) == 2


def test_sequential_chain_is_cut_short_when_direct_answers_are_on():
    # Documented trade-off: if the model splits a multi-step request across calls, the first
    # result is returned as the answer. The prompt asks for one expression to make this rare.
    assistant, llm, _ = build([tool_reply("calculator", {"expression": "5000 * 20%"}), text_reply("unused")], cfg=DIRECT)
    assert ask(assistant, "20% of 5000 then add 750") == "5000 * 20% = 1000" and len(llm.calls) == 1


# --------------------------------------------- history window that keeps the prompt prefix stable
def conversation(exchanges, size=100):
    messages = []
    for i in range(exchanges):
        messages.append(Message(2 * i + 1, 1, "user", "u" * size, ""))
        messages.append(Message(2 * i + 2, 1, "assistant", "a" * size, ""))
    return messages


def window_starts(block, exchanges=40, **overrides):
    cfg = replace(CFG, max_history_messages=20, max_history_chars=10**6, history_trim_block=block, **overrides)
    return [(_select_history(conversation(n), cfg) or [Message(0, 1, "user", "", "")])[0].id for n in range(1, exchanges + 1)]


def test_block_one_is_the_exact_sliding_window():
    cfg = replace(CFG, max_history_messages=20, max_history_chars=10**6, history_trim_block=1)
    kept = _select_history(conversation(15), cfg)
    assert [m.id for m in kept] == list(range(11, 31))


def test_window_start_moves_much_less_often_with_blocks():
    changes_exact = sum(a != b for a, b in zip(window_starts(1), window_starts(1)[1:]))
    changes_block = sum(a != b for a, b in zip(window_starts(6), window_starts(6)[1:]))
    assert changes_block < changes_exact / 2


def test_limits_are_still_respected_with_blocks():
    cfg = replace(CFG, max_history_messages=20, max_history_chars=1500, history_trim_block=6)
    for n in range(1, 41):
        kept = _select_history(conversation(n, size=100), cfg)
        assert len(kept) <= 20 and sum(len(m.content) for m in kept) <= 1500
        assert not kept or kept[0].role == "user"


def test_block_window_never_keeps_less_than_the_block_allows():
    cfg = replace(CFG, max_history_messages=20, max_history_chars=10**6, history_trim_block=6)
    assert all(len(_select_history(conversation(n), cfg)) >= 14 for n in range(10, 41))


def test_oversized_single_message_yields_no_history():
    cfg = replace(CFG, max_history_chars=50)
    assert _select_history(conversation(1, size=200), cfg) == []


def test_follow_up_still_receives_recent_context_with_default_block():
    assistant, llm, _ = build([text_reply(f"answer {i}") for i in range(30)])
    for i in range(30):
        ask(assistant, f"question {i}")
    last_prompt = llm.calls[-1]
    assert "question 28" in " ".join(str(m.content) for m in last_prompt)   # most recent exchange present


# ------------------------------------------------------------------------------ warm-up
def test_warm_up_primes_the_same_prompt_prefix_a_real_request_uses():
    assistant, llm, memory = build([text_reply("OK"), text_reply("Paris.")])
    assert assistant.warm_up() is True
    ask(assistant, "Capital of France?")
    warm, real = llm.calls
    assert warm[0].content == real[0].content           # identical system prompt (incl. tool rules)
    assert [t["function"]["name"] for t in llm.bound] == ["calculator"]
    assert [m.role for m in memory.rows] == ["user", "assistant"]   # warm-up saved nothing


def test_warm_up_saves_nothing_and_never_raises():
    assistant, _, memory = build([ConnectionError("Ollama is down")])
    assert assistant.warm_up() is False
    assert memory.rows == []


def test_warm_up_without_agent_uses_the_plain_prompt():
    assistant, llm, _ = build([text_reply("OK")], cfg=replace(CFG, agent_enabled=False))
    assert assistant.warm_up() is True
    assert llm.bound == [] and "calculator" not in llm.calls[0][0].content


# ------------------------------------------ thinking stays disabled on every path
def _option(model, name):
    value = getattr(model, name, None)
    if value is None and hasattr(model, "k"):  # sandbox stub of ChatOllama keeps its kwargs in .k
        value = model.k.get(name)
    return value


def test_thinking_is_disabled_on_the_model_used_for_chat_and_tools():
    model = build_chat_model(replace(CFG, ollama_think=False))
    assert _option(model, "reasoning") is False


def test_no_think_switch_is_sent_on_plain_chat_warmup_and_agent_requests():
    for cfg in (CFG, replace(CFG, agent_enabled=False)):
        assistant, llm, _ = build([text_reply("OK"), text_reply("Fine.")], cfg=cfg)
        assistant.warm_up()
        ask(assistant, "hello")
        for prompt in llm.calls:
            assert prompt[0].content.endswith("/no_think") and prompt[-1].content.endswith("/no_think")


def test_output_cap_and_thread_options_are_only_set_when_configured():
    plain = build_chat_model(replace(CFG, ollama_num_predict=0, ollama_num_thread=0))
    tuned = build_chat_model(replace(CFG, ollama_num_predict=300, ollama_num_thread=6))
    assert not _option(plain, "num_predict") and not _option(plain, "num_thread")
    assert _option(tuned, "num_predict") == 300 and _option(tuned, "num_thread") == 6


# ------------------------------------- findings from the first real benchmark (hidden reasoning)
def test_output_cap_is_off_by_default(monkeypatch):
    # A cap would cut a reasoning model off before its answer; it is only safe with a non-reasoning model.
    assert default_settings(monkeypatch).ollama_num_predict == 0


def test_removed_reasoning_is_counted_as_hidden_reasoning():
    metrics = RunMetrics()
    reply = invoke_chat(ScriptedToolLLM([AIMessage(content="Okay, let me think about 15% of 8500." + "</think>1275")]), [], CFG, metrics=metrics)
    assert reply.content == "1275"
    assert metrics.calls[0].reasoning_removed_chars > 30 and metrics.hidden_reasoning_chars > 30
    assert "hidden reasoning" in metrics.summary()


def test_separate_thinking_field_counts_as_hidden_reasoning():
    raw = AIMessage(content="1275")
    raw.additional_kwargs = {"reasoning_content": "x" * 400}
    metrics = RunMetrics()
    invoke_chat(ScriptedToolLLM([raw]), [], CFG, metrics=metrics)
    assert metrics.hidden_reasoning_chars == 400


def test_clean_replies_report_no_hidden_reasoning():
    metrics = RunMetrics()
    invoke_chat(ScriptedToolLLM([AIMessage(content="Paris.")]), [], CFG, metrics=metrics)
    assert metrics.hidden_reasoning_chars == 0 and "hidden reasoning" not in metrics.summary()


def test_hidden_reasoning_is_summed_across_the_calls_of_a_request():
    assistant, _, _ = build([
        AIMessage(content="thinking one</think>", tool_calls=[{"name": "calculator", "args": {"expression": "1+1"}, "id": "t", "type": "tool_call"}]),
        AIMessage(content="thinking two</think>Two."),
    ])
    assert collect_metrics(assistant, "1+1?").hidden_reasoning_chars > 20


def test_warm_up_uses_a_model_capped_at_one_output_token():
    assistant = Assistant(FakeMemory(), llm=None, cfg=CFG, registry=default_registry())
    assert _option(assistant._warmup_llm, "num_predict") == 1       # no multi-minute reasoning pass at start-up
    assert not _option(assistant._llm, "num_predict")                # real requests are not capped
    assert _option(assistant._warmup_llm, "num_ctx") == _option(assistant._llm, "num_ctx")  # same load options


def test_warm_up_uses_the_injected_model_when_given_one():
    assistant, llm, _ = build([text_reply("OK")])
    assert assistant._warmup_llm is None and assistant.warm_up() is True and len(llm.calls) == 1


# ------------------------------------------------ non-thinking ("instruct") builds
INSTRUCT = replace(CFG, ollama_model="qwen3:4b-instruct-2507-q4_K_M")


def test_think_false_is_sent_to_every_build_including_instruct():
    # the instruct build still lists the "thinking" capability and honours think=false (checked with the diagnose script)
    assert _option(build_chat_model(INSTRUCT), "reasoning") is False
    assert _option(build_chat_model(CFG), "reasoning") is False

def test_non_thinking_build_gets_no_no_think_switch():
    assistant, llm, _ = build([text_reply("Paris.")], cfg=INSTRUCT)
    ask(assistant, "Capital of France?")
    assert "/no_think" not in llm.calls[0][0].content and "/no_think" not in llm.calls[0][-1].content


def test_warm_up_does_not_report_a_cut_short_warning_or_note():
    raw = AIMessage(content="To")
    raw.response_metadata = {"done_reason": "length"}   # a 1-token warm-up always stops on length
    assert invoke_chat(ScriptedToolLLM([raw]), [], CFG, mark_truncation=False).content == "To"



# -------- the "final answer only" rule made the instruct model skip the calculator (probe: 0/6 vs 6/6)
def test_may_reason_is_true_only_for_thinking_capable_qwen3_builds():
    assert may_reason(CFG) is True
    assert may_reason(INSTRUCT) is False
    assert may_reason(replace(CFG, ollama_model="llama3.2:3b")) is False


def test_instruct_build_does_not_get_the_answer_only_rule():
    assistant, llm, _ = build([text_reply("ok")], cfg=INSTRUCT)
    ask(assistant, "hello")
    system = llm.calls[0][0].content
    assert "final answer only" not in system
    assert "calculator" in system and "you MUST call it" in system and "Be concise" in system


def test_thinking_build_keeps_the_answer_only_rule():
    assistant, llm, _ = build([text_reply("ok")], cfg=CFG)
    ask(assistant, "hello")
    assert "final answer only" in llm.calls[0][0].content


def test_warm_up_uses_the_same_system_prompt_for_the_instruct_build():
    assistant, llm, _ = build([text_reply("OK"), text_reply("Paris.")], cfg=INSTRUCT)
    assistant.warm_up()
    ask(assistant, "Capital of France?")
    assert llm.calls[0][0].content == llm.calls[1][0].content