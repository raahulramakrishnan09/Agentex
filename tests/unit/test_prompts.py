from datetime import datetime

from agent.prompts import get_system_prompt
from agent.prompts import ANSWER_ONLY_RULE, SYSTEM_PROMPT_TEMPLATE, get_system_prompt

NOW = datetime(2026, 11, 23, 9, 0)


def test_prompt_forbids_showing_reasoning():
    prompt = get_system_prompt(NOW)
    assert "final answer only" in prompt
    assert "Okay, the user" in prompt  # named as a forbidden opening


def test_prompt_asks_for_concise_answers_and_pronoun_resolution():
    prompt = get_system_prompt(NOW)
    assert "concise" in prompt
    assert '"he"' in prompt and "earlier messages" in prompt


def test_prompt_handles_current_facts_without_deliberation():
    prompt = get_system_prompt(NOW)
    assert "may be out of date" in prompt
    assert "Do not deliberate" in prompt


def test_prompt_contains_date():
    assert "Monday, 23 November 2026" in get_system_prompt(NOW)


def test_no_think_switch_only_when_requested():
    assert get_system_prompt(NOW, no_think=True).endswith("/no_think")
    assert "/no_think" not in get_system_prompt(NOW)


def test_tool_rules_appear_only_when_tools_exist():
    assert "Tools:" not in get_system_prompt(NOW)
    prompt = get_system_prompt(NOW, tool_hints=["calculator: use it for arithmetic"])
    assert "Tools:" in prompt and "calculator: use it for arithmetic" in prompt
    assert "without any tool" in prompt and "write nothing else" in prompt


def test_no_think_switch_stays_last_with_tools():
    assert get_system_prompt(NOW, no_think=True, tool_hints=["x: y"]).endswith("/no_think")



def test_calculator_guidance_is_mandatory_not_optional():
    from tools import default_registry

    prompt = get_system_prompt(NOW, tool_hints=default_registry().usage_hints())
    assert "you MUST call it" in prompt and "even when it looks easy" in prompt
    assert "Use a tool only when" not in prompt   # the hedge that let the model skip the calculator


def test_answer_only_rule_is_part_of_the_template_and_can_be_omitted():
    assert ANSWER_ONLY_RULE in SYSTEM_PROMPT_TEMPLATE            # guards against the two copies drifting apart
    with_rule, without = get_system_prompt(NOW), get_system_prompt(NOW, answer_only=False)
    assert "final answer only" in with_rule and "final answer only" not in without
    assert "Rules:\n- Be concise" in without                      # the other rules are untouched



def test_tool_rules_tell_the_model_to_continue_a_multi_step_request():
    # Live finding: "state the result" after every tool made the model stop after looking a reminder up.
    prompt = get_system_prompt(NOW, tool_hints=["x: y"])
    assert "call the next tool now" in prompt and "state the result in one clear sentence" in prompt

    

def test_tool_rules_forbid_claiming_an_action_without_calling_the_tool():
    # Live finding: the model wrote "I have deleted your reminder" without any tool call.
    prompt = get_system_prompt(NOW, tool_hints=["x: y"])
    assert "unless you call the tool for it in that same message" in prompt