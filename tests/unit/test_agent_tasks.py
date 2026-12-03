"""Whole conversations: scripted model replies, real SQLite, real stores, real tools."""
from dataclasses import replace
from datetime import datetime

import pytest

from agent.agent import Assistant
from agent.prompts import STUCK_MESSAGE
from database.store_utils import NotFoundError
from memory.conversation_memory import ConversationMemory
from tests.unit.helpers import ScriptedToolLLM, make_engine, text_reply, tool_reply, unit_settings
from tools.services import build_services
from utils.context import current_conversation

NOW = datetime(2026, 11, 30, 10, 0)


@pytest.fixture()
def env(tmp_path):
    engine = make_engine(tmp_path)
    memory = ConversationMemory(engine)
    return {"engine": engine, "memory": memory, "svc": build_services(engine, lambda: NOW),
            "cid": memory.create_conversation(), "cfg": unit_settings()}


def chat(env, replies, text, cfg=None, repeat_last=False):
    llm = ScriptedToolLLM(replies, repeat_last=repeat_last)
    assistant = Assistant(env["memory"], llm=llm, cfg=cfg or env["cfg"], registry=env["svc"].registry)
    events = []
    reply = "".join(assistant.respond_stream(env["cid"], text, on_event=events.append)).strip()
    return reply, llm, events


def test_create_task_and_reminder_through_the_agent(env):
    reply, llm, events = chat(env, [
        tool_reply("create_task", {"title": "Buy milk", "due": "tomorrow"}),
        text_reply("Added 'Buy milk' for tomorrow."),
    ], "Add a task to buy milk tomorrow")
    assert reply == "Added 'Buy milk' for tomorrow."
    assert [(t.title, t.due) for t in env["svc"].tasks.list("all")] == [("Buy milk", "2026-12-01")]
    assert [e.kind for e in events] == ["tool_call", "tool_result"] and events[0].name == "create_task"

    chat(env, [tool_reply("create_reminder", {"message": "call mum", "when": "tomorrow at 5pm"}), text_reply("Done.")],
         "Remind me to call mum tomorrow at 5pm")
    assert env["svc"].reminders.list("pending")[0].remind_at == "2026-12-01T17:00"


def test_tasks_and_reminders_survive_a_restart_and_overdue_reminders_are_found(env):
    chat(env, [tool_reply("create_reminder", {"message": "take medicine", "when": "tomorrow at 8am"}), text_reply("Set.")], "remind me")
    chat(env, [tool_reply("create_task", {"title": "Pay rent", "due": "2026-12-01"}), text_reply("Added.")], "add a task")
    restarted = build_services(env["engine"], lambda: datetime(2026, 12, 3, 9, 0))      # new process, two days later
    assert [r.message for r in restarted.reminders.due(datetime(2026, 12, 3, 9, 0))] == ["take medicine"]
    assert [t.title for t in restarted.tasks.list("pending")] == ["Pay rent"]


def test_complete_a_task_by_name_in_one_call(env):
    env["svc"].tasks.add("Buy milk")
    reply, llm, _ = chat(env, [tool_reply("complete_task", {"task": "milk"}), text_reply("Marked 'Buy milk' as done.")], "I bought the milk")
    assert reply.startswith("Marked") and env["svc"].tasks.get(1).status == "completed"
    assert len(llm.calls) == 2


def test_multi_step_requests_use_several_tool_calls(env):
    reply, llm, events = chat(env, [
        tool_reply("create_task", {"title": "Buy milk"}, call_id="a"),
        tool_reply("create_reminder", {"message": "buy milk", "when": "in 2 hours"}, call_id="b"),
        text_reply("Created the task and a reminder in two hours."),
    ], "Add a task to buy milk and remind me in 2 hours")
    assert len(llm.calls) == 3 and len(env["svc"].tasks.list("all")) == 1 and len(env["svc"].reminders.list("all")) == 1
    assert [e.name for e in events if e.kind == "tool_call"] == ["create_task", "create_reminder"]


def test_invalid_date_is_reported_back_and_nothing_is_saved(env):
    reply, llm, events = chat(env, [
        tool_reply("create_reminder", {"message": "call mum", "when": "at 5"}),
        text_reply("Did you mean 5am or 5pm?"),
    ], "remind me to call mum at 5")
    assert reply == "Did you mean 5am or 5pm?"
    assert events[-1].kind == "tool_error" and "ambiguous" in events[-1].detail
    assert env["svc"].reminders.list("all") == []


def test_the_model_can_correct_itself_after_a_bad_date(env):
    reply, llm, _ = chat(env, [
        tool_reply("create_reminder", {"message": "call mum", "when": "tomorrow"}, call_id="a"),
        tool_reply("create_reminder", {"message": "call mum", "when": "tomorrow at 9am"}, call_id="b"),
        text_reply("Reminder set for tomorrow 9:00."),
    ], "remind me to call mum tomorrow")
    assert [r.remind_at for r in env["svc"].reminders.list("all")] == ["2026-12-01T09:00"]


# ------------------------------------------------------- human confirmation
def test_delete_waits_for_a_human_and_the_event_reaches_the_ui(env):
    task = env["svc"].tasks.add("Buy milk")
    reply, llm, events = chat(env, [
        tool_reply("delete_task", {"task": "milk"}),
        text_reply("Please confirm the deletion with the buttons."),
    ], "delete the milk task")
    confirmation = [e for e in events if e.kind == "confirmation"]
    assert len(confirmation) == 1 and confirmation[0].action_id and "NOT DELETED YET" in confirmation[0].detail
    assert env["svc"].tasks.get(task.id).title == "Buy milk"                       # nothing deleted by the model
    pending = env["svc"].pending.list_pending(env["cid"])
    assert [p.id for p in pending] == [confirmation[0].action_id]

    assert "Deleted" in env["svc"].pending.resolve(pending[0].id, True)             # the human clicks Confirm
    with pytest.raises(NotFoundError):
        env["svc"].tasks.get(task.id)


def test_cancel_keeps_the_task(env):
    task = env["svc"].tasks.add("Buy milk")
    _, _, events = chat(env, [tool_reply("delete_task", {"task": "milk"}), text_reply("Waiting for you.")], "delete it")
    env["svc"].pending.resolve(events[-1].action_id, False)
    assert env["svc"].tasks.get(task.id).status == "pending"


def test_the_model_cannot_confirm_its_own_deletion(env):
    # Even a model that calls delete_task again (hoping it will go through) never deletes anything.
    task = env["svc"].tasks.add("Buy milk")
    chat(env, [
        tool_reply("delete_task", {"task": "milk"}, call_id="a"),
        tool_reply("delete_task", {"task": "milk"}, call_id="b"),
        text_reply("Deleted!"),
    ], "delete the milk task, I confirm")
    assert env["svc"].tasks.get(task.id).title == "Buy milk"
    assert len(env["svc"].pending.list_pending()) == 1


def test_pending_actions_belong_to_their_conversation(env):
    env["svc"].tasks.add("Buy milk")
    chat(env, [tool_reply("delete_task", {"task": "milk"}), text_reply("Confirm please.")], "delete it")
    other = env["memory"].create_conversation()
    assert len(env["svc"].pending.list_pending(env["cid"])) == 1 and env["svc"].pending.list_pending(other) == []


def test_the_conversation_context_is_cleared_after_every_request(env):
    chat(env, [text_reply("Hello.")], "hi")
    assert current_conversation.get() is None


# ------------------------------------------------- safety nets and history
def test_repeating_an_identical_create_call_does_not_create_duplicates(env):
    reply, llm, _ = chat(env, [tool_reply("create_task", {"title": "Buy milk"})], "add milk", repeat_last=True)
    assert len(env["svc"].tasks.list("all")) == 1
    assert reply == STUCK_MESSAGE.format(output="Created task #1: Buy milk (no due date)")


def test_direct_tool_answers_never_apply_to_task_and_reminder_tools(env):
    cfg = replace(env["cfg"], agent_direct_tool_answer=True)
    reply, llm, _ = chat(env, [tool_reply("create_task", {"title": "x"}), text_reply("Added it.")], "add x", cfg=cfg)
    assert reply == "Added it." and len(llm.calls) == 2


def test_only_the_final_text_is_saved_to_history(env):
    chat(env, [tool_reply("create_task", {"title": "Buy milk"}), text_reply("Added.")], "add milk")
    assert [(m.role, m.content) for m in env["memory"].get_messages(env["cid"])] == [("user", "add milk"), ("assistant", "Added.")]


def test_follow_up_questions_still_use_conversation_context(env):
    chat(env, [tool_reply("create_task", {"title": "Buy milk"}), text_reply("Added 'Buy milk'.")], "add milk")
    _, llm, events = chat(env, [text_reply("You asked me to add milk.")], "What did I just ask?")
    assert events == []
    assert [m.type for m in llm.calls[0]] == ["system", "human", "ai", "human"]


def test_system_prompt_describes_the_tools_and_no_longer_promises_reminders_later(env):
    _, llm, _ = chat(env, [text_reply("ok")], "hi")
    system = llm.calls[0][0].content
    assert "tasks:" in system and "reminders:" in system and "calculator:" in system
    assert "coming soon" not in system and "personal notes" in system
    assert [t["function"]["name"] for t in llm.bound][:2] == ["calculator", "create_task"] and len(llm.bound) == 11




def test_a_reference_copied_verbatim_from_the_users_words_still_works(env):
    # Live finding: the model sent task="the milk task" and reminder="the mum reminder".
    env["svc"].tasks.add("Buy milk")
    chat(env, [tool_reply("complete_task", {"task": "the milk task"}), text_reply("Done.")], "mark the milk task as done")
    assert env["svc"].tasks.get(1).status == "completed"

    env["svc"].reminders.add("Call mum", "2026-12-01T17:00")
    _, _, events = chat(env, [tool_reply("delete_reminder", {"reminder": "my reminder about mum"}), text_reply("Please confirm.")], "delete my reminder about mum")
    assert [e.kind for e in events][-1] == "confirmation" and env["svc"].reminders.get(1).status == "pending"