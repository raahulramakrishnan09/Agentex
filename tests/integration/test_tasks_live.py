"""Task and reminder behaviour with the REAL model (needs Ollama):  pytest -m integration -v

These check the model's own tool choices among all 11 tools. A 4B model can occasionally choose
differently; rerun once before treating a single failure as a bug.
"""
from datetime import datetime, timedelta

import pytest

from agent.agent import Assistant
from database.db import create_db_engine, init_db
from llm.ollama_client import check_connection
from memory.conversation_memory import ConversationMemory
from tools.services import build_services

pytestmark = pytest.mark.integration


@pytest.fixture()
def env(tmp_path):
    status = check_connection()
    if not status.ok:
        pytest.skip(status.message)
    engine = create_db_engine(tmp_path / "live_tasks.db")
    init_db(engine)
    memory = ConversationMemory(engine)
    services = build_services(engine)
    return {"assistant": Assistant(memory, registry=services.registry), "svc": services, "cid": memory.create_conversation()}


def say(env, text):
    events = []
    reply = "".join(env["assistant"].respond_stream(env["cid"], text, on_event=events.append))
    return reply, events


def tools_used(events):
    return [e.name for e in events if e.kind == "tool_call"]


def test_create_a_task_with_a_due_date(env):
    _, events = say(env, "Add a task to buy milk tomorrow")
    assert "create_task" in tools_used(events)
    task = env["svc"].tasks.list("pending")[0]
    assert "milk" in task.title.lower()
    assert task.due == (datetime.now() + timedelta(days=1)).date().isoformat()


def test_create_a_reminder_with_date_and_time(env):
    _, events = say(env, "Remind me to call mum tomorrow at 5pm")
    assert "create_reminder" in tools_used(events)
    reminder = env["svc"].reminders.list("pending")[0]
    assert "mum" in reminder.message.lower()
    assert reminder.remind_at == (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d") + "T17:00"


def test_listing_tasks_uses_the_store(env):
    env["svc"].tasks.add("Buy milk")
    reply, events = say(env, "What tasks do I have?")
    assert "list_tasks" in tools_used(events) and "milk" in reply.lower()


def test_completing_a_task_by_name(env):
    env["svc"].tasks.add("Buy milk")
    _, events = say(env, "I bought the milk, mark that task as done")
    assert "complete_task" in tools_used(events)
    assert env["svc"].tasks.get(1).status == "completed"


def test_deleting_needs_the_human_to_confirm(env):
    task = env["svc"].tasks.add("Buy milk")
    _, events = say(env, "Delete the milk task")
    confirmations = [e for e in events if e.kind == "confirmation"]
    assert len(confirmations) == 1
    assert env["svc"].tasks.get(task.id).title == "Buy milk"            # the model never deletes by itself
    env["svc"].pending.resolve(confirmations[0].action_id, True)         # the human clicks Confirm
    assert env["svc"].tasks.list("all") == []


@pytest.mark.parametrize("question", ["Who is Cristiano Ronaldo?", "Give me tips for organising my week"])
def test_general_questions_use_no_tool(env, question):
    reply, events = say(env, question)
    assert tools_used(events) == [] and reply.strip()


def test_the_calculator_still_works_with_eleven_tools(env):
    reply, events = say(env, "Calculate 15% of 8500")
    assert "calculator" in tools_used(events) and "1275" in reply.replace(",", "")


def _tomorrow_at(hour: int) -> str:
    return (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d") + f"T{hour:02d}:00"


def test_moving_a_reminder(env):
    reminder = env["svc"].reminders.add("Call mum", _tomorrow_at(17))
    say(env, "Move my mum reminder to 6pm tomorrow")          # may look the reminder up first, then change it
    assert env["svc"].reminders.get(reminder.id).remind_at == _tomorrow_at(18)


def test_clearing_a_reminder(env):
    reminder = env["svc"].reminders.add("Call mum", _tomorrow_at(17))
    done = lambda: env["svc"].reminders.get(reminder.id).status == "completed"
    say(env, "I called mum, clear that reminder")
    if not done():  # the model may ask which reminder or whether to proceed; one clear answer is allowed
        say(env, "Please mark the mum reminder as done")
    assert done()


def test_deleting_a_reminder_needs_the_human_to_confirm(env):
    reminder = env["svc"].reminders.add("Call mum", _tomorrow_at(17))
    _, events = say(env, "Delete my reminder about mum")
    if not [e for e in events if e.kind == "confirmation"]:  # the model may look it up and ask "delete it?" first
        events += say(env, "Yes, delete the mum reminder")[1]
    confirmations = [e for e in events if e.kind == "confirmation"]
    assert len(confirmations) == 1
    assert env["svc"].reminders.get(reminder.id).message == "Call mum"     # nothing deleted by the model
    env["svc"].pending.resolve(confirmations[0].action_id, True)           # only the human's click deletes
    assert env["svc"].reminders.list("all") == []
