from datetime import datetime

import pytest

from tests.unit.helpers import make_engine
from tools.services import build_services

NOW = datetime(2026, 11, 30, 10, 0)     # a Monday, 10:00


@pytest.fixture()
def engine(tmp_path):
    return make_engine(tmp_path)


@pytest.fixture()
def svc(engine):
    return build_services(engine, lambda: NOW)


def run(svc, tool, **args):
    return svc.registry.execute(tool, args)


# ------------------------------------------------------------------ registry
def test_all_tools_are_registered_with_valid_schemas(svc):
    names = svc.registry.names()
    assert names == ["calculator", "create_task", "list_tasks", "complete_task", "update_task", "delete_task",
                     "create_reminder", "list_reminders", "complete_reminder", "update_reminder", "delete_reminder"]
    for schema in svc.registry.openai_schemas():
        params = schema["function"]["parameters"]
        assert set(params["required"]) <= set(params["properties"])
        assert schema["function"]["description"]


def test_usage_hints_cover_calculator_tasks_and_reminders(svc):
    hints = svc.registry.usage_hints()
    assert [h.split(":")[0] for h in hints] == ["calculator", "tasks", "reminders"]


def test_argument_validation_applies_to_the_new_tools(svc):
    assert not run(svc, "create_task", title=5).ok
    assert "unexpected argument" in run(svc, "create_task", title="x", priority="high").content
    assert "missing required" in run(svc, "create_task").content


# --------------------------------------------------------------------- tasks
def test_create_task_with_and_without_a_due_date(svc):
    assert run(svc, "create_task", title="Buy milk", due="tomorrow").content == "Created task #1: Buy milk (due 2026-12-01)"
    assert run(svc, "create_task", title="Call mum", due="tomorrow at 5pm").content.endswith("(due 2026-12-01 17:00)")
    assert run(svc, "create_task", title="Water plants").content.endswith("(no due date)")
    assert [t.due for t in svc.tasks.list("all")] == ["2026-12-01", "2026-12-01T17:00", None]


def test_create_task_rejects_bad_input_and_stores_nothing(svc):
    assert "couldn't understand" in run(svc, "create_task", title="x", due="whenever").content
    assert "ambiguous" in run(svc, "create_task", title="x", due="12/05/2026").content
    assert "needs a title" in run(svc, "create_task", title="  ").content
    assert svc.tasks.list("all") == []


def test_list_tasks(svc):
    assert run(svc, "list_tasks").content == "No tasks found."
    run(svc, "create_task", title="soon", due="tomorrow")
    run(svc, "create_task", title="old", due="2026-11-01")
    run(svc, "create_task", title="later", due="2026-12-20")
    done = run(svc, "create_task", title="finished")
    svc.tasks.complete(4)
    text = run(svc, "list_tasks").content
    assert text.startswith("3 task(s):") and "finished" not in text
    assert "old" in run(svc, "list_tasks", due="overdue").content and "soon" not in run(svc, "list_tasks", due="overdue").content
    assert "soon" in run(svc, "list_tasks", due="tomorrow").content
    assert "finished" in run(svc, "list_tasks", status="completed").content
    assert run(svc, "list_tasks", status="all").content.startswith("4 task(s):")
    assert done.ok


def test_list_tasks_rejects_a_bad_status_or_filter(svc):
    assert "status must be" in run(svc, "list_tasks", status="started").content
    assert not run(svc, "list_tasks", due="whenever").ok


def test_complete_task_by_title_number_and_repeat(svc):
    run(svc, "create_task", title="Buy milk")
    run(svc, "create_task", title="Buy bread")
    assert run(svc, "complete_task", task="milk").content == "Completed task #1: Buy milk"
    assert run(svc, "complete_task", task="#2").content == "Completed task #2: Buy bread"
    assert "already completed" in run(svc, "complete_task", task="milk").content


def test_complete_task_ambiguous_or_missing(svc):
    run(svc, "create_task", title="Buy milk")
    run(svc, "create_task", title="Buy bread")
    result = run(svc, "complete_task", task="buy")
    assert not result.ok and "#1" in result.content and "#2" in result.content
    assert "No task matches" in run(svc, "complete_task", task="walk the dog").content
    assert "no task #99" in run(svc, "complete_task", task="99").content.lower()


def test_update_task(svc):
    run(svc, "create_task", title="Buy milk", due="tomorrow")
    assert "Buy oat milk" in run(svc, "update_task", task="milk", title="Buy oat milk").content
    assert "(due 2026-12-04)" in run(svc, "update_task", task="oat", due="friday").content
    assert "due" not in run(svc, "update_task", task="oat", due="none").content
    assert svc.tasks.get(1).due is None
    assert "Nothing to change" in run(svc, "update_task", task="oat").content
    assert not run(svc, "update_task", task="oat", due="whenever").ok


def test_delete_task_never_deletes_without_confirmation(svc):
    run(svc, "create_task", title="Buy milk")
    result = run(svc, "delete_task", task="milk")
    assert result.ok and result.pending_action_id and "NOT DELETED YET" in result.content
    assert svc.tasks.get(1).title == "Buy milk"
    svc.pending.resolve(result.pending_action_id, True)
    assert svc.tasks.list("all") == []


def test_delete_task_errors(svc):
    assert "No task matches" in run(svc, "delete_task", task="ghost").content
    run(svc, "create_task", title="a one")
    run(svc, "create_task", title="a two")
    assert "several" in run(svc, "delete_task", task="a").content


# ----------------------------------------------------------------- reminders
def test_create_reminder(svc):
    result = run(svc, "create_reminder", message="Call mum", when="tomorrow at 5pm")
    assert result.content == "Reminder #1 set for 2026-12-01 17:00: Call mum"
    assert run(svc, "create_reminder", message="Stretch", when="in 2 hours").content.startswith("Reminder #2 set for 2026-11-30 12:00")


def test_create_reminder_rejects_unclear_or_past_times(svc):
    assert "time of day" in run(svc, "create_reminder", message="x", when="tomorrow").content
    assert "ambiguous" in run(svc, "create_reminder", message="x", when="tomorrow at 5").content
    assert "ambiguous" in run(svc, "create_reminder", message="x", when="at 5").content
    assert "in the past" in run(svc, "create_reminder", message="x", when="2026-11-30 09:00").content
    assert "couldn't understand" in run(svc, "create_reminder", message="x", when="sometime").content
    assert "needs a message" in run(svc, "create_reminder", message=" ", when="tomorrow at 5pm").content
    assert svc.reminders.list("all") == []


def test_list_reminders_separates_overdue_from_upcoming(engine, svc):
    run(svc, "create_reminder", message="take medicine", when="tomorrow at 8am")
    run(svc, "create_reminder", message="dentist", when="2026-12-10 09:00")
    later = build_services(engine, lambda: datetime(2026, 12, 2, 9, 0))        # the app is opened two days later
    text = run(later, "list_reminders").content
    assert text.index("Due or overdue") < text.index("take medicine") < text.index("Upcoming") < text.index("dentist")
    assert run(later, "list_reminders", status="completed").content == "No reminders found."


def test_list_reminders_when_empty(svc):
    assert run(svc, "list_reminders").content == "No pending reminders."


def test_complete_update_and_delete_reminders(svc):
    run(svc, "create_reminder", message="Call mum", when="tomorrow at 5pm")
    assert "Updated reminder" in run(svc, "update_reminder", reminder="mum", when="tomorrow at 6pm").content
    assert svc.reminders.get(1).remind_at == "2026-12-01T18:00"
    assert "in the past" in run(svc, "update_reminder", reminder="mum", when="2026-11-01 10:00").content
    assert "Nothing to change" in run(svc, "update_reminder", reminder="mum").content
    assert run(svc, "complete_reminder", reminder="mum").content == "Marked reminder #1 as done: Call mum"
    assert "already completed" in run(svc, "complete_reminder", reminder="mum").content
    assert not run(svc, "update_reminder", reminder="mum", message="x").ok       # completed reminders are not editable


def test_delete_reminder_needs_confirmation(svc):
    run(svc, "create_reminder", message="Call mum", when="tomorrow at 5pm")
    result = run(svc, "delete_reminder", reminder="mum")
    assert result.pending_action_id and svc.reminders.get(1)
    svc.pending.resolve(result.pending_action_id, False)
    assert svc.reminders.get(1)



def test_tool_text_gives_the_model_no_reason_to_ask_before_acting(svc):
    # Probe finding: "must confirm in the app" made the model ask the user first instead of calling delete_*.
    descriptions = {s["function"]["name"]: s["function"]["description"] for s in svc.registry.openai_schemas()}
    assert "confirm" not in descriptions["delete_task"].lower() and "confirm" not in descriptions["delete_reminder"].lower()
    hints = " ".join(svc.registry.usage_hints())
    assert "confirm in the app" not in hints
    assert "never invent any" in hints and "do not ask for more details first" in hints
    assert hints.count("no lookup is needed") == 2          # live finding: a lookup first led to "I'll delete it now" with no tool call
    assert hints.count("call list_tasks") == 1 and hints.count("call list_reminders") == 1

def test_tool_text_gives_the_model_no_reason_to_ask_before_acting(svc):
    # Probe finding: "must confirm in the app" made the model ask the user first instead of calling delete_*.
    descriptions = {s["function"]["name"]: s["function"]["description"] for s in svc.registry.openai_schemas()}
    assert "confirm" not in descriptions["delete_task"].lower() and "confirm" not in descriptions["delete_reminder"].lower()
    hints = " ".join(svc.registry.usage_hints())
    assert "confirm in the app" not in hints
    assert "never invent any" in hints and "do not ask for more details first" in hints
    assert hints.count("no lookup is needed") == 2          # live finding: a lookup first led to "I'll delete it now" with no tool call
    assert hints.count("call list_tasks") == 1 and hints.count("call list_reminders") == 1