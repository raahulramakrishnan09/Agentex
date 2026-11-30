import pytest

from database.pending_store import PendingStore
from database.reminder_store import ReminderStore
from database.store_utils import NotFoundError
from database.task_store import TaskStore
from memory.conversation_memory import ConversationMemory
from tests.unit.helpers import make_engine
from tools.pending import PendingActions
from tools.registry import ConfirmationRequired
from utils.context import current_conversation


@pytest.fixture()
def env(tmp_path):
    engine = make_engine(tmp_path)
    tasks, reminders, store = TaskStore(engine), ReminderStore(engine), PendingStore(engine)
    memory = ConversationMemory(engine)
    return {"tasks": tasks, "reminders": reminders, "store": store, "memory": memory,
            "pending": PendingActions(store, tasks, reminders)}


def request_delete(env, cid, task):
    current_conversation.set(cid)
    try:
        return env["pending"].request("delete_task", task.id, f"Delete task #{task.id}: {task.title}")
    finally:
        current_conversation.set(None)


def test_request_records_the_action_and_deletes_nothing(env):
    cid = env["memory"].create_conversation()
    task = env["tasks"].add("Buy milk")
    exc = request_delete(env, cid, task)
    assert isinstance(exc, ConfirmationRequired) and "NOT DELETED YET" in exc.message
    assert env["tasks"].get(task.id).title == "Buy milk"
    pending = env["store"].get(exc.action_id)
    assert (pending.conversation_id, pending.kind, pending.status) == (cid, "delete_task", "pending")


def test_the_same_request_twice_creates_one_pending_action(env):
    cid = env["memory"].create_conversation()
    task = env["tasks"].add("x")
    assert request_delete(env, cid, task).action_id == request_delete(env, cid, task).action_id
    assert len(env["pending"].list_pending(cid)) == 1


def test_confirm_deletes_the_task(env):
    cid = env["memory"].create_conversation()
    task = env["tasks"].add("Buy milk")
    action_id = request_delete(env, cid, task).action_id
    assert "Deleted" in env["pending"].resolve(action_id, True)
    with pytest.raises(NotFoundError):
        env["tasks"].get(task.id)
    assert env["pending"].list_pending(cid) == []


def test_cancel_keeps_the_task(env):
    cid = env["memory"].create_conversation()
    task = env["tasks"].add("Buy milk")
    action_id = request_delete(env, cid, task).action_id
    assert "Nothing was deleted" in env["pending"].resolve(action_id, False)
    assert env["tasks"].get(task.id).status == "pending"
    assert env["store"].get(action_id).status == "cancelled"


def test_an_action_can_only_be_resolved_once(env):
    cid = env["memory"].create_conversation()
    task = env["tasks"].add("x")
    action_id = request_delete(env, cid, task).action_id
    env["pending"].resolve(action_id, False)
    assert "already cancelled" in env["pending"].resolve(action_id, True)
    assert env["tasks"].get(task.id)          # the late "confirm" did nothing


def test_confirming_after_the_target_is_gone_is_handled(env):
    cid = env["memory"].create_conversation()
    task = env["tasks"].add("x")
    action_id = request_delete(env, cid, task).action_id
    env["tasks"].delete(task.id)
    assert "no longer exists" in env["pending"].resolve(action_id, True)


def test_reminder_deletion_flow(env):
    cid = env["memory"].create_conversation()
    reminder = env["reminders"].add("Call mum", "2026-12-01T17:00")
    current_conversation.set(cid)
    action_id = env["pending"].request("delete_reminder", reminder.id, f"Delete reminder #{reminder.id}: Call mum").action_id
    current_conversation.set(None)
    assert env["reminders"].get(reminder.id)
    env["pending"].resolve(action_id, True)
    with pytest.raises(NotFoundError):
        env["reminders"].get(reminder.id)


def test_pending_actions_are_isolated_per_conversation(env):
    first, second = env["memory"].create_conversation(), env["memory"].create_conversation()
    request_delete(env, first, env["tasks"].add("a"))
    assert len(env["pending"].list_pending(first)) == 1 and env["pending"].list_pending(second) == []


def test_deleting_a_conversation_removes_its_pending_actions(env):
    cid = env["memory"].create_conversation()
    request_delete(env, cid, env["tasks"].add("a"))
    env["memory"].delete_conversation(cid)
    assert env["pending"].list_pending() == []


def test_unknown_action_id(env):
    with pytest.raises(NotFoundError):
        env["pending"].resolve(999, True)
