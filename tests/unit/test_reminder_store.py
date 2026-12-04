from datetime import datetime

import pytest

from database.reminder_store import ReminderStore
from database.store_utils import AmbiguousReferenceError, NotFoundError, StoreError
from tests.unit.helpers import make_engine

NOW = datetime(2026, 11, 30, 10, 0)


@pytest.fixture()
def engine(tmp_path):
    return make_engine(tmp_path)


@pytest.fixture()
def store(engine):
    return ReminderStore(engine)


def test_add_get_and_validation(store):
    reminder = store.add("  Call   mum ", "2026-12-01T17:00")
    assert (reminder.message, reminder.remind_at, reminder.status) == ("Call mum", "2026-12-01T17:00", "pending")
    assert store.get(reminder.id) == reminder
    for message in ("", "  "):
        with pytest.raises(StoreError):
            store.add(message, "2026-12-01T17:00")
    with pytest.raises(StoreError):
        store.add("x" * 301, "2026-12-01T17:00")
    with pytest.raises(NotFoundError):
        store.get(404)


def test_due_and_upcoming_split_at_the_current_minute(store):
    past = store.add("past", "2026-11-30T09:00")
    now_exactly = store.add("now", "2026-11-30T10:00")
    future = store.add("future", "2026-11-30T10:01")
    assert [r.id for r in store.due(NOW)] == [past.id, now_exactly.id]
    assert [r.id for r in store.upcoming(NOW)] == [future.id]


def test_reminders_missed_while_the_app_was_closed_are_found_again(engine):
    ReminderStore(engine).add("take medicine", "2026-12-01T08:00")
    ReminderStore(engine).add("later one", "2026-12-05T08:00")
    after_restart = ReminderStore(engine)                       # a new process, three days later
    due = after_restart.due(datetime(2026, 12, 4, 9, 0))
    assert [r.message for r in due] == ["take medicine"]
    assert [r.message for r in after_restart.upcoming(datetime(2026, 12, 4, 9, 0))] == ["later one"]


def test_completed_reminders_are_no_longer_due(store):
    reminder = store.add("x", "2026-11-30T09:00")
    store.complete(reminder.id)
    assert store.due(NOW) == [] and store.list("completed")[0].completed_at


def test_list_is_ordered_by_time(store):
    b = store.add("b", "2026-12-02T10:00")
    a = store.add("a", "2026-12-01T10:00")
    assert [r.id for r in store.list("pending")] == [a.id, b.id]
    assert len(store.list("all")) == 2


def test_find_update_delete(store):
    call = store.add("Call mum", "2026-12-01T17:00")
    store.add("Call dentist", "2026-12-02T17:00")
    assert store.find("mum").id == call.id
    with pytest.raises(AmbiguousReferenceError):
        store.find("call")
    with pytest.raises(NotFoundError):
        store.find("gym")
    changed = store.update(call.id, message="Call mum back", remind_at="2026-12-03T09:00")
    assert (changed.message, changed.remind_at) == ("Call mum back", "2026-12-03T09:00")
    assert store.update(call.id, remind_at=None).remind_at == "2026-12-03T09:00"
    store.delete(call.id)
    with pytest.raises(NotFoundError):
        store.get(call.id)
    with pytest.raises(NotFoundError):
        store.delete(call.id)


def test_references_with_filler_words_still_match(store):
    call = store.add("Call mum", "2026-12-01T17:00")
    store.add("Dentist appointment", "2026-12-02T09:00")
    for ref in ("the mum reminder", "my reminder about mum", "that mum reminder", "mum", "Mum Reminder"):
        assert store.find(ref).id == call.id, ref
    with pytest.raises(NotFoundError):
        store.find("my reminder")
