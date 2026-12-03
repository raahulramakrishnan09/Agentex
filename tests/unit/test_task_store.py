from datetime import datetime

import pytest

from database.store_utils import AmbiguousReferenceError, NotFoundError, StoreError
from database.task_store import UNSET, TaskStore
from tests.unit.helpers import make_engine
from utils.date_parser import parse_day_filter

NOW = datetime(2026, 11, 30, 10, 0)


@pytest.fixture()
def engine(tmp_path):
    return make_engine(tmp_path)


@pytest.fixture()
def store(engine):
    return TaskStore(engine)


def test_add_and_get(store):
    task = store.add("  Buy   milk ", "two litres", "2026-12-01")
    assert (task.title, task.description, task.status, task.due) == ("Buy milk", "two litres", "pending", "2026-12-01")
    assert store.get(task.id) == task


def test_validation(store):
    for title in ("", "   "):
        with pytest.raises(StoreError):
            store.add(title)
    with pytest.raises(StoreError):
        store.add("x" * 201)
    with pytest.raises(StoreError):
        store.add("ok", "y" * 1001)
    with pytest.raises(NotFoundError):
        store.get(999)


def test_list_orders_by_due_date_with_undated_and_completed_last(store):
    late = store.add("late", due="2026-12-09")
    undated = store.add("undated")
    soon = store.add("soon", due="2026-12-01T09:00")
    done = store.add("done", due="2026-11-01")
    store.complete(done.id)
    assert [t.id for t in store.list("all")] == [soon.id, late.id, undated.id, done.id]
    assert [t.id for t in store.list("pending")] == [soon.id, late.id, undated.id]
    assert [t.id for t in store.list("completed")] == [done.id]


def test_filter_by_day_week_and_overdue(store):
    today = store.add("today", due="2026-11-30")
    tomorrow = store.add("tomorrow", due="2026-12-01T17:00")
    later = store.add("later", due="2026-12-20")
    store.add("undated")
    yesterday = store.add("yesterday", due="2026-11-29")
    earlier_today = store.add("earlier today", due="2026-11-30T08:00")
    later_today = store.add("later today", due="2026-11-30T18:00")
    ids = lambda f: sorted(t.id for t in store.list("pending", parse_day_filter(f, NOW), NOW))
    assert ids("today") == sorted([today.id, earlier_today.id, later_today.id])
    assert ids("tomorrow") == [tomorrow.id]
    assert ids("this week") == sorted([today.id, tomorrow.id, earlier_today.id, later_today.id])
    assert ids("overdue") == sorted([yesterday.id, earlier_today.id])     # date-only due today is not overdue yet
    assert later.id not in ids("this week")


def test_completed_tasks_are_never_overdue(store):
    task = store.add("old", due="2026-01-01")
    store.complete(task.id)
    assert store.list("pending", parse_day_filter("overdue", NOW), NOW) == []
    assert store.get(task.id).is_overdue(NOW) is False


def test_is_overdue_rules(store):
    assert store.add("a", due="2026-11-29").is_overdue(NOW)
    assert not store.add("b", due="2026-11-30").is_overdue(NOW)
    assert store.add("c", due="2026-11-30T09:59").is_overdue(NOW)
    assert not store.add("d").is_overdue(NOW)


def test_find_by_number_and_title(store):
    milk = store.add("Buy milk")
    bread = store.add("Buy bread")
    assert store.find(str(milk.id)).id == milk.id
    assert store.find(f"#{bread.id}").id == bread.id
    assert store.find("milk").id == milk.id
    assert store.find("BUY BREAD").id == bread.id


def test_exact_title_beats_a_partial_match(store):
    exact = store.add("milk")
    store.add("buy milk")
    assert store.find("milk").id == exact.id


def test_ambiguous_and_missing_references(store):
    first, second = store.add("Buy milk"), store.add("Buy bread")
    with pytest.raises(AmbiguousReferenceError) as info:
        store.find("buy")
    assert f"#{first.id}" in str(info.value) and f"#{second.id}" in str(info.value)
    with pytest.raises(NotFoundError):
        store.find("walk the dog")
    with pytest.raises(StoreError):
        store.find("  ")


def test_find_respects_the_status_filter(store):
    done = store.add("Buy milk")
    store.complete(done.id)
    with pytest.raises(NotFoundError):
        store.find("milk", status="pending")
    with pytest.raises(NotFoundError):
        store.find(str(done.id), status="pending")
    assert store.find("milk").id == done.id


def test_wildcard_characters_in_a_search_are_literal(store):
    store.add("100% done")
    store.add("plain")
    assert store.find("100%").title == "100% done"       # a literal percent sign is just text
    with pytest.raises(NotFoundError):
        store.find("_")                                    # as a SQL LIKE wildcard this would match every title


def test_complete_sets_status_and_time(store):
    task = store.complete(store.add("x").id)
    assert task.status == "completed" and task.completed_at


def test_update_changes_only_the_given_fields(store):
    task = store.add("Buy milk", "2 litres", "2026-12-01")
    assert store.update(task.id, title="Buy oat milk").description == "2 litres"
    assert store.update(task.id, description="1 litre").title == "Buy oat milk"
    assert store.update(task.id, due="2026-12-09").due == "2026-12-09"
    assert store.update(task.id, due=None).due is None
    assert store.update(task.id, due=UNSET).due is None
    with pytest.raises(StoreError):
        store.update(task.id, title="  ")


def test_delete(store):
    task = store.add("x")
    store.delete(task.id)
    with pytest.raises(NotFoundError):
        store.get(task.id)
    with pytest.raises(NotFoundError):
        store.delete(task.id)


def test_tasks_persist_across_store_instances(engine):
    TaskStore(engine).add("survives a restart", due="2026-12-01")
    assert [t.title for t in TaskStore(engine).list("pending")] == ["survives a restart"]


def test_sql_injection_attempts_are_stored_as_plain_text(store):
    nasty = "x'); DROP TABLE tasks; --"
    store.add(nasty)
    assert store.list("all")[0].title == nasty




def test_references_with_filler_words_still_match(store):
    # Live finding: the model passed "the milk task" verbatim, which matched nothing.
    milk = store.add("Buy milk")
    store.add("Pay rent")
    for ref in ("the milk task", "my milk task", "that milk task", "milk", "the task about milk", "Milk Task"):
        assert store.find(ref).id == milk.id, ref


def test_filler_only_references_match_nothing(store):
    store.add("Buy milk")
    for ref in ("the task", "that", "my"):
        with pytest.raises(NotFoundError):
            store.find(ref)


def test_key_words_may_be_in_any_order_and_still_need_to_be_unique(store):
    store.add("Buy oat milk")
    store.add("Buy cow milk")
    assert store.find("milk oat").title == "Buy oat milk"
    with pytest.raises(AmbiguousReferenceError):
        store.find("the milk task")