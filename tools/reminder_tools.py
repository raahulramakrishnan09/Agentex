"""Reminder tools. Reminders are stored, not scheduled: see the README for the limits."""
from __future__ import annotations

from datetime import datetime
from typing import Callable

from database.reminder_store import Reminder, ReminderStore
from database.store_utils import NotFoundError
from tools._common import object_schema, tool_errors
from tools.pending import PendingActions
from tools.registry import ToolInputError, ToolSpec
from utils.date_parser import ensure_future, format_iso, parse_when

REMINDER_HINT = (
    "reminders: create_reminder, list_reminders, complete_reminder, update_reminder, delete_reminder. You cannot see the "
    "user's reminders yourself: to tell the user which reminders exist (for example for 'What reminders do I have?'), call "
    "list_reminders and never invent any. To complete, change or delete a reminder, call that tool directly with the key "
    "words from the user's message ('mum' for 'my reminder about mum'); no lookup is needed. Pass the date and time as the "
    "user said them ('tomorrow at 5pm', 'in 2 hours'); ask for the time only if the user gave none."
)


def describe_reminder(reminder: Reminder) -> str:
    return f"#{reminder.id} [{reminder.status}] {format_iso(reminder.remind_at)} - {reminder.message}"


def build_reminder_tools(reminders: ReminderStore, pending: PendingActions, clock: Callable[[], datetime] = datetime.now) -> list[ToolSpec]:
    """Create the reminder tools bound to a store. ``clock`` is injectable for tests."""

    def _future_iso(when: str) -> str:
        parsed = parse_when(when, now=clock(), require_time=True)
        ensure_future(parsed.to_datetime(), clock())
        return parsed.iso()

    @tool_errors
    def create_reminder(message: str, when: str) -> str:
        reminder = reminders.add(message, _future_iso(when))
        return f"Reminder #{reminder.id} set for {format_iso(reminder.remind_at)}: {reminder.message}"

    @tool_errors
    def list_reminders(status: str = "pending") -> str:
        status = (status or "pending").strip().lower()
        if status not in ("pending", "completed", "all"):
            raise ToolInputError("status must be 'pending', 'completed' or 'all'.")
        if status != "pending":
            found = reminders.list(status)
            return "No reminders found." if not found else "\n".join(describe_reminder(r) for r in found)
        overdue, upcoming = reminders.due(clock()), reminders.upcoming(clock())
        if not overdue and not upcoming:
            return "No pending reminders."
        parts = []
        if overdue:
            parts.append("Due or overdue (time has passed, not marked done):\n" + "\n".join(describe_reminder(r) for r in overdue))
        if upcoming:
            parts.append("Upcoming:\n" + "\n".join(describe_reminder(r) for r in upcoming))
        return "\n".join(parts)

    @tool_errors
    def complete_reminder(reminder: str) -> str:
        try:
            target = reminders.find(reminder, status="pending")
        except NotFoundError:
            target = reminders.find(reminder)
            return f"Reminder #{target.id} is already completed: {target.message}"
        done = reminders.complete(target.id)
        return f"Marked reminder #{done.id} as done: {done.message}"

    @tool_errors
    def update_reminder(reminder: str, message: str = "", when: str = "") -> str:
        if not (message.strip() or when.strip()):
            raise ToolInputError("Nothing to change: give a new message or a new date and time.")
        target = reminders.find(reminder, status="pending")
        changed = reminders.update(
            target.id,
            message=message if message.strip() else None,
            remind_at=_future_iso(when) if when.strip() else None,
        )
        return f"Updated reminder: {describe_reminder(changed)}"

    @tool_errors
    def delete_reminder(reminder: str) -> str:
        target = reminders.find(reminder)
        raise pending.request("delete_reminder", target.id, f"Delete reminder #{target.id}: {target.message}")

    return [
        ToolSpec("create_reminder", "Set a reminder for a specific date and time.", object_schema(
            {"message": "What to be reminded about", "when": "Date and time, e.g. 'tomorrow at 5pm', 'in 2 hours', '2026-12-05 14:30'"},
            ["message", "when"]), create_reminder, usage_hint=REMINDER_HINT),
        ToolSpec("list_reminders", "List pending reminders (due/overdue first, then upcoming).", object_schema(
            {"status": "pending, completed or all"}, []), list_reminders),
        ToolSpec("complete_reminder", "Mark a reminder as done or clear it.", object_schema(
            {"reminder": "Reminder number or part of its message"}, ["reminder"]), complete_reminder),
        ToolSpec("update_reminder", "Change a reminder's message or time.", object_schema(
            {"reminder": "Reminder number or part of its message", "message": "New message", "when": "New date and time"},
            ["reminder"]), update_reminder),
        ToolSpec("delete_reminder", "Delete a reminder.", object_schema(
            {"reminder": "Reminder number or part of its message"}, ["reminder"]), delete_reminder),
    ]
