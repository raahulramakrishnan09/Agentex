"""Reminders in SQLite.

Reminders are stored, not scheduled: nothing fires while the app is closed.
``due()`` returns every pending reminder whose time has passed, so reminders
missed while the app was closed are found again at the next start.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import text
from sqlalchemy.engine import Engine

from database.store_utils import NotFoundError, StoreError, db_errors, pick_one

MESSAGE_MAX = 300
_COLUMNS = "id, message, remind_at, status, created_at, completed_at"
_MINUTE = "%Y-%m-%dT%H:%M"


@dataclass(frozen=True)
class Reminder:
    id: int
    message: str
    remind_at: str
    status: str
    created_at: str
    completed_at: str | None


def _clean(message: str) -> str:
    message = " ".join((message or "").split())
    if not message:
        raise StoreError("The reminder needs a message.")
    if len(message) > MESSAGE_MAX:
        raise StoreError(f"The message is too long (maximum {MESSAGE_MAX} characters).")
    return message


class ReminderStore:
    """CRUD for reminders."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def add(self, message: str, remind_at: str) -> Reminder:
        message = _clean(message)
        with db_errors("create reminder"), self._engine.begin() as conn:
            result = conn.execute(
                text("INSERT INTO reminders (message, remind_at) VALUES (:message, :at)"),
                {"message": message, "at": remind_at},
            )
            reminder_id = int(result.lastrowid)
        return self.get(reminder_id)

    def get(self, reminder_id: int) -> Reminder:
        with db_errors("load reminder"), self._engine.connect() as conn:
            row = conn.execute(text(f"SELECT {_COLUMNS} FROM reminders WHERE id = :id"), {"id": reminder_id}).first()
        if row is None:
            raise NotFoundError(f"There is no reminder #{reminder_id}.")
        return Reminder(*row)

    def list(self, status: str = "pending") -> list[Reminder]:
        where, params = ("", {}) if status == "all" else ("WHERE status = :status", {"status": status})
        with db_errors("list reminders"), self._engine.connect() as conn:
            rows = conn.execute(
                text(f"SELECT {_COLUMNS} FROM reminders {where} ORDER BY remind_at, id"), params
            ).all()
        return [Reminder(*row) for row in rows]

    def due(self, now: datetime | None = None) -> list[Reminder]:
        """Pending reminders whose time has come or passed (including those missed while the app was closed)."""
        now = now or datetime.now()
        return [r for r in self.list("pending") if r.remind_at <= now.strftime(_MINUTE)]

    def upcoming(self, now: datetime | None = None) -> list[Reminder]:
        """Pending reminders still in the future."""
        now = now or datetime.now()
        return [r for r in self.list("pending") if r.remind_at > now.strftime(_MINUTE)]

    def find(self, ref: str, status: str | None = None) -> Reminder:
        """Resolve '3', '#3' or part of the message to exactly one reminder."""
        ref = (ref or "").strip()
        if not ref:
            raise StoreError("Say which reminder (its number or part of its message).")
        if ref.lstrip("#").isdigit():
            reminder = self.get(int(ref.lstrip("#")))
            if status and reminder.status != status:
                raise NotFoundError(f"Reminder #{reminder.id} is {reminder.status}, not {status}.")
            return reminder
        with db_errors("search reminders"), self._engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT id, message FROM reminders WHERE (:status IS NULL OR status = :status) "
                    "AND instr(lower(message), lower(:q)) > 0 ORDER BY id"
                ),
                {"status": status, "q": ref},
            ).all()
        return self.get(pick_one(rows, ref, "reminder"))

    def complete(self, reminder_id: int) -> Reminder:
        with db_errors("complete reminder"), self._engine.begin() as conn:
            conn.execute(
                text("UPDATE reminders SET status = 'completed', completed_at = datetime('now') WHERE id = :id"),
                {"id": reminder_id},
            )
        return self.get(reminder_id)

    def update(self, reminder_id: int, message: str | None = None, remind_at: str | None = None) -> Reminder:
        current = self.get(reminder_id)
        with db_errors("update reminder"), self._engine.begin() as conn:
            conn.execute(
                text("UPDATE reminders SET message = :m, remind_at = :at WHERE id = :id"),
                {"m": _clean(message) if message is not None else current.message,
                 "at": remind_at or current.remind_at, "id": reminder_id},
            )
        return self.get(reminder_id)

    def delete(self, reminder_id: int) -> None:
        self.get(reminder_id)
        with db_errors("delete reminder"), self._engine.begin() as conn:
            conn.execute(text("DELETE FROM reminders WHERE id = :id"), {"id": reminder_id})
