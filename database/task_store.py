"""Tasks in SQLite. Dates arrive as ISO text (the date parser lives one layer up)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import text
from sqlalchemy.engine import Engine

from database.store_utils import NotFoundError, StoreError, db_errors, pick_one
from utils.date_parser import DayFilter

UNSET = object()
TITLE_MAX, DESCRIPTION_MAX = 200, 1000
_COLUMNS = "id, title, description, status, due, created_at, completed_at"


@dataclass(frozen=True)
class Task:
    id: int
    title: str
    description: str
    status: str
    due: str | None
    created_at: str
    completed_at: str | None

    def is_overdue(self, now: datetime | None = None) -> bool:
        """A pending task is overdue once its due date (end of day) or due time has passed."""
        if self.status != "pending" or not self.due:
            return False
        now = now or datetime.now()
        if len(self.due) == 10:
            return self.due < now.date().isoformat()
        return self.due < now.strftime("%Y-%m-%dT%H:%M")


def _clean(title: str, description: str) -> tuple[str, str]:
    title = " ".join((title or "").split())
    if not title:
        raise StoreError("The task needs a title.")
    if len(title) > TITLE_MAX:
        raise StoreError(f"The title is too long (maximum {TITLE_MAX} characters).")
    description = (description or "").strip()
    if len(description) > DESCRIPTION_MAX:
        raise StoreError(f"The description is too long (maximum {DESCRIPTION_MAX} characters).")
    return title, description


class TaskStore:
    """CRUD for tasks."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def add(self, title: str, description: str = "", due: str | None = None) -> Task:
        title, description = _clean(title, description)
        with db_errors("create task"), self._engine.begin() as conn:
            result = conn.execute(
                text("INSERT INTO tasks (title, description, due) VALUES (:title, :description, :due)"),
                {"title": title, "description": description, "due": due},
            )
            task_id = int(result.lastrowid)
        return self.get(task_id)

    def get(self, task_id: int) -> Task:
        with db_errors("load task"), self._engine.connect() as conn:
            row = conn.execute(text(f"SELECT {_COLUMNS} FROM tasks WHERE id = :id"), {"id": task_id}).first()
        if row is None:
            raise NotFoundError(f"There is no task #{task_id}.")
        return Task(*row)

    def list(self, status: str = "pending", day_filter: DayFilter | None = None, now: datetime | None = None) -> list[Task]:
        """Tasks ordered by status, then due date (undated last)."""
        now = now or datetime.now()
        clauses: list[str] = []
        params: dict[str, object] = {}
        if status != "all":
            clauses.append("status = :status")
            params["status"] = status
        if day_filter is not None and day_filter.kind == "overdue":
            clauses.append(
                "status = 'pending' AND due IS NOT NULL AND "
                "((length(due) = 10 AND due < :today) OR (length(due) > 10 AND due < :now))"
            )
            params.update(today=now.date().isoformat(), now=now.strftime("%Y-%m-%dT%H:%M"))
        elif day_filter is not None:
            clauses.append("due IS NOT NULL AND substr(due, 1, 10) BETWEEN :start AND :end")
            params.update(start=day_filter.start.isoformat(), end=day_filter.end.isoformat())
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT {_COLUMNS} FROM tasks {where} ORDER BY (status = 'completed'), (due IS NULL), due, id"
        with db_errors("list tasks"), self._engine.connect() as conn:
            rows = conn.execute(text(sql), params).all()
        return [Task(*row) for row in rows]

    def find(self, ref: str, status: str | None = None) -> Task:
        """Resolve '3', '#3' or part of a title to exactly one task."""
        ref = (ref or "").strip()
        if not ref:
            raise StoreError("Say which task (its number or part of its title).")
        if ref.lstrip("#").isdigit():
            task = self.get(int(ref.lstrip("#")))
            if status and task.status != status:
                raise NotFoundError(f"Task #{task.id} is {task.status}, not {status}.")
            return task
        with db_errors("search tasks"), self._engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT id, title FROM tasks WHERE (:status IS NULL OR status = :status) "
                    "AND instr(lower(title), lower(:q)) > 0 ORDER BY id"
                ),
                {"status": status, "q": ref},
            ).all()
        return self.get(pick_one(rows, ref, "task"))

    def complete(self, task_id: int) -> Task:
        with db_errors("complete task"), self._engine.begin() as conn:
            conn.execute(
                text("UPDATE tasks SET status = 'completed', completed_at = datetime('now') WHERE id = :id"),
                {"id": task_id},
            )
        return self.get(task_id)

    def update(self, task_id: int, title: object = UNSET, description: object = UNSET, due: object = UNSET) -> Task:
        """Change only the fields that are given. ``due=None`` removes the due date."""
        current = self.get(task_id)
        new_title, new_description = _clean(
            current.title if title is UNSET else str(title),
            current.description if description is UNSET else str(description),
        )
        new_due = current.due if due is UNSET else due
        with db_errors("update task"), self._engine.begin() as conn:
            conn.execute(
                text("UPDATE tasks SET title = :t, description = :d, due = :due WHERE id = :id"),
                {"t": new_title, "d": new_description, "due": new_due, "id": task_id},
            )
        return self.get(task_id)

    def delete(self, task_id: int) -> None:
        self.get(task_id)  # raises if missing
        with db_errors("delete task"), self._engine.begin() as conn:
            conn.execute(text("DELETE FROM tasks WHERE id = :id"), {"id": task_id})
