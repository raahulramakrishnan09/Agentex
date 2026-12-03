"""Task tools: create, list, complete, update and delete (delete needs human confirmation)."""
from __future__ import annotations

from datetime import datetime
from typing import Callable

from database.store_utils import NotFoundError
from database.task_store import UNSET, Task, TaskStore
from tools._common import object_schema, tool_errors
from tools.pending import PendingActions
from tools.registry import ToolInputError, ToolSpec
from utils.date_parser import format_iso, parse_day_filter, parse_when

STATUSES = ("pending", "completed", "all")
_CLEAR = {"none", "no", "remove", "clear"}

TASK_HINT = (
    "tasks: create_task, list_tasks, complete_task, update_task, delete_task. You cannot see the user's tasks yourself: "
    "to tell the user which tasks exist (for example for 'What tasks do I have?'), call list_tasks and never invent any. "
    "To complete, change or delete a task, call that tool directly with the key words from the user's message ('milk' for "
    "'the milk task'); no lookup is needed, and do not ask for more details first, because the tool reports when nothing "
    "matches or several match. Pass due dates as the user said them ('tomorrow', 'next monday')."
)


def describe_task(task: Task) -> str:
    line = f"#{task.id} [{task.status}] {task.title}"
    if task.due:
        line += f" (due {format_iso(task.due)})"
    if task.description:
        line += f" - {task.description}"
    return line


def build_task_tools(tasks: TaskStore, pending: PendingActions, clock: Callable[[], datetime] = datetime.now) -> list[ToolSpec]:
    """Create the task tools bound to a store. ``clock`` is injectable for tests."""

    def _due_iso(text: str) -> str | None:
        text = (text or "").strip()
        if not text or text.lower() in _CLEAR:
            return None
        return parse_when(text, now=clock(), require_time=False).iso()

    @tool_errors
    def create_task(title: str, description: str = "", due: str = "") -> str:
        task = tasks.add(title, description, _due_iso(due))
        return f"Created task #{task.id}: {task.title}" + (f" (due {format_iso(task.due)})" if task.due else " (no due date)")

    @tool_errors
    def list_tasks(status: str = "pending", due: str = "") -> str:
        status = (status or "pending").strip().lower()
        if status not in STATUSES:
            raise ToolInputError("status must be 'pending', 'completed' or 'all'.")
        day_filter = parse_day_filter(due, now=clock()) if due.strip() else None
        if day_filter and day_filter.kind == "overdue":
            status = "pending"
        found = tasks.list(status, day_filter, now=clock())
        if not found:
            return "No tasks found."
        return f"{len(found)} task(s):\n" + "\n".join(describe_task(t) for t in found)

    @tool_errors
    def complete_task(task: str) -> str:
        try:
            target = tasks.find(task, status="pending")
        except NotFoundError:
            target = tasks.find(task)  # only to say that it is already completed
            return f"Task #{target.id} is already completed: {target.title}"
        done = tasks.complete(target.id)
        return f"Completed task #{done.id}: {done.title}"

    @tool_errors
    def update_task(task: str, title: str = "", description: str = "", due: str = "") -> str:
        if not (title.strip() or description.strip() or due.strip()):
            raise ToolInputError("Nothing to change: give a new title, description or due date.")
        target = tasks.find(task)
        changed = tasks.update(
            target.id,
            title=title if title.strip() else UNSET,
            description=description if description.strip() else UNSET,
            due=_due_iso(due) if due.strip() else UNSET,
        )
        return f"Updated task: {describe_task(changed)}"

    @tool_errors
    def delete_task(task: str) -> str:
        target = tasks.find(task)
        raise pending.request("delete_task", target.id, f"Delete task #{target.id}: {target.title}")

    return [
        ToolSpec("create_task", "Add a to-do task, optionally with a due date.", object_schema(
            {"title": "Short task title", "description": "Optional details", "due": "Optional due date, e.g. 'tomorrow', 'next monday', '2026-12-05'"},
            ["title"]), create_task, usage_hint=TASK_HINT),
        ToolSpec("list_tasks", "List tasks (pending by default), optionally filtered by due date.", object_schema(
            {"status": "pending, completed or all", "due": "Optional filter: today, tomorrow, this week, overdue, or a date"}, []), list_tasks),
        ToolSpec("complete_task", "Mark a task as done (or clear it).", object_schema(
            {"task": "Task number or part of its title"}, ["task"]), complete_task),
        ToolSpec("update_task", "Change a task's title, description or due date ('none' removes the due date).", object_schema(
            {"task": "Task number or part of its title", "title": "New title", "description": "New description", "due": "New due date, or 'none'"},
            ["task"]), update_task),
        ToolSpec("delete_task", "Delete a task.", object_schema(
            {"task": "Task number or part of its title"}, ["task"]), delete_task),
    ]
