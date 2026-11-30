"""Wires the stores, the confirmation service and every tool together."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from sqlalchemy.engine import Engine

from database.pending_store import PendingStore
from database.reminder_store import ReminderStore
from database.task_store import TaskStore
from tools.calculator_tool import CALCULATOR_TOOL
from tools.pending import PendingActions
from tools.registry import ToolRegistry
from tools.reminder_tools import build_reminder_tools
from tools.task_tools import build_task_tools


@dataclass(frozen=True)
class Services:
    """Everything the app needs for tasks and reminders; the UI uses the stores directly."""

    registry: ToolRegistry
    tasks: TaskStore
    reminders: ReminderStore
    pending: PendingActions


def build_services(engine: Engine, clock: Callable[[], datetime] = datetime.now) -> Services:
    tasks, reminders = TaskStore(engine), ReminderStore(engine)
    pending = PendingActions(PendingStore(engine), tasks, reminders)
    registry = ToolRegistry([CALCULATOR_TOOL, *build_task_tools(tasks, pending, clock), *build_reminder_tools(reminders, pending, clock)])
    return Services(registry, tasks, reminders, pending)
