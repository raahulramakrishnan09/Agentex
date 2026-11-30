"""Human-in-the-loop confirmation for destructive actions.

A delete tool never deletes. It records a pending action and tells the model to
ask the user; only ``resolve(action_id, confirm=True)``, called by the UI when the
user clicks Confirm, performs the deletion. The model cannot confirm by itself.
"""
from __future__ import annotations

from database.pending_store import PendingAction, PendingStore
from database.reminder_store import ReminderStore
from database.store_utils import NotFoundError
from database.task_store import TaskStore
from tools.registry import ConfirmationRequired
from utils.context import current_conversation
from utils.logger import get_logger

logger = get_logger("tools.pending")


class PendingActions:
    """Creates and resolves pending destructive actions."""

    def __init__(self, store: PendingStore, tasks: TaskStore, reminders: ReminderStore) -> None:
        self._store = store
        self._tasks = tasks
        self._reminders = reminders

    def request(self, kind: str, target_id: int, description: str) -> ConfirmationRequired:
        """Record the action and return the exception a tool should raise."""
        action = self._store.create(current_conversation.get(), kind, target_id, description)
        return ConfirmationRequired(
            action.id,
            f"NOT DELETED YET. {description} is waiting for the user's confirmation: the app shows Confirm and "
            "Cancel buttons. Tell the user to confirm or cancel there. Do not call the delete tool again.",
        )

    def list_pending(self, conversation_id: int | None = None) -> list[PendingAction]:
        return self._store.list_pending(conversation_id)

    def resolve(self, action_id: int, confirm: bool) -> str:
        """Carry out (confirm=True) or drop (confirm=False) a pending action. Returns a message for the user."""
        action = self._store.get(action_id)
        if action.status != "pending":
            return f"That request was already {action.status}."
        if not confirm:
            self._store.set_status(action_id, "cancelled")
            return f"Cancelled: {action.description}. Nothing was deleted."
        try:
            if action.kind == "delete_task":
                self._tasks.delete(action.target_id)
            elif action.kind == "delete_reminder":
                self._reminders.delete(action.target_id)
            else:
                raise ValueError(f"Unknown action kind '{action.kind}'")
        except NotFoundError:
            self._store.set_status(action_id, "confirmed")
            return f"{action.description}: it no longer exists, so nothing was deleted."
        self._store.set_status(action_id, "confirmed")
        logger.info("Confirmed and executed %s #%d", action.kind, action.target_id)
        return f"Deleted {action.description.removeprefix('Delete ')}."
