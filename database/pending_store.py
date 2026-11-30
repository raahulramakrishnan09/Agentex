"""Destructive actions waiting for a human decision."""
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.engine import Engine

from database.store_utils import NotFoundError, db_errors

_COLUMNS = "id, conversation_id, kind, target_id, description, status, created_at"


@dataclass(frozen=True)
class PendingAction:
    id: int
    conversation_id: int | None
    kind: str
    target_id: int
    description: str
    status: str
    created_at: str


class PendingStore:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def create(self, conversation_id: int | None, kind: str, target_id: int, description: str) -> PendingAction:
        """Create a pending action (or return the identical one that is still waiting)."""
        with db_errors("save pending action"), self._engine.begin() as conn:
            existing = conn.execute(
                text(
                    f"SELECT {_COLUMNS} FROM pending_actions WHERE status = 'pending' AND kind = :kind "
                    "AND target_id = :target AND conversation_id IS :cid"
                ),
                {"kind": kind, "target": target_id, "cid": conversation_id},
            ).first()
            if existing is not None:
                return PendingAction(*existing)
            result = conn.execute(
                text(
                    "INSERT INTO pending_actions (conversation_id, kind, target_id, description) "
                    "VALUES (:cid, :kind, :target, :description)"
                ),
                {"cid": conversation_id, "kind": kind, "target": target_id, "description": description},
            )
            action_id = int(result.lastrowid)
        return self.get(action_id)

    def get(self, action_id: int) -> PendingAction:
        with db_errors("load pending action"), self._engine.connect() as conn:
            row = conn.execute(text(f"SELECT {_COLUMNS} FROM pending_actions WHERE id = :id"), {"id": action_id}).first()
        if row is None:
            raise NotFoundError(f"There is no pending action #{action_id}.")
        return PendingAction(*row)

    def list_pending(self, conversation_id: int | None = None) -> list[PendingAction]:
        where = "WHERE status = 'pending'" + (" AND conversation_id = :cid" if conversation_id is not None else "")
        with db_errors("list pending actions"), self._engine.connect() as conn:
            rows = conn.execute(
                text(f"SELECT {_COLUMNS} FROM pending_actions {where} ORDER BY id"),
                {"cid": conversation_id} if conversation_id is not None else {},
            ).all()
        return [PendingAction(*row) for row in rows]

    def set_status(self, action_id: int, status: str) -> None:
        with db_errors("update pending action"), self._engine.begin() as conn:
            conn.execute(
                text("UPDATE pending_actions SET status = :status, resolved_at = datetime('now') WHERE id = :id"),
                {"status": status, "id": action_id},
            )
