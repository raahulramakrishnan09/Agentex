"""Shared helpers for the task, reminder and pending-action stores."""
from __future__ import annotations

import re
from contextlib import contextmanager
from typing import Iterator, Sequence

from sqlalchemy.exc import SQLAlchemyError

from database.db import DatabaseError
from utils.logger import get_logger

logger = get_logger("database.store")


class StoreError(ValueError):
    """A request the store cannot fulfil. The message is safe to show to the user."""


class NotFoundError(StoreError):
    """No record matches."""


class AmbiguousReferenceError(StoreError):
    """A reference (part of a title) matches several records."""


@contextmanager
def db_errors(action: str) -> Iterator[None]:
    """Convert SQLAlchemy errors into DatabaseError with logging."""
    try:
        yield
    except SQLAlchemyError as exc:
        logger.exception("Database error while trying to %s", action)
        raise DatabaseError(f"Failed to {action}: {exc}") from exc


# Words people (and models) wrap around the real name: "the milk task", "my reminder about mum".
_FILLER_WORDS = frozenset({"the", "a", "an", "my", "that", "this", "it", "task", "tasks", "reminder", "reminders", "about"})


def match_candidates(rows: Sequence[tuple[int, str]], ref: str) -> list[tuple[int, str]]:
    """Rows whose title contains ``ref``; failing that, rows containing all of its key words.

    "the milk task" and "my reminder about mum" are reduced to "milk" and "mum", so the exact
    phrasing of the reference does not matter. Plain substring matches are always tried first.
    """
    ref_lower = ref.strip().lower()
    direct = [(rid, title) for rid, title in rows if ref_lower in title.lower()]
    if direct:
        return direct
    words = [w for w in re.findall(r"\w+", ref_lower) if w not in _FILLER_WORDS]
    if not words:
        return []
    return [(rid, title) for rid, title in rows if all(w in title.lower() for w in words)]


def pick_one(candidates: Sequence[tuple[int, str]], ref: str, noun: str) -> int:
    """Choose the record a text reference means; exact title wins, otherwise it must be unique."""
    exact = [cid for cid, title in candidates if title.strip().lower() == ref.strip().lower()]
    if len(exact) == 1:
        return exact[0]
    if not candidates:
        raise NotFoundError(f"No {noun} matches '{ref}'.")
    if len(candidates) == 1:
        return candidates[0][0]
    listing = "; ".join(f"#{cid} {title}" for cid, title in candidates[:6])
    raise AmbiguousReferenceError(
        f"'{ref}' matches several {noun}s: {listing}. Ask the user which one, or use the number."
    )
