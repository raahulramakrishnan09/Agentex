"""Helpers shared by the task and reminder tools."""
from __future__ import annotations

from functools import wraps
from typing import Any, Callable

from database.store_utils import StoreError
from tools.registry import ToolInputError
from utils.date_parser import DateParseError


def tool_errors(func: Callable[..., str]) -> Callable[..., str]:
    """Turn store and date-parser errors into ToolInputError so the model sees a clear message."""

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> str:
        try:
            return func(*args, **kwargs)
        except (StoreError, DateParseError) as exc:
            raise ToolInputError(str(exc)) from exc

    return wrapper


def object_schema(properties: dict[str, str], required: list[str]) -> dict[str, Any]:
    """JSON schema of string arguments: ``{name: description}``."""
    return {
        "type": "object",
        "properties": {name: {"type": "string", "description": desc} for name, desc in properties.items()},
        "required": required,
    }
