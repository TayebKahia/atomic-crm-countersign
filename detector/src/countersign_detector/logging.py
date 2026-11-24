"""Structured JSON logging: one JSON object per line, context passed through `extra=`.

Logs carry ids, counts, hashes and timings, never a note's text. An exception is written
as its type and traceback without its message, because a message can quote the text that
failed to parse."""

import json
import logging
import sys
import traceback
from datetime import UTC, datetime
from typing import Any, TextIO

# Attributes every LogRecord carries; anything else on a record came from `extra=`.
_STANDARD_ATTRIBUTES = frozenset(
    logging.LogRecord("", 0, "", 0, "", None, None).__dict__.keys()
    | {"message", "asctime", "color_message"}
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRIBUTES:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = _without_messages(record.exc_info)
        return json.dumps(payload, default=_without_message)


def configure_logging(level: str, stream: TextIO | None = None) -> None:
    """Route all logging through one JSON handler. Call once per entrypoint."""
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


def _without_messages(exc_info: Any) -> str:
    """An exception chain as tracebacks and qualified type names, oldest first."""
    _, error, _ = exc_info
    if not isinstance(error, BaseException):
        return ""
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    parts: list[str] = []
    for link in reversed(chain):
        parts.append("Traceback (most recent call last):\n")
        parts.extend(traceback.format_tb(link.__traceback__))
        kind = type(link)
        name = (
            kind.__qualname__
            if kind.__module__ in ("builtins", "__main__")
            else f"{kind.__module__}.{kind.__qualname__}"
        )
        parts.append(name + "\n")
    return "".join(parts)


def _without_message(value: object) -> str:
    """What json cannot write becomes its str(), but an exception becomes its type only."""
    if isinstance(value, BaseException):
        return type(value).__name__
    return str(value)
