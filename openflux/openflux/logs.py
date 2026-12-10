"""Logging setup (Phase 6): one JSON object per line, or plain text for development.

    OPENFLUX_LOG_FORMAT=json|text   OPENFLUX_LOG_LEVEL=INFO

Inside a /v2/listen session every record carries that session's `request_id` (the same id the
client sees in its messages), set once with `request_id_var` and inherited by the session's tasks.
Extra fields: log.info("...", extra={"fields": {...}}) adds them to the JSON object.
"""

from __future__ import annotations

import contextvars
import json
import logging
import time
from typing import Optional

request_id_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("request_id", default=None)


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = request_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        rid = getattr(record, "request_id", None)
        if rid:
            out["request_id"] = rid
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            out.update(fields)
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


class TextFormatter(logging.Formatter):
    def __init__(self):
        super().__init__("%(asctime)s %(levelname)s %(name)s: %(message)s")

    def format(self, record: logging.LogRecord) -> str:
        s = super().format(record)
        rid = getattr(record, "request_id", None)
        fields = getattr(record, "fields", None)
        if rid:
            s += f" [request_id={rid}]"
        if isinstance(fields, dict) and fields:
            s += " " + " ".join(f"{k}={v}" for k, v in fields.items())
        return s


def adopt_logger(name: str, level: str = "WARNING") -> None:
    """Send a library logger that installed its own handler (NeMo) through ours instead."""
    lg = logging.getLogger(name)
    lg.handlers[:] = []
    lg.propagate = True
    lg.setLevel(level)


def setup_logging(fmt: str = "text", level: str = "INFO") -> None:
    """Route every logger (uvicorn's too) through one handler on the root logger."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    handler.addFilter(_RequestIdFilter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers[:] = []
        lg.propagate = True
