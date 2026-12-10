"""Who may open a session, and the live sessions (Phase 6): API keys, per-key limits, draining."""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from openflux.auth import KeyStore

log = logging.getLogger(__name__)


class Gate:
    def __init__(self, keys: Optional[KeyStore] = None):
        self.keys = keys or KeyStore({})
        self.draining = False
        self.connections: set = set()  # live ListenConnections (event-loop thread only)

    # ---- shutdown (openflux/serve.py, on the event loop) ------------------------------------------
    def begin_drain(self, grace_s: float) -> int:
        """Refuse new sessions from now on; tell the live ones. Returns how many are live."""
        self.draining = True
        for c in list(self.connections):
            asyncio.ensure_future(c.notify_shutdown(grace_s))
        return len(self.connections)

    def close_all(self) -> None:
        for c in list(self.connections):
            asyncio.ensure_future(c.close_for_shutdown())
