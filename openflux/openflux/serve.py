"""Server entry point with a graceful shutdown (Phase 6).

    python -m openflux.serve          (the container's command)

uvicorn on its own closes every open WebSocket at once on SIGTERM (code 1012), cutting live
conversations mid-sentence. Here the first SIGTERM/SIGINT starts a drain instead:

  1. new /v2/listen connections are refused (SHUTTING_DOWN, close 1013: "try again later"),
     /ready answers 503, so a load balancer stops sending traffic;
  2. live sessions get a Warning (SERVER_SHUTTING_DOWN, with the seconds left) and keep working;
  3. once they have all ended, or OPENFLUX_SHUTDOWN_GRACE_SECONDS have passed (the rest then get
     an Error and are closed), uvicorn shuts down as usual.

A second signal exits at once. Set the orchestrator's stop timeout above the grace period
(docker-compose.yml: stop_grace_period).
"""

from __future__ import annotations

import logging
import time
from types import FrameType
from typing import Optional

import uvicorn

from openflux.config import settings
from openflux.logs import setup_logging

log = logging.getLogger("openflux.serve")


class DrainingServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config, app_module, grace_s: float):
        super().__init__(config)
        self.app_module = app_module
        self.grace_s = grace_s
        self._drain_requested = False
        self._deadline: Optional[float] = None
        self._closing_at: Optional[float] = None

    def handle_exit(self, sig: int, frame: Optional[FrameType]) -> None:
        if self._drain_requested or self.grace_s <= 0:
            return super().handle_exit(sig, frame)  # second signal: now
        self._captured_signals.append(sig)
        self._drain_requested = True

    async def on_tick(self, counter: int) -> bool:
        if self._drain_requested and self._deadline is None:
            self._deadline = time.monotonic() + self.grace_s
            n = self.app_module.begin_drain(self.grace_s)
            log.info("shutting down: draining %d live session(s), up to %.0f s", n, self.grace_s)
        if self._deadline is not None and not self.should_exit:
            live = self.app_module.live_sessions()
            now = time.monotonic()
            if live == 0:
                log.info("all sessions ended; stopping")
                self.should_exit = True
            elif self._closing_at is None and now >= self._deadline:
                log.warning("grace period over; closing %d session(s)", live)
                self.app_module.close_all_sessions()
                self._closing_at = now
            elif self._closing_at is not None and now - self._closing_at > 1.0:
                self.should_exit = True
        return await super().on_tick(counter)


def main() -> None:
    setup_logging(settings.log_format, settings.log_level)
    import openflux.app as app_module

    config = uvicorn.Config(
        app_module.app, host=settings.host, port=settings.port, log_config=None,
        access_log=settings.access_log,
        ws_ping_interval=settings.ws_ping_interval_s, ws_ping_timeout=settings.ws_ping_interval_s,
        ws_max_size=settings.ws_max_message_bytes,
        timeout_graceful_shutdown=5,
    )
    DrainingServer(config, app_module, settings.shutdown_grace_seconds).run()


if __name__ == "__main__":
    main()
