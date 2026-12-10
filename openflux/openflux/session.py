"""Per-connection session: the asyncio side of one stream.

Converts client audio bytes to float32 samples, hands them to the Scheduler, and
receives the scheduler's events on an asyncio.Queue (delivered thread-safely).
"""

from __future__ import annotations

import asyncio
from typing import Optional

from openflux.audio import AudioDecoder
from openflux.scheduler import ClosedEvent, Scheduler


class Session:
    def __init__(self, scheduler: Scheduler, loop: Optional[asyncio.AbstractEventLoop] = None,
                 decoder: Optional[AudioDecoder] = None, language: Optional[str] = None):
        self.scheduler = scheduler
        self.loop = loop or asyncio.get_running_loop()
        self.events: asyncio.Queue = asyncio.Queue()
        self.decoder = decoder or AudioDecoder("linear16", scheduler.sample_rate, scheduler.sample_rate)
        self.closed = False
        self.recording: Optional[list] = None  # set to [] to keep the decoded audio (debugging)
        opts = {"language": language} if language is not None else {}
        self.id = scheduler.open(self._emit, **opts)  # raises SchedulerFull

    def _emit(self, event: object) -> None:
        """Called from the scheduler thread."""
        try:
            self.loop.call_soon_threadsafe(self.events.put_nowait, event)
        except RuntimeError:  # event loop already closed (shutdown): nothing to deliver to
            pass

    def send_audio(self, data: bytes) -> None:
        """Client audio in the session's encoding/sample rate."""
        if self.closed:
            return
        pcm = self.decoder.decode(data)
        if self.recording is not None and pcm.size:
            self.recording.append(pcm)
        if pcm.size:
            self.scheduler.submit_audio(self.id, pcm)

    def finish(self) -> None:
        """Client is done sending: the scheduler flushes and then emits ClosedEvent."""
        if not self.closed:
            tail = self.decoder.flush()
            if tail.size:
                self.scheduler.submit_audio(self.id, tail)
            self.closed = True
            self.scheduler.close_input(self.id)

    def finalize(self, until: Optional[float] = None) -> None:
        """The turn is about to end: ask for the STT's pending text now (comes as a final tick)."""
        if not self.closed:
            self.scheduler.finalize(self.id, until)

    def end_turn(self, at: float) -> None:
        """A turn ended at audio time `at` (turn detection uses only later audio for the next one)."""
        if not self.closed:
            self.scheduler.end_turn(self.id, at)

    def cancel(self) -> None:
        """Client disconnected: drop the stream immediately."""
        self.closed = True
        self.scheduler.cancel(self.id)

    async def next_event(self) -> object:
        return await self.events.get()

    @staticmethod
    def is_final(event: object) -> bool:
        return isinstance(event, ClosedEvent)
