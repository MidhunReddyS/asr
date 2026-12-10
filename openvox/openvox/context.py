"""One voice context, the asyncio side: text in -> segments -> scheduler -> encoded audio out.

Used by every API: an HTTP request is a context that gets all its text at once; a stream-input
socket is one context; each context_id of a multi-stream-input socket is one.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Optional, Sequence

from openvox.encode import AudioEncoder
from openvox.scheduler import ChunkEvent, Scheduler, SegmentDone, SegmentError
from openvox.text import TextBuffer
from openvox.tts.base import Alignment, SynthRequest, Voice, VoiceSettings


@dataclass
class Output:
    audio: bytes = b""
    alignment: Optional[Alignment] = None  # times relative to the start of this output's audio
    seconds: float = 0.0  # model audio in this output (alignment spans exactly this)
    final: bool = False  # last output of the context (audio = the encoder's tail)
    error: Optional[str] = None


class _Wake:
    pass


class VoiceContext:
    def __init__(self, scheduler: Scheduler, voice: Voice, settings: VoiceSettings, output_format: str, *,
                 auto_mode: bool = False, schedule: Optional[Sequence[int]] = None, language: Optional[str] = None,
                 loop: Optional[asyncio.AbstractEventLoop] = None):
        self.scheduler = scheduler
        self.voice = voice
        self.settings = settings
        self.language = language
        self.loop = loop or asyncio.get_running_loop()
        self.events: asyncio.Queue = asyncio.Queue()
        self.encoder = AudioEncoder(output_format, scheduler.sample_rate)  # FormatError
        self.buffer = TextBuffer(auto_mode, schedule)
        self.outstanding: set[int] = set()
        self.input_closed = False
        self.final_sent = False
        self.closed = False
        self.last_was_flush = False  # the client's last message for this context was a flush (ws.py)
        self.chars = 0  # characters sent to synthesis (usage)
        self.audio_seconds = 0.0
        self.created = time.monotonic()
        self.first_audio_s: Optional[float] = None  # created -> first audio
        self.sid = scheduler.open(self._emit)  # SchedulerFull

    # ---- scheduler thread -> loop ------------------------------------------------------------------
    def _emit(self, ev: object) -> None:
        try:
            self.loop.call_soon_threadsafe(self.events.put_nowait, ev)
        except RuntimeError:  # loop closed (shutdown)
            pass

    # ---- text in (event loop) ---------------------------------------------------------------------
    def _submit(self, segments: list[str]) -> None:
        if self.closed:
            return
        for s in segments:
            self.chars += len(s.strip())
            self.outstanding.add(self.scheduler.submit(
                self.sid, SynthRequest(s, self.voice, self.settings, language=self.language)))

    def add_text(self, text: str, flush: bool = False, try_trigger: bool = False) -> None:
        if self.input_closed:
            return
        self._submit(self.buffer.add(text))
        if flush:
            self._submit(self.buffer.flush())
        elif try_trigger:
            self._submit(self.buffer.try_trigger())

    def flush(self) -> None:
        if not self.input_closed:
            self._submit(self.buffer.flush())

    def end_input(self, drop_unflushed: bool = False) -> None:
        """No more text. The last output (final=True) comes once all submitted text is spoken."""
        if self.input_closed:
            return
        if drop_unflushed:
            self.buffer.clear()
        else:
            self._submit(self.buffer.flush())
        self.input_closed = True
        self.events.put_nowait(_Wake())

    def deprioritize(self) -> None:
        self.scheduler.deprioritize(self.sid)

    def interrupt(self) -> None:
        """Barge-in: end input, drop unflushed text and every segment not yet started. The step that is
        running finishes (its audio is still sent) and the final output follows."""
        self.end_input(drop_unflushed=True)
        self.deprioritize()
        for seg in self.scheduler.drop_queued(self.sid):
            self.outstanding.discard(seg)
        self.events.put_nowait(_Wake())

    def close(self) -> None:
        """Free the scheduler stream (any time; idempotent)."""
        if not self.closed:
            self.closed = True
            self.scheduler.close(self.sid)
            self.events.put_nowait(_Wake())

    @property
    def done(self) -> bool:
        return self.final_sent

    # ---- audio out --------------------------------------------------------------------------------
    async def next_output(self) -> Output:
        while True:
            if self.input_closed and not self.outstanding and not self.final_sent:
                self.final_sent = True
                return Output(audio=self.encoder.flush(), final=True)
            if self.closed and not self.final_sent:
                self.final_sent = True
                return Output(final=True)
            ev = await self.events.get()
            if isinstance(ev, ChunkEvent) and ev.seg in self.outstanding:
                secs = ev.chunk.samples / self.scheduler.sample_rate
                if self.first_audio_s is None:
                    self.first_audio_s = time.monotonic() - self.created
                self.audio_seconds += secs
                return Output(audio=self.encoder.encode(ev.chunk.pcm), alignment=ev.chunk.alignment, seconds=secs)
            if isinstance(ev, SegmentDone):
                self.outstanding.discard(ev.seg)
            elif isinstance(ev, SegmentError):
                self.outstanding.discard(ev.seg)
                return Output(error=ev.message)
