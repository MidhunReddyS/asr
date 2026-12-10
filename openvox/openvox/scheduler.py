"""Worker threads that own the model, shared fairly by every stream (earliest deadline first).

A stream is one voice context (an HTTP request, a stream-input socket, or one context_id of a
multi-stream-input socket). It holds an ordered queue of text segments. A unit of work is one
`next()` on the adapter's chunk iterator for the stream's current segment (a sentence for Kokoro,
a few tokens' audio for an incremental model). Each free worker takes the runnable stream whose
listener needs audio soonest:

    deadline = when the segment arrived                        (nothing playing yet: first audio ASAP)
             = playback start + audio already sent             (playing: the moment it would run dry)

so a new stream's first audio jumps ahead of streams that already have seconds of audio buffered,
and under load every stream degrades the same way instead of one starving. Streams marked
low-priority (interrupted by the user: their audio will not be played) run only when nothing
else is waiting. A stream runs on one worker at a time, so its chunks stay in order.

Events go back through the stream's `emit` callback (called on a worker thread):
    ChunkEvent(seg, chunk)   SegmentDone(seg)   SegmentError(seg, message)
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterator, Optional

import numpy as np

from openvox.tts.base import AudioChunk, StreamingTTS, SynthRequest

log = logging.getLogger(__name__)

UTIL_WINDOW_S = 10.0


class SchedulerFull(Exception):
    pass


@dataclass
class ChunkEvent:
    seg: int
    chunk: AudioChunk
    first: bool  # the stream's first audio


@dataclass
class SegmentDone:
    seg: int


@dataclass
class SegmentError:
    seg: int
    message: str


@dataclass
class _Seg:
    id: int
    request: SynthRequest
    submitted: float


class _Stream:
    def __init__(self, sid: int, emit: Callable[[object], None]):
        self.id = sid
        self.emit = emit
        self.queue: collections.deque[_Seg] = collections.deque()
        self.current: Optional[_Seg] = None
        self.iterator: Optional[Iterator[AudioChunk]] = None
        self.running = False
        self.low_priority = False
        self.cancelled = False
        self.play_start: Optional[float] = None  # wall time of the first audio
        self.audio_s = 0.0  # seconds of audio sent
        self.cur_has_audio = False  # the current segment has produced audio

    def runnable(self) -> bool:
        return not self.running and not self.cancelled and (self.current is not None or bool(self.queue))

    def deadline(self) -> float:
        seg = self.current or self.queue[0]
        if self.play_start is None:
            return seg.submitted
        return max(self.play_start + self.audio_s, seg.submitted)


class Stats:
    """Rolling numbers for /stats (thread-safe)."""

    def __init__(self, keep: int = 500):
        self._lock = threading.Lock()
        self.first_audio_ms: collections.deque[float] = collections.deque(maxlen=keep)  # stream start -> first audio
        self.segment_ms: collections.deque[float] = collections.deque(maxlen=keep)  # segment queued -> its first audio
        self.rtf: collections.deque[float] = collections.deque(maxlen=keep)  # compute s / audio s per step
        self.late_ms: collections.deque[float] = collections.deque(maxlen=keep)
        self.audio_seconds = 0.0
        self.steps = 0
        self.underruns = 0  # chunks that arrived after the listener's audio had run out
        self.errors = 0
        self.busy_s = 0.0
        self.started = time.monotonic()
        self.recent: collections.deque[tuple[float, float]] = collections.deque()  # (end time, compute s), last 10 s

    def add_step(self, compute_s: float, audio_s: float, late_s: float) -> None:
        with self._lock:
            self.steps += 1
            self.busy_s += compute_s
            now = time.monotonic()
            self.recent.append((now, compute_s))
            while self.recent and self.recent[0][0] < now - UTIL_WINDOW_S:
                self.recent.popleft()
            self.audio_seconds += audio_s
            if audio_s > 0:
                self.rtf.append(compute_s / audio_s)
            if late_s > 0.02:
                self.underruns += 1
                self.late_ms.append(late_s * 1000)

    def add(self, name: str, v: float) -> None:
        with self._lock:
            getattr(self, name).append(v)

    def snapshot(self, workers: int) -> dict:
        with self._lock:
            def pct(d, q, nd=1):
                return round(float(np.percentile(list(d), q)), nd) if d else None

            now = time.monotonic()
            window = max(min(UTIL_WINDOW_S, now - self.started), 1e-9)
            busy = sum(c for t, c in self.recent if t >= now - UTIL_WINDOW_S)
            return {
                "first_audio_ms": {"p50": pct(self.first_audio_ms, 50), "p95": pct(self.first_audio_ms, 95),
                                   "n": len(self.first_audio_ms)},
                "segment_ms": {"p50": pct(self.segment_ms, 50), "p95": pct(self.segment_ms, 95)},
                "rtf": {"p50": pct(self.rtf, 50, 3), "p95": pct(self.rtf, 95, 3)},
                "underruns": self.underruns, "late_ms_p95": pct(self.late_ms, 95),
                "audio_seconds": round(self.audio_seconds, 1), "steps": self.steps, "errors": self.errors,
                "utilization": round(busy / window / max(workers, 1), 3),  # share of worker time, last 10 s
            }


class Scheduler:
    def __init__(self, tts: StreamingTTS, workers: int = 1, max_streams: int = 64):
        self.tts = tts
        self.sample_rate = tts.info.sample_rate
        self.n_workers = max(1, workers)
        self.max_streams = max_streams
        self.stats = Stats()
        self._cv = threading.Condition()
        self._streams: dict[int, _Stream] = {}
        self._next_stream = 1
        self._next_seg = 1
        self._busy = 0
        self._stop = False
        self._threads: list[threading.Thread] = []

    # ---- lifecycle --------------------------------------------------------------------------------
    def start(self) -> None:
        for i in range(self.n_workers):
            t = threading.Thread(target=self._run, name=f"tts-worker-{i}", daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        for t in self._threads:
            t.join(timeout=5)

    # ---- streams (any thread) ---------------------------------------------------------------------
    def open(self, emit: Callable[[object], None]) -> int:
        with self._cv:
            if len(self._streams) >= self.max_streams:
                raise SchedulerFull(f"server is at capacity ({self.max_streams} streams)")
            sid = self._next_stream
            self._next_stream += 1
            self._streams[sid] = _Stream(sid, emit)
            return sid

    def submit(self, sid: int, request: SynthRequest) -> int:
        """Queue a segment; returns its id (events name it)."""
        with self._cv:
            s = self._streams[sid]
            seg = _Seg(self._next_seg, request, time.monotonic())
            self._next_seg += 1
            s.queue.append(seg)
            self._cv.notify()
            return seg.id

    def deprioritize(self, sid: int) -> None:
        with self._cv:
            if sid in self._streams:
                self._streams[sid].low_priority = True

    def drop_queued(self, sid: int) -> list[int]:
        """Forget segments that have not started; returns their ids (no events come for them)."""
        with self._cv:
            s = self._streams.get(sid)
            if not s:
                return []
            ids = [seg.id for seg in s.queue]
            s.queue.clear()
            return ids

    def close(self, sid: int) -> None:
        """Stream over: drop it and any work in flight (a running step finishes and is discarded)."""
        with self._cv:
            s = self._streams.pop(sid, None)
            if s:
                s.cancelled = True
                s.queue.clear()

    def pending(self, sid: int) -> int:
        """Segments not finished (queued + current)."""
        with self._cv:
            s = self._streams.get(sid)
            return 0 if not s else len(s.queue) + (s.current is not None)

    def counts(self) -> dict:
        with self._cv:
            return {"streams": len(self._streams), "busy_workers": self._busy, "workers": self.n_workers,
                    "queued_segments": sum(len(s.queue) + (s.current is not None) for s in self._streams.values()),
                    "max_streams": self.max_streams}

    # ---- workers ----------------------------------------------------------------------------------
    def _pick(self) -> Optional[_Stream]:
        best, key = None, None
        for s in self._streams.values():
            if s.runnable():
                k = (s.low_priority, s.deadline())
                if key is None or k < key:
                    best, key = s, k
        return best

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._stop and (s := self._pick()) is None:
                    self._cv.wait()
                if self._stop:
                    return
                s.running = True
                self._busy += 1
                if s.current is None:
                    s.current = s.queue.popleft()
                    s.iterator = None
                    s.cur_has_audio = False
                seg = s.current
                deadline = s.deadline()
                playing = s.play_start is not None
            events: list[object] = []
            t0 = time.monotonic()
            finished = False
            chunk = None
            try:
                if s.iterator is None:
                    s.iterator = iter(self.tts.synthesize(seg.request))
                chunk = next(s.iterator)
            except StopIteration:
                finished = True
            except Exception as e:  # noqa: BLE001 - one request's failure must not stop the worker
                log.exception("synthesis failed (stream %d, segment %d)", s.id, seg.id)
                self.stats.errors += 1
                events.append(SegmentError(seg.id, f"{type(e).__name__}: {e}"))
                finished = True
            now = time.monotonic()
            with self._cv:
                if chunk is not None:
                    audio_s = chunk.samples / self.sample_rate
                    first = s.play_start is None
                    if first:
                        s.play_start = now
                        self.stats.add("first_audio_ms", (now - seg.submitted) * 1000)
                    if not s.cur_has_audio:
                        s.cur_has_audio = True
                        self.stats.add("segment_ms", (now - seg.submitted) * 1000)
                    s.audio_s += audio_s
                    self.stats.add_step(now - t0, audio_s, (now - deadline) if playing else 0.0)
                    events.insert(0, ChunkEvent(seg.id, chunk, first))
                if finished:
                    if not any(isinstance(e, SegmentError) for e in events):
                        events.append(SegmentDone(seg.id))
                    s.current, s.iterator = None, None
                cancelled = s.cancelled
            if not cancelled:
                for ev in events:
                    s.emit(ev)
            with self._cv:
                s.running = False
                self._busy -= 1
                self._cv.notify()
