"""The one thread that owns the GPU.

Sessions (asyncio side) only put audio into a per-stream inbox; this thread does all
model work. Each round it (1) moves new audio from every inbox into its stream (features
only), then (2) gives every stream with a full step ready exactly ONE model step. So a
stream with a long backlog can't starve the others. Phase 4 swaps (2) for one batched
step over all ready streams.

Kept free of torch/NeMo imports: the engine is passed in (any object with
`new_stream()`), so scheduling logic is unit-tested with a fake engine.
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

log = logging.getLogger(__name__)


# ---- events delivered to a session (called from the scheduler thread) --------------------------
@dataclass
class TickEvent:
    tick: Any  # engine.stream.Tick


@dataclass
class ErrorEvent:
    code: str
    description: str


@dataclass
class ClosedEvent:
    pass


Emit = Callable[[object], None]


class SchedulerFull(Exception):
    pass


@dataclass
class _Slot:
    id: int
    stream: Any
    emit: Emit
    inbox: deque = field(default_factory=deque)  # np.ndarray float32 packets
    inbox_samples: int = 0
    close_requested: bool = False
    cancelled: bool = False


@dataclass
class SchedulerStats:
    active_streams: int = 0
    rounds: int = 0
    steps: int = 0
    step_seconds: float = 0.0  # total time spent in model steps
    rejected_full: int = 0
    dropped_lagging: int = 0
    errors: int = 0

    @property
    def mean_step_ms(self) -> float:
        return 1000 * self.step_seconds / self.steps if self.steps else 0.0


class Scheduler:
    def __init__(self, engine, *, max_streams: int, max_backlog_seconds: float, sample_rate: int = 16000,
                 idle_wait: float = 0.05):
        self.engine = engine
        self.max_streams = max_streams
        self.max_backlog_seconds = max_backlog_seconds
        self.sample_rate = sample_rate
        self.idle_wait = idle_wait
        self.stats = SchedulerStats()
        self._slots: dict[int, _Slot] = {}
        self._ids = itertools.count(1)
        self._lock = threading.Lock()  # guards _slots membership and inbox counters
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ---- lifecycle ------------------------------------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="openflux-scheduler", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout)

    # ---- session-facing API (any thread) ---------------------------------------------------------
    def open(self, emit: Emit) -> int:
        """Register a stream. Raises SchedulerFull at capacity. `emit` is called from the
        scheduler thread and must be thread-safe (e.g. loop.call_soon_threadsafe)."""
        with self._lock:
            if len(self._slots) >= self.max_streams:
                self.stats.rejected_full += 1
                raise SchedulerFull(f"server is at capacity ({self.max_streams} streams)")
            sid = next(self._ids)
            # Stream creation allocates small GPU tensors; safe from any thread.
            self._slots[sid] = _Slot(id=sid, stream=self.engine.new_stream(), emit=emit)
            self.stats.active_streams = len(self._slots)
        return sid

    def submit_audio(self, sid: int, pcm: np.ndarray) -> None:
        with self._lock:
            slot = self._slots.get(sid)
            if slot is None or slot.close_requested:
                return
            slot.inbox.append(pcm)
            slot.inbox_samples += pcm.size
        self._wake.set()

    def close_input(self, sid: int) -> None:
        """Client finished sending: flush and finish with a ClosedEvent."""
        with self._lock:
            slot = self._slots.get(sid)
            if slot:
                slot.close_requested = True
        self._wake.set()

    def cancel(self, sid: int) -> None:
        """Client went away: drop the stream without emitting anything else."""
        with self._lock:
            slot = self._slots.get(sid)
            if slot:
                slot.cancelled = True
        self._wake.set()

    def backlog_seconds(self, sid: int) -> float:
        with self._lock:
            slot = self._slots.get(sid)
            return self._backlog(slot) if slot else 0.0

    # ---- scheduler thread -----------------------------------------------------------------------
    def _backlog(self, slot: _Slot) -> float:
        return slot.inbox_samples / self.sample_rate + slot.stream.backlog_seconds

    def _remove(self, slot: _Slot) -> None:
        with self._lock:
            self._slots.pop(slot.id, None)
            self.stats.active_streams = len(self._slots)

    def _fail(self, slot: _Slot, code: str, description: str) -> None:
        slot.emit(ErrorEvent(code, description))
        slot.emit(ClosedEvent())
        self._remove(slot)

    def _ingest(self, slot: _Slot) -> None:
        with self._lock:
            packets = list(slot.inbox)
            slot.inbox.clear()
            slot.inbox_samples = 0
            close = slot.close_requested
        if packets:
            slot.stream.ingest(packets[0] if len(packets) == 1 else np.concatenate(packets))
        if close:
            slot.stream.close_input()

    def _run(self) -> None:
        log.info("scheduler started (max_streams=%d, max_backlog=%.1fs)", self.max_streams,
                 self.max_backlog_seconds)
        while not self._stop.is_set():
            with self._lock:
                slots = list(self._slots.values())
            worked = False
            for slot in slots:
                try:
                    worked |= self._service(slot)
                except Exception as e:  # noqa: BLE001 - one bad stream must not kill the others
                    log.exception("stream %d failed", slot.id)
                    self.stats.errors += 1
                    self._fail(slot, "INTERNAL", f"{type(e).__name__}: {e}")
            self.stats.rounds += 1
            if not worked:
                self._wake.wait(self.idle_wait)
                self._wake.clear()
        log.info("scheduler stopped")

    def _service(self, slot: _Slot) -> bool:
        """Ingest + at most one step for one stream. Returns True if any model step ran."""
        if slot.cancelled:
            self._remove(slot)
            return False
        self._ingest(slot)
        if self._backlog(slot) > self.max_backlog_seconds:
            self.stats.dropped_lagging += 1
            self._fail(slot, "TOO_FAR_BEHIND",
                       f"server is more than {self.max_backlog_seconds:.0f}s behind this stream's audio")
            return False
        stream = slot.stream
        if stream.ready():
            t0 = time.perf_counter()
            tick = stream.step()
            self.stats.step_seconds += time.perf_counter() - t0
            self.stats.steps += 1
            slot.emit(TickEvent(tick))
            return True
        if stream.done:
            slot.emit(ClosedEvent())
            self._remove(slot)
        return False
