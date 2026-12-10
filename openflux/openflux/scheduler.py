"""The one thread that owns the GPU.

Sessions (asyncio side) only put audio into a per-stream inbox; this thread does all
model work. Each round it (1) moves new audio from every inbox into its stream (features
only; one batched feature call for all streams), then (2) gives every stream with a step ready exactly ONE model step, all of them
together as one batch per model (Phase 4; at most `max_batch` streams per batch). One
step per stream per round means a stream with a long backlog can't starve the others.

There is no fixed tick: a round starts as soon as the previous one ends. Under load,
streams gather audio while a batch runs, so the next round's batch fills up by itself.

Errors: a stream whose own output is bad gets INTERNAL and is closed; the rest of its
batch carries on. If a batched GPU call itself fails (features or model step), every
stream in that batch is closed with INTERNAL, since their states may be half-updated.

Turn signals (Smart Turn verdicts, computed in a worker thread) are delivered as
TurnSignalEvents as soon as they are ready; the engine wakes this loop through `notify`.

Kept free of torch/NeMo imports: the engine is passed in (any object with `new_stream()`
and `step_streams(streams)`; optionally `ingest_streams`, `take_turn_signal` and `notify`),
so scheduling logic is unit-tested with a fake engine.
"""

from __future__ import annotations

import itertools
import logging
import math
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
class TurnSignalEvent:
    signal: Any  # engine.stream.TurnSignal: Smart Turn's verdict on a pause, sent as soon as it is ready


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
    finalize_requested: bool = False  # flush this stream's pending text (its turn is ending)
    finalize_until: Optional[float] = None  # ... for its audio up to here


def _pct(xs: list[float], q: float) -> float:
    """q-th percentile (nearest rank) of xs; 0 if empty."""
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(q / 100 * len(xs)) - 1))]


def _copy(d: deque) -> list:
    for _ in range(3):  # another thread may append while we copy
        try:
            return list(d)
        except RuntimeError:
            continue
    return []


@dataclass
class SchedulerStats:
    active_streams: int = 0
    rounds: int = 0
    steps: int = 0  # stream steps (one per stream per 160 ms of audio)
    batches: int = 0  # batched model calls
    step_seconds: float = 0.0  # total time spent in batched model steps
    rejected_full: int = 0
    dropped_lagging: int = 0
    errors: int = 0
    # Recent batches as (end time, seconds, size) and recent busy rounds as (end time, seconds,
    # streams stepped). Appended by the scheduler thread only; read via snapshot().
    recent: deque = field(default_factory=lambda: deque(maxlen=2000))
    recent_rounds: deque = field(default_factory=lambda: deque(maxlen=2000))

    @property
    def mean_batch_ms(self) -> float:
        return 1000 * self.step_seconds / self.batches if self.batches else 0.0

    def snapshot(self, window: float = 5.0, step_seconds: float = 0.16) -> dict:
        """Summary for /ready and /stats. Safe from any thread. `recent_*` cover the last
        `window` seconds. A round = ingest + one step for every ready stream; a stream keeps up
        in real time while rounds take less than one step of audio (`step_seconds`)."""
        now = time.perf_counter()
        batches = [b for b in _copy(self.recent) if b[0] >= now - window]
        rounds = [r for r in _copy(self.recent_rounds) if r[0] >= now - window]
        bt = [1000 * t for _, t, _ in batches]
        rt = [1000 * t for _, t, _ in rounds]
        busy = sum(t for _, t, _ in rounds)
        steps = sum(n for _, _, n in rounds)
        return {
            "active": self.active_streams,
            "steps": self.steps,
            "batches": self.batches,
            "mean_batch_ms": round(self.mean_batch_ms, 1),
            "window_s": window,
            "recent_p50_batch_ms": round(_pct(bt, 50), 1),
            "recent_p95_batch_ms": round(_pct(bt, 95), 1),
            "recent_mean_batch_size": round(sum(n for *_, n in batches) / len(batches), 1) if batches else 0.0,
            "recent_p50_round_ms": round(_pct(rt, 50), 1),
            "recent_p95_round_ms": round(_pct(rt, 95), 1),
            "recent_max_round_ms": round(max(rt), 1) if rt else 0.0,
            # Share of the window spent in rounds. Not "how full": streams at different phases are
            # stepped in back-to-back small batches, so this reaches 1.0 long before rounds get slow.
            "busy": round(min(1.0, busy / window), 3),
            # Seconds of audio processed per second (about the number of streams receiving audio).
            "audio_x_realtime": round(steps * step_seconds / window, 2),
            "round_budget_ms": round(1000 * step_seconds, 1),
            "rejected_full": self.rejected_full,
            "dropped_lagging": self.dropped_lagging,
            "errors": self.errors,
        }


class Scheduler:
    def __init__(self, engine, *, max_streams: int, max_backlog_seconds: float, sample_rate: int = 16000,
                 idle_wait: float = 0.05, max_batch: int = 64):
        if max_batch < 1:
            raise ValueError("max_batch must be >= 1")
        self.engine = engine
        self.max_streams = max_streams
        self.max_batch = max_batch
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
        if hasattr(engine, "notify"):  # async turn signals (Smart Turn) wake the loop when ready
            engine.notify = self._wake.set
        self._take_signal = getattr(engine, "take_turn_signal", None)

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
    def open(self, emit: Emit, **stream_options) -> int:
        """Register a stream. Raises SchedulerFull at capacity. `emit` is called from the
        scheduler thread and must be thread-safe (e.g. loop.call_soon_threadsafe).
        `stream_options` go to engine.new_stream (e.g. language=...)."""
        with self._lock:
            if len(self._slots) >= self.max_streams:
                self.stats.rejected_full += 1
                raise SchedulerFull(f"server is at capacity ({self.max_streams} streams)")
            sid = next(self._ids)
            # Stream creation allocates small GPU tensors; safe from any thread.
            self._slots[sid] = _Slot(id=sid, stream=self.engine.new_stream(**stream_options), emit=emit)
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
        self._remove(slot)  # first: a client that sees ClosedEvent must not still count as active
        slot.emit(ErrorEvent(code, description))
        slot.emit(ClosedEvent())

    def _take_inbox(self, slot: _Slot) -> tuple[Optional[np.ndarray], bool]:
        """New audio for one stream (None if there is none), and whether its input is closed."""
        with self._lock:
            packets = list(slot.inbox)
            slot.inbox.clear()
            slot.inbox_samples = 0
            close = slot.close_requested
        pcm = (packets[0] if len(packets) == 1 else np.concatenate(packets)) if packets else None
        return pcm, close

    def _ingest_all(self, slots: list[_Slot]) -> list[_Slot]:
        """Move every stream's new audio into it (features only): one batched feature call for
        all of them when the engine has `ingest_streams`. Returns the streams still alive."""
        live, todo = [], []
        for slot in slots:
            if slot.cancelled:
                self._remove(slot)
                continue
            pcm, close = self._take_inbox(slot)
            live.append((slot, close))
            if pcm is not None:
                todo.append((slot, pcm))
        failed: set[int] = set()
        batch_ingest = getattr(self.engine, "ingest_streams", None)
        if batch_ingest is not None and len(todo) > 1:
            try:
                batch_ingest([s.stream for s, _ in todo], [p for _, p in todo])
            except Exception as e:  # noqa: BLE001 - shared feature call failed: states may be half-updated
                log.exception("batched ingest of %d streams failed", len(todo))
                for slot, _ in todo:
                    failed.add(slot.id)
                    self._internal_error(slot, e)
            todo = []
        for slot, pcm in todo:
            try:
                slot.stream.ingest(pcm)
            except Exception as e:  # noqa: BLE001
                failed.add(slot.id)
                self._internal_error(slot, e)
        out = []
        for slot, close in live:
            if slot.id in failed:
                continue
            if close:
                try:
                    slot.stream.close_input()
                except Exception as e:  # noqa: BLE001
                    self._internal_error(slot, e)
                    continue
            out.append(slot)
        return out

    def _run(self) -> None:
        log.info("scheduler started (max_streams=%d, max_batch=%d, max_backlog=%.1fs)", self.max_streams,
                 self.max_batch, self.max_backlog_seconds)
        while not self._stop.is_set():
            with self._lock:
                slots = list(self._slots.values())
            t0 = time.perf_counter()
            ready = []
            for slot in self._ingest_all(slots):
                try:
                    if self._check(slot):
                        ready.append(slot)
                except Exception as e:  # noqa: BLE001 - one bad stream must not kill the others
                    self._internal_error(slot, e)
            for i in range(0, len(ready), self.max_batch):
                self._step_batch(ready[i: i + self.max_batch])
            self._run_finalize(slots)
            self._deliver_turn_signals(slots)
            self.stats.rounds += 1
            if ready:
                t1 = time.perf_counter()
                self.stats.recent_rounds.append((t1, t1 - t0, len(ready)))
            if not ready:
                self._wake.wait(self.idle_wait)
                self._wake.clear()
        log.info("scheduler stopped")

    def finalize(self, stream_id: int, until: Optional[float] = None) -> None:
        """Ask for this stream's pending text now (any thread); it comes as a TickEvent whose
        tick.stt.final is True. Ignored if the engine cannot do it."""
        slot = self._slots.get(stream_id)
        if slot is not None and hasattr(self.engine, "finalize_streams"):
            slot.finalize_until = until
            slot.finalize_requested = True
            self._wake.set()

    def _run_finalize(self, slots: list[_Slot]) -> None:
        todo = [s for s in slots if s.finalize_requested and not s.cancelled and s.id in self._slots]
        if not todo:
            return
        for s in todo:
            s.finalize_requested = False
        try:
            results = self.engine.finalize_streams([s.stream for s in todo], [s.finalize_until for s in todo])
        except Exception as e:  # noqa: BLE001
            log.exception("finalize for %d streams failed", len(todo))
            for s in todo:
                self._internal_error(s, e)
            return
        for slot, res in zip(todo, results):
            if isinstance(res, Exception):
                self._internal_error(slot, res)
            else:
                slot.emit(TickEvent(res))

    def end_turn(self, stream_id: int, at: float) -> None:
        """Tell the engine a turn ended at audio time `at` (any thread: it only sets a number)."""
        slot = self._slots.get(stream_id)
        end_turn = getattr(self.engine, "end_turn", None)
        if slot is not None and end_turn is not None:
            end_turn(slot.stream, at)

    def _deliver_turn_signals(self, slots: list[_Slot]) -> None:
        if self._take_signal is None:
            return
        for slot in slots:
            if slot.cancelled or slot.id not in self._slots:
                continue
            try:
                sig = self._take_signal(slot.stream)
            except Exception as e:  # noqa: BLE001 - a turn signal problem must not kill the stream
                log.warning("turn signal for stream %d failed: %s: %s", slot.id, type(e).__name__, e)
                continue
            if sig is not None:
                slot.emit(TurnSignalEvent(sig))

    def _internal_error(self, slot: _Slot, e: BaseException) -> None:
        log.error("stream %d failed: %s: %s", slot.id, type(e).__name__, e, exc_info=e)
        self.stats.errors += 1
        self._fail(slot, "INTERNAL", f"{type(e).__name__}: {e}")

    def _check(self, slot: _Slot) -> bool:
        """After ingest: drop a stream that is too far behind, close a finished one. True if it
        has a model step ready."""
        if self._backlog(slot) > self.max_backlog_seconds:
            self.stats.dropped_lagging += 1
            self._fail(slot, "TOO_FAR_BEHIND",
                       f"server is more than {self.max_backlog_seconds:.0f}s behind this stream's audio")
            return False
        if slot.stream.ready():
            return True
        if slot.stream.done:
            self._remove(slot)
            slot.emit(ClosedEvent())
        return False

    def _step_batch(self, batch: list[_Slot]) -> None:
        """One batched model step for these streams, then deliver each stream's result."""
        t0 = time.perf_counter()
        try:
            results = self.engine.step_streams([slot.stream for slot in batch])
        except Exception as e:  # noqa: BLE001 - shared GPU work failed: the whole batch is unusable
            log.exception("batched step for %d streams failed", len(batch))
            for slot in batch:
                self._internal_error(slot, e)
            return
        dt = time.perf_counter() - t0
        st = self.stats
        st.step_seconds += dt
        st.batches += 1
        st.steps += len(batch)
        st.recent.append((t0 + dt, dt, len(batch)))
        for slot, res in zip(batch, results):
            if slot.cancelled:  # client left while its step ran; removed next round
                continue
            if isinstance(res, Exception):
                self._internal_error(slot, res)
            else:
                slot.emit(TickEvent(res))
