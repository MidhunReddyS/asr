"""One audio stream through any STT adapter plus the turn signals (Phase 5).

    engine = Engine(stt, vad=SileroVAD(), smart_turn=SmartTurn())
    s = engine.new_stream()
    for pcm in packets: ticks = s.feed(pcm)   # float32 mono at engine.sample_rate, any packet size
    ticks = s.finish()

Each Tick is one STT step: the new text pieces, the model's own end-of-utterance signal if
it has one, and the VAD silence length at the end of the step. Smart Turn runs once per
pause in a worker thread; its result comes out separately (`take_turn_signal`) as soon as
it is ready, not with the next step. Turn events are built on top (openflux.turn).

The scheduler drives many streams at once: `ingest_streams` (STT features + VAD, batched)
and `step_streams` (one batched STT step).
"""

from __future__ import annotations

import logging
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Callable, Optional, Union

import numpy as np

from openflux.stt.base import SttUpdate, StreamingSTT

log = logging.getLogger(__name__)

_RING_SECONDS = 10.0  # audio kept per stream for Smart Turn (it uses at most the last 8 s)


@dataclass
class Tick:
    stt: SttUpdate
    vad_silence_s: float  # seconds of silence at the end of this step (0 while speaking)
    vad_speech_s: float = 0.0  # seconds of continuous speech at the end of this step (0 while silent)


@dataclass
class TurnSignal:
    """Smart Turn's verdict on the pause that started at `pause_start`."""

    p_complete: float
    pause_start: float
    audio_end: float  # end of the audio it judged


@dataclass(frozen=True)
class TurnSignalConfig:
    stop_s: float = 0.2  # VAD silence before Smart Turn runs (Pipecat's recommended stop_secs)
    pre_speech_s: float = 0.5  # audio kept before the turn's first speech
    # Smart Turn unsure (P in [recheck_above, recheck_below))? Ask once more when the pause has
    # lasted `recheck_s`: with more trailing silence it is usually decisive, so the slow silence
    # fallback isn't needed. Not after a clear "incomplete": more silence alone pushes Smart Turn
    # toward "complete" (a mid-sentence hesitation went from 0.03 to 0.84), which would cut it.
    recheck_above: float = 0.3
    recheck_below: float = 0.8
    recheck_s: float = 0.6


class Engine:
    def __init__(self, stt: StreamingSTT, vad=None, smart_turn=None,
                 turn_cfg: TurnSignalConfig = TurnSignalConfig(), start_vad=None):
        self.stt = stt
        self.vad = vad  # pauses: when speech stops (Smart Turn, end of turn)
        # Optional second VAD that only decides when speech starts (Tick.vad_speech_s, the early
        # StartOfTurn). Silero 5 ignores clicks and short noises that Silero 6 calls speech, but
        # holds "speech" longer at the end of a sentence; so each does the part it is better at.
        self.start_vad = start_vad if vad is not None else None
        self.smart_turn = smart_turn
        self.turn_cfg = turn_cfg
        self.sample_rate = stt.info.sample_rate
        self.step_seconds = stt.info.step_seconds
        if vad is not None and self.sample_rate != 16000:
            raise ValueError(f"the VAD needs 16 kHz audio; this STT model takes {self.sample_rate} Hz")
        self.notify: Optional[Callable[[], None]] = None  # called when a Smart Turn result is ready

    @property
    def cuda_graphs(self) -> bool:
        return bool(getattr(self.stt, "cuda_graphs", False))

    def new_stream(self, language: Optional[str] = None) -> "Stream":
        """language: one of stt.info.languages (multilingual models only), None = default."""
        return Stream(self, language)

    def warm_up(self, up_to: int) -> None:
        """One-time setup for batches of up to `up_to` streams; call before serving."""
        self.stt.warm_up(up_to)

    def describe(self) -> dict:
        return {"stt": {**self.stt.info.as_dict(), "details": self.stt.describe()},
                "vad": "silero" if self.vad is not None else None,
                "start_vad": getattr(self.start_vad, "path", None),
                "smart_turn": getattr(self.smart_turn, "path", None),
                "turn_stop_s": self.turn_cfg.stop_s}

    # ---- batched, for the scheduler -----------------------------------------------------------
    def ingest_streams(self, streams: list["Stream"], pcms: list[np.ndarray]) -> None:
        """New audio for many streams: STT features and VAD, each batched across streams."""
        self.stt.ingest([s.stt for s in streams], pcms)
        if self.vad is not None:
            self.vad.process([s.vad for s in streams], pcms)
        if self.start_vad is not None:
            self.start_vad.process([s.start_vad for s in streams], pcms)
        for s, p in zip(streams, pcms):
            s._keep_audio(p)
            s._maybe_run_smart_turn()  # as soon as a pause is long enough (every packet)

    def step_streams(self, streams: list["Stream"]) -> list[Union[Tick, Exception]]:
        """One STT step for every stream (each must be ready()). Returns a Tick per stream, or an
        Exception for a stream whose own output was bad. Raises if the shared work failed."""
        ups = self.stt.step([s.stt for s in streams])
        ticks: list[Union[Tick, Exception]] = []
        for s, up in zip(streams, ups):
            if isinstance(up, Exception):
                ticks.append(up)
                continue
            ticks.append(s._tick(up))
            s._maybe_run_smart_turn()
        return ticks

    @property
    def can_finalize(self) -> bool:
        return hasattr(self.stt, "finalize")

    def finalize_streams(self, streams: list["Stream"],
                         until: Optional[list[Optional[float]]] = None) -> list[Union[Tick, Exception]]:
        """Flush each stream's text for its audio up to `until` (the turn is ending); see
        StreamingSTT.finalize."""
        ups = self.stt.finalize([s.stt for s in streams], until)
        return [up if isinstance(up, Exception) else s._tick(up) for s, up in zip(streams, ups)]

    def take_turn_signal(self, stream: "Stream") -> Optional[TurnSignal]:
        return stream._take_turn_signal()

    def end_turn(self, stream: "Stream", at: float) -> None:
        """The turn ended at audio time `at`: Smart Turn judges only audio after it from now on."""
        stream._turn_from = max(stream._turn_from, at)


class Stream:
    def __init__(self, engine: Engine, language: Optional[str] = None):
        self.e = engine
        self.stt = engine.stt.new_state(language=language) if language is not None else engine.stt.new_state()
        self.vad = engine.vad.new_state() if engine.vad is not None else None
        self.start_vad = engine.start_vad.new_state() if engine.start_vad is not None else self.vad
        self.audio = np.zeros(0, dtype=np.float32)  # the last _RING_SECONDS of audio
        self.audio_start = 0  # absolute sample index of audio[0]
        self.input_closed = False
        self._pause_judged: Optional[float] = None  # pause_start Smart Turn was asked about
        self._turn_from = 0.0  # audio after this belongs to the current turn (set by end_turn)
        self._future: Optional[Future] = None
        self._future_meta: Optional[tuple[float, float]] = None  # (pause_start, audio_end)
        self._recheck: Optional[float] = None  # pause_start to ask Smart Turn about once more

    # ---- scheduler API -------------------------------------------------------------------------
    def ingest(self, pcm: np.ndarray) -> None:
        self.e.ingest_streams([self], [pcm])

    def close_input(self) -> None:
        if not self.input_closed:
            self.e.stt.close_input(self.stt)
            self.input_closed = True

    def ready(self) -> bool:
        return self.e.stt.ready(self.stt)

    def step(self) -> Tick:
        (tick,) = self.e.step_streams([self])
        if isinstance(tick, Exception):
            raise tick
        return tick

    @property
    def done(self) -> bool:
        return self.e.stt.done(self.stt)

    @property
    def backlog_seconds(self) -> float:
        return self.e.stt.backlog_seconds(self.stt)

    # ---- convenience for tools/tests: run everything that is ready ---------------------------
    def feed(self, pcm: np.ndarray) -> list[Tick]:
        self.ingest(pcm)
        return self._drain()

    def finish(self) -> list[Tick]:
        self.close_input()
        return self._drain()

    def _drain(self) -> list[Tick]:
        ticks = []
        while self.ready():
            ticks.append(self.step())
        return ticks

    def _tick(self, up: SttUpdate) -> Tick:
        v, sv = self.vad, self.start_vad
        return Tick(stt=up, vad_silence_s=v.silence_at(up.end) if v is not None else 0.0,
                    vad_speech_s=sv.speech_at(up.end) if sv is not None else 0.0)

    # ---- Smart Turn ------------------------------------------------------------------------------
    def _keep_audio(self, pcm: np.ndarray) -> None:
        if self.e.smart_turn is None or not pcm.size:
            return
        self.audio = np.concatenate([self.audio, pcm.astype(np.float32, copy=False)])
        keep = int(_RING_SECONDS * self.e.sample_rate)
        if self.audio.size > keep:
            self.audio_start += self.audio.size - keep
            self.audio = self.audio[-keep:]

    def _maybe_run_smart_turn(self) -> None:
        """Ask Smart Turn about each pause once it has lasted `stop_s` (once per pause, in order,
        one at a time). A pause that already ended counts too: with audio arriving in bursts the
        speaker may have resumed before we looked; the TurnManager decides in STT time whether
        the verdict still applies, so the outcome doesn't depend on load."""
        e, v = self.e, self.vad
        if e.smart_turn is None or v is None or self._future is not None:
            return
        cfg = e.turn_cfg
        pause = v.first_pause_after(self._pause_judged, cfg.stop_s)
        if pause is not None:
            self._pause_judged, self._recheck = pause, None
            self._submit(pause, pause + cfg.stop_s)
            return
        r = self._recheck
        if r is None:
            return
        if v.first_pause_after(r - 1e-6, cfg.recheck_s) == r:  # this pause lasted recheck_s
            self._recheck = None
            self._submit(r, r + cfg.recheck_s)
        elif v.pause_start_at(v.processed_s) != r:
            self._recheck = None  # it ended sooner: the speaker went on

    def _submit(self, pause: float, until: float) -> None:
        e, v = self.e, self.vad
        sr = e.sample_rate
        end = int(round(until * sr))
        # The whole turn so far (it may span hesitation pauses), at most 8 s, with a little lead-in.
        speech = v.first_speech_after(self._turn_from)
        turn_start = (speech if speech is not None else self._turn_from) - e.turn_cfg.pre_speech_s
        start = max(end - 8 * sr, int(turn_start * sr), self.audio_start, 0)
        clip = self.audio[start - self.audio_start: end - self.audio_start].copy()
        if not clip.size:
            return
        self._future = e.smart_turn.submit(clip, done=e.notify)
        self._future_meta = (pause, end / sr)

    def _take_turn_signal(self) -> Optional[TurnSignal]:
        fut = self._future
        if fut is None or not fut.done():
            return None
        pause, audio_end = self._future_meta
        self._future = self._future_meta = None
        try:
            p = fut.result()
        except Exception as e:  # noqa: BLE001 - no verdict for this pause; fallbacks still apply
            log.warning("Smart Turn failed: %s: %s", type(e).__name__, e)
            return None
        cfg = self.e.turn_cfg
        if cfg.recheck_above <= p < cfg.recheck_below and audio_end < pause + cfg.recheck_s - 1e-6:
            self._recheck = pause
        return TurnSignal(p_complete=p, pause_start=pause, audio_end=audio_end)
