"""Test doubles for the engine: same Stream API as openflux.engine.stream, no torch.

Each 160 ms step (2560 samples) emits one word piece whose text is "w<N>", N being the int16
value of the step's first sample, so tests can encode an exact sequence into the audio and
check it comes back to the right session, in order. `special_tokens=True` (turn tests):
  SILENCE (0)  = a silent step: no text; the VAD silence grows by 0.16 s per silent step
  EOU (999)    = a silent step in which the STT model's own end-of-utterance fires
  DONE (998)   = a silent step after which Smart Turn says "complete" (p = 0.95), delivered
                 as a turn signal like the real engine does
  LANG (997)   = a silent step in which a multilingual model recognises `engine.detected`
`languages=[...]` makes the engine multilingual (stt.info.languages, new_stream(language=)).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from openflux.stt.base import Piece

STEP = 2560
SR = 16000
SILENCE = 0
EOU = 999
DONE = 998
LANG = 997
STEP_S = 0.16


def audio_for(tokens: list[int]) -> bytes:
    """linear16 bytes that make FakeStream emit exactly `tokens`."""
    return np.repeat(np.array(tokens, dtype="<i2"), STEP).tobytes()


def token_ids(tick) -> list[int]:
    """The N of each "w<N>" piece in a tick."""
    return [int(p.text[1:]) for p in tick.stt.pieces]


class FakeStream:
    def __init__(self, engine: "FakeEngine", language=None):
        self.engine = engine
        self.language = language
        self.buf = np.zeros(0, dtype=np.float32)
        self.input_closed = False
        self.t = 0.0
        self.silence = 0.0
        self.signal = None  # pending turn signal (Smart Turn verdict)

    def ingest(self, pcm: np.ndarray) -> None:
        self.buf = np.concatenate([self.buf, pcm])

    def close_input(self) -> None:
        self.input_closed = True

    def ready(self) -> bool:
        return self.buf.size >= STEP or (self.input_closed and self.buf.size > 0)

    def step(self):
        chunk, self.buf = self.buf[:STEP], self.buf[STEP:]
        token = int(round(float(chunk[0]) * 32768))
        if token in self.engine.fail_on:
            raise RuntimeError(f"boom on token {token}")
        if self.engine.step_delay:
            time.sleep(self.engine.step_delay)
        self.engine.log.append((id(self), token))
        special = self.engine.special_tokens and token in (SILENCE, EOU, DONE, LANG)
        start, self.t = self.t, self.t + STEP_S
        if special:
            pause_start = start - self.silence
            self.silence += STEP_S
            if token == DONE:
                self.signal = SimpleNamespace(p_complete=0.95, pause_start=pause_start, audio_end=self.t)
            pieces = []
        else:
            self.silence = 0.0
            pieces = [Piece(text=f"w{token}", word_start=True, punct=False, time=start, prob=0.9)]
        stt = SimpleNamespace(start=start, end=self.t, pieces=pieces, eou=special and token == EOU,
                              language=self.engine.detected if special and token == LANG else None)
        return SimpleNamespace(stt=stt, vad_silence_s=self.silence)

    @property
    def done(self) -> bool:
        return self.input_closed and self.buf.size == 0

    @property
    def backlog_seconds(self) -> float:
        return self.buf.size / SR


class FakeEngine:
    sample_rate = SR
    step_seconds = STEP_S

    def __init__(self, step_delay: float = 0.0, fail_on: tuple[int, ...] = (), special_tokens: bool = False,
                 languages=None, default_language=None, detected="te-IN"):
        self.special_tokens = special_tokens  # interpret SILENCE / EOU / DONE / LANG (turn tests)
        if languages is not None:  # multilingual, like a NemoStreamingSTT with a prompt model
            self.stt = SimpleNamespace(info=SimpleNamespace(languages=list(languages),
                                                            default_language=default_language))
        self.detected = detected
        self.opened_languages: list = []  # language passed to each new_stream()
        self.step_delay = step_delay
        self.fail_on = set(fail_on)
        self.log: list[tuple[int, int]] = []  # (stream id, token) in global step order
        self.batch_sizes: list[int] = []  # size of every step_streams() call
        self.fail_batch_on: set[int] = set()  # a token here makes the whole batched call raise
        self.ingest_sizes: list[int] = []  # size of every ingest_streams() call
        self.fail_ingest = False  # make the next ingest_streams() call raise
        self.notify = None  # set by the Scheduler

    def ingest_streams(self, streams: list[FakeStream], pcms: list) -> None:
        """Like Engine.ingest_streams: one batched feature call for many streams."""
        self.ingest_sizes.append(len(streams))
        if self.fail_ingest:
            self.fail_ingest = False
            raise RuntimeError("CUDA error in the batched feature call (fake)")
        for s, p in zip(streams, pcms):
            s.ingest(p)

    def new_stream(self, language=None) -> FakeStream:
        self.opened_languages.append(language)
        return FakeStream(self, language)

    def step_streams(self, streams: list[FakeStream]) -> list:
        """Like Engine.step_streams: one result per stream, an Exception for a stream that failed."""
        self.batch_sizes.append(len(streams))
        if any(int(round(float(s.buf[0]) * 32768)) in self.fail_batch_on for s in streams if s.buf.size):
            raise RuntimeError("CUDA error in the shared batch (fake)")
        out = []
        for s in streams:
            try:
                out.append(s.step())
            except Exception as e:  # noqa: BLE001
                out.append(e)
        return out

    def take_turn_signal(self, stream: FakeStream):
        sig, stream.signal = stream.signal, None
        return sig
