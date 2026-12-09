"""Test doubles for the engine: same Stream API as openflux.engine.stream, no torch.

Each 160 ms step (2560 samples) emits one token whose id is the int16 value of the
step's first sample, so tests can encode an exact token sequence into the audio and
check it comes back to the right session, in order. Value 0 = silence (no token),
EOU (999) = the EOU model fires in that step (no token).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

STEP = 2560
SR = 16000
SILENCE = 0
EOU = 999


def audio_for(tokens: list[int]) -> bytes:
    """linear16 bytes that make FakeStream emit exactly `tokens`."""
    return np.repeat(np.array(tokens, dtype="<i2"), STEP).tobytes()


class FakeStream:
    def __init__(self, engine: "FakeEngine"):
        self.engine = engine
        self.buf = np.zeros(0, dtype=np.float32)
        self.input_closed = False
        self.frames = 0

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
        toks = [] if token in (SILENCE, EOU) and self.engine.special_tokens else [token]
        tick = SimpleNamespace(
            asr=SimpleNamespace(tokens=toks, token_probs=[0.9] * len(toks), token_frames=[self.frames] * len(toks),
                                frame_start=self.frames, n_frames=2),
            eou_emitted=token == EOU and self.engine.special_tokens, eob_emitted=False, logp_eou=float("-inf"))
        self.frames += 2
        return tick

    @property
    def done(self) -> bool:
        return self.input_closed and self.buf.size == 0

    @property
    def backlog_seconds(self) -> float:
        return self.buf.size / SR


class FakeEngine:
    sample_rate = SR
    frame_seconds = 0.08

    def __init__(self, step_delay: float = 0.0, fail_on: tuple[int, ...] = (), special_tokens: bool = False):
        self.special_tokens = special_tokens  # interpret SILENCE / EOU (turn tests)
        self.step_delay = step_delay
        self.fail_on = set(fail_on)
        self.log: list[tuple[int, int]] = []  # (stream id, token) in global step order
        self.batch_sizes: list[int] = []  # size of every step_streams() call
        self.fail_batch_on: set[int] = set()  # a token here makes the whole batched call raise
        self.ingest_sizes: list[int] = []  # size of every ingest_streams() call
        self.fail_ingest = False  # make the next ingest_streams() call raise

    def ingest_streams(self, streams: list[FakeStream], pcms: list) -> None:
        """Like Engine.ingest_streams: one batched feature call for many streams."""
        self.ingest_sizes.append(len(streams))
        if self.fail_ingest:
            self.fail_ingest = False
            raise RuntimeError("CUDA error in the batched feature call (fake)")
        for s, p in zip(streams, pcms):
            s.ingest(p)

    def new_stream(self) -> FakeStream:
        return FakeStream(self)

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

    def detokenize(self, ids: list[int]) -> str:
        return " ".join(f"w{i}" for i in ids)

    def is_word_start(self, token_id: int) -> bool:
        return True

    def is_punct(self, token_id: int) -> bool:
        return False
