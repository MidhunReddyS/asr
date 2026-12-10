"""Silero VAD on every stream, batched across streams (Phase 5).

The ONNX model takes 512-sample windows (32 ms at 16 kHz) plus the previous 64 samples as
context, and carries a recurrent state [2, batch, 128]. Each stream keeps its own context
and state; every round, all streams with a full window are run as ONE batch per window
position (batched output == one stream at a time, checked).

Speech/silence with hysteresis, as Silero's VADIterator: speech starts at prob >= threshold
(0.5), silence starts at prob < threshold - 0.15. The pause start is the start of the first
silent window. `silence_at(t)` gives how long the stream has been silent at audio time t.
"""

from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

WINDOW = 512
CONTEXT = 64
SAMPLE_RATE = 16000


def default_model_path() -> str:
    import silero_vad

    return os.path.join(os.path.dirname(silero_vad.__file__), "data", "silero_vad.onnx")


@dataclass
class VadState:
    pending: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    context: np.ndarray = field(default_factory=lambda: np.zeros(CONTEXT, dtype=np.float32))
    rnn: np.ndarray = field(default_factory=lambda: np.zeros((2, 128), dtype=np.float32))
    samples: int = 0  # samples run through the model
    speaking: bool = False
    # (time, speaking) at each change, oldest first. Before the first entry: silent, never spoke.
    changes: deque = field(default_factory=lambda: deque(maxlen=64))
    last_prob: float = 0.0

    @property
    def processed_s(self) -> float:
        return self.samples / SAMPLE_RATE

    def _change_at(self, t: float) -> Optional[tuple[float, bool]]:
        for c in reversed(self.changes):
            if c[0] <= t + 1e-9:
                return c
        return None

    def silence_at(self, t: float) -> float:
        """Seconds of silence at audio time t (0 while speaking or before any speech)."""
        c = self._change_at(t)
        if c is None or c[1]:
            return 0.0
        return max(0.0, t - c[0])

    def speech_at(self, t: float) -> float:
        """Seconds of continuous speech at audio time t (0 while silent)."""
        c = self._change_at(t)
        if c is None or not c[1]:
            return 0.0
        return max(0.0, t - c[0])

    def pause_start_at(self, t: float) -> Optional[float]:
        """Start of the pause in progress at time t (after speech), or None."""
        c = self._change_at(t)
        return c[0] if c is not None and not c[1] else None

    def first_pause_after(self, t: Optional[float], min_len: float) -> Optional[float]:
        """Start of the first pause (after speech) that starts after t and lasted at least
        `min_len`, ended or still going; None if there is none yet."""
        ch = list(self.changes)
        for k, (at, speaking) in enumerate(ch):
            if speaking or (t is not None and at <= t + 1e-9):
                continue
            end = ch[k + 1][0] if k + 1 < len(ch) else self.processed_s
            if end - at >= min_len - 1e-9:
                return at
        return None

    def first_speech_after(self, t: float) -> Optional[float]:
        """Start of the first speech segment that starts at or after t (None if none is kept)."""
        for c in self.changes:
            if c[1] and c[0] >= t - 1e-9:
                return c[0]
        return None


class SileroVAD:
    def __init__(self, model_path: Optional[str] = None, threshold: float = 0.5, threads: int = 1):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = threads
        self.path = model_path or default_model_path()
        self.session = ort.InferenceSession(self.path, opts,
                                            providers=["CPUExecutionProvider"])
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.01)
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)

    def new_state(self) -> VadState:
        return VadState()

    def process(self, states: Sequence[VadState], pcms: Sequence[np.ndarray]) -> None:
        """Add audio to each stream and run every full window, batched across streams."""
        for st, pcm in zip(states, pcms):
            if pcm.size:
                st.pending = np.concatenate([st.pending, pcm.astype(np.float32, copy=False)])
        while True:
            todo = [st for st in states if st.pending.size >= WINDOW]
            if not todo:
                return
            x = np.stack([np.concatenate([st.context, st.pending[:WINDOW]]) for st in todo])
            rnn = np.stack([st.rnn for st in todo], axis=1)
            prob, rnn_out = self.session.run(None, {"input": x, "state": rnn, "sr": self._sr})
            for k, st in enumerate(todo):
                st.context = x[k, -CONTEXT:].copy()
                st.rnn = rnn_out[:, k].copy()
                st.pending = st.pending[WINDOW:]
                self._update(st, float(prob[k, 0]))
                st.samples += WINDOW

    def _update(self, st: VadState, p: float) -> None:
        st.last_prob = p
        t = st.samples / SAMPLE_RATE  # start of this window
        if not st.speaking and p >= self.threshold:
            st.speaking = True
            st.changes.append((t, True))
        elif st.speaking and p < self.neg_threshold:
            st.speaking = False
            st.changes.append((t, False))
