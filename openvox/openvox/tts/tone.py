"""A model-free adapter: a tone per letter, silence for spaces and punctuation, exact alignment.

For unit tests, protocol work on a laptop, and load tests of the server itself:

  OPENVOX_TTS_BACKEND=tone  OPENVOX_TONE_RTF=0.2   (simulate a model that takes 0.2 s per 1 s of audio)

It yields a chunk every few words ("incremental" streaming, like a token-streaming model), so the
scheduler interleaves streams exactly as it would with a real incremental model.
"""

from __future__ import annotations

import re
import time
from typing import Iterator

import numpy as np

from openvox.tts.base import Alignment, AudioChunk, SynthRequest, TtsInfo, Voice

_PAUSE = {",": 0.15, ";": 0.2, ":": 0.2, ".": 0.3, "!": 0.3, "?": 0.3, "…": 0.3}


class ToneTTS:
    def __init__(self, sample_rate: int = 24000, rtf: float = 0.0, chars_per_second: float = 14.0,
                 chunk_words: int = 4):
        self.sample_rate = sample_rate
        self.rtf = rtf
        self.cps = chars_per_second
        self.chunk_words = max(1, chunk_words)
        self.info = TtsInfo(backend="tone", model="openvox_tone", sample_rate=sample_rate, languages=["en"],
                            streaming="incremental", alignment="model",
                            details={"rtf": rtf, "chars_per_second": chars_per_second})
        self._voices = [
            Voice("tone_high", "Tone (high)", "en-us", "female", "american", "test voice: 330 Hz"),
            Voice("tone_low", "Tone (low)", "en-us", "male", "american", "test voice: 165 Hz"),
        ]

    @classmethod
    def from_settings(cls, s) -> "ToneTTS":
        return cls(sample_rate=getattr(s, "tone_sample_rate", 24000), rtf=getattr(s, "tone_rtf", 0.0))

    def voices(self) -> list[Voice]:
        return list(self._voices)

    def warm_up(self) -> None:
        pass

    def describe(self) -> dict:
        return self.info.as_dict()

    def synthesize(self, request: SynthRequest) -> Iterator[AudioChunk]:
        if "__fail__" in request.text:  # tests: a request whose synthesis fails
            raise RuntimeError("tone: requested failure")
        base = 330.0 if request.voice.voice_id == "tone_high" else 165.0
        speed = request.settings.speed or 1.0
        groups = re.findall(r"(?:\S+\s*){1,%d}|\s+" % self.chunk_words, request.text) or [request.text]
        for g in groups:
            t0 = time.perf_counter()
            chars, durs, parts = [], [], []
            for c in g:
                if c.isalnum():
                    d = 1.0 / self.cps / speed
                    n = int(round(d * self.sample_rate))
                    t = np.arange(n) / self.sample_rate
                    f = base * (1 + (ord(c.lower()) % 12) / 12)
                    env = np.minimum(1.0, np.minimum(t, d - t) * 200)  # 5 ms ramps: no clicks
                    parts.append((0.3 * np.sin(2 * np.pi * f * t) * env).astype(np.float32))
                else:
                    d = (_PAUSE.get(c, 0.05 if c.isspace() else 0.03)) / speed
                    n = int(round(d * self.sample_rate))
                    parts.append(np.zeros(n, dtype=np.float32))
                chars.append(c)
                durs.append(n / self.sample_rate)
            pcm = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
            starts = np.concatenate([[0.0], np.cumsum(durs)[:-1]]).tolist() if durs else []
            if self.rtf > 0:  # pretend to compute
                time.sleep(max(0.0, self.rtf * pcm.size / self.sample_rate - (time.perf_counter() - t0)))
            yield AudioChunk(pcm, Alignment(chars, starts, durs))
