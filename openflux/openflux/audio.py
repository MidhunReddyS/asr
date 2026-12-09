"""Client audio -> float32 mono at the engine's rate (16 kHz).

Supports `linear16` (little-endian int16) and `mulaw` (G.711 mu-law, telephony) at any
sample rate. Resampling uses soxr's streaming resampler, which keeps filter state across
packets (resampling each packet separately would add clicks at every boundary).
"""

from __future__ import annotations

import numpy as np


def _mulaw_table() -> np.ndarray:
    u = ~np.arange(256, dtype=np.int32) & 0xFF
    sign = u & 0x80
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    magnitude = (((mantissa << 3) + 0x84) << exponent) - 0x84
    return (np.where(sign, -magnitude, magnitude) / 32768.0).astype(np.float32)


_MULAW = _mulaw_table()


class AudioDecoder:
    def __init__(self, encoding: str = "linear16", sample_rate: int = 16000, target_rate: int = 16000):
        if encoding not in ("linear16", "mulaw"):
            raise ValueError(f"unsupported encoding {encoding!r}")
        self.encoding = encoding
        self.sample_rate = sample_rate
        self.target_rate = target_rate
        self._carry = b""  # half an int16 sample split across messages
        self._resampler = None
        if sample_rate != target_rate:
            import soxr

            self._resampler = soxr.ResampleStream(sample_rate, target_rate, 1, dtype="float32", quality="HQ")

    def decode(self, data: bytes) -> np.ndarray:
        if self.encoding == "linear16":
            if self._carry:
                data, self._carry = self._carry + data, b""
            if len(data) % 2:
                data, self._carry = data[:-1], data[-1:]
            pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        else:
            pcm = _MULAW[np.frombuffer(data, dtype=np.uint8)]
        if self._resampler is not None:
            pcm = self._resampler.resample_chunk(pcm, last=False)
        return pcm

    def flush(self) -> np.ndarray:
        """End of stream: the resampler's buffered tail."""
        if self._resampler is not None:
            return self._resampler.resample_chunk(np.zeros(0, dtype=np.float32), last=True)
        return np.zeros(0, dtype=np.float32)
