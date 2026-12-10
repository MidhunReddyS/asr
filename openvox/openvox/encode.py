"""Model audio (float32 mono) -> the client's `output_format`, streaming.

ElevenLabs' format names:  pcm_<rate> (s16le), ulaw_8000, alaw_8000 (telephony), mp3_<rate>_<kbps>.
Resampling uses soxr's streaming resampler, which keeps filter state across chunks (resampling each
chunk separately would click at every boundary); `flush()` returns the tail at the end of a context.
"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np

PCM_RATES = (8000, 16000, 22050, 24000, 32000, 44100, 48000)
MP3_RATES = (22050, 24000, 44100, 48000)
_SEG_END = np.array([0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF])


class FormatError(ValueError):
    pass


def to_int16(pcm: np.ndarray) -> np.ndarray:
    return (np.clip(pcm, -1.0, 1.0) * 32767.0).round().astype("<i2")


def ulaw_encode(x: np.ndarray) -> bytes:
    """int16 -> G.711 mu-law bytes."""
    v = x.astype(np.int32)
    sign = (v < 0).astype(np.int32) << 7
    v = np.minimum(np.abs(v), 32635) + 0x84
    exp = np.clip(np.floor(np.log2(v)).astype(np.int32) - 7, 0, 7)
    mant = (v >> (exp + 3)) & 0x0F
    return (~(sign | (exp << 4) | mant) & 0xFF).astype(np.uint8).tobytes()


def alaw_encode(x: np.ndarray) -> bytes:
    """int16 -> G.711 A-law bytes."""
    v = x.astype(np.int32) >> 3
    mask = np.where(v >= 0, 0xD5, 0x55)
    v = np.where(v >= 0, v, -v - 1)
    seg = np.searchsorted(_SEG_END, v, side="left")
    low = np.where(seg < 2, (v >> 1) & 0x0F, (v >> np.maximum(seg, 1)) & 0x0F)
    a = np.where(seg >= 8, 0x7F, (np.minimum(seg, 7) << 4) | low)
    return ((a ^ mask) & 0xFF).astype(np.uint8).tobytes()


def parse_format(fmt: str) -> tuple[str, int, int]:
    """'pcm_24000' -> ('pcm', 24000, 0); 'mp3_44100_128' -> ('mp3', 44100, 128)."""
    m = re.fullmatch(r"(pcm|ulaw|alaw|mp3)_(\d+)(?:_(\d+))?", fmt or "")
    if not m:
        raise FormatError(f"unsupported output_format {fmt!r}")
    kind, rate, kbps = m.group(1), int(m.group(2)), int(m.group(3) or 0)
    if kind == "pcm" and rate not in PCM_RATES:
        raise FormatError(f"pcm sample rate must be one of {PCM_RATES}")
    if kind in ("ulaw", "alaw") and rate != 8000:
        raise FormatError(f"{kind} is 8000 Hz only")
    if kind == "mp3":
        if rate not in MP3_RATES or kbps not in (32, 48, 64, 96, 128, 160, 192):
            raise FormatError(f"unsupported mp3 format {fmt!r}")
        try:
            import lameenc  # noqa: F401
        except ImportError:
            raise FormatError("mp3 needs the lameenc package on the server; use pcm_* or ulaw_8000") from None
    return kind, rate, kbps


CONTENT_TYPES = {"pcm": "audio/pcm", "ulaw": "audio/basic", "alaw": "audio/x-alaw-basic", "mp3": "audio/mpeg"}


class AudioEncoder:
    def __init__(self, fmt: str, src_rate: int):
        self.kind, self.rate, self.kbps = parse_format(fmt)
        self.format = fmt
        self.src_rate = src_rate
        self.content_type = CONTENT_TYPES[self.kind]
        self._resampler = None
        if self.rate != src_rate:
            import soxr

            self._resampler = soxr.ResampleStream(src_rate, self.rate, 1, dtype="float32", quality="HQ")
        self._mp3 = None
        if self.kind == "mp3":
            import lameenc

            self._mp3 = lameenc.Encoder()
            self._mp3.set_bit_rate(self.kbps)
            self._mp3.set_in_sample_rate(self.rate)
            self._mp3.set_channels(1)
            self._mp3.set_quality(2)

    def _out(self, pcm: np.ndarray) -> bytes:
        if pcm.size == 0:
            return b""
        s16 = to_int16(pcm)
        if self.kind == "pcm":
            return s16.tobytes()
        if self.kind == "ulaw":
            return ulaw_encode(s16)
        if self.kind == "alaw":
            return alaw_encode(s16)
        return bytes(self._mp3.encode(s16.tobytes()))

    def encode(self, pcm: np.ndarray) -> bytes:
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if self._resampler is not None:
            pcm = self._resampler.resample_chunk(pcm, last=False)
        return self._out(pcm)

    def flush(self) -> bytes:
        """End of the stream: the resampler's tail (and the mp3 encoder's last frames)."""
        out = b""
        if self._resampler is not None:
            out += self._out(self._resampler.resample_chunk(np.zeros(0, dtype=np.float32), last=True))
        if self._mp3 is not None:
            out += bytes(self._mp3.flush())
        return out


def check_format(fmt: Optional[str], default: str) -> str:
    fmt = fmt or default
    parse_format(fmt)
    return fmt
