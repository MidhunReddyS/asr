"""Character timings: estimating them, and the two ElevenLabs wire shapes.

Models that report their own durations give real timings; for the others `estimate` spreads the
speech over the characters in proportion to a weight per word (Kokoro's adapter uses the word's
phoneme count), with pauses for punctuation. Good to about a word, which is what clients use
alignment for (captions, and knowing how much of a reply was heard before a barge-in).

Rules every chunk's alignment follows (see openvox/tts/base.py): the characters are the text the
chunk speaks, in order; start times ascend; the last character ends exactly at the end of the
chunk (trailing silence goes to it, normally a space).
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

import numpy as np

from openvox.tts.base import Alignment

# Relative weight of a non-letter character (a letter of a word with weight W gets W / letters).
_PUNCT_WEIGHT = {",": 1.5, ";": 2.0, ":": 2.0, ".": 3.0, "!": 3.0, "?": 3.0, "…": 3.0, "-": 0.5, "—": 1.5}
_SPACE_WEIGHT = 0.3
_OTHER_WEIGHT = 0.2
_WORD = re.compile(r"\S+")


def words(text: str) -> list[str]:
    """Whitespace-separated tokens: the unit `word_weights` refers to."""
    return _WORD.findall(text)


def estimate(text: str, total: float, start: float = 0.0, end: Optional[float] = None,
             word_weights: Optional[Sequence[float]] = None) -> Alignment:
    """Spread `text` over [start, end] (speech) inside a chunk of `total` seconds.

    word_weights: one per `words(text)` token (e.g. phonemes); default: letters per word.
    """
    end = total if end is None else min(end, total)
    start = max(0.0, min(start, end))
    n = len(text)
    if n == 0:
        return Alignment()
    w = np.zeros(n)
    for i, m in enumerate(_WORD.finditer(text)):
        letters = [j for j in range(m.start(), m.end()) if text[j].isalnum()]
        ww = float(word_weights[i]) if word_weights is not None and i < len(word_weights) else float(len(letters))
        if letters:
            w[letters] = max(ww, 0.5) / len(letters)
        for j in range(m.start(), m.end()):
            if not text[j].isalnum():
                w[j] = _PUNCT_WEIGHT.get(text[j], _OTHER_WEIGHT)
    for j, c in enumerate(text):
        if c.isspace():
            w[j] = _SPACE_WEIGHT
    span = max(end - start, 0.0)
    dur = w / w.sum() * span if w.sum() > 0 else np.full(n, span / n)
    starts = start + np.concatenate([[0.0], np.cumsum(dur)[:-1]])
    dur[-1] += max(total - end, 0.0)  # trailing silence belongs to the last character
    return Alignment(list(text), starts.tolist(), dur.tolist())


def concat(parts: Sequence[tuple[Alignment, float]]) -> Alignment:
    """Join alignments of consecutive pieces: (alignment, offset of that piece in seconds)."""
    out = Alignment()
    for a, off in parts:
        out.chars += a.chars
        out.starts += [s + off for s in a.starts]
        out.durations += list(a.durations)
    return out


def speech_bounds(pcm: np.ndarray, sample_rate: int, threshold_db: float = -40.0) -> tuple[float, float]:
    """(first, last) time with sound above threshold_db relative to the peak, in seconds."""
    if pcm.size == 0:
        return 0.0, 0.0
    hop = max(1, sample_rate // 100)  # 10 ms frames
    frames = pcm[: (pcm.size // hop) * hop].reshape(-1, hop) if pcm.size >= hop else pcm.reshape(1, -1)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) + 1e-9
    loud = np.nonzero(20 * np.log10(rms / rms.max()) > threshold_db)[0]
    if loud.size == 0:
        return 0.0, pcm.size / sample_rate
    return loud[0] * hop / sample_rate, min((loud[-1] + 1) * hop, pcm.size) / sample_rate


# ---- ElevenLabs wire shapes -------------------------------------------------------------------------
def to_ws(a: Alignment) -> Optional[dict]:
    """WebSocket (stream-input): times in integer ms, relative to the start of this audio message.
    Durations are rounded so that each character ends where the next starts (no cumulative drift)."""
    if not a.chars:
        return None
    ends = [s + d for s, d in zip(a.starts, a.durations)]
    st = [int(round(s * 1000)) for s in a.starts]
    en = [int(round(e * 1000)) for e in ends]
    return {"chars": list(a.chars), "charStartTimesMs": st, "charDurationsMs": [max(0, e - s) for s, e in zip(st, en)]}


def to_http(a: Alignment, offset: float = 0.0) -> Optional[dict]:
    """HTTP (with-timestamps): seconds from the start of the whole request's audio."""
    if not a.chars:
        return None
    return {
        "characters": list(a.chars),
        "character_start_times_seconds": [round(s + offset, 3) for s in a.starts],
        "character_end_times_seconds": [round(s + d + offset, 3) for s, d in zip(a.starts, a.durations)],
    }
