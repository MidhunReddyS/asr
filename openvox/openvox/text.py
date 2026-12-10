"""Streaming text in -> segments to synthesize (ElevenLabs' buffering rules).

An LLM sends text a few characters at a time. Synthesizing each piece alone sounds choppy (no
prosody across it); waiting for the whole reply is slow. ElevenLabs' WebSocket API buffers like
this, and so do we:

  * auto_mode=true: a segment is ready at each sentence end (. ! ? … or a newline). A message that
    ends with sentence punctuation completes its sentence (clients in auto mode send whole
    sentences/phrases, e.g. Pipecat). Lowest latency; the recommended mode.
  * auto_mode=false: `chunk_length_schedule` (default [120, 160, 250, 290]): the n-th segment is
    ready once the buffer holds schedule[n] characters (the last value repeats). It is cut at the
    best boundary below that length: a sentence end, else a clause (, ; :), else a space.
  * flush: everything buffered is a segment now (end of the reply, or the client knows best).
  * try_trigger_generation (deprecated in ElevenLabs): a segment if >= 50 characters are buffered.

Segments are whitespace-trimmed and end with one space, so each segment's alignment ends with a
space and clients that rebuild words from characters (Pipecat) finish every word in time.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

DEFAULT_SCHEDULE = (120, 160, 250, 290)
TRY_TRIGGER_CHARS = 50

_ABBREV = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "no", "inc", "ltd",
           "co", "mt", "approx", "dept", "fig", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
           "oct", "nov", "dec"}
# Sentence end: terminal punctuation (+ closing quotes/brackets) followed by whitespace; or a newline.
_SENT_END = re.compile(r"[.!?…]+[\"'”’)\]]*(?=\s)|\n")
_CLAUSE_END = re.compile(r"[,;:—]+[\"'”’)\]]*(?=\s)")
_TERMINAL = re.compile(r"[.!?…]+[\"'”’)\]]*\s*$")


def _is_abbrev(text: str, dot_pos: int) -> bool:
    """`text[dot_pos]` is a '.' ending an abbreviation or an initial ("Dr.", "J.")."""
    if text[dot_pos] != ".":
        return False
    m = re.search(r"([A-Za-z.]+)$", text[:dot_pos])
    if not m:
        return False
    word = m.group(1).lower().strip(".")
    return word in _ABBREV or (len(word) == 1 and word.isalpha())


def _sentence_cuts(text: str) -> list[int]:
    """Positions just after each sentence end in `text` (abbreviations skipped)."""
    cuts = []
    for m in _SENT_END.finditer(text):
        if m.group() != "\n" and _is_abbrev(text, m.start()):
            continue
        cuts.append(m.end())
    return cuts


def segment_text(s: str) -> Optional[str]:
    """The form a segment is synthesized in: trimmed, one trailing space; None if nothing to say."""
    s = " ".join(s.split())
    return s + " " if s else None


class TextBuffer:
    def __init__(self, auto_mode: bool = False, schedule: Optional[Sequence[int]] = None):
        self.auto_mode = auto_mode
        self.schedule = [max(1, int(x)) for x in (schedule or DEFAULT_SCHEDULE)] or list(DEFAULT_SCHEDULE)
        self.buf = ""
        self.n_segments = 0  # segments produced so far (position in the schedule)

    def __len__(self) -> int:
        return len(self.buf)

    def _take(self, n: int) -> Optional[str]:
        seg, self.buf = self.buf[:n], self.buf[n:]
        out = segment_text(seg)
        if out:
            self.n_segments += 1
        return out

    def add(self, text: str) -> list[str]:
        """Append client text; returns the segments that are now ready."""
        self.buf += text
        out: list[str] = []
        if self.auto_mode:
            cuts = _sentence_cuts(self.buf)
            stripped = self.buf.rstrip()
            if stripped and _TERMINAL.search(stripped):  # the message completed its sentence...
                k = len(stripped.rstrip("\"'”’)]")) - 1
                # ...unless it may go on: "Dr." or a number cut by tokenization ("3." of "3.5")
                if not _is_abbrev(stripped, k) and not (stripped[k] == "." and k > 0 and stripped[k - 1].isdigit()):
                    cuts.append(len(self.buf))
            prev = 0
            for c in sorted(set(cuts)):  # one segment per sentence: the first one plays sooner
                s = self._seg(prev, c)
                if s:
                    out.append(s)
                prev = c
            self.buf = self.buf[prev:]
            return out
        while True:
            need = self.schedule[min(self.n_segments, len(self.schedule) - 1)]
            if len(self.buf.strip()) < need:
                return out
            cut = self._best_cut(need)
            s = self._take(cut)
            if s:
                out.append(s)

    def _seg(self, a: int, b: int) -> Optional[str]:
        s = segment_text(self.buf[a:b])
        if s:
            self.n_segments += 1
        return s

    def _best_cut(self, limit: int) -> int:
        """Where to cut the buffer, at most `limit` (non-space) characters in."""
        # map "limit non-leading-space chars" to a buffer index
        lead = len(self.buf) - len(self.buf.lstrip())
        hi = min(len(self.buf), lead + limit)
        head = self.buf[:hi + 1]  # +1: a boundary right at the limit counts
        for finder in (lambda t: _sentence_cuts(t), lambda t: [m.end() for m in _CLAUSE_END.finditer(t)]):
            cuts = [c for c in finder(head) if c > lead]
            if cuts:
                return cuts[-1]
        sp = self.buf.rfind(" ", lead, hi + 1)
        if sp > lead:
            return sp + 1
        # one long word: cut at the next space, or everything
        sp = self.buf.find(" ", hi)
        return sp + 1 if sp != -1 else len(self.buf)

    def flush(self) -> list[str]:
        """Everything buffered, as one segment (or nothing)."""
        s = self._take(len(self.buf))
        return [s] if s else []

    def try_trigger(self) -> list[str]:
        return self.flush() if len(self.buf.strip()) >= TRY_TRIGGER_CHARS else []

    def clear(self) -> str:
        dropped, self.buf = self.buf, ""
        return dropped
