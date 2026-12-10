"""The model-neutral streaming speech-to-text interface (Phase 5).

Everything outside `openflux/stt/` (engine, scheduler, turn manager, protocol, demo) sees
only these types. A model family plugs in with one adapter that implements `StreamingSTT`;
see `openflux/stt/nemo/` for the reference adapter and `openflux/stt/__init__.py` for the
registry.

Rules for an adapter:
  * The adapter object is shared by all streams and holds no per-stream data. Per-stream
    state comes from `new_state()` and is passed back in on every call.
  * `ingest` and `step` take MANY streams at once, so an adapter can batch them on the GPU.
    `step` returns one result per stream: an `SttUpdate`, or an Exception for a stream whose
    own output was bad (only that stream is dropped). It raises if shared work failed.
  * Times are seconds of audio from the start of the stream. Text comes as pieces (sub-word
    tokens or whole words) with a word-start flag, so callers can rebuild words and attach
    punctuation without knowing the tokenizer.
  * A model with its own end-of-utterance signal reports it in `SttUpdate.eou`; its text
    pieces never contain the marker token.
  * A multilingual model lists the language codes it can be told to use in `SttInfo.languages`
    and takes one per stream: `new_state(language=...)` (None = the model's default, often
    automatic detection). It reports a language it recognised in `SttUpdate.language`.
    Single-language adapters leave `languages` empty and are never passed a language.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Protocol, Sequence, Union

import numpy as np


@dataclass
class Piece:
    text: str  # without any word-boundary marker, e.g. "Bos", "ton", ","
    word_start: bool  # starts a new word (punctuation attaches to the previous word regardless)
    punct: bool  # sentence punctuation only (, . ? ! : ;)
    time: float  # audio time (s) of this piece
    prob: float  # model probability of this piece, 0..1


@dataclass
class SttUpdate:
    start: float  # audio time (s) at the start of this step
    end: float  # ... and at its end
    pieces: list[Piece] = field(default_factory=list)  # new text in this step, in order
    eou: bool = False  # the model's own end-of-utterance signal fired in this step
    final: bool = False  # from finalize(): all text for the audio so far; the model started afresh
    language: Optional[str] = None  # language the model recognised in this step (multilingual models)


@dataclass
class SttInfo:
    backend: str  # registry name, e.g. "nemo"
    model: str
    sample_rate: int  # audio the adapter takes in `ingest` (float32 mono)
    step_seconds: float  # audio per steady-state step (a stream needs one step per this much audio)
    has_eou: bool = False  # reports its own end-of-utterance signal
    punctuation: bool = False
    languages: list[str] = field(default_factory=list)  # codes for new_state(language=...); [] = one language
    default_language: Optional[str] = None  # used when a stream asks for none
    details: dict = field(default_factory=dict)  # adapter-specific, shown in /ready

    def as_dict(self) -> dict:
        return asdict(self)


Result = Union[SttUpdate, Exception]


class StreamingSTT(Protocol):
    info: SttInfo

    def new_state(self, language: Optional[str] = None) -> Any:
        """Fresh per-stream state. `language` (multilingual adapters only): one of
        `info.languages`, or None for `info.default_language`."""

    def ingest(self, states: Sequence[Any], pcms: Sequence[np.ndarray]) -> None:
        """Add float32 mono audio at `info.sample_rate` to each stream (feature extraction only;
        no model step). Raises if shared work failed (every stream in the call is then unusable)."""

    def close_input(self, state: Any) -> None:
        """No more audio for this stream: the rest becomes a (possibly short) last step."""

    def ready(self, state: Any) -> bool:
        """A step can run now (a full chunk, or the tail after close_input)."""

    def done(self, state: Any) -> bool:
        """Input closed and every step has run."""

    def backlog_seconds(self, state: Any) -> float:
        """Audio received but not yet stepped."""

    def step(self, states: Sequence[Any]) -> list[Result]:
        """One step for each stream (each must be ready), batched."""

    def warm_up(self, max_batch: int) -> None:
        """One-time setup for batches of up to `max_batch` streams, before serving."""

    # Optional: def finalize(self, states) -> list[Result]
    #   "The turn is ending": emit now all text for the audio received so far (as at end of input),
    #   then continue the stream afresh for the next turn. Streaming models emit words some time
    #   after they are spoken (Nemotron: up to ~0.8 s on mic speech); without this an EndOfTurn
    #   would have to wait for them. Returns an SttUpdate(final=True) per state.

    def describe(self) -> dict:
        """Details for /ready."""


def join_pieces(pieces: Sequence[Piece]) -> list[list[Piece]]:
    """Group pieces into words: a new word at each word-start piece that is not punctuation.
    A leading continuation piece starts a word too."""
    words: list[list[Piece]] = []
    for p in pieces:
        if not words or (p.word_start and not p.punct):
            words.append([p])
        else:
            words[-1].append(p)
    return words


def pieces_text(pieces: Sequence[Piece]) -> str:
    """Plain text of a piece sequence: words separated by spaces, punctuation attached."""
    return " ".join("".join(p.text for p in w) for w in join_pieces(pieces)).strip()


def resolve_language(code: Optional[str], languages: Sequence[str], default: Optional[str]) -> Optional[str]:
    """Map a requested language to one of `languages`: exact or case-insensitive match, or a
    bare language ("hi", "en") to the first locale of it ("hi-IN", "en-US"). None -> `default`.
    Raises ValueError for a language the model doesn't have."""
    if not languages:
        return None
    if code is None or not str(code).strip():
        return default
    code = str(code).strip()
    lower = {lang.lower(): lang for lang in languages}
    if code.lower() in lower:
        return lower[code.lower()]
    base = code.lower().replace("_", "-").split("-")[0]
    for lang in languages:  # dictionary order: the model's own first locale of that language
        if lang.lower().split("-")[0] == base:
            return lang
    shown = ", ".join(list(languages)[:12]) + (", ..." if len(languages) > 12 else "")
    raise ValueError(f"language {code!r} is not supported by this model (available: {shown})")
