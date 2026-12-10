"""The model-neutral streaming text-to-speech interface.

Everything outside `openvox/tts/` (scheduler, text chunking, encoders, ElevenLabs-compatible API,
demo) sees only these types. A model family plugs in with one adapter that implements
`StreamingTTS`; see `openvox/tts/kokoro/` for the reference adapter and `openvox/tts/__init__.py`
for the registry.

Rules for an adapter:
  * The adapter object is shared by all streams and holds no per-stream data.
  * `synthesize(request)` returns an iterator of `AudioChunk`s for ONE text segment. The scheduler
    calls `next()` on it from a worker thread: each call is one unit of work, so a model that
    produces audio incrementally (token-streaming LLM-style TTS) should yield small chunks as
    soon as it has them, and a model that renders a sentence at a time (Kokoro) yields one chunk
    per sentence. Between two `next()` calls the scheduler may run other streams' work.
  * Audio is float32 mono at `info.sample_rate`, in [-1, 1].
  * Every chunk carries the characters of the request text it speaks, with start times and
    durations in seconds *relative to the start of that chunk*. Together the chunks of a request
    cover all of its characters exactly once, in order (spaces included), and each chunk's
    character spans cover the chunk's whole duration (silence is given to spaces/punctuation),
    so clients that add the spans up never drift (Pipecat does exactly that).
  * Exceptions raised from `next()` fail only that request.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterator, Optional, Protocol

import numpy as np


@dataclass
class Voice:
    voice_id: str  # what clients pass in the URL, e.g. "af_heart"
    name: str
    language: str  # BCP-47-ish, e.g. "en-us"
    gender: str = ""  # "female" | "male" | ""
    accent: str = ""
    description: str = ""


@dataclass
class VoiceSettings:
    """ElevenLabs' voice_settings. Adapters use what they can (Kokoro: speed only)."""
    speed: float = 1.0
    stability: Optional[float] = None
    similarity_boost: Optional[float] = None
    style: Optional[float] = None
    use_speaker_boost: Optional[bool] = None

    @classmethod
    def from_json(cls, d: Optional[dict], base: Optional["VoiceSettings"] = None) -> "VoiceSettings":
        out = VoiceSettings(**asdict(base)) if base else VoiceSettings()
        for k, v in (d or {}).items():
            if v is not None and hasattr(out, k):
                setattr(out, k, v)
        out.speed = float(min(4.0, max(0.25, float(out.speed))))
        return out


@dataclass
class SynthRequest:
    text: str  # one segment (a sentence or a few); already chunked by openvox.text
    voice: Voice
    settings: VoiceSettings = field(default_factory=VoiceSettings)
    language: Optional[str] = None  # override of the voice's language, if the adapter supports it
    seed: Optional[int] = None


@dataclass
class Alignment:
    chars: list[str] = field(default_factory=list)
    starts: list[float] = field(default_factory=list)  # seconds from the start of the chunk
    durations: list[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.chars)


@dataclass
class AudioChunk:
    pcm: np.ndarray  # float32 mono at TtsInfo.sample_rate
    alignment: Alignment = field(default_factory=Alignment)

    @property
    def samples(self) -> int:
        return int(self.pcm.shape[0])


@dataclass
class TtsInfo:
    backend: str  # registry name, e.g. "kokoro"
    model: str  # what /v1/models reports as model_id
    sample_rate: int
    languages: list[str] = field(default_factory=list)
    streaming: str = "sentence"  # "sentence": a chunk per sentence | "incremental": many small chunks
    alignment: str = "estimated"  # "model": from the model's durations | "estimated": spread over phonemes
    details: dict = field(default_factory=dict)  # adapter-specific, shown in /ready

    def as_dict(self) -> dict:
        return asdict(self)


class StreamingTTS(Protocol):
    info: TtsInfo

    def voices(self) -> list[Voice]:
        """Every voice this adapter can speak with."""

    def synthesize(self, request: SynthRequest) -> Iterator[AudioChunk]:
        """Audio for one segment, as chunks (see the module docstring)."""

    def warm_up(self) -> None:
        """One-time setup before serving (first inference is often slow)."""

    def describe(self) -> dict:
        """Details for /ready."""
