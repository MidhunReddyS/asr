"""Wire protocol of /v2/listen, following Deepgram Flux's message shapes.

Checked against Deepgram's Flux API reference (2026-12): Connected, TurnInfo (with
`trigger` on EndOfTurn and per-word start/end), Error, Warning, Configure{Success,Failure};
client messages CloseStream, ForceEndTurn, Configure. Kept free of torch/NeMo.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class Encoding(str, Enum):
    linear16 = "linear16"
    mulaw = "mulaw"


class _Thresholds(BaseModel):
    eot_threshold: float = Field(0.7, ge=0.5, le=1.0)  # 1.0 disables model-triggered EndOfTurn
    eager_eot_threshold: Optional[float] = Field(None, ge=0.3, le=0.9)
    eot_timeout_ms: int = Field(5000, ge=500, le=60000)

    @model_validator(mode="after")
    def _eager_not_above_eot(self):
        if self.eager_eot_threshold is not None and self.eager_eot_threshold > self.eot_threshold:
            raise ValueError("eager_eot_threshold must be <= eot_threshold")
        return self


class ListenParams(_Thresholds):
    """Query-string parameters of /v2/listen. Unknown parameters are ignored."""

    model: str = "flux-general-en"  # accepted for Flux compatibility; the server's models are fixed
    encoding: Encoding = Encoding.linear16
    sample_rate: int = Field(16000, ge=8000, le=48000)


class TurnEvent(str, Enum):
    StartOfTurn = "StartOfTurn"
    Update = "Update"
    EagerEndOfTurn = "EagerEndOfTurn"
    TurnResumed = "TurnResumed"
    EndOfTurn = "EndOfTurn"


class Word(BaseModel):
    word: str
    confidence: float
    start: Optional[float] = None
    end: Optional[float] = None


class _ServerMessage(BaseModel):
    request_id: str
    sequence_id: int


class Connected(_ServerMessage):
    type: Literal["Connected"] = "Connected"


class TurnInfo(_ServerMessage):
    type: Literal["TurnInfo"] = "TurnInfo"
    event: TurnEvent
    turn_index: int
    audio_window_start: float  # seconds since stream start
    audio_window_end: float
    transcript: str  # full text of the current turn so far
    words: list[Word] = []
    end_of_turn_confidence: float
    trigger: Optional[str] = None  # EndOfTurn only: model | timeout | manual | end_of_stream
    # Multilingual models only: the language in use (pinned by language_hint, or the last one the
    # model recognised when detecting automatically). Not part of Flux; null otherwise.
    language: Optional[str] = None


class Error(BaseModel):
    type: Literal["Error"] = "Error"
    sequence_id: int = 0
    code: str
    description: str


class Warning(_ServerMessage):  # noqa: A001 - Flux message name
    type: Literal["Warning"] = "Warning"
    code: str
    description: str


class ThresholdsUpdate(BaseModel):
    eot_threshold: Optional[float] = None
    eager_eot_threshold: Optional[float] = None
    eot_timeout_ms: Optional[int] = None


class ConfigureSuccess(_ServerMessage):
    type: Literal["ConfigureSuccess"] = "ConfigureSuccess"
    thresholds: dict
    keyterms: list[str] = []


class ConfigureFailure(_ServerMessage):
    type: Literal["ConfigureFailure"] = "ConfigureFailure"
    code: str
    description: str


# Client -> server control messages (binary frames are audio).
class CloseStream(BaseModel):
    type: Literal["CloseStream"]


class ForceEndTurn(BaseModel):
    type: Literal["ForceEndTurn"]


class Configure(BaseModel):
    type: Literal["Configure"]
    thresholds: Optional[ThresholdsUpdate] = None


def merge_thresholds(current: _Thresholds, update: ThresholdsUpdate) -> _Thresholds:
    """Apply a Configure update (omitted values keep their setting). Raises ValueError if invalid."""
    data = current.model_dump(include={"eot_threshold", "eager_eot_threshold", "eot_timeout_ms"})
    data.update(update.model_dump(exclude_unset=True))
    return _Thresholds(**data)
