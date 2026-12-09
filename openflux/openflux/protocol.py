"""Wire protocol: connection parameters and server -> client events (Flux-style).

See PLAN.md section 2. Kept free of torch/NeMo so it can be unit-tested anywhere.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class Encoding(str, Enum):
    linear16 = "linear16"
    mulaw = "mulaw"


class ListenParams(BaseModel):
    """Query-string parameters of /v2/listen."""

    encoding: Encoding = Encoding.linear16
    sample_rate: int = Field(16000, ge=8000, le=48000)
    eot_threshold: float = Field(0.7, ge=0.5, le=0.9)
    eager_eot_threshold: Optional[float] = Field(None, ge=0.3, le=0.9)
    eot_timeout_ms: int = Field(5000, ge=500, le=60000)

    @model_validator(mode="after")
    def _eager_not_above_eot(self) -> "ListenParams":
        if self.eager_eot_threshold is not None and self.eager_eot_threshold > self.eot_threshold:
            raise ValueError("eager_eot_threshold must be <= eot_threshold")
        return self


class TurnEvent(str, Enum):
    StartOfTurn = "StartOfTurn"
    Update = "Update"
    EagerEndOfTurn = "EagerEndOfTurn"
    TurnResumed = "TurnResumed"
    EndOfTurn = "EndOfTurn"


class Word(BaseModel):
    word: str
    confidence: float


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


class Error(BaseModel):
    type: Literal["Error"] = "Error"
    code: str
    description: str


# Client -> server control messages (binary frames are audio).
class CloseStream(BaseModel):
    type: Literal["CloseStream"]


class ForceEndOfTurn(BaseModel):
    type: Literal["ForceEndOfTurn"]
