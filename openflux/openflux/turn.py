"""TurnManager: model ticks -> Flux-style turn events. Pure Python (no torch), fully unit-tested.

States: IDLE -> (StartOfTurn) -> IN_TURN <-> (EagerEndOfTurn / TurnResumed) <-> EAGER -> (EndOfTurn) -> IDLE

End-of-turn confidence (see PLAN.md, Phase 3 findings): the EOU model's raw <EOU>
log-probability is not calibrated, so the confidence is built from the reliable events:
  * after the EOU model emits <EOU> (with no new words since): starts at `eou_confidence`
    and rises linearly to 1.0 over `eou_ramp_s` of continued silence;
  * otherwise silence alone rises to at most `silence_confidence_max` over `silence_ramp_s`
    (can trigger EagerEndOfTurn on long pauses, never EndOfTurn - the timeout covers that).
New words reset it. Calibrating this on real data is Phase 6.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Protocol


class Vocab(Protocol):
    def detokenize(self, ids: list[int]) -> str: ...
    def is_word_start(self, token_id: int) -> bool: ...
    def is_punct(self, token_id: int) -> bool: ...


@dataclass
class TurnParams:
    eot_threshold: float = 0.7
    eager_eot_threshold: Optional[float] = None
    eot_timeout_ms: int = 5000


@dataclass(frozen=True)
class ConfidenceConfig:
    eou_confidence: float = 0.6
    eou_ramp_s: float = 1.0
    silence_confidence_max: float = 0.45  # stays below the minimum eot_threshold (0.5)
    silence_ramp_s: float = 3.0
    update_interval_s: float = 0.24  # Flux: an Update about every 0.25 s of audio


@dataclass
class TickIn:
    start: float  # seconds of audio at the start of this step
    end: float  # ... and at its end
    tokens: list[int]
    token_probs: list[float]
    token_times: list[float]  # audio time of each token
    eou: bool  # EOU model emitted <EOU> (or <EOB>) in this step


@dataclass
class Word:
    word: str
    confidence: float
    start: float
    end: float


@dataclass
class TurnEventOut:
    event: str  # StartOfTurn | Update | EagerEndOfTurn | TurnResumed | EndOfTurn
    turn_index: int
    audio_window_start: float
    audio_window_end: float
    transcript: str
    words: list[Word]
    end_of_turn_confidence: float
    trigger: Optional[str] = None  # EndOfTurn only: model | timeout | manual | end_of_stream


class State(str, Enum):
    IDLE = "idle"
    IN_TURN = "in_turn"
    EAGER = "eager"


@dataclass
class _Turn:
    tokens: list[int] = field(default_factory=list)
    probs: list[float] = field(default_factory=list)
    times: list[float] = field(default_factory=list)


class TurnManager:
    def __init__(self, vocab: Vocab, params: Optional[TurnParams] = None,
                 conf: ConfidenceConfig = ConfidenceConfig()):
        self.vocab = vocab
        self.params = params or TurnParams()
        self.cfg = conf
        self.state = State.IDLE
        self.turn_index = 0
        self.now = 0.0  # audio time processed so far
        self._reset_turn()

    def _reset_turn(self) -> None:
        self.turn = _Turn()
        self.t_last_word: Optional[float] = None
        self.t_eou: Optional[float] = None  # first <EOU> after the last word
        self.t_last_msg = 0.0

    # ---- inputs -----------------------------------------------------------------------------
    def on_tick(self, t: TickIn) -> list[TurnEventOut]:
        self.now = t.end
        new_tokens = self._add_tokens(t)
        has_words = any(not self.vocab.is_punct(i) for i in new_tokens)

        if self.state == State.IDLE:
            if not self.turn.tokens:
                return []  # silence, or <EOU> with no words: nothing to end
            self.state = State.IN_TURN
            self.t_last_word = t.end
            if t.eou:
                self.t_eou = t.end
            return [self._event("StartOfTurn")]

        if has_words:
            self.t_last_word = t.end
            self.t_eou = None
        if t.eou and self.t_eou is None:
            self.t_eou = t.end

        if self.state == State.EAGER and new_tokens:
            self.state = State.IN_TURN
            return [self._event("TurnResumed")]

        conf = self.confidence()
        p = self.params
        if p.eot_threshold < 1.0 and conf >= p.eot_threshold:
            return [self._end("model")]
        if (self.now - self.t_last_word) * 1000 >= p.eot_timeout_ms:
            return [self._end("timeout")]
        if p.eager_eot_threshold is not None and self.state == State.IN_TURN and conf >= p.eager_eot_threshold:
            self.state = State.EAGER
            return [self._event("EagerEndOfTurn")]
        if self.now - self.t_last_msg >= self.cfg.update_interval_s - 1e-9:
            return [self._event("Update")]
        return []

    def force_end(self) -> list[TurnEventOut]:
        """Client ForceEndTurn: end the current turn with what has been transcribed so far."""
        return [self._end("manual")] if self.state != State.IDLE else []

    def finish(self) -> list[TurnEventOut]:
        """End of stream: close an open turn."""
        return [self._end("end_of_stream")] if self.state != State.IDLE else []

    def configure(self, params: TurnParams) -> None:
        self.params = params

    # ---- confidence -------------------------------------------------------------------------
    def confidence(self) -> float:
        c = self.cfg
        if self.state == State.IDLE or self.t_last_word is None:
            return 0.0
        if self.t_eou is not None:
            return min(1.0, c.eou_confidence + (1 - c.eou_confidence) * (self.now - self.t_eou) / c.eou_ramp_s)
        silence = max(0.0, self.now - self.t_last_word)
        return min(c.silence_confidence_max, c.silence_confidence_max * silence / c.silence_ramp_s)

    # ---- helpers ----------------------------------------------------------------------------
    def _add_tokens(self, t: TickIn) -> list[int]:
        added = []
        for tok, prob, tm in zip(t.tokens, t.token_probs, t.token_times):
            # Nemotron emits a sentence's final punctuation together with the NEXT word, so a
            # new turn would start with the previous turn's "." / "?" -> drop it.
            if not self.turn.tokens and self.vocab.is_punct(tok):
                continue
            self.turn.tokens.append(tok)
            self.turn.probs.append(prob)
            self.turn.times.append(tm)
            added.append(tok)
        return added

    def _end(self, trigger: str) -> TurnEventOut:
        ev = self._event("EndOfTurn", trigger=trigger)
        self.state = State.IDLE
        self.turn_index += 1
        self._reset_turn()
        return ev

    def _event(self, name: str, trigger: Optional[str] = None) -> TurnEventOut:
        self.t_last_msg = self.now
        words = self._words()
        transcript = self.vocab.detokenize(self.turn.tokens).strip()
        if transcript:
            transcript = transcript[0].upper() + transcript[1:]
        if words:
            words[0].word = words[0].word[0].upper() + words[0].word[1:]
        return TurnEventOut(
            event=name,
            turn_index=self.turn_index,
            audio_window_start=round(words[0].start if words else self.now, 3),
            audio_window_end=round(self.now, 3),
            transcript=transcript,
            words=words,
            end_of_turn_confidence=round(self.confidence(), 3),
            trigger=trigger,
        )

    def _words(self) -> list[Word]:
        groups: list[list[int]] = []  # indices into turn tokens
        for i, tok in enumerate(self.turn.tokens):
            if not groups or (self.vocab.is_word_start(tok) and not self.vocab.is_punct(tok)):
                groups.append([i])
            else:
                groups[-1].append(i)  # word continuation or attached punctuation
        words = []
        for g in groups:
            text = self.vocab.detokenize([self.turn.tokens[i] for i in g]).strip()
            if not text:
                continue
            probs = [self.turn.probs[i] for i in g]
            words.append(Word(word=text, confidence=round(sum(probs) / len(probs), 3),
                              start=round(self.turn.times[g[0]], 3), end=round(self.turn.times[g[-1]] + 0.08, 3)))
        return words
