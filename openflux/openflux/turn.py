"""TurnManager: STT steps + turn signals -> Flux-style turn events. Pure Python, fully unit-tested.

States: IDLE -> (StartOfTurn) -> IN_TURN <-> (EagerEndOfTurn / TurnResumed) <-> EAGER -> (EndOfTurn) -> IDLE

End-of-turn confidence (Phase 5: "fastest signal for eager, more for final"), from:
  * Smart Turn's P(complete) for the current pause (from audio, after `stop_s` of VAD
    silence), lowered by `filler_penalty` if the turn ends in a filler/conjunction ("and", "um")
  * the STT model's own end-of-utterance signal, if the model has one: `model_eou_confidence`
    alone (eager range). It counts as final evidence only with a second opinion: Smart Turn
    agreeing (P >= 0.5 -> at least `agree_confidence`); if Smart Turn says "incomplete" the
    two are averaged. Without Smart Turn (`turn_signals=False`), VAD silence of `stop_s` is
    the second opinion. (EOU models fire at hesitations; Smart Turn catches those.)
  * once any of these exists, confidence rises to 1.0 over `fallback_s` of continued silence
    (the fallback when Smart Turn says "incomplete")
  * silence alone (no verdict yet) rises to at most `silence_confidence_max`: it can trigger
    EagerEndOfTurn, never EndOfTurn (`eot_timeout_ms` covers that)
New words reset it. A Smart Turn verdict only counts once the transcript has caught up with
the audio it judged, so EndOfTurn never leaves the last word out. Calibrating on real
conversations is Phase 7.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from openflux.stt.base import Piece, join_pieces

# Words a finished sentence rarely ends with (English). Lowers Smart Turn's "complete" (it hears only
# the audio, and on a mid-sentence pause it often says "complete": P >= 0.7 at 41% of the hesitations
# in bench/turnset). Kept short on purpose: "log in", "yes I do", "where are you from" end sentences;
# for those the STT's punctuation decides (see TurnManager._ends_with_filler).
FILLERS = frozenset("""and but or so because um uh er erm hmm the a an to of with for like i my your our
their his her if that then which who when where while um-hmm""".split())


@dataclass
class TurnParams:
    eot_threshold: float = 0.7
    eager_eot_threshold: Optional[float] = None
    eot_timeout_ms: int = 5000


@dataclass(frozen=True)
class ConfidenceConfig:
    model_eou_confidence: float = 0.6
    agree_confidence: float = 0.8
    turn_signals: bool = True  # Smart Turn verdicts will arrive (else VAD confirms a model EOU)
    stop_s: float = 0.2  # VAD silence that counts as a pause (Smart Turn runs after it)
    fallback_s: float = 3.0
    filler_penalty: float = 0.5
    silence_confidence_max: float = 0.45  # stays below the minimum eot_threshold (0.5)
    silence_ramp_s: float = 3.0
    update_interval_s: float = 0.24  # Flux: an Update about every 0.25 s of audio
    word_tail_s: float = 0.08  # a word ends this long after its last piece (one model frame)
    # The STT emits words up to ~0.8 s after they are spoken (mic tests). With `finalize` (the engine
    # can flush the STT), the TurnManager asks for the pending text before EagerEndOfTurn / EndOfTurn
    # and decides on the complete transcript. Without it: wait until no new text for `settle_s`.
    finalize: bool = False
    finalize_wait_s: float = 0.48  # give up waiting for a flush after this much audio
    # Start a turn once the VAD has heard this much continuous speech, before the STT has any words
    # (it emits a word ~0.8 s after it is said, too late to interrupt a talking bot). 0: start on
    # the first word. A turn started this way that gets no words ends with an empty EndOfTurn
    # (trigger "no_words") once a pause comes and a flush turns up nothing.
    start_speech_s: float = 0.0
    # The STT punctuates (Nemotron does): a flushed transcript without . ? ! counts as unfinished.
    punctuation: bool = False
    empty_wait_s: float = 0.8  # without a flush: silence before an empty turn is given up
    settle_s: float = 0.16
    # Speech the VAD hears this long after a model end-of-utterance means the speaker went on
    # (the EOU can fire while the VAD still hears the end of the word).
    eou_resume_s: float = 0.25


@dataclass
class TickIn:
    start: float  # seconds of audio at the start of this step
    end: float  # ... and at its end
    pieces: list[Piece]
    eou: bool = False  # the STT model's own end-of-utterance signal fired in this step
    vad_silence_s: float = 0.0  # VAD silence at the end of this step
    vad_speech_s: float = 0.0  # VAD continuous speech at the end of this step
    final: bool = False  # the STT flushed: all text for the audio so far is in (finalize)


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
    trigger: Optional[str] = None  # EndOfTurn only: model | timeout | manual | end_of_stream | no_words


class State(str, Enum):
    IDLE = "idle"
    IN_TURN = "in_turn"
    EAGER = "eager"


@dataclass
class _Turn:
    pieces: list[Piece] = field(default_factory=list)


class TurnManager:
    def __init__(self, params: Optional[TurnParams] = None, conf: ConfidenceConfig = ConfidenceConfig()):
        self.params = params or TurnParams()
        self.cfg = conf
        self.state = State.IDLE
        self.turn_index = 0
        self.finalize_requested = False  # caller: ask the engine to flush the STT (take_finalize_request)
        self.finalize_until: Optional[float] = None  # ... for the audio up to here (None: all of it)
        self.now = 0.0  # audio time processed by the STT so far
        self.silence = 0.0  # VAD silence at `now`
        self._reset_turn()

    def _reset_turn(self) -> None:
        self.turn = _Turn()
        self.t_last_word: Optional[float] = None  # step end when the last word arrived (None: no words yet)
        self.t_start = 0.0  # step end when the turn started
        self.speech_start: Optional[float] = None  # VAD speech start, for a turn the VAD started
        self.t_last_text: Optional[float] = None  # step end when the STT last emitted any text
        self.t_eou: Optional[float] = None  # model end-of-utterance after the last speech
        self.eou_ref = 0.0  # VAD speech after this audio time makes t_eou stale
        self.turn_p: Optional[float] = None  # Smart Turn verdict for the current pause
        self.turn_p_pause = 0.0  # ... the pause it judged (VAD silence started here)
        self.turn_p_at = 0.0  # ... counts once the STT has reached this audio time
        self.t_last_msg = 0.0
        self._stale_decision = False  # the evidence behind an EagerEndOfTurn went away
        self._finalized = False  # the STT flushed since the last new speech: the transcript is complete
        self._finalize_at: Optional[float] = None  # a flush was requested at this audio time

    # ---- inputs -----------------------------------------------------------------------------
    def on_tick(self, t: TickIn) -> list[TurnEventOut]:
        self.now = t.end
        self.silence = t.vad_silence_s
        new = self._add_pieces(self._time_pieces(t))
        words = [p for p in new if not p.punct]
        if t.final:
            self._finalized, self._finalize_at = True, None
        elif words:
            self._finalized = False  # new speech after a flush
        if new and not t.final:
            self.t_last_text = t.end

        if self.state == State.IDLE:
            if not self.turn.pieces:
                if 0 < self.cfg.start_speech_s <= t.vad_speech_s + 1e-9:
                    # the VAD hears a speaker: start now, the words follow
                    self.state = State.IN_TURN
                    self.t_start = t.end
                    self.speech_start = t.end - t.vad_speech_s
                    return [self._event("StartOfTurn")]
                return []  # silence, or an end-of-utterance with no words: nothing to end
            self.state = State.IN_TURN
            self.t_start = self.t_last_word = t.end
            if t.eou:
                self._set_eou()
            return [self._event("StartOfTurn")]

        # Resumption is decided by the VAD (real time), not by when the STT emits text: the STT
        # often emits the end of the last word after the pause began, and that is not new speech.
        self._drop_stale_signals()
        resumed = False
        if words:
            self.t_last_word = t.end
            resumed = self.state == State.EAGER and self._stale_decision
        if t.eou and self.t_eou is None and self.t_last_word is not None:
            self._set_eou()

        if resumed:
            self.state = State.IN_TURN
            self._stale_decision = False
            return [self._event("TurnResumed")]
        return self._decide(allow_update=True)

    def on_turn_signal(self, p_complete: float, pause_start: float, audio_end: float) -> list[TurnEventOut]:
        """Smart Turn's verdict on the pause that started at `pause_start` (audio up to `audio_end`)."""
        if self.state == State.IDLE:
            return []
        if self._speech_after(pause_start):
            return []  # the speaker already went on
        self.turn_p = p_complete
        self.turn_p_pause = pause_start
        self.turn_p_at = audio_end
        return self._decide(allow_update=False)

    def take_finalize_request(self) -> bool:
        """True once after the TurnManager decided it needs the STT's pending text."""
        r, self.finalize_requested = self.finalize_requested, False
        return r

    def _speech_after(self, t: float) -> bool:
        """Did the VAD hear speech after audio time t (as of `now`)?"""
        if self.now <= t + 1e-3:
            return False
        return self.silence <= 0 or self.now - self.silence > t + 1e-3

    def _set_eou(self) -> None:
        self.t_eou = self.now
        # New speech counts from the VAD pause the EOU fired in; if the VAD still heard the word
        # (EOU before the pause), from a little after the EOU.
        self.eou_ref = self.now - self.silence if self.silence > 0 else self.now + self.cfg.eou_resume_s

    def _drop_stale_signals(self) -> None:
        """Forget the verdict / model EOU once the VAD hears new speech after them."""
        if self.turn_p is not None and self._speech_after(self.turn_p_pause):
            self.turn_p = None
            self._stale_decision = True
        if self.t_eou is not None and self._speech_after(self.eou_ref):
            self.t_eou = None
            self._stale_decision = True
        if self.state == State.EAGER and self.turn_p is None and self.t_eou is None and self.silence <= 0:
            self._stale_decision = True  # eager on silence alone, and the speaker is talking again
        if self.silence <= 0:
            self._finalize_at = None  # speaking again: a new pause will ask again

    def force_end(self) -> list[TurnEventOut]:
        """Client ForceEndTurn: end the current turn with what has been transcribed so far."""
        return [self._end("manual")] if self.state != State.IDLE else []

    def finish(self) -> list[TurnEventOut]:
        """End of stream: close an open turn."""
        return [self._end("end_of_stream")] if self.state != State.IDLE else []

    def configure(self, params: TurnParams) -> None:
        self.params = params

    # ---- confidence -------------------------------------------------------------------------
    def confidence(self, text: bool = True) -> float:
        """End-of-turn confidence now. text=False: without the check of the transcript (used to
        decide whether to flush the STT, which brings out the text that check needs)."""
        c = self.cfg
        if self.state == State.IDLE or self.t_last_word is None:
            return 0.0
        s = self.silence
        base: Optional[float] = None
        if self.turn_p is not None and self.now >= self.turn_p_at - 1e-9:
            base = self.turn_p * (c.filler_penalty if text and self._ends_with_filler() else 1.0)
        if self.t_eou is not None:
            if base is None:  # model EOU, no verdict (yet): eager range unless the VAD is the 2nd opinion
                base = c.agree_confidence if (not c.turn_signals and s >= c.stop_s) else c.model_eou_confidence
            elif base >= 0.5:  # model and Smart Turn agree
                base = max(base, c.agree_confidence)
            else:  # they disagree: Smart Turn hears a hesitation
                base = (base + c.model_eou_confidence) / 2
        if base is None:
            return min(c.silence_confidence_max, c.silence_confidence_max * s / c.silence_ramp_s)
        return min(1.0, base + (1.0 - base) * min(1.0, s / c.fallback_s))

    def _ends_with_filler(self) -> bool:
        """The transcript so far does not read as a finished sentence: it ends in a filler or
        conjunction, or (an STT that punctuates, with its text flushed) without . ? !"""
        words = [w for w in join_pieces(self.turn.pieces) if not all(p.punct for p in w)]
        if not words:
            return False
        last = "".join(p.text for p in words[-1]).strip(".,?!:;").lower()
        if last in FILLERS:
            return True
        if self.cfg.punctuation and self._finalized:
            tail = "".join(p.text for p in self.turn.pieces).rstrip()
            return not tail.endswith((".", "?", "!"))
        return False

    # ---- helpers ----------------------------------------------------------------------------
    def _decide(self, allow_update: bool) -> list[TurnEventOut]:
        if self.t_last_word is None:
            return self._decide_without_words()
        conf = self.confidence()
        p = self.params
        # The last word may not be out of the STT yet. Ask for a flush (finalize), or wait until the
        # text has stopped for a step.
        lowest = min(p.eot_threshold, p.eager_eot_threshold if p.eager_eot_threshold is not None else 1.0)
        if (self.cfg.finalize and not self._finalized and self.state == State.IN_TURN
                and self.confidence(text=False) >= lowest):
            if self._finalize_at is None:
                self._finalize_at = self.now
                self.finalize_requested = True
                # This turn's audio ends in the pause, at `now`: the VAD heard silence up to here
                # (and a Smart Turn verdict only counts once the STT got past the audio it judged).
                # Audio that arrives before the flush runs may already be the next sentence.
                self.finalize_until = round(self.now, 3) if self.silence > 0 else None
            if self.now - self._finalize_at < self.cfg.finalize_wait_s - 1e-9:
                return []  # the flush comes as the next tick
        settled = (self._finalized or self.t_last_text is None
                   or self.now - self.t_last_text >= self.cfg.settle_s - 1e-9)
        if settled and p.eot_threshold < 1.0 and conf >= p.eot_threshold:
            # With eager on, every EndOfTurn is announced, even when confidence jumps past both.
            eager = [self._event("EagerEndOfTurn")] if p.eager_eot_threshold is not None and self.state == State.IN_TURN else []
            return eager + [self._end("model")]
        if self.t_last_word is not None and (self.now - self.t_last_word) * 1000 >= p.eot_timeout_ms:
            return [self._end("timeout")]
        if settled and p.eager_eot_threshold is not None and self.state == State.IN_TURN and conf >= p.eager_eot_threshold:
            self.state = State.EAGER
            return [self._event("EagerEndOfTurn")]
        if allow_update and self.now - self.t_last_msg >= self.cfg.update_interval_s - 1e-9:
            return [self._event("Update")]
        return []

    def _decide_without_words(self) -> list[TurnEventOut]:
        """A turn the VAD started that has no words yet: wait for them while the speaker goes on;
        in a pause, flush the STT for any word still inside it, and end the turn empty if none."""
        c = self.cfg
        if (self.now - self.t_start) * 1000 >= self.params.eot_timeout_ms:
            return [self._end("no_words")]  # noise the VAD takes for speech, with no words in it
        if self.silence < c.stop_s - 1e-9:
            return []
        if c.finalize:
            if not self._finalized:
                if self._finalize_at is None:
                    self._finalize_at = self.now
                    self.finalize_requested = True
                    self.finalize_until = round(self.now, 3)
                if self.now - self._finalize_at < c.finalize_wait_s - 1e-9:
                    return []
        elif self.silence < c.empty_wait_s - 1e-9:
            return []
        return [self._end("no_words")]

    def _time_pieces(self, t: TickIn) -> list[Piece]:
        """A piece's time is when the STT emitted it: on mic speech up to ~0.8 s after it was said,
        and at the flush for finalized words. Text that comes out while the VAD hears a pause was
        spoken before that pause: stamp it no later than the pause start, so words[].end (and
        every latency measured from it) is where the speech stopped, not where the text came."""
        if t.vad_silence_s <= 0 or not t.pieces:
            return t.pieces
        latest = t.end - t.vad_silence_s - self.cfg.word_tail_s  # word end = time + word_tail_s
        floor = self.turn.pieces[-1].time if self.turn.pieces else float("-inf")
        cap = max(latest, floor)
        return [p if p.time <= cap else dataclasses.replace(p, time=round(cap, 3)) for p in t.pieces]

    def _add_pieces(self, pieces: list[Piece]) -> list[Piece]:
        added = []
        for p in pieces:
            # Some models (Nemotron) emit a sentence's final punctuation together with the NEXT
            # word, so a new turn would start with the previous turn's "." / "?" -> drop it.
            if not self.turn.pieces and p.punct:
                continue
            self.turn.pieces.append(p)
            added.append(p)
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
        transcript = " ".join(w.word for w in words)
        return TurnEventOut(
            event=name,
            turn_index=self.turn_index,
            audio_window_start=round(words[0].start if words else
                                     self.speech_start if self.speech_start is not None else self.now, 3),
            audio_window_end=round(self.now, 3),
            transcript=transcript,
            words=words,
            end_of_turn_confidence=round(self.confidence(), 3),
            trigger=trigger,
        )

    def _words(self) -> list[Word]:
        words = []
        for g in join_pieces(self.turn.pieces):
            text = "".join(p.text for p in g).strip()
            if not text:
                continue
            probs = [p.prob for p in g]
            words.append(Word(word=text, confidence=round(sum(probs) / len(probs), 3),
                              start=round(g[0].time, 3), end=round(g[-1].time + self.cfg.word_tail_s, 3)))
        if words:
            words[0].word = words[0].word[0].upper() + words[0].word[1:]
        return words
