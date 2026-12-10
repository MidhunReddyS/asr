"""TurnManager state machine and signal combining (Phase 5): every transition, no models."""

from openflux.stt.base import Piece
from openflux.turn import ConfidenceConfig, TickIn, TurnManager, TurnParams

PUNCT = {",", ".", "?"}
CONF = ConfidenceConfig(model_eou_confidence=0.6, agree_confidence=0.8, stop_s=0.2, fallback_s=3.0,
                        filler_penalty=0.5, silence_confidence_max=0.45, silence_ramp_s=3.0, update_interval_s=0.24)


def piece(tok: str, t: float) -> Piece:
    return Piece(text=tok.replace("▁", ""), word_start=tok.startswith("▁"), punct=tok in PUNCT, time=t, prob=0.9)


class Feed:
    """Drives a TurnManager with 160 ms steps, tracking VAD silence like the engine does."""

    def __init__(self, **params):
        self.tm = TurnManager(TurnParams(**params), CONF)
        self.t = 0.0
        self.silence = 0.0
        self.events = []

    def tick(self, *pieces, eou=False, n=1, piece_time=None):
        out = []
        for k in range(n):
            ps = [piece(p, self.t if piece_time is None else piece_time) for p in pieces] if k == 0 else []
            # a step with words is speech; an empty step is silence
            self.silence = 0.0 if any(not p.punct for p in ps) else self.silence + 0.16
            ev = self.tm.on_tick(TickIn(self.t, self.t + 0.16, ps, eou=eou and k == 0, vad_silence_s=self.silence))
            self.t += 0.16
            out += ev
        self.events += out
        return [(e.event, e.transcript, e.trigger) for e in out]

    def smart_turn(self, p):
        """Smart Turn's verdict on the current pause (judged up to now)."""
        ev = self.tm.on_turn_signal(p, self.t - self.silence, self.t)
        self.events += ev
        return [(e.event, e.transcript, e.trigger) for e in ev]

    def names(self):
        return [e.event for e in self.events]


def test_silence_and_lone_signals_do_not_start_a_turn():
    f = Feed()
    assert f.tick(n=5) == []
    assert f.tick(eou=True) == []
    assert f.smart_turn(0.99) == []
    assert f.tm.turn_index == 0


def test_start_update_and_end_on_smart_turn():
    f = Feed(eot_threshold=0.7)
    assert f.tick("▁hi") == [("StartOfTurn", "Hi", None)]
    assert f.tick("▁there") == []  # only 0.16 s since last message
    assert f.tick() == [("Update", "Hi there", None)]  # 0.32 s >= 0.24 s cadence
    f.tick()  # 0.32 s of silence: the engine runs Smart Turn now
    assert f.smart_turn(0.9) == [("EndOfTurn", "Hi there", "model")]
    assert f.tm.turn_index == 1


def test_incomplete_verdict_waits_then_falls_back():
    f = Feed(eot_threshold=0.7, eot_timeout_ms=60000)
    f.tick("▁i", "▁was", "▁thinking")
    f.tick(n=2)
    assert f.smart_turn(0.1) == []  # "incomplete": keep listening
    # confidence 0.1 + 0.9 * silence / 3 s reaches 0.7 after 2 s of silence
    f.tick(n=8)
    assert "EndOfTurn" not in f.names()
    f.tick(n=6)
    assert f.events[-1].event == "EndOfTurn" and f.events[-1].trigger == "model"


def test_filler_ending_lowers_smart_turn():
    f = Feed(eot_threshold=0.7)
    f.tick("▁fly", "▁to", "▁boston", "▁and")
    f.tick(n=2)
    assert f.smart_turn(0.9) == []  # 0.9 * 0.5 < 0.7: "…and" is rarely the end
    g = Feed(eot_threshold=0.7)
    g.tick("▁fly", "▁to", "▁boston")
    g.tick(n=2)
    assert g.smart_turn(0.9)[0][0] == "EndOfTurn"


def test_model_eou_alone_is_eager_range_and_smart_turn_agreement_ends():
    f = Feed(eot_threshold=0.7, eager_eot_threshold=0.6)
    f.tick("▁how", "▁are", "▁you")
    assert f.tick(eou=True) == [("EagerEndOfTurn", "How are you", None)]  # 0.16 s silence: 0.6
    assert f.tick() == []  # VAD silence alone does not make a model EOU final while Smart Turn is on
    assert f.smart_turn(0.55) == [("EndOfTurn", "How are you", "model")]  # agree: >= 0.8


def test_model_eou_at_a_hesitation_is_overruled_by_smart_turn():
    f = Feed(eot_threshold=0.7, eager_eot_threshold=0.6, eot_timeout_ms=60000)
    f.tick("▁i", "▁was", "▁thinking")
    f.tick(eou=True)
    f.tick()
    assert f.smart_turn(0.03) == []  # (0.6 + 0.03) / 2 = 0.315 + silence ramp
    assert f.tm.confidence() < 0.5
    assert f.tick("▁maybe") == [("TurnResumed", "I was thinking maybe", None)]


def test_model_eou_with_vad_ends_when_smart_turn_is_off():
    import dataclasses

    f = Feed(eot_threshold=0.7)
    f.tm.cfg = dataclasses.replace(CONF, turn_signals=False)
    f.tick("▁how", "▁are", "▁you")
    assert f.tick(eou=True) == []  # 0.6
    assert f.tick() == [("EndOfTurn", "How are you", "model")]  # VAD agrees (>= 0.2 s): 0.8


def test_eager_is_sent_before_an_end_that_jumps_past_it():
    f = Feed(eot_threshold=0.7, eager_eot_threshold=0.5)
    f.tick("▁hi")
    f.tick(n=2)
    assert [e for e, _, _ in f.smart_turn(0.95)] == ["EagerEndOfTurn", "EndOfTurn"]


def test_eager_then_resumed_on_new_speech():
    f = Feed(eot_threshold=0.9, eager_eot_threshold=0.6)
    f.tick("▁fri")
    f.tick()
    f.tick()
    assert f.smart_turn(0.65)[0][0] == "EagerEndOfTurn"
    assert f.tick("day") == [("TurnResumed", "Friday", None)]
    assert f.tm.state.value == "in_turn" and f.tm.turn_p is None


def test_late_word_from_before_the_pause_is_not_a_resumption():
    f = Feed(eot_threshold=0.9, eager_eot_threshold=0.6)
    f.tick("▁hi")
    f.tick(n=2)
    pause = f.t - f.silence
    assert f.smart_turn(0.7)[0][0] == "EagerEndOfTurn"
    # the STT emits the last word late (its audio time is before the pause): same turn, no resume
    ev = f.tm.on_tick(TickIn(f.t, f.t + 0.16, [piece("▁there", pause - 0.1)], vad_silence_s=f.silence + 0.16))
    assert [e.event for e in ev] != ["TurnResumed"] and f.tm.turn_p == 0.7


def test_verdict_waits_until_the_transcript_caught_up():
    f = Feed(eot_threshold=0.7)
    f.tick("▁hi")
    f.tick(n=2)
    # judged audio ends 0.1 s after what the STT has processed: no EndOfTurn yet
    assert f.tm.on_turn_signal(0.95, f.t - f.silence, f.t + 0.1) == []
    f.tick()
    assert f.events[-1].event == "EndOfTurn"


def test_stale_verdict_after_new_words_is_ignored():
    f = Feed(eot_threshold=0.7)
    f.tick("▁hi")
    f.tick(n=3)
    pause = f.t - f.silence
    f.tick("▁there")
    assert f.tm.on_turn_signal(0.99, pause, pause + 0.2) == []


def test_silence_alone_can_trigger_eager_but_not_end():
    f = Feed(eot_threshold=0.5, eager_eot_threshold=0.3, eot_timeout_ms=60000)
    f.tick("▁um")
    f.tick(n=30)  # 4.8 s of silence, no verdict
    assert "EagerEndOfTurn" in f.names()
    assert "EndOfTurn" not in f.names()
    assert f.tm.confidence() <= 0.45


def test_timeout():
    f = Feed(eot_timeout_ms=1000)
    f.tick("▁um")
    f.tick(n=7)  # 1.12 s
    assert f.events[-1].event == "EndOfTurn" and f.events[-1].trigger == "timeout"


def test_eot_threshold_one_disables_model_end():
    f = Feed(eot_threshold=1.0, eot_timeout_ms=60000)
    f.tick("▁hi")
    f.tick(eou=True)
    f.smart_turn(0.99)
    f.tick(n=20)
    assert "EndOfTurn" not in f.names()


def test_force_end_and_finish():
    f = Feed()
    assert f.tm.force_end() == []  # nothing to end
    f.tick("▁hi")
    (ev,) = f.tm.force_end()
    assert (ev.event, ev.trigger, ev.transcript) == ("EndOfTurn", "manual", "Hi")
    f.tick("▁there")
    (ev,) = f.tm.finish()
    assert (ev.event, ev.trigger, ev.turn_index) == ("EndOfTurn", "end_of_stream", 1)


def test_leading_punctuation_from_previous_turn_is_dropped():
    f = Feed()
    f.tick("▁hi")
    f.tm.force_end()
    assert f.tick(".") == []  # lone punctuation does not start a turn
    assert f.tick(",", "▁how") == [("StartOfTurn", "How", None)]


def test_words_have_confidence_times_and_attached_punctuation():
    f = Feed()
    f.tick("▁hi", ",")
    f.tick("▁fri", "day")
    (ev,) = f.tm.force_end()
    assert [w.word for w in ev.words] == ["Hi,", "friday"]
    assert ev.transcript == "Hi, friday"
    assert ev.words[1].start == 0.16 and ev.words[1].confidence == 0.9 and ev.words[1].end == 0.24
    assert ev.audio_window_start == 0.0 and ev.audio_window_end == 0.32


def test_turn_index_increments():
    f = Feed(eot_threshold=0.7)
    for _ in range(3):
        f.tick("▁hi")
        f.tick(n=2)
        f.smart_turn(0.9)
    ends = [e for e in f.events if e.event == "EndOfTurn"]
    assert [e.turn_index for e in ends] == [0, 1, 2]


def test_late_word_pieces_are_not_cut_and_do_not_resume():
    """Mic recording (Phase 5): the VAD hears silence after "Hyd" while the STT still emits
    "er", "ab", "ad" over the next steps. The turn must end with the whole word, once text stops."""
    f = Feed(eot_threshold=0.9, eager_eot_threshold=0.6)
    f.tick("▁from")
    f.tick("▁hyd")
    late = []
    for piece_text in ("er", "ab", "ad"):  # VAD silence keeps growing (the speaker stopped)
        f.silence += 0.16
        late += f.tm.on_tick(TickIn(f.t, f.t + 0.16, [piece(piece_text, f.t)], vad_silence_s=f.silence))
        f.t += 0.16
        if piece_text == "er":
            late += f.tm.on_turn_signal(0.95, 0.32, f.t)  # Smart Turn: complete
    assert [e.event for e in late if e.event != "Update"] == []  # text still arriving: no end yet
    assert f.tick() == [("EagerEndOfTurn", "From hyderabad", None), ("EndOfTurn", "From hyderabad", "model")]  # one quiet step


def test_eager_on_a_late_piece_is_not_resumed_without_new_speech():
    f = Feed(eot_threshold=0.95, eager_eot_threshold=0.6)
    f.tick("▁fri")
    f.tick(n=2)
    assert f.smart_turn(0.7)[0][0] == "EagerEndOfTurn"
    f.silence += 0.16  # VAD: still silent, the STT emits the rest of the word late
    ev = f.tm.on_tick(TickIn(f.t, f.t + 0.16, [piece("day", f.t)], vad_silence_s=f.silence))
    assert "TurnResumed" not in [e.event for e in ev] and f.tm.turn_p == 0.7


def test_finalize_flushes_the_last_word_before_ending():
    """With an engine that can flush the STT: ask for the pending text, end on the complete words."""
    import dataclasses

    f = Feed(eot_threshold=0.7, eager_eot_threshold=0.6)
    f.tm.cfg = dataclasses.replace(CONF, finalize=True)
    f.tick("▁to")
    f.tick("▁chen")
    f.tick(n=2)
    assert f.smart_turn(0.99) == []  # not yet: the STT may still owe us words
    assert f.tm.take_finalize_request() and not f.tm.take_finalize_request()  # asked once
    ev = f.tm.on_tick(TickIn(f.t, f.t, [piece("nai", f.t), piece("?", f.t)], vad_silence_s=f.silence, final=True))
    assert [(e.event, e.transcript) for e in ev] == [("EagerEndOfTurn", "To chennai?"), ("EndOfTurn", "To chennai?")]


def test_finalize_that_never_comes_falls_back_to_settle():
    import dataclasses

    f = Feed(eot_threshold=0.7)
    f.tm.cfg = dataclasses.replace(CONF, finalize=True)
    f.tick("▁hi")
    f.tick(n=2)
    assert f.smart_turn(0.95) == []
    f.tick(n=2)
    assert "EndOfTurn" not in f.names()
    f.tick()  # 0.48 s without the flush: decide on what we have
    assert f.events[-1].event == "EndOfTurn" and f.events[-1].transcript == "Hi"


def test_words_emitted_during_a_pause_are_stamped_at_the_pause_start():
    """The STT emits words late (and finalize at the flush): words[].end must be where the speech
    stopped, not when the text came out, or every latency measured from it reads ~0."""
    tm = TurnManager(TurnParams(eot_threshold=0.7), CONF)
    tm.on_tick(TickIn(0.0, 0.16, [piece("▁to", 0.08)], vad_silence_s=0.0))
    # speech stopped at 0.40; "chennai" only comes out at 0.88, during the pause
    tm.on_tick(TickIn(0.72, 0.88, [piece("▁chen", 0.80), piece("nai", 0.80)], vad_silence_s=0.48))
    ev = tm.finish()
    words = ev[-1].words
    assert words[-1].word == "chennai" and abs(words[-1].end - 0.40) < 1e-6
    assert words[0].end <= words[-1].end  # times stay in order


def test_finalize_is_cut_at_the_judged_part_of_the_pause():
    import dataclasses

    f = Feed(eot_threshold=0.7)
    f.tm.cfg = dataclasses.replace(CONF, finalize=True)
    f.tick("▁hello")
    f.tick(n=3)  # 0.48 s of pause
    f.smart_turn(0.97)
    assert f.tm.take_finalize_request()
    assert abs(f.tm.finalize_until - f.t) < 1e-6  # all the silence heard so far, nothing later


# ---- VAD-started turns (barge-in before the first word) -------------------------------------
VCONF = ConfidenceConfig(**{**vars(CONF), "start_speech_s": 0.2, "finalize": True})


class VadFeed:
    """160 ms steps with explicit VAD state: speech (s of continuous speech) or silence."""

    def __init__(self, conf=VCONF, **params):
        self.tm = TurnManager(TurnParams(**params), conf)
        self.t, self.speech, self.silence = 0.0, 0.0, 0.0

    def tick(self, *toks, speaking: bool, final: bool = False):
        if speaking:
            self.speech, self.silence = self.speech + 0.16, 0.0
        else:
            self.speech, self.silence = 0.0, self.silence + 0.16
        ps = [piece(x, self.t) for x in toks]
        end = self.t if final else self.t + 0.16
        ev = self.tm.on_tick(TickIn(self.t, end, ps, vad_silence_s=self.silence, vad_speech_s=self.speech, final=final))
        self.t = end
        return [(e.event, e.transcript, e.trigger) for e in ev]


def test_vad_starts_the_turn_before_the_first_word():
    f = VadFeed()
    assert f.tick(speaking=True) == []  # 0.16 s of speech: not yet
    assert f.tick(speaking=True) == [("StartOfTurn", "", None)]  # 0.32 s: start, no words yet
    assert f.tm.turn_index == 0 and f.tm.state.value == "in_turn"
    assert f.tick(speaking=True) == []  # no Update without words
    assert f.tick("▁hello", speaking=True) == [("Update", "Hello", None)]
    assert f.tick(speaking=False) == []
    f.tick(speaking=False)
    # the normal path from here on: Smart Turn ends it
    ev = f.tm.on_turn_signal(0.95, f.t - f.silence, f.t)
    assert [(e.event, e.transcript) for e in ev] in ([], [("EndOfTurn", "Hello")])


def test_vad_turn_without_words_ends_empty_after_a_flush():
    f = VadFeed()
    f.tick(speaking=True)
    assert f.tick(speaking=True)[0][0] == "StartOfTurn"
    assert f.tick(speaking=False) == []  # 0.16 s pause: below stop_s
    assert f.tick(speaking=False) == []  # 0.32 s: pause -> ask for a flush, wait for it
    assert f.tm.take_finalize_request() and f.tm.finalize_until is not None
    assert f.tick(speaking=False, final=True) == [("EndOfTurn", "", "no_words")]  # flush: nothing
    assert f.tm.turn_index == 1 and f.tm.state.value == "idle"


def test_vad_turn_flush_that_finds_a_word_keeps_the_turn():
    f = VadFeed()
    f.tick(speaking=True)
    f.tick(speaking=True)
    f.tick(speaking=False)
    f.tick(speaking=False)
    assert f.tm.take_finalize_request()
    ev = f.tick("▁yes", speaking=False, final=True)  # the flush brings the word out
    assert all(e[0] != "EndOfTurn" for e in ev)  # a normal turn now: waits for Smart Turn / silence
    assert f.tm.state.value == "in_turn" and f.tm.t_last_word is not None
    ev = f.tm.on_turn_signal(0.95, f.t - f.silence, f.t)
    assert [(e.event, e.transcript, e.trigger) for e in ev][-1] == ("EndOfTurn", "Yes", "model")


def test_vad_turn_of_endless_noise_times_out():
    f = VadFeed(eot_timeout_ms=1000)
    names = [e for _ in range(12) for e in f.tick(speaking=True)]
    assert names[0][0] == "StartOfTurn" and ("EndOfTurn", "", "no_words") in names


def test_start_on_first_word_when_disabled():
    f = VadFeed(conf=ConfidenceConfig(**{**vars(CONF), "start_speech_s": 0.0}))
    assert f.tick(speaking=True) == [] and f.tick(speaking=True) == []
    assert f.tick("▁hi", speaking=True) == [("StartOfTurn", "Hi", None)]


# ---- punctuation as a "finished sentence" signal ---------------------------------------------
def _flushed_turn(*toks, punctuation=True):
    conf = ConfidenceConfig(**{**vars(CONF), "finalize": True, "punctuation": punctuation})
    f = VadFeed(conf=conf)
    f.tick(toks[0], speaking=True)
    f.tick(speaking=False)
    f.tick(speaking=False)  # pause: Smart Turn says "complete"
    ev = f.tm.on_turn_signal(0.95, f.t - f.silence, f.t)
    assert ev == [] and f.tm.take_finalize_request()  # the flush is asked for on Smart Turn alone
    return f, f.tick(*toks[1:], speaking=False, final=True)


def test_flushed_text_without_final_punctuation_waits():
    f, ev = _flushed_turn("▁my", "▁name", "▁is")
    assert all(e[0] != "EndOfTurn" for e in ev)  # "My name is" reads unfinished: P halved
    assert f.tm.confidence() < 0.7


def test_flushed_text_with_final_punctuation_ends():
    f, ev = _flushed_turn("▁sure", "▁go", "▁ahead", ".")
    assert ev[-1][:2] == ("EndOfTurn", "Sure go ahead.")


def test_no_punctuation_rule_for_stt_without_punctuation():
    f, ev = _flushed_turn("▁sure", "▁go", "▁ahead", punctuation=False)
    assert ev[-1][:2] == ("EndOfTurn", "Sure go ahead")
