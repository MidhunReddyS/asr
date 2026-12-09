"""TurnManager state machine: every transition, with a tiny fake vocabulary (no models)."""

from openflux.turn import ConfidenceConfig, TickIn, TurnManager, TurnParams

PIECES = ["▁hi", ",", "▁there", ".", "▁how", "▁are", "▁you", "?", "▁fri", "day", "▁um"]
ID = {p: i for i, p in enumerate(PIECES)}


class Vocab:
    def detokenize(self, ids):
        return "".join(PIECES[i] for i in ids).replace("▁", " ").strip()

    def is_word_start(self, i):
        return PIECES[i].startswith("▁")

    def is_punct(self, i):
        return PIECES[i] in {",", ".", "?"}


CONF = ConfidenceConfig(eou_confidence=0.6, eou_ramp_s=1.0, silence_confidence_max=0.45,
                        silence_ramp_s=3.0, update_interval_s=0.24)


class Feed:
    """Drives a TurnManager with 160 ms ticks; collects (event, transcript, trigger)."""

    def __init__(self, **params):
        self.tm = TurnManager(Vocab(), TurnParams(**params), CONF)
        self.t = 0.0
        self.events = []

    def tick(self, *pieces, eou=False, n=1):
        out = []
        for k in range(n):
            ids = [ID[p] for p in pieces] if k == 0 else []
            ev = self.tm.on_tick(TickIn(self.t, self.t + 0.16, ids, [0.9] * len(ids), [self.t] * len(ids),
                                        eou=eou and k == 0))
            self.t += 0.16
            out += ev
        self.events += out
        return [(e.event, e.transcript, e.trigger) for e in out]

    def names(self):
        return [e.event for e in self.events]


def test_silence_and_lone_eou_do_not_start_a_turn():
    f = Feed()
    assert f.tick(n=5) == []
    assert f.tick(eou=True) == []
    assert f.tm.turn_index == 0


def test_start_update_end_on_eou():
    f = Feed(eot_threshold=0.7)
    assert f.tick("▁hi") == [("StartOfTurn", "Hi", None)]
    assert f.tick("▁there") == []  # only 0.16 s since last message
    assert f.tick() == [("Update", "Hi there", None)]  # 0.32 s >= 0.24 s cadence
    assert f.tick(eou=True) == []  # conf 0.6 < 0.7
    # conf rises 0.1 per 0.25 s of silence: 0.7 after 0.25 s -> 2 more ticks
    assert f.tick(n=2)[-1] == ("EndOfTurn", "Hi there", "model")
    assert f.tm.turn_index == 1


def test_eot_threshold_controls_hold_after_eou():
    f = Feed(eot_threshold=0.9)
    f.tick("▁hi")
    f.tick(eou=True)
    ends = [i for i in range(10) if f.tick() and f.events[-1].event == "EndOfTurn"]
    # 0.9 needs 0.75 s after <EOU> -> the 5th tick after it
    assert ends and ends[0] == 4


def test_new_words_after_eou_cancel_the_end():
    f = Feed(eot_threshold=0.9)
    f.tick("▁hi")
    f.tick(eou=True)            # premature <EOU> (hesitation)
    f.tick()
    f.tick("▁there")            # speech resumes -> confidence back to silence-only
    assert f.tm.confidence() < 0.1
    f.tick(n=3)
    assert "EndOfTurn" not in f.names()


def test_eager_then_end():
    f = Feed(eot_threshold=0.9, eager_eot_threshold=0.6)
    f.tick("▁how", "▁are", "▁you")
    assert f.tick(eou=True) == [("EagerEndOfTurn", "How are you", None)]
    f.tick(n=6)
    end = f.events[-1]
    assert end.event == "EndOfTurn" and end.transcript == "How are you"  # same transcript as eager


def test_eager_then_resumed():
    f = Feed(eot_threshold=0.9, eager_eot_threshold=0.6)
    f.tick("▁fri")
    assert f.tick(eou=True)[0][0] == "EagerEndOfTurn"
    assert f.tick("day") == [("TurnResumed", "Friday", None)]
    assert f.tm.state.value == "in_turn"


def test_silence_alone_can_trigger_eager_but_not_end():
    f = Feed(eot_threshold=0.5, eager_eot_threshold=0.3, eot_timeout_ms=60000)
    f.tick("▁um")
    f.tick(n=30)  # 4.8 s of silence, no <EOU>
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
    assert ev.words[1].start == 0.16 and ev.words[1].confidence == 0.9
    assert ev.audio_window_start == 0.0 and ev.audio_window_end == 0.32


def test_turn_index_increments():
    f = Feed(eot_threshold=0.6)
    for _ in range(3):
        f.tick("▁hi")
        f.tick(eou=True)
        f.tick(n=8)
    ends = [e for e in f.events if e.event == "EndOfTurn"]
    assert [e.turn_index for e in ends] == [0, 1, 2]
