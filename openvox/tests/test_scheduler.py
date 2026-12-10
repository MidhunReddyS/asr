import threading
import time

from openvox.scheduler import ChunkEvent, Scheduler, SegmentDone, SegmentError
from openvox.tts.base import SynthRequest
from openvox.tts.tone import ToneTTS

TTS = ToneTTS(rtf=0.05)
VOICE = TTS.voices()[0]


def _collect():
    events, done = [], threading.Event()

    def emit(ev):
        events.append((time.monotonic(), ev))
        if isinstance(ev, (SegmentDone, SegmentError)):
            done.set()
    return events, done, emit


def test_chunks_in_order_and_done():
    sch = Scheduler(TTS, workers=2)
    sch.start()
    try:
        events, done, emit = _collect()
        sid = sch.open(emit)
        text = "one two three four five six seven eight nine ten "
        seg = sch.submit(sid, SynthRequest(text, VOICE))
        assert done.wait(5)
        chunks = [e for _, e in events if isinstance(e, ChunkEvent)]
        assert len(chunks) == 3 and chunks[0].first and not chunks[1].first
        assert "".join(c for ch in chunks for c in ch.chunk.alignment.chars) == text
        assert isinstance(events[-1][1], SegmentDone) and events[-1][1].seg == seg
    finally:
        sch.stop()


def test_failure_is_contained():
    sch = Scheduler(TTS, workers=1)
    sch.start()
    try:
        events, done, emit = _collect()
        sid = sch.open(emit)
        sch.submit(sid, SynthRequest("__fail__ ", VOICE))
        assert done.wait(5)
        assert isinstance(events[-1][1], SegmentError)
        done.clear()
        sch.submit(sid, SynthRequest("still works ", VOICE))
        assert done.wait(5) and isinstance(events[-1][1], SegmentDone)
    finally:
        sch.stop()


def test_new_stream_first_audio_jumps_the_queue():
    """One worker, a stream with lots of audio already sent: a new stream's first chunk goes next."""
    sch = Scheduler(ToneTTS(rtf=0.2), workers=1)
    sch.start()
    try:
        long_ev, long_done, long_emit = _collect()
        a = sch.open(long_emit)
        sch.submit(a, SynthRequest("word " * 60, VOICE))
        while len(long_ev) < 2:  # A is playing, with audio buffered ahead
            time.sleep(0.01)
        new_ev, new_done, new_emit = _collect()
        t0 = time.monotonic()
        b = sch.open(new_emit)
        sch.submit(b, SynthRequest("hi there ", VOICE))
        assert new_done.wait(5)
        assert new_ev[0][0] - t0 < 0.5  # one step of A at most, not the rest of A
        assert not long_done.is_set()
    finally:
        sch.stop()


def test_close_discards_and_capacity():
    sch = Scheduler(ToneTTS(rtf=0.1), workers=1, max_streams=1)
    sch.start()
    try:
        events, done, emit = _collect()
        sid = sch.open(emit)
        try:
            sch.open(emit)
            raise AssertionError("expected SchedulerFull")
        except Exception as e:  # noqa: BLE001
            assert type(e).__name__ == "SchedulerFull"
        sch.submit(sid, SynthRequest("word " * 40, VOICE))
        time.sleep(0.2)
        sch.close(sid)
        n = len(events)
        time.sleep(0.4)
        assert len(events) <= n + 1  # at most the step that was running
        sch.open(emit)  # capacity freed
    finally:
        sch.stop()
