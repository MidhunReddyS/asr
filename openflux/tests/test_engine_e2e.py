"""End-to-end engine tests with the real models. Slow; runs only with OPENFLUX_MODEL_TESTS=1.

    OPENFLUX_MODEL_TESTS=1 pytest tests/test_engine_e2e.py
"""

import os

import pytest

if os.getenv("OPENFLUX_MODEL_TESTS") != "1":
    pytest.skip("set OPENFLUX_MODEL_TESTS=1 to run model tests", allow_module_level=True)

import soundfile as sf  # noqa: E402

from openflux.config import Settings  # noqa: E402
from openflux.engine.build import build_engine  # noqa: E402
from openflux.engine.replay import replay  # noqa: E402
from openflux.stt.base import pieces_text  # noqa: E402
from openflux.turn import TurnParams  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "data")


@pytest.fixture(scope="module")
def engine():
    return build_engine(Settings())


def _audio(name="two_turns.wav"):
    audio, _ = sf.read(os.path.join(DATA, name), dtype="float32")
    return audio


def _run(engine, packet, audio=None):
    audio = _audio() if audio is None else audio
    st = engine.new_stream()
    ticks = []
    for i in range(0, len(audio), packet):
        ticks += st.feed(audio[i: i + packet])
    ticks += st.finish()
    return ticks


def _texts(ticks):
    return [([p.text for p in t.stt.pieces], t.stt.eou) for t in ticks]


def test_transcript(engine):
    text = pieces_text([p for t in _run(engine, 320) for p in t.stt.pieces]).lower()
    assert "table for two people tomorrow evening" in text
    assert "three people instead" in text


def test_packet_size_does_not_change_output(engine):
    a = [p for x, _ in _texts(_run(engine, 320)) for p in x]
    b = [p for x, _ in _texts(_run(engine, 4096)) for p in x]
    assert a == b


def test_state_does_not_grow(engine):
    st = engine.new_stream()
    audio = _audio()
    for _ in range(3):
        for i in range(0, len(audio), 2560):
            st.feed(audio[i: i + 2560])
    assert st.stt.run.dec is not None and not hasattr(st.stt.run.dec, "alignments")  # decoder state only
    assert st.stt.run.pending.shape[1] < 16 and st.stt.feat.audio.size < 4096
    assert st.audio.size <= 10 * 16000 and len(st.vad.changes) <= 64


def test_transcribe_does_not_leave_dropout_on(engine):
    """Regression (Phase 1): NeMo transcribe() leaves modules in train mode -> random streaming output."""
    before = _texts(_run(engine, 2560))
    engine.stt.model.transcribe([_audio()], batch_size=1, verbose=False)
    assert _texts(_run(engine, 2560)) == before


def test_vad_marks_the_pauses(engine):
    ticks = _run(engine, 320)
    assert max(t.vad_silence_s for t in ticks) > 0.5  # two_turns has a long pause
    assert any(t.vad_silence_s == 0 for t in ticks)


def test_three_turns_with_hesitation_flux_events(engine):
    """Exit test (Phase 3, again in Phase 5): 3 utterances, one with a 0.7 s mid-sentence pause
    -> exactly 3 EndOfTurns, ended by the turn signals (not the timeout)."""
    r = replay(engine, _audio("three_turns.wav"), params=TurnParams(eot_threshold=0.7, eager_eot_threshold=0.5))
    trace = [(e.event, e.transcript, e.end_of_turn_confidence, e.audio_window_end)
             for e in r.events if e.event != "Update"]
    assert [e.transcript for e in r.ends] == [
        "Hi, I need to change my flight to Boston.",
        "I was thinking maybe next Friday morning if there is a seat available.",
        "What would the change fee be?",
    ], trace
    assert all(e.trigger == "model" for e in r.ends), trace
    eager = [e.transcript for e in r.events if e.event == "EagerEndOfTurn"]
    assert all(e.transcript in eager for e in r.ends), trace  # every EndOfTurn was announced


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="CUDA graphs need a GPU")
def test_cuda_graph_encoders_match_eager(engine):
    """The CUDA-graph encoder step (Phase 4) gives exactly the eager output, alone and batched
    (3 streams -> padded into the 4-stream graph)."""
    from openflux.engine.stream import Engine
    from openflux.stt.nemo.adapter import NemoStreamingSTT

    stt = engine.stt
    graphed = Engine(NemoStreamingSTT(stt.model, stt.model_info, stt.device, cuda_graphs=True, max_batch=8),
                     vad=engine.vad)
    assert graphed.cuda_graphs
    eager = _texts(_run(engine, 2560))
    assert _texts(_run(graphed, 2560)) == eager
    assert graphed.stt.runner._graphs, "steady-state steps should have used a graph"

    audio = _audio()
    streams = [graphed.new_stream() for _ in range(3)]
    got = [[] for _ in streams]
    for i in range(0, len(audio) + 2560, 2560):
        live = [s for s in streams if not s.input_closed]
        if i < len(audio):
            graphed.ingest_streams(live, [audio[i: i + 2560]] * len(live))
        else:
            for s in live:
                s.close_input()
        while any(s.ready() for s in streams):
            ready = [k for k, s in enumerate(streams) if s.ready()]
            for k, t in zip(ready, graphed.step_streams([streams[k] for k in ready])):
                got[k] += _texts([t])
    for g in got:
        assert g == eager
