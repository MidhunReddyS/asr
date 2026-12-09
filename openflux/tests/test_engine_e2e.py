"""End-to-end engine test with the real models. Slow; runs only with OPENFLUX_MODEL_TESTS=1.

    OPENFLUX_MODEL_TESTS=1 pytest tests/test_engine_e2e.py
"""

import os

import pytest

if os.getenv("OPENFLUX_MODEL_TESTS") != "1":
    pytest.skip("set OPENFLUX_MODEL_TESTS=1 to run model tests", allow_module_level=True)

import soundfile as sf  # noqa: E402

from openflux.config import Settings  # noqa: E402
from openflux.engine.models import load_all  # noqa: E402
from openflux.engine.stream import Engine  # noqa: E402

WAV = os.path.join(os.path.dirname(__file__), "data", "two_turns.wav")


@pytest.fixture(scope="module")
def engine():
    s = Settings()
    return Engine(load_all(s.asr_model, s.eou_model, s.device, list(s.asr_att_context)))


def _run(engine, packet):
    audio, sr = sf.read(WAV, dtype="float32")
    st = engine.new_stream()
    ticks = []
    for i in range(0, len(audio), packet):
        ticks += st.feed(audio[i: i + packet])
    ticks += st.finish()
    return ticks


def _turns(engine, ticks):
    turns, cur = [], []
    for t in ticks:
        cur += t.asr.tokens
        if t.eou_emitted:
            turns.append(engine.detokenize(cur))
            cur = []
    return turns, engine.detokenize(cur)


def test_two_turns_detected(engine):
    turns, rest = _turns(engine, _run(engine, 320))
    assert len(turns) == 2, turns  # needs the EOU-model reset after each <EOU>
    assert "table for two people tomorrow evening" in turns[0]
    assert "three people instead" in turns[1]
    assert rest.strip() == ""


def test_packet_size_does_not_change_output(engine):
    a = [t.asr.tokens for t in _run(engine, 320)]
    b = [t.asr.tokens for t in _run(engine, 4096)]
    assert sum(a, []) == sum(b, [])


def test_state_does_not_grow(engine):
    st = engine.new_stream()
    audio, _ = sf.read(WAV, dtype="float32")
    for _ in range(3):
        for i in range(0, len(audio), 2560):
            st.feed(audio[i: i + 2560])
    assert st.asr.dec is not None and not hasattr(st.asr.dec, "alignments")  # decoder state only
    assert st.asr.pending.shape[1] < 16 and st.feat.audio.size < 4096


def test_transcribe_does_not_leave_dropout_on(engine):
    """Regression (Phase 1): NeMo transcribe() leaves modules in train mode -> random streaming output."""
    before = [t.asr.tokens for t in _run(engine, 2560)]
    audio, _ = sf.read(WAV, dtype="float32")
    engine.asr.model.transcribe([audio], batch_size=1, verbose=False)
    after = [t.asr.tokens for t in _run(engine, 2560)]
    assert sum(after, []) == sum(before, [])


def test_three_turns_with_hesitation_flux_events(engine):
    """Phase 3 exit test: 3 utterances (one with a 0.7 s mid-sentence pause) -> exactly 3 EndOfTurns."""
    from openflux.listen import tick_to_input
    from openflux.turn import TurnManager, TurnParams

    audio, _ = sf.read(os.path.join(os.path.dirname(__file__), "data", "three_turns.wav"), dtype="float32")
    st = engine.new_stream()
    tm = TurnManager(engine, TurnParams(eot_threshold=0.9, eager_eot_threshold=0.6))
    events = []
    for i in range(0, len(audio), 320):
        for tick in st.feed(audio[i: i + 320]):
            events += tm.on_tick(tick_to_input(tick, engine.frame_seconds))
    for tick in st.finish():
        events += tm.on_tick(tick_to_input(tick, engine.frame_seconds))
    events += tm.finish()
    ends = [e for e in events if e.event == "EndOfTurn"]
    assert [e.transcript for e in ends] == [
        "Hi, I need to change my flight to Boston",
        "I was thinking maybe next Friday morning if there is a seat available",
        "What would the change fee be",
    ]
    assert all(e.trigger == "model" for e in ends)
    # every EndOfTurn was announced by an EagerEndOfTurn with the same transcript
    eager = [e.transcript for e in events if e.event == "EagerEndOfTurn"]
    assert all(e.transcript in eager for e in ends)


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="CUDA graphs need a GPU")
def test_cuda_graph_encoders_match_eager(engine):
    """The CUDA-graph encoder step (Phase 4) gives exactly the eager output, alone and batched
    (3 streams -> padded into the 4-stream graph)."""
    graphed = Engine(engine.models, cuda_graphs=True, max_batch=8)
    assert graphed.cuda_graphs
    eager = [(t.asr.tokens, t.eou_emitted) for t in _run(engine, 2560)]
    assert [(t.asr.tokens, t.eou_emitted) for t in _run(graphed, 2560)] == eager
    assert graphed.asr._graphs, "steady-state steps should have used a graph"

    audio, _ = sf.read(WAV, dtype="float32")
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
                got[k].append((t.asr.tokens, t.eou_emitted))
    for g in got:
        assert g == eager
