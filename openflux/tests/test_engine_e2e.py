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


def test_batched_finalize_matches_one_at_a_time(engine):
    """Flushing several streams together gives each the same words as flushing it alone."""
    audio = _audio("three_turns.wav")
    cuts = [2.0, 2.56, 3.12, 3.33]  # different points in a step: different remaining chunk lengths

    def fed(cut):
        st = engine.new_stream()
        n = int(cut * engine.sample_rate)
        for i in range(0, n, 320):
            st.feed(audio[i: min(i + 320, n)])
        return st

    solo = [engine.finalize_streams([fed(c)])[0] for c in cuts]
    batch = engine.finalize_streams([fed(c) for c in cuts])
    for a, b in zip(solo, batch):
        assert [p.text for p in a.stt.pieces] == [p.text for p in b.stt.pieces]
        assert a.stt.final and b.stt.final and (a.stt.start, a.stt.end) == (b.stt.start, b.stt.end)


def test_finalize_stops_at_the_cut_and_keeps_the_next_sentence(engine):
    """With a short pause the next sentence may already be in when the flush runs: it must not be
    flushed into this turn, nor lost; it goes to the fresh model (live mic bug: "Hello, I. I would")."""
    audio = _audio("two_turns.wav")
    st = engine.new_stream()
    cut = 0.80  # "Hello" ends at 0.52 s, "I" starts at 0.88 s (a 0.34 s pause)
    n = int(1.6 * engine.sample_rate)  # the flush runs late: "I would" has started
    c = int(cut * engine.sample_rate)
    turn = []
    for i in range(0, c, 320):  # steps run while the pause goes on ...
        turn += [p for t in st.feed(audio[i: min(i + 320, c)]) for p in t.stt.pieces]
    st.ingest(audio[c:n])  # ... then audio arrives before the flush runs: "I would" has started
    (flush,) = engine.finalize_streams([st], [cut])
    assert pieces_text(turn + flush.stt.pieces) == "Hello."
    rest = []
    for i in range(n, len(audio), 320):
        rest += [p for t in st.feed(audio[i: i + 320]) for p in t.stt.pieces]
    rest += [p for t in st.finish() for p in t.stt.pieces]
    assert pieces_text(rest).startswith("I would like to book a table")


def test_multilingual_prompt_path_end_to_end(engine, monkeypatch):
    """The multilingual code path (per-stream language prompt in the batched runner, CUDA graphs
    included) on the real model, without a multilingual checkpoint: the English model gets a
    prompt projection that passes the encoder output through unchanged for "en-US" and scrambles
    it for "xx-XX". Two streams in ONE batch must each get their own language: en-US gives exactly
    the plain model's text, xx-XX does not."""
    import numpy as np
    import torch

    import openflux.stt.nemo.runner as runner_mod
    from openflux.stt.nemo.adapter import NemoStreamingSTT

    stt0 = engine.stt
    m = stt0.model
    d = int(m.cfg.encoder.d_model)
    n_prompts = 4
    langs = {"auto": 0, "en-US": 1, "xx-XX": 3}
    kernel = torch.nn.Sequential(torch.nn.Linear(d + n_prompts, 2 * d), torch.nn.ReLU(), torch.nn.Linear(2 * d, d))
    with torch.no_grad():  # relu(x) - relu(-x) = x; prompt 3 adds a large offset to every value
        for lin in (kernel[0], kernel[2]):
            lin.weight.zero_()
            lin.bias.zero_()
        eye = torch.eye(d)
        kernel[0].weight[:d, :d] = eye
        kernel[0].weight[d:, :d] = -eye
        kernel[0].weight[:d, d + 3] = 3.0
        kernel[2].weight[:, :d] = eye
        kernel[2].weight[:, d:] = -eye
    m.prompt_kernel = kernel.to(stt0.runner.device)
    monkeypatch.setattr(m, "concat", True, raising=False)
    monkeypatch.setattr(m, "num_prompts", n_prompts, raising=False)
    monkeypatch.setattr(runner_mod, "prompt_dictionary", lambda model: dict(langs))
    try:
        stt = NemoStreamingSTT(m, stt0.model_info, stt0.device, cuda_graphs=stt0.cuda_graphs, name="fake-multi")
        assert stt.info.languages == list(langs) and stt.info.default_language == "auto"
        eng = build_engine(Settings(), stt=stt, smart_turn=False)

        audio = _audio()
        streams = [eng.new_stream(language="en-US"), eng.new_stream(language="xx")]
        pieces = [[], []]
        for i in range(0, len(audio), 2560):
            eng.ingest_streams(streams, [audio[i: i + 2560]] * 2)
            while all(s.ready() for s in streams):
                for k, t in enumerate(eng.step_streams(streams)):
                    pieces[k] += t.stt.pieces
        for s in streams:
            s.close_input()
        for k, s in enumerate(streams):
            for t in s.finish():
                pieces[k] += t.stt.pieces
        plain = pieces_text([p for t in _run(engine, 2560) for p in t.stt.pieces])
        assert pieces_text(pieces[0]) == plain
        assert pieces_text(pieces[1]) != plain
        assert np.all([isinstance(p.text, str) for p in pieces[1]])
    finally:
        del m.prompt_kernel
