"""/v2/listen over a real WebSocket with the fake engine: protocol shape and turn flow."""

import json
import os
import sys

os.environ["OPENFLUX_LOAD_MODELS"] = "0"

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from fakes import DONE, EOU, SILENCE, STEP, FakeEngine, audio_for  # noqa: E402

import openflux.app as appmod  # noqa: E402
from openflux.scheduler import Scheduler  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    eng = FakeEngine(special_tokens=True)
    sch = Scheduler(eng, max_streams=2, max_backlog_seconds=60, idle_wait=0.005)
    sch.start()
    monkeypatch.setattr(appmod.state, "engine", eng)
    monkeypatch.setattr(appmod.state, "scheduler", sch)
    pin_settings(monkeypatch)
    with TestClient(appmod.app) as c:
        yield c
    sch.stop()


def pin_settings(monkeypatch):
    """The defaults these tests assume, whatever .env says."""
    import dataclasses

    monkeypatch.setattr(appmod, "settings", dataclasses.replace(
        appmod.settings, default_eot_threshold=0.7, default_eot_timeout_ms=5000, record_dir="", smart_turn=True,
        turn_stop_ms=200, turn_fallback_seconds=3.0, model_eou_confidence=0.6, api_keys=frozenset()))


def run(client, tokens, query="", before_close=None):
    """Stream fake audio, close, return all server messages."""
    msgs = []
    with client.websocket_connect(f"/v2/listen{query}") as ws:
        msgs.append(json.loads(ws.receive_text()))
        ws.send_bytes(audio_for(tokens))
        if before_close:
            before_close(ws)
        ws.send_text(json.dumps({"type": "CloseStream"}))
        while True:
            try:
                msgs.append(json.loads(ws.receive_text()))
            except Exception:
                break
    return msgs


def turns(msgs):
    return [(m["event"], m["transcript"], m.get("trigger")) for m in msgs if m["type"] == "TurnInfo"
            and m["event"] != "Update"]


def test_connected_first_and_sequence_ids(client):
    msgs = run(client, [5, 6, EOU] + [SILENCE] * 8)
    assert msgs[0]["type"] == "Connected" and msgs[0]["sequence_id"] == 0
    assert [m["sequence_id"] for m in msgs] == list(range(len(msgs)))
    assert len({m["request_id"] for m in msgs}) == 1


def test_one_turn_ends_on_eou(client):
    msgs = run(client, [5, 6, EOU] + [SILENCE] * 8)
    assert turns(msgs) == [("StartOfTurn", "W5", None), ("EndOfTurn", "W5 w6", "model")]
    end = [m for m in msgs if m.get("event") == "EndOfTurn"][0]
    assert end["turn_index"] == 0 and end["end_of_turn_confidence"] >= 0.7
    assert [w["word"] for w in end["words"]] == ["W5", "w6"] and end["words"][0]["confidence"] == 0.9
    assert end["audio_window_start"] == 0.0


def test_turn_ends_on_smart_turn_signal(client):
    """Smart Turn's verdict arrives as its own event and ends the turn right away."""
    msgs = run(client, [5, 6, DONE] + [SILENCE] * 3, "?eot_threshold=0.9")
    assert turns(msgs) == [("StartOfTurn", "W5", None), ("EndOfTurn", "W5 w6", "model")]
    end = [m for m in msgs if m.get("event") == "EndOfTurn"][0]
    assert end["audio_window_end"] == 0.48  # at the DONE step, not 3 silent steps later
    assert end["end_of_turn_confidence"] >= 0.9


def test_two_turns_and_turn_index(client):
    msgs = run(client, [5, EOU] + [SILENCE] * 6 + [7, EOU] + [SILENCE] * 6)
    ends = [m for m in msgs if m.get("event") == "EndOfTurn"]
    assert [(e["turn_index"], e["transcript"]) for e in ends] == [(0, "W5"), (1, "W7")]


def test_eager_and_resumed(client):
    msgs = run(client, [5, EOU, 6, EOU] + [SILENCE] * 10, "?eot_threshold=0.9&eager_eot_threshold=0.6")
    assert [t[0] for t in turns(msgs)] == ["StartOfTurn", "EagerEndOfTurn", "TurnResumed", "EagerEndOfTurn",
                                           "EndOfTurn"]


def test_open_turn_closed_at_end_of_stream(client):
    msgs = run(client, [5, 6])
    assert turns(msgs)[-1] == ("EndOfTurn", "W5 w6", "end_of_stream")


def test_force_end_turn(client):
    import time

    def force(ws):
        time.sleep(0.3)  # let the scheduler process the audio first
        ws.send_text(json.dumps({"type": "ForceEndTurn"}))

    msgs = run(client, [5, 6], before_close=force)
    assert ("EndOfTurn", "W5 w6", "manual") in turns(msgs)


def test_configure(client):
    got = []

    def configure(ws):
        ws.send_text(json.dumps({"type": "Configure", "thresholds": {"eot_threshold": 0.8}}))
        ws.send_text(json.dumps({"type": "Configure", "thresholds": {"eager_eot_threshold": 0.85}}))
        ws.send_text(json.dumps({"type": "Bogus"}))

    msgs = run(client, [SILENCE], before_close=configure)
    types = [m["type"] for m in msgs]
    ok = next(m for m in msgs if m["type"] == "ConfigureSuccess")
    assert ok["thresholds"]["eot_threshold"] == 0.8
    assert "ConfigureFailure" in types  # eager 0.85 > eot 0.8
    assert any(m["type"] == "Warning" and m["code"] == "UNKNOWN_MESSAGE" for m in msgs)


@pytest.mark.parametrize("query,needle", [("?eot_threshold=0.2", "eot_threshold"),
                                          ("?eot_threshold=0.6&eager_eot_threshold=0.8", "eager"),
                                          ("?encoding=opus", "encoding")])
def test_bad_params(client, query, needle):
    with client.websocket_connect(f"/v2/listen{query}") as ws:
        m = json.loads(ws.receive_text())
    assert m["type"] == "Error" and m["code"] == "BAD_REQUEST" and needle in m["description"]


def test_unsupported_param_warns(client):
    msgs = run(client, [SILENCE], "?keyterm=OpenFlux&model=flux-general-en")
    assert any(m["type"] == "Warning" and m["code"] == "UNSUPPORTED_PARAMETER" for m in msgs)


def test_mulaw_8k_is_accepted(client):
    with client.websocket_connect("/v2/listen?encoding=mulaw&sample_rate=8000") as ws:
        assert json.loads(ws.receive_text())["type"] == "Connected"
        ws.send_bytes(bytes([0xFF]) * (STEP // 2))  # 160 ms of mu-law silence at 8 kHz
        ws.send_text(json.dumps({"type": "CloseStream"}))


def test_not_ready_without_models(monkeypatch):
    monkeypatch.setattr(appmod.state, "scheduler", None)
    with TestClient(appmod.app) as c, c.websocket_connect("/v2/listen") as ws:
        assert json.loads(ws.receive_text())["code"] == "NOT_READY"


@pytest.fixture
def slow(monkeypatch):
    """An engine that takes 50 ms per 160 ms step, so a backlog builds up."""
    eng = FakeEngine(special_tokens=True, step_delay=0.05)
    sch = Scheduler(eng, max_streams=2, max_backlog_seconds=60, idle_wait=0.005)
    sch.start()
    monkeypatch.setattr(appmod.state, "engine", eng)
    monkeypatch.setattr(appmod.state, "scheduler", sch)
    pin_settings(monkeypatch)
    with TestClient(appmod.app) as c:
        yield c, eng, sch
    sch.stop()


def test_disconnect_after_close_stream_cancels_backlog(slow):
    import time

    client, eng, sch = slow
    with client.websocket_connect("/v2/listen") as ws:
        ws.receive_text()  # Connected
        ws.send_bytes(audio_for([5] * 100))  # 100 steps = 5 s of work
        ws.send_text(json.dumps({"type": "CloseStream"}))
        time.sleep(0.2)
    # client gone: the stream must be dropped well before its 5 s backlog is done
    deadline = time.time() + 1.0
    while sch.stats.active_streams and time.time() < deadline:
        time.sleep(0.02)
    assert sch.stats.active_streams == 0
    assert len(eng.log) < 50


def test_audio_after_close_stream_is_ignored(slow):
    client, eng, sch = slow
    msgs = []
    with client.websocket_connect("/v2/listen") as ws:
        msgs.append(json.loads(ws.receive_text()))
        ws.send_bytes(audio_for([5, 6]))
        ws.send_text(json.dumps({"type": "CloseStream"}))
        for _ in range(5):
            ws.send_bytes(audio_for([7]))  # late packets, as a browser may still send
        while True:
            try:
                msgs.append(json.loads(ws.receive_text()))
            except Exception:
                break
    assert turns(msgs)[-1] == ("EndOfTurn", "W5 w6", "end_of_stream")
    assert 7 not in [t for _, t in eng.log]


def test_record_dir_saves_audio_and_events(client, monkeypatch, tmp_path):
    import dataclasses
    import time
    import wave

    monkeypatch.setattr(appmod, "settings", dataclasses.replace(appmod.settings, record_dir=str(tmp_path)))
    run(client, [5, 6, EOU] + [SILENCE] * 3)
    deadline = time.time() + 2
    while len(list(tmp_path.glob("*.json"))) < 1 and time.time() < deadline:
        time.sleep(0.02)
    (wav,) = tmp_path.glob("*.wav")
    with wave.open(str(wav)) as w:
        assert w.getframerate() == 16000 and w.getnframes() == 6 * STEP
    data = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert data["events"][0]["type"] == "Connected"
    assert any(e.get("event") == "EndOfTurn" for e in data["events"])
