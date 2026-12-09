"""/debug/stream over a real WebSocket (Starlette TestClient) with the fake engine."""

import dataclasses
import json
import os
import sys

os.environ["OPENFLUX_LOAD_MODELS"] = "0"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEngine, audio_for  # noqa: E402

import openflux.app as appmod  # noqa: E402
from openflux.scheduler import Scheduler  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(appmod, "settings", dataclasses.replace(appmod.settings, debug_endpoints=True))
    eng = FakeEngine()
    sch = Scheduler(eng, max_streams=1, max_backlog_seconds=60, idle_wait=0.005)
    sch.start()
    monkeypatch.setattr(appmod.state, "engine", eng)
    monkeypatch.setattr(appmod.state, "scheduler", sch)
    with TestClient(appmod.app) as c:
        yield c
    sch.stop()


def _drain(ws):
    msgs = []
    while True:
        try:
            msgs.append(json.loads(ws.receive_text()))
        except Exception:  # server closed the socket
            return msgs


def test_stream_round_trip(client):
    with client.websocket_connect("/debug/stream") as ws:
        ws.send_bytes(audio_for([11, 12, 13]))
        ws.send_text(json.dumps({"type": "CloseStream"}))
        msgs = _drain(ws)
    assert [m["pieces"] for m in msgs] == [["w11"], ["w12"], ["w13"]]
    assert msgs[0]["type"] == "Tick" and msgs[0]["text"] == "w11" and msgs[0]["eou"] is False
    assert [m["start"] for m in msgs] == [0.0, 0.16, 0.32]


def test_at_capacity_rejected(client):
    with client.websocket_connect("/debug/stream") as first:
        first.send_bytes(audio_for([1]))
        with client.websocket_connect("/debug/stream") as second:
            msg = json.loads(second.receive_text())
            assert (msg["type"], msg["code"]) == ("Error", "AT_CAPACITY")


def test_disabled_by_default(monkeypatch, client):
    monkeypatch.setattr(appmod, "settings", dataclasses.replace(appmod.settings, debug_endpoints=False))
    with client.websocket_connect("/debug/stream") as ws:
        assert json.loads(ws.receive_text())["code"] == "NOT_ENABLED"


def test_ready_reports_stream_stats(client):
    body = client.get("/ready").json()
    assert body["ready"] is True
    assert body["streams"]["max"] == 1


def test_stats_endpoint_reports_recent_load(client):
    with client.websocket_connect("/debug/stream") as ws:
        ws.send_bytes(audio_for([1, 2, 3, 4]))
        ws.send_text(json.dumps({"type": "CloseStream"}))
        _drain(ws)
    body = client.get("/stats").json()
    st = body["streams"]
    assert body["ready"] is True and body["gpu"] is None  # fake engine: no GPU
    assert st["steps"] == 4 and st["max"] == 1
    assert st["recent_p95_round_ms"] >= st["recent_p50_round_ms"] >= 0
    assert 0 <= st["busy"] <= 1 and st["audio_x_realtime"] > 0
    assert st["round_budget_ms"] == 160.0


def test_stats_not_ready_without_models(monkeypatch, client):
    monkeypatch.setattr(appmod.state, "scheduler", None)
    r = client.get("/stats")
    assert r.status_code == 503 and r.json()["ready"] is False
